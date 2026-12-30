"""Kesayri-Colab 0.1 — architecture blueprint implementation.

Two orthogonal axes grafted across 4 phases on one base checkpoint:
  Phase 1: Flat Base     (2 Prelude + 8 Middle + 2 Coda, RoPE, QK-Norm, SwiGLU, GQA)
  Phase 2: + Loop + RTP  (3 progressive bottleneck gates, pass_emb, FiLM, Hybrid KV, RTP)
  Phase 3: + Plastic M   (2 contractive chunk-wise Delta memory blocks framing Middle)
  Phase 4: Character SFT (same Phase 3 model, trained with pure AdamW on dialogue + QA)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class ModelConfig:
    vocab_size: int = 32768
    dim: int = 384
    ffn_dim: int = 1024
    n_prelude: int = 2
    n_middle: int = 8
    n_coda: int = 2
    n_heads: int = 6
    n_kv_heads: int = 2
    head_dim: int = 64
    rope_theta: float = 50000.0
    max_seq_len: int = 2048
    kv_window: int = 256
    max_loops: int = 4
    gate_rank: int = 32
    loop_arch: str = "gated"  # "gated" (convex ProgressiveGate) | "anchored" (Huginn Prelude re-injection)
    plastic_heads: int = 6
    plastic_dim: int = 64
    chunk_size: int = 64
    norm_eps: float = 1e-6
    phase: int = 1

    @property
    def n_total_layers(self) -> int:
        return self.n_prelude + self.n_middle + self.n_coda

    @property
    def enable_loop(self) -> bool:
        return self.phase >= 2

    @property
    def enable_plastic(self) -> bool:
        return self.phase >= 3

    @classmethod
    def mini(cls, phase: int = 1) -> "ModelConfig":
        """Local RTX 5060 8 GB profile (~31.47M -> 31.59M -> 32.78M params)."""
        return cls(
            vocab_size=32768,
            dim=384,
            ffn_dim=1024,
            n_prelude=2,
            n_middle=8,
            n_coda=2,
            n_heads=6,
            n_kv_heads=2,
            head_dim=64,
            rope_theta=50000.0,
            max_seq_len=2048,
            kv_window=256,
            max_loops=4,
            gate_rank=32,
            plastic_heads=6,
            plastic_dim=64,
            chunk_size=64,
            phase=phase,
        )

    @classmethod
    def main(cls, phase: int = 1) -> "ModelConfig":
        """Colab A100 profile (~100.68M -> 101.08M -> 105.82M params, exact 2x width)."""
        return cls(
            vocab_size=32768,
            dim=768,
            ffn_dim=2048,
            n_prelude=2,
            n_middle=8,
            n_coda=2,
            n_heads=12,
            n_kv_heads=4,
            head_dim=64,
            rope_theta=50000.0,
            max_seq_len=4096,
            kv_window=512,
            max_loops=4,
            gate_rank=64,
            plastic_heads=6,
            plastic_dim=128,
            chunk_size=64,
            phase=phase,
        )

    def to_dict(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in self.__dataclass_fields__}

    @classmethod
    def from_dict(cls, data: dict[str, Any], phase_override: int | None = None) -> "ModelConfig":
        cfg = cls(**data)
        if phase_override is not None:
            cfg.phase = phase_override
        return cfg


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (self.weight.numel(),), self.weight.to(x.dtype), self.eps)
        out = x.float() * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (out * self.weight.float()).to(x.dtype)


def precompute_rope(head_dim: int, max_seq_len: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_seq_len, dtype=torch.float32)
    angles = torch.outer(pos, freqs)  # [max_seq_len, head_dim // 2]
    return torch.cos(angles), torch.sin(angles)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D], cos/sin: [T, D//2]
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    c = cos.to(x.dtype).unsqueeze(0).unsqueeze(0)
    s = sin.to(x.dtype).unsqueeze(0).unsqueeze(0)
    out = torch.stack((x_even * c - x_odd * s, x_even * s + x_odd * c), dim=-1)
    return out.flatten(-2)


class Attention(nn.Module):
    """Grouped-Query Attention with QK-Norm, RoPE, and optional sliding-window KV cache."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.n_rep = cfg.n_heads // cfg.n_kv_heads
        self.head_dim = cfg.head_dim

        self.w_q = nn.Linear(cfg.dim, cfg.n_heads * cfg.head_dim, bias=False)
        self.w_k = nn.Linear(cfg.dim, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.w_v = nn.Linear(cfg.dim, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.w_o = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.dim, bias=False)

        # QK-Norm stabilizes attention logits under Muon and multi-pass looping.
        self.q_norm = RMSNorm(cfg.head_dim, eps=cfg.norm_eps)
        self.k_norm = RMSNorm(cfg.head_dim, eps=cfg.norm_eps)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        window_size: int | None = None,
        window_mask: torch.Tensor | None = None,
        kv_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        cache_key: str | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.w_q(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        past_len = 0
        if kv_cache is not None and cache_key is not None:
            if cache_key in kv_cache:
                k_past, v_past = kv_cache[cache_key]
                past_len = k_past.size(2)
                k = torch.cat((k_past, k), dim=2)
                v = torch.cat((v_past, v), dim=2)
            # Hybrid KV: trim sliding-window cache on repeated passes so KV memory stays small.
            if window_size is not None and k.size(2) > window_size:
                k = k[:, :, -window_size:, :]
                v = v[:, :, -window_size:, :]
            kv_cache[cache_key] = (k, v)

        # Expand KV heads explicitly for universal SDPA support across causal & masked modes.
        if self.n_rep > 1:
            k_attn = k.repeat_interleave(self.n_rep, dim=1)
            v_attn = v.repeat_interleave(self.n_rep, dim=1)
        else:
            k_attn, v_attn = k, v

        if seq_len == 1 and kv_cache is not None:
            out = F.scaled_dot_product_attention(q, k_attn, v_attn, is_causal=False)
        elif window_size is None:
            if past_len == 0:
                out = F.scaled_dot_product_attention(q, k_attn, v_attn, is_causal=True)
            else:
                k_len = k_attn.size(2)
                q_pos = torch.arange(past_len, past_len + seq_len, device=x.device).unsqueeze(1)
                k_pos = torch.arange(k_len, device=x.device).unsqueeze(0)
                mask = k_pos <= q_pos
                out = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=mask)
        else:
            # Sliding-window causal mask: q attends to [q_pos - window_size + 1, q_pos].
            if window_mask is not None and past_len == 0 and kv_cache is None:
                mask = window_mask
            else:
                k_len = k_attn.size(2)
                q_abs_start = past_len
                k_abs_start = max(0, past_len + seq_len - k_len)
                q_pos = torch.arange(q_abs_start, q_abs_start + seq_len, device=x.device).unsqueeze(1)
                k_pos = torch.arange(k_abs_start, k_abs_start + k_len, device=x.device).unsqueeze(0)
                mask = (k_pos <= q_pos) & ((q_pos - k_pos) < window_size)
            out = F.scaled_dot_product_attention(q, k_attn, v_attn, attn_mask=mask)

        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        return self.w_o(out)


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.w_gate = nn.Linear(cfg.dim, cfg.ffn_dim, bias=False)
        self.w_up = nn.Linear(cfg.dim, cfg.ffn_dim, bias=False)
        self.w_down = nn.Linear(cfg.ffn_dim, cfg.dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.ffn = SwiGLU(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        film: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        window_size: int | None = None,
        window_mask: torch.Tensor | None = None,
        kv_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        cache_key: str | None = None,
    ) -> torch.Tensor:
        h = self.attn_norm(x)
        if film is not None:
            ag, ab, fg, fb = film
            h = h * (1.0 + ag) + ab
        x = x + self.attn(
            h,
            cos,
            sin,
            window_size=window_size,
            window_mask=window_mask,
            kv_cache=kv_cache,
            cache_key=cache_key,
        )

        h = self.ffn_norm(x)
        if film is not None:
            _, _, fg, fb = film
            h = h * (1.0 + fg) + fb
        x = x + self.ffn(h)
        return x


class ProgressiveGate(nn.Module):
    """Per-token bottleneck gate for Gated Progressive Updates.

    Initialized with W_up=0, b=-2.0 -> g ≈ 0.119 at step 0, giving repeated passes
    stronger gradient flow while staying gentle on the residual stream.
    """

    def __init__(self, dim: int, rank: int) -> None:
        super().__init__()
        self.down = nn.Linear(dim, rank, bias=False)
        self.up = nn.Linear(rank, dim, bias=True)
        nn.init.zeros_(self.up.weight)
        nn.init.constant_(self.up.bias, -2.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.up(F.silu(self.down(x))))


class PlasticDeltaMemory(nn.Module):
    """Contractive chunk-wise fast-weight Delta memory.

    Updates on chunk boundaries (C = 64):
        M_c = alpha_c * M_{c-1} + (1 / C) * sum_{i in c} beta_i * k_i (v_i - alpha_c M_{c-1}^T k_i)^T
    With ||k_i||_2 = 1 and alpha_c, beta_i in (0, 1), the transition stays contractive.
    Grafted via zero-init `res_gate` so Phase 2 output is preserved identically at step 0.
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.n_heads = cfg.plastic_heads
        self.head_dim = cfg.plastic_dim
        self.chunk_size = cfg.chunk_size
        inner_dim = self.n_heads * self.head_dim

        self.norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.w_q = nn.Linear(cfg.dim, inner_dim, bias=False)
        self.w_k = nn.Linear(cfg.dim, inner_dim, bias=False)
        self.w_v = nn.Linear(cfg.dim, inner_dim, bias=False)
        self.w_o = nn.Linear(inner_dim, cfg.dim, bias=False)

        self.w_alpha = nn.Linear(cfg.dim, self.n_heads, bias=True)
        self.w_beta = nn.Linear(cfg.dim, self.n_heads, bias=True)
        nn.init.constant_(self.w_alpha.bias, 2.0)   # gentle decay (~0.88) at init
        nn.init.zeros_(self.w_beta.bias)            # balanced write gate (0.50, steepest grad)

        self.res_gate = nn.Parameter(torch.zeros(cfg.dim))

    def empty_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, self.n_heads, self.head_dim, self.head_dim, dtype=torch.float32, device=device)

    def _project_qkv(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = h.shape
        q = self.w_q(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(h).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        q = F.normalize(q.float(), p=2, dim=-1, eps=1e-6)
        k = F.normalize(k.float(), p=2, dim=-1, eps=1e-6)
        return q, k, v.float()

    def _update_state(
        self,
        h_chunk: torch.Tensor,
        k_chunk: torch.Tensor,
        v_chunk: torch.Tensor,
        state: torch.Tensor,
    ) -> torch.Tensor:
        alpha_c = torch.sigmoid(self.w_alpha(h_chunk).mean(dim=1)).view(h_chunk.size(0), self.n_heads, 1, 1).float()
        beta_c = torch.sigmoid(self.w_beta(h_chunk)).transpose(1, 2).unsqueeze(-1).float()

        pred = alpha_c * torch.matmul(k_chunk, state)  # [B, H_p, L, d_p]
        err = v_chunk - pred
        delta = torch.matmul((k_chunk * beta_c).transpose(-1, -2), err) / float(self.chunk_size)
        return alpha_c * state + delta

    @torch.no_grad()
    def commit_chunk(self, x_chunk: torch.Tensor, state: torch.Tensor | None = None) -> torch.Tensor:
        """Update fast memory matrix M using a buffered chunk of hidden states (used by chat)."""
        bsz = x_chunk.size(0)
        if state is None:
            state = self.empty_state(bsz, x_chunk.device)
        h = self.norm(x_chunk)
        _, k, v = self._project_qkv(h)
        return self._update_state(h, k, v, state)

    def forward(
        self,
        x: torch.Tensor,
        state: torch.Tensor | None = None,
        update_memory: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = x.shape
        if state is None:
            state = self.empty_state(bsz, x.device)
        else:
            state = state.float()

        h = self.norm(x)
        q, k, v = self._project_qkv(h)
        outs: list[torch.Tensor] = []

        for start in range(0, seq_len, self.chunk_size):
            end = min(start + self.chunk_size, seq_len)
            y_c = torch.matmul(q[:, :, start:end, :], state)
            outs.append(y_c)
            if update_memory:
                state = self._update_state(h[:, start:end, :], k[:, :, start:end, :], v[:, :, start:end, :], state)

        y = torch.cat(outs, dim=2).transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        # Parameter-free RMSNorm lifts retrieved memory out of tiny scale/AdamW eps while keeping M=0 -> 0.
        y = F.rms_norm(y.float(), (y.size(-1),), None, 1e-6).to(x.dtype)
        out = x + self.res_gate.to(x.dtype) * self.w_o(y)
        return out, state


class KesayriModel(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.prelude = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_prelude)])
        self.middle = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_middle)])
        self.coda = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_coda)])
        self.final_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)

        cos, sin = precompute_rope(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._win_mask_cache: dict[tuple[int, int, torch.device], torch.Tensor] = {}

        if cfg.enable_loop:
            if cfg.loop_arch == "anchored":
                self.loop_gates = None
                self.loop_inject_norm = RMSNorm(cfg.dim, eps=cfg.norm_eps)
                self.loop_inject = nn.Linear(cfg.dim, cfg.dim, bias=False)
            else:
                self.loop_gates = nn.ModuleList(
                    [ProgressiveGate(cfg.dim, cfg.gate_rank) for _ in range(cfg.max_loops - 1)]
                )
                self.loop_inject_norm = None
                self.loop_inject = None
            self.pass_emb = nn.Parameter(torch.zeros(cfg.max_loops, cfg.dim))
            self.middle_film = nn.Parameter(torch.zeros(cfg.max_loops, cfg.n_middle, 4, cfg.dim))
            self.rtp_head = nn.Linear(cfg.dim, 1, bias=True)
        else:
            self.loop_gates = None
            self.loop_inject_norm = None
            self.loop_inject = None
            self.pass_emb = None
            self.middle_film = None
            self.rtp_head = None

        if cfg.enable_plastic:
            self.plastic_pre = PlasticDeltaMemory(cfg)
            self.plastic_post = PlasticDeltaMemory(cfg)
        else:
            self.plastic_pre = None
            self.plastic_post = None

        self._init_weights()

    def _init_weights(self) -> None:
        resid_scale = 0.02 / math.sqrt(2 * self.cfg.n_total_layers)
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                if name.endswith("w_o") or name.endswith("w_down"):
                    nn.init.normal_(module.weight, mean=0.0, std=resid_scale)
                else:
                    nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

        if self.cfg.enable_loop:
            if self.loop_gates is not None:
                for gate in self.loop_gates:
                    nn.init.zeros_(gate.up.weight)
                    nn.init.constant_(gate.up.bias, -2.0)
            if self.loop_inject is not None:
                nn.init.zeros_(self.loop_inject.weight)
            nn.init.zeros_(self.pass_emb)
            nn.init.zeros_(self.middle_film)
            nn.init.zeros_(self.rtp_head.weight)
            nn.init.constant_(self.rtp_head.bias, -1.0)

        if self.cfg.enable_plastic:
            for pm in (self.plastic_pre, self.plastic_post):
                nn.init.normal_(pm.w_o.weight, mean=0.0, std=0.02)
                nn.init.constant_(pm.w_alpha.bias, 2.0)
                nn.init.zeros_(pm.w_beta.bias)
                nn.init.zeros_(pm.res_gate)

    def graft_from(self, state_dict: dict[str, torch.Tensor]) -> tuple[list[str], list[str]]:
        """Load weights from an earlier phase checkpoint while preserving newly grafted modules."""
        clean_sd = {k: v for k, v in state_dict.items() if not k.startswith(("rope_cos", "rope_sin"))}
        missing, unexpected = self.load_state_dict(clean_sd, strict=False)
        if unexpected:
            raise ValueError(f"Unexpected keys while grafting checkpoint: {unexpected}")
        return missing, unexpected

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        emb = self.tok_emb.weight.numel()
        loop = 0
        if self.cfg.enable_loop:
            if self.loop_gates is not None:
                loop += sum(p.numel() for p in self.loop_gates.parameters())
            if self.loop_inject is not None:
                loop += sum(p.numel() for p in self.loop_inject.parameters())
            if self.loop_inject_norm is not None:
                loop += sum(p.numel() for p in self.loop_inject_norm.parameters())
            loop += (
                self.pass_emb.numel()
                + self.middle_film.numel()
                + sum(p.numel() for p in self.rtp_head.parameters())
            )
        plastic = 0
        if self.cfg.enable_plastic:
            plastic = sum(p.numel() for p in self.plastic_pre.parameters()) + sum(
                p.numel() for p in self.plastic_post.parameters()
            )
        body = total - emb - loop - plastic
        return {"total": total, "body": body, "emb": emb, "loop": loop, "plastic": plastic}

    def rtp_logit(self, h: torch.Tensor) -> torch.Tensor:
        """Parameter-free RMSNorm before rtp_head prevents raw-activation gradient spikes."""
        h_norm = F.rms_norm(h.float(), (h.size(-1),), None, self.cfg.norm_eps)
        return self.rtp_head(h_norm.to(self.rtp_head.weight.dtype))

    def _get_window_mask(self, seq_len: int, window_size: int, device: torch.device) -> torch.Tensor:
        key = (seq_len, window_size, device)
        mask = self._win_mask_cache.get(key)
        if mask is None:
            pos = torch.arange(seq_len, device=device)
            mask = (pos.unsqueeze(0) <= pos.unsqueeze(1)) & ((pos.unsqueeze(1) - pos.unsqueeze(0)) < window_size)
            self._win_mask_cache[key] = mask
        return mask

    def _run_middle_pass(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pass_idx: int,
        kv_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        if self.cfg.enable_loop:
            x = x + self.pass_emb[pass_idx].to(x.dtype)
        window_size = (
            None
            if self.cfg.loop_arch == "anchored"
            else (self.cfg.kv_window if pass_idx >= 1 else None)
        )
        window_mask = (
            self._get_window_mask(x.size(1), window_size, x.device)
            if (window_size is not None and kv_cache is None)
            else None
        )

        for layer_idx, blk in enumerate(self.middle):
            film = None
            if self.cfg.enable_loop:
                f = self.middle_film[pass_idx, layer_idx].to(x.dtype)
                film = (f[0], f[1], f[2], f[3])
            cache_key = f"mid_p{pass_idx}_l{layer_idx}" if kv_cache is not None else None
            x = blk(
                x,
                cos,
                sin,
                film=film,
                window_size=window_size,
                window_mask=window_mask,
                kv_cache=kv_cache,
                cache_key=cache_key,
            )
        return x

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        n_loops: int | None = None,
        lambda_ponder: float = 0.0,
        loop_mode: str = "rtp",
        target_loops: float | None = None,
        plastic_states: tuple[torch.Tensor | None, torch.Tensor | None] | None = None,
        use_grad_ckpt: bool = False,
        kv_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        rtp_threshold: float | None = None,
        pos_offset: int = 0,
        update_memory: bool = True,
        return_pre_plastic: bool = False,
    ) -> dict[str, Any]:
        bsz, seq_len = input_ids.shape
        if pos_offset + seq_len > self.cfg.max_seq_len:
            raise ValueError(f"Sequence {pos_offset + seq_len} exceeds max_seq_len={self.cfg.max_seq_len}")

        cos = self.rope_cos[pos_offset : pos_offset + seq_len]
        sin = self.rope_sin[pos_offset : pos_offset + seq_len]

        x = self.tok_emb(input_ids)

        for idx, blk in enumerate(self.prelude):
            ck = f"pre_l{idx}" if kv_cache is not None else None
            x = blk(x, cos, sin, kv_cache=kv_cache, cache_key=ck)

        m1_in, m2_in = plastic_states if plastic_states is not None else (None, None)
        pre_plastic_x = x if return_pre_plastic else None
        if self.cfg.enable_plastic:
            x, m1_out = self.plastic_pre(x, state=m1_in, update_memory=update_memory)
        else:
            m1_out = None

        metrics: dict[str, Any] = {}
        ponder_loss = x.new_zeros((), dtype=torch.float32)

        if not self.cfg.enable_loop:
            x = self._run_middle_pass(x, cos, sin, pass_idx=0, kv_cache=kv_cache)
            metrics["loops_used"] = 1.0
        else:
            max_l = self.cfg.max_loops if n_loops is None else int(n_loops)
            max_l = max(1, min(max_l, self.cfg.max_loops))
            x_pre = x

            if max_l == 1:
                x = self._run_middle_pass(x, cos, sin, pass_idx=0, kv_cache=kv_cache)
                metrics["loops_used"] = 1.0
            elif rtp_threshold is not None:
                loops_done = 0
                x_state = x
                for k in range(max_l):
                    if self.cfg.loop_arch == "anchored":
                        pass_in = x_pre if k == 0 else x_pre + self.loop_inject(self.loop_inject_norm(x_state))
                        x_state = self._run_middle_pass(pass_in, cos, sin, pass_idx=k, kv_cache=kv_cache)
                    else:
                        h = self._run_middle_pass(x_state, cos, sin, pass_idx=k, kv_cache=kv_cache)
                        if k == 0:
                            x_state = h
                        else:
                            g = self.loop_gates[k - 1](x_state)
                            x_state = (1.0 - g) * x_state + g * h
                    loops_done = k + 1
                    if k < max_l - 1:
                        p_exit = torch.sigmoid(self.rtp_logit(x_state[:, -1:, :])).mean().item()
                        if p_exit >= rtp_threshold:
                            if kv_cache is not None:
                                # CALM KV-copy: keep skipped passes' KV caches aligned at pos+1.
                                for layer_idx in range(self.cfg.n_middle):
                                    src_k, src_v = kv_cache[f"mid_p{k}_l{layer_idx}"]
                                    new_k = src_k[:, :, -seq_len:, :]
                                    new_v = src_v[:, :, -seq_len:, :]
                                    for m in range(k + 1, max_l):
                                        dst_key = f"mid_p{m}_l{layer_idx}"
                                        if dst_key in kv_cache:
                                            dk, dv = kv_cache[dst_key]
                                            ck = torch.cat((dk, new_k), dim=2)
                                            cv = torch.cat((dv, new_v), dim=2)
                                        else:
                                            ck, cv = new_k, new_v
                                        if self.cfg.loop_arch != "anchored" and ck.size(2) > self.cfg.kv_window:
                                            ck = ck[:, :, -self.cfg.kv_window:, :]
                                            cv = cv[:, :, -self.cfg.kv_window:, :]
                                        kv_cache[dst_key] = (ck, cv)
                            break
                x = x_state
                metrics["loops_used"] = float(loops_done)
            else:
                pass_states: list[torch.Tensor] = []
                x_state = x
                for k in range(max_l):
                    if self.cfg.loop_arch == "anchored":
                        pass_in = x_pre if k == 0 else x_pre + self.loop_inject(self.loop_inject_norm(x_state))
                        if use_grad_ckpt and self.training:
                            h = checkpoint(self._run_middle_pass, pass_in, cos, sin, k, None, use_reentrant=False)
                        else:
                            h = self._run_middle_pass(pass_in, cos, sin, pass_idx=k, kv_cache=kv_cache)
                        x_state = h
                    else:
                        if use_grad_ckpt and self.training:
                            h = checkpoint(
                                self._run_middle_pass,
                                x_state,
                                cos,
                                sin,
                                k,
                                None,
                                use_reentrant=False,
                            )
                        else:
                            h = self._run_middle_pass(x_state, cos, sin, pass_idx=k, kv_cache=kv_cache)

                        if k == 0:
                            x_state = h
                        else:
                            g = self.loop_gates[k - 1](x_state)
                            x_state = (1.0 - g) * x_state + g * h
                    pass_states.append(x_state)

                if loop_mode == "forced" or (kv_cache is not None and rtp_threshold is None):
                    x = pass_states[-1]
                    metrics["loops_used"] = float(max_l)
                else:
                    rem = torch.ones(bsz, seq_len, 1, device=x.device, dtype=torch.float32)
                    x_blend = torch.zeros_like(pass_states[0], dtype=torch.float32)
                    expected_loops = torch.zeros(bsz, seq_len, 1, device=x.device, dtype=torch.float32)

                    for k, h_k in enumerate(pass_states):
                        if k == max_l - 1:
                            q_k = rem
                        else:
                            p_k = torch.sigmoid(self.rtp_logit(h_k).float())
                            q_k = rem * p_k
                            rem = rem - q_k
                        x_blend = x_blend + q_k * h_k.float()
                        expected_loops = expected_loops + q_k * float(k + 1)

                    x = x_blend.to(pass_states[0].dtype)
                    ponder_mean = expected_loops.mean()
                    metrics["loops_used"] = float(ponder_mean.detach().item())
                    if lambda_ponder > 0.0:
                        if target_loops is not None:
                            ponder_loss = lambda_ponder * (ponder_mean - float(target_loops)).pow(2)
                        else:
                            ponder_loss = lambda_ponder * ponder_mean

        post_plastic_x = x if return_pre_plastic else None
        if self.cfg.enable_plastic:
            x, m2_out = self.plastic_post(x, state=m2_in, update_memory=update_memory)
        else:
            m2_out = None

        for idx, blk in enumerate(self.coda):
            ck = f"cod_l{idx}" if kv_cache is not None else None
            x = blk(x, cos, sin, kv_cache=kv_cache, cache_key=ck)

        x = self.final_norm(x)
        logits = F.linear(x, self.tok_emb.weight)

        loss = None
        lm_loss = None
        if targets is not None:
            lm_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
            loss = lm_loss + ponder_loss.to(lm_loss.dtype)
            metrics["lm_loss"] = float(lm_loss.detach().item())
            metrics["ponder_loss"] = float(ponder_loss.detach().item())

        out: dict[str, Any] = {
            "logits": logits,
            "loss": loss,
            "lm_loss": lm_loss,
            "metrics": metrics,
            "plastic_states": (m1_out, m2_out),
        }
        if return_pre_plastic:
            out["plastic_inputs"] = (pre_plastic_x, post_plastic_x)
        return out

    def forward_all_passes(
        self,
        input_ids: torch.Tensor,
        plastic_states: tuple[torch.Tensor | None, torch.Tensor | None] | None = None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Run all Middle passes (1..max_loops) and return hidden states + logits for each pass.

        Used under no_grad for self-supervised RTP distillation and Pareto curve evaluation.
        """
        if not self.cfg.enable_loop:
            raise ValueError("forward_all_passes requires enable_loop=True (phase >= 2)")

        _, seq_len = input_ids.shape
        cos = self.rope_cos[:seq_len]
        sin = self.rope_sin[:seq_len]

        x = self.tok_emb(input_ids)
        for blk in self.prelude:
            x = blk(x, cos, sin)

        m1_in, m2_in = plastic_states if plastic_states is not None else (None, None)
        if self.cfg.enable_plastic:
            x, _ = self.plastic_pre(x, state=m1_in, update_memory=True)

        x_pre = x
        x_state = x
        pass_hiddens: list[torch.Tensor] = []
        pass_logits: list[torch.Tensor] = []

        for k in range(self.cfg.max_loops):
            if self.cfg.loop_arch == "anchored":
                pass_in = x_pre if k == 0 else x_pre + self.loop_inject(self.loop_inject_norm(x_state))
                x_state = self._run_middle_pass(pass_in, cos, sin, pass_idx=k)
            else:
                h = self._run_middle_pass(x_state, cos, sin, pass_idx=k)
                if k == 0:
                    x_state = h
                else:
                    g = self.loop_gates[k - 1](x_state)
                    x_state = (1.0 - g) * x_state + g * h

            pass_hiddens.append(x_state)
            xc = x_state
            if self.cfg.enable_plastic:
                xc, _ = self.plastic_post(xc, state=m2_in, update_memory=True)
            for blk in self.coda:
                xc = blk(xc, cos, sin)
            xc = self.final_norm(xc)
            pass_logits.append(F.linear(xc, self.tok_emb.weight))

        return pass_hiddens, pass_logits
