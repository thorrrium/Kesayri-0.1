"""Kesayri-Colab 0.1 — 4-phase trainer with Muon+AdamW, WSD schedule, grafting & Drive auto-save."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import numpy as np
from torch.optim import AdamW

from data import ShardDataset, sample_synthetic_batch
from model import KesayriModel, ModelConfig

# Parameter names whose 2D weight matrices go to Muon (orthogonalized updates).
MUON_SUFFIXES = ("w_q.weight", "w_k.weight", "w_v.weight", "w_o.weight", "w_gate.weight", "w_up.weight", "w_down.weight")
NEW_P2_PREFIXES = ("loop_gates.", "loop_inject.", "loop_inject_norm.", "pass_emb", "middle_film", "rtp_head.")
NEW_P3_PREFIXES = ("plastic_pre.", "plastic_post.")


def _newton_schulz_5(grad: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    a, b, c = 3.4445, -4.7750, 2.0315
    x = grad.bfloat16()
    if x.size(0) > x.size(1):
        x = x.T
        transposed = True
    else:
        transposed = False
    x = x / (x.norm() + eps)
    for _ in range(steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    return x.T if transposed else x


class FallbackMuon(torch.optim.Optimizer):
    """Compact Muon fallback if torch.optim.Muon is unavailable (e.g. older Colab torch)."""

    def __init__(
        self,
        params: list[dict[str, Any]],
        lr: float = 0.02,
        weight_decay: float = 0.01,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
    ) -> None:
        defaults = dict(lr=lr, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self) -> None:
        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            mu = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.lerp_(g, 1.0 - mu)
                update = g.lerp(buf, mu) if nesterov else buf
                orth = _newton_schulz_5(update, steps=ns_steps).to(p.dtype)
                # RMS-matching scale so Muon LR transfers cleanly across layer shapes.
                scale = 0.2 * math.sqrt(max(p.size(0), p.size(1)))
                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(orth, alpha=-lr * scale)


def _make_muon(groups: list[dict[str, Any]], lr: float) -> torch.optim.Optimizer:
    if hasattr(torch.optim, "Muon"):
        try:
            return torch.optim.Muon(
                groups,
                lr=lr,
                weight_decay=0.01,
                momentum=0.95,
                nesterov=True,
                ns_steps=5,
                adjust_lr_fn="match_rms_adamw",
            )
        except Exception:
            pass
    return FallbackMuon(groups, lr=lr, weight_decay=0.01, momentum=0.95, nesterov=True, ns_steps=5)


def _make_adamw(groups: Any, lr: float, weight_decay: float | None = None) -> AdamW:
    params_to_check = []
    if isinstance(groups, list) and groups and isinstance(groups[0], dict):
        for g in groups:
            params_to_check.extend(g["params"])
    else:
        params_to_check = list(groups)
        groups = params_to_check
    all_cuda = bool(params_to_check) and all(p.is_cuda for p in params_to_check)
    kwargs: dict[str, Any] = {"lr": lr, "betas": (0.9, 0.95)}
    if weight_decay is not None:
        kwargs["weight_decay"] = weight_decay
    if all_cuda:
        try:
            return AdamW(groups, fused=True, **kwargs)
        except Exception:
            pass
    return AdamW(groups, **kwargs)


def build_optimizers(
    model: KesayriModel,
    profile: str,
    phase: int,
    sft_lr: float | None = None,
) -> tuple[list[torch.optim.Optimizer], list[tuple[torch.optim.Optimizer, list[float]]]]:
    """Build exact Muon+AdamW (Phases 1-3) or pure AdamW (Phase 4) optimizers per ARCHITECTURE.md."""
    if phase == 4:
        lr = sft_lr if sft_lr is not None else (2.5e-4 if profile == "mini" else 1.0e-4)
        body_wd, body_nowd, plastic_params = [], [], []
        for name, p in model.named_parameters():
            if name.startswith("rtp_head."):
                # Freeze RTP head during Phase 4 SFT so weight decay doesn't drift it;
                # refresh it right after SFT via loop_mode='rtp_distill'.
                p.requires_grad = False
                continue
            if not p.requires_grad:
                continue
            if name.startswith(NEW_P3_PREFIXES):
                plastic_params.append(p)
            elif p.ndim >= 2 and name not in ("tok_emb.weight", "middle_film", "pass_emb"):
                body_wd.append(p)
            else:
                body_nowd.append(p)
        groups, base_lrs = [], []
        if body_wd:
            groups.append({"params": body_wd, "lr": lr, "weight_decay": 0.01})
            base_lrs.append(lr)
        if body_nowd:
            groups.append({"params": body_nowd, "lr": lr, "weight_decay": 0.0})
            base_lrs.append(lr)
        if plastic_params:
            groups.append({"params": plastic_params, "lr": lr * 0.05, "weight_decay": 0.0})
            base_lrs.append(lr * 0.05)
        opt = _make_adamw(groups, lr=lr)
        return [opt], [(opt, base_lrs)]

    base_muon_lr = 0.02 if profile == "mini" else 0.015
    base_adam_lr = 3e-3 if profile == "mini" else 2e-3

    def group_mult(name: str) -> float:
        if phase == 1:
            return 1.0
        if phase == 2:
            return 1.0 if name.startswith(NEW_P2_PREFIXES) else 0.4
        # Phase 3: newly grafted Plastic blocks train at 1.0x, backbone + Loop at 0.25x.
        return 1.0 if name.startswith(NEW_P3_PREFIXES) else 0.25

    muon_new, muon_old = [], []
    adam_emb_new, adam_emb_old = [], []
    adam_film_new, adam_film_old = [], []
    adam_inj_wd_new, adam_inj_wd_old = [], []
    adam_inj_nowd_new, adam_inj_nowd_old = [], []
    adam_nowd_new, adam_nowd_old = [], []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_new = group_mult(name) == 1.0
        if p.ndim == 2 and name.endswith(MUON_SUFFIXES):
            (muon_new if is_new else muon_old).append(p)
        elif name == "tok_emb.weight":
            (adam_emb_new if is_new else adam_emb_old).append(p)
        elif name in ("middle_film", "pass_emb"):
            # Calm LR (0.2x) + mild wd prevents FiLM/pass_emb norm blowup under AdamW.
            (adam_film_new if is_new else adam_film_old).append(p)
        elif name.startswith("loop_inject."):
            # Keep zero-init anchored injection on calm AdamW (0.33x), not Muon.
            (adam_inj_wd_new if is_new else adam_inj_wd_old).append(p)
        elif name.startswith("loop_inject_norm."):
            (adam_inj_nowd_new if is_new else adam_inj_nowd_old).append(p)
        else:
            (adam_nowd_new if is_new else adam_nowd_old).append(p)

    old_mult = 0.4 if phase == 2 else (0.25 if phase == 3 else 1.0)
    muon_groups, muon_base_lrs = [], []
    if muon_new:
        muon_groups.append({"params": muon_new, "lr": base_muon_lr, "weight_decay": 0.01})
        muon_base_lrs.append(base_muon_lr)
    if muon_old:
        muon_groups.append({"params": muon_old, "lr": base_muon_lr * old_mult, "weight_decay": 0.01})
        muon_base_lrs.append(base_muon_lr * old_mult)

    adam_groups, adam_base_lrs = [], []
    if adam_emb_new:
        adam_groups.append({"params": adam_emb_new, "lr": base_adam_lr, "weight_decay": 0.01})
        adam_base_lrs.append(base_adam_lr)
    if adam_emb_old:
        adam_groups.append({"params": adam_emb_old, "lr": base_adam_lr * old_mult, "weight_decay": 0.01})
        adam_base_lrs.append(base_adam_lr * old_mult)
    if adam_film_new:
        adam_groups.append({"params": adam_film_new, "lr": base_adam_lr * 0.2, "weight_decay": 0.01})
        adam_base_lrs.append(base_adam_lr * 0.2)
    if adam_film_old:
        adam_groups.append({"params": adam_film_old, "lr": base_adam_lr * old_mult * 0.2, "weight_decay": 0.01})
        adam_base_lrs.append(base_adam_lr * old_mult * 0.2)
    if adam_inj_wd_new:
        adam_groups.append({"params": adam_inj_wd_new, "lr": base_adam_lr * 0.33, "weight_decay": 0.01})
        adam_base_lrs.append(base_adam_lr * 0.33)
    if adam_inj_wd_old:
        adam_groups.append({"params": adam_inj_wd_old, "lr": base_adam_lr * old_mult * 0.33, "weight_decay": 0.01})
        adam_base_lrs.append(base_adam_lr * old_mult * 0.33)
    if adam_inj_nowd_new:
        adam_groups.append({"params": adam_inj_nowd_new, "lr": base_adam_lr * 0.33, "weight_decay": 0.0})
        adam_base_lrs.append(base_adam_lr * 0.33)
    if adam_inj_nowd_old:
        adam_groups.append({"params": adam_inj_nowd_old, "lr": base_adam_lr * old_mult * 0.33, "weight_decay": 0.0})
        adam_base_lrs.append(base_adam_lr * old_mult * 0.33)
    if adam_nowd_new:
        adam_groups.append({"params": adam_nowd_new, "lr": base_adam_lr, "weight_decay": 0.0})
        adam_base_lrs.append(base_adam_lr)
    if adam_nowd_old:
        adam_groups.append({"params": adam_nowd_old, "lr": base_adam_lr * old_mult, "weight_decay": 0.0})
        adam_base_lrs.append(base_adam_lr * old_mult)

    muon_opt = _make_muon(muon_groups, base_muon_lr)
    adam_opt = _make_adamw(adam_groups, lr=base_adam_lr)
    return [muon_opt, adam_opt], [(muon_opt, muon_base_lrs), (adam_opt, adam_base_lrs)]


def lr_factor(step: int, total_steps: int, warmup_steps: int, phase: int, cooldown: bool, cosine: bool = False) -> float:
    if step < warmup_steps:
        return float(step + 1) / max(1, warmup_steps)
    if phase == 4 or cosine:
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    if cooldown:
        decay_steps = max(1, int(0.15 * total_steps))
        decay_start = total_steps - decay_steps
        if step >= decay_start:
            min_f = 0.05 if phase == 3 else 0.1
            t = (step - decay_start) / decay_steps
            return 1.0 - (1.0 - min_f) * min(1.0, t)
    return 1.0


def deep_sup_depth(micro_idx: int, grad_accum: int, max_l: int) -> int:
    """Distribute microbatches across 1..max_l biased toward deeper passes so every pass gets CE gradient."""
    if max_l <= 1 or grad_accum <= 1:
        return max_l
    frac = (micro_idx + 0.5) / float(grad_accum)
    if max_l == 2:
        return 1 if frac < 0.25 else 2
    if max_l == 3:
        if frac < 0.15:
            return 1
        if frac < 0.40:
            return 2
        return 3
    if frac < 0.125:
        return 1
    if frac < 0.3125:
        return 2
    if frac < 0.50:
        return 3
    return 4


def phase2_curriculum(step: int, total_steps: int) -> tuple[int, float]:
    frac = step / max(1, total_steps)
    if frac < 0.25:
        n_loops = 2
    elif frac < 0.50:
        n_loops = 3
    else:
        n_loops = 4
    # Ramp ponder penalty 0 -> 0.01 over first 20% (used only in loop_mode='rtp').
    lambda_ponder = 0.01 * min(1.0, frac / 0.20)
    return n_loops, lambda_ponder


class SftDataset:
    """Packed SFT dataset (.npz) with -100 label masking on non-assistant tokens."""

    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        self.x = x
        self.y = y

    @classmethod
    def from_npz(cls, path: Path) -> tuple["SftDataset", "SftDataset | None"]:
        data = np.load(path)
        train_ds = cls(data["train_x"], data["train_y"])
        val_ds = cls(data["val_x"], data["val_y"]) if ("val_x" in data and len(data["val_x"]) > 0) else None
        return train_ds, val_ds

    def sample_batch(self, batch_size: int, ctx_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        idx = np.random.randint(0, len(self.x), size=batch_size)
        xb = self.x[idx, :ctx_len].astype(np.int64)
        yb = self.y[idx, :ctx_len].astype(np.int64)
        return torch.from_numpy(xb).to(device, non_blocking=True), torch.from_numpy(yb).to(device, non_blocking=True)


@torch.no_grad()
def evaluate(
    model: KesayriModel,
    val_ds: Any,
    micro_batch: int,
    ctx_len: int,
    device: torch.device,
    eval_batches: int = 16,
    eval_rtp: bool = False,
    fixed_loops: int | None = None,
    plastic_carry_segs: int = 1,
) -> dict[str, float]:
    if val_ds is None:
        return {}
    was_training = model.training
    model.eval()
    # Deterministic window selection so Flat vs Loop comparisons have low noise (±0.01).
    rng = np.random.default_rng(12345)
    windows: list[tuple[torch.Tensor, torch.Tensor]] = []
    if isinstance(val_ds, SftDataset):
        n_val = min(eval_batches, max(1, len(val_ds.x) // micro_batch))
        for _ in range(n_val):
            idx = rng.integers(0, len(val_ds.x), size=micro_batch)
            xb = val_ds.x[idx, :ctx_len].astype(np.int64)
            yb = val_ds.y[idx, :ctx_len].astype(np.int64)
            windows.append((torch.from_numpy(xb).to(device), torch.from_numpy(yb).to(device)))
    else:
        for _ in range(eval_batches):
            xs = np.empty((micro_batch, ctx_len), dtype=np.int64)
            ys = np.empty((micro_batch, ctx_len), dtype=np.int64)
            s_choices = rng.choice(len(val_ds.arrays), size=micro_batch, p=val_ds.probs)
            for i, s_idx in enumerate(s_choices):
                arr = val_ds.arrays[s_idx]
                start = int(rng.integers(0, len(arr) - ctx_len - 1))
                chunk = arr[start : start + ctx_len + 1].astype(np.int64)
                xs[i] = chunk[:-1]
                ys[i] = chunk[1:]
            windows.append((torch.from_numpy(xs).to(device), torch.from_numpy(ys).to(device)))

    if not model.cfg.enable_loop:
        loops_list = [1]
    elif fixed_loops is not None:
        loops_list = sorted({1, fixed_loops})
    else:
        loops_list = [1, 2, 3, 4]
    res: dict[str, float] = {}
    for l_cnt in loops_list:
        losses = []
        for x, y in windows:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(x, targets=y, n_loops=l_cnt, lambda_ponder=0.0, loop_mode="forced")
            losses.append(out["metrics"]["lm_loss"])
        res[f"val_loss_l{l_cnt}"] = sum(losses) / len(losses)

    if eval_rtp and model.cfg.enable_loop:
        losses, used = [], []
        for x, y in windows:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out = model(x, targets=y, n_loops=model.cfg.max_loops, lambda_ponder=0.0, loop_mode="rtp")
            losses.append(out["metrics"]["lm_loss"])
            used.append(out["metrics"]["loops_used"])
        res["val_loss_rtp"] = sum(losses) / len(losses)
        res["val_loops_rtp"] = sum(used) / len(used)

    # Cross-boundary Plastic Memory test: compare cold (M=0) vs warm (M from seg0) on seg1 (fresh Attention).
    if model.cfg.enable_plastic and plastic_carry_segs > 1 and not isinstance(val_ds, SftDataset):
        mem_rng = np.random.default_rng(54321)
        cold_losses, warm_losses = [], []
        mem_loops = fixed_loops if fixed_loops is not None else (model.cfg.max_loops if model.cfg.enable_loop else 1)
        for _ in range(eval_batches):
            x_full, y_full = val_ds.sample_continuous_batch(
                micro_batch, ctx_len * 2, device, boundary_pos=ctx_len, rng=mem_rng
            )
            x0, x1 = x_full[:, :ctx_len], x_full[:, ctx_len:]
            y1 = y_full[:, ctx_len:]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                out_cold = model(x1, targets=y1, n_loops=mem_loops, loop_mode="forced", plastic_states=None)
                out_seg0 = model(x0, targets=None, n_loops=mem_loops, loop_mode="forced", plastic_states=None)
                out_warm = model(
                    x1,
                    targets=y1,
                    n_loops=mem_loops,
                    loop_mode="forced",
                    plastic_states=out_seg0["plastic_states"],
                )
            cold_losses.append(out_cold["metrics"]["lm_loss"])
            warm_losses.append(out_warm["metrics"]["lm_loss"])
        c_avg = sum(cold_losses) / len(cold_losses)
        w_avg = sum(warm_losses) / len(warm_losses)
        res["val_seg1_cold"] = c_avg
        res["val_seg1_warm"] = w_avg
        res["mem_gain"] = c_avg - w_avg

    if was_training:
        model.train()
    return res


def save_checkpoint(
    path: Path,
    model: KesayriModel,
    optimizers: list[torch.optim.Optimizer],
    step: int,
    tokens_seen: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "config": model.cfg.to_dict(),
            "model": model.state_dict(),
            "optimizers": [o.state_dict() for o in optimizers],
            "step": step,
            "tokens_seen": tokens_seen,
        },
        tmp,
    )
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Kesayri-Colab 0.1 Trainer")
    parser.add_argument("--profile", choices=("mini", "main"), default="mini")
    parser.add_argument("--phase", type=int, choices=(1, 2, 3, 4), required=True)
    parser.add_argument("--shards-dir", default="data/shards")
    parser.add_argument("--sft-file", default=None, help="Packed masked SFT .npz built by sft_data.py (for Phase 4)")
    parser.add_argument("--replay-shards-dir", default=None, help="Optional pretrain shards mixed into Phase 4 / rtp_distill")
    parser.add_argument("--replay-ratio", type=float, default=0.0, help="Fraction of microbatches drawn from --replay-shards-dir")
    parser.add_argument("--replay-carry-segs", type=int, default=2, help="Consecutive segments for replay batches when Plastic is enabled")
    parser.add_argument("--sft-lr", type=float, default=None, help="Override Phase 4 SFT base AdamW LR (default: 2.5e-4 mini, 1.0e-4 main)")
    parser.add_argument("--synthetic", action="store_true", help="Use random tokens for smoke tests")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--init-from", default=None, help="Graft weights from an earlier phase checkpoint")
    parser.add_argument("--resume", default=None, help="Resume exact step + optimizer state")
    parser.add_argument("--ctx-len", type=int, default=None)
    parser.add_argument("--batch-tokens", type=int, default=None)
    parser.add_argument("--micro-batch", type=int, default=None)
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--cooldown", action="store_true", help="Enable final 15% WSD decay branch")
    parser.add_argument("--grad-ckpt", action="store_true", help="Activation checkpoint Middle loop passes")
    parser.add_argument("--compile", action="store_true", help="Use torch.compile (recommended on Colab Linux)")
    parser.add_argument("--loop-arch", choices=("gated", "anchored"), default="gated", help="Loop mechanism: gated or Huginn-style anchored Prelude re-injection")
    parser.add_argument("--loop-mode", choices=("deep_sup", "forced", "rtp", "rtp_distill"), default=None, help="Loop training mode (default: deep_sup for P2, forced for P3+)")
    parser.add_argument("--fixed-loops", type=int, default=None, help="Override Phase 2 curriculum to train strictly at N loops")
    parser.add_argument("--target-loops", type=float, default=2.0, help="Target avg loops penalty center when --loop-mode rtp")
    parser.add_argument("--rtp-kl-tau", type=float, default=0.008, help="KL temperature for self-supervised rtp_distill targets exp(-KL/tau)")
    parser.add_argument("--plastic-carry-segs", type=int, default=1, help="Consecutive ctx_len segments carrying differentiable Plastic state M")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--save-every-steps", type=int, default=500)
    parser.add_argument("--save-every-min", type=float, default=25.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = ModelConfig.mini(phase=args.phase) if args.profile == "mini" else ModelConfig.main(phase=args.phase)
    cfg.loop_arch = args.loop_arch

    # Profile-appropriate defaults matching ARCHITECTURE.md.
    if args.ctx_len is None:
        if args.profile == "mini":
            ctx_len = 2048 if args.phase >= 3 else 1024
        else:
            ctx_len = 4096 if args.phase >= 3 else 2048
    else:
        ctx_len = args.ctx_len

    batch_tokens = args.batch_tokens or (65536 if (args.profile == "mini" or args.phase == 4) else 262144)
    if args.micro_batch is None:
        micro_batch = 4 if args.profile == "mini" else 8
    else:
        micro_batch = args.micro_batch

    carry_segs = max(1, int(args.plastic_carry_segs))
    tokens_per_micro = micro_batch * ctx_len * carry_segs
    if batch_tokens % tokens_per_micro != 0:
        grad_accum = max(1, batch_tokens // tokens_per_micro)
    else:
        grad_accum = batch_tokens // tokens_per_micro
    eff_batch_tokens = grad_accum * tokens_per_micro

    if args.warmup_steps is None:
        if args.phase == 4:
            warmup_steps = max(1, int(0.03 * args.max_steps))
        elif args.phase == 1:
            warmup_steps = 200 if args.profile == "mini" else 400
        else:
            warmup_steps = 150 if args.profile == "mini" else 200
    else:
        warmup_steps = args.warmup_steps

    model = KesayriModel(cfg).to(device)
    counts = model.count_parameters()
    print(
        f"Kesayri-Colab 0.1 | profile={args.profile} phase={args.phase} device={device} "
        f"| total={counts['total']:,} (body={counts['body']:,}, emb={counts['emb']:,}, "
        f"loop={counts['loop']:,}, plastic={counts['plastic']:,})"
    )
    print(f"ctx={ctx_len} micro={micro_batch} carry_segs={carry_segs} grad_accum={grad_accum} eff_batch_tokens={eff_batch_tokens:,} grad_ckpt={args.grad_ckpt}")

    loop_mode = args.loop_mode
    if loop_mode is None:
        if args.phase == 2 or (args.phase in (3, 4) and cfg.loop_arch == "anchored"):
            loop_mode = "deep_sup"
        else:
            loop_mode = "forced"

    if args.init_from:
        ckpt = torch.load(args.init_from, map_location=device, weights_only=False)
        missing, _ = model.graft_from(ckpt["model"])
        print(f"Grafted from {args.init_from} | newly initialized keys: {len(missing)}")
        if args.phase == 4 and loop_mode != "rtp_distill" and int(ckpt.get("config", {}).get("phase", 1)) < 4:
            with torch.no_grad():
                w = model.tok_emb.weight
                before_norms = [round(float(w[i].float().norm().item()), 3) for i in range(2, 8)]
                trained = w[8:].float()
                mean_vec = trained.mean(dim=0)
                mean_norm = float(trained.norm(dim=-1).mean().item())
                noise_scale = 0.05 * mean_norm / math.sqrt(float(w.size(1)))
                gen = torch.Generator(device=w.device).manual_seed(args.seed + 2026)
                for idx in range(2, 8):
                    v = mean_vec + torch.randn(w.size(1), generator=gen, device=w.device, dtype=torch.float32) * noise_scale
                    v = v * (mean_norm / v.norm().clamp_min(1e-6))
                    w[idx].copy_(v.to(w.dtype))
                after_norms = [round(float(w[i].float().norm().item()), 3) for i in range(2, 8)]
            print(f"Initialized untrained special token embeddings [2..7]: norm {before_norms} -> {after_norms} (target {mean_norm:.3f})")

    if loop_mode == "rtp_distill":
        if not cfg.enable_loop:
            raise ValueError("rtp_distill requires phase >= 2 (enable_loop=True)")
        for n, p in model.named_parameters():
            p.requires_grad = n.startswith("rtp_head.")
        trainable = [p for p in model.parameters() if p.requires_grad]
        rtp_opt = _make_adamw(trainable, lr=1e-3, weight_decay=0.0)
        optimizers, opt_lr_specs = [rtp_opt], [(rtp_opt, [1e-3])]
        muon_label = f"rtp_distill(AdamW, trainable={sum(p.numel() for p in trainable)})"
    else:
        optimizers, opt_lr_specs = build_optimizers(model, args.profile, args.phase, sft_lr=args.sft_lr)
        muon_label = f"{type(optimizers[0]).__module__}.{type(optimizers[0]).__name__}"
    start_step = 0
    tokens_seen = 0

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.graft_from(ckpt["model"])
        for opt, sd in zip(optimizers, ckpt["optimizers"]):
            opt.load_state_dict(sd)
        start_step = int(ckpt["step"])
        tokens_seen = int(ckpt["tokens_seen"])
        print(f"Resumed {args.resume} at step={start_step}, tokens_seen={tokens_seen:,}")

    compiled = False
    run_model = model
    if args.compile:
        run_model = torch.compile(model)
        compiled = True

    print(
        f"optimizer={muon_label} | adamw_fused={getattr(optimizers[-1], 'defaults', {}).get('fused', False)} "
        f"| compiled={compiled} | loop_arch={cfg.loop_arch} | loop_mode={loop_mode}"
        + (f" | fixed_loops={args.fixed_loops}" if args.fixed_loops is not None else "")
        + (f" | rtp_kl_tau={args.rtp_kl_tau}" if loop_mode == "rtp_distill" else "")
    )

    train_ds: Any = None
    val_ds: Any = None
    replay_train_ds: Any = None
    replay_val_ds: Any = None
    if args.sft_file:
        train_ds, val_ds = SftDataset.from_npz(Path(args.sft_file))
        print(f"Loaded SFT file {args.sft_file}: train={len(train_ds.x):,}, val={len(val_ds.x) if val_ds else 0:,}")
    elif not args.synthetic:
        sdir = Path(args.shards_dir)
        train_files = sorted(sdir.glob("train_*.bin"))
        val_file = sdir / "val.bin"
        train_ds = ShardDataset(train_files)
        val_ds = ShardDataset([val_file]) if val_file.exists() else None
        print(f"Loaded {len(train_files)} train shards from {sdir} (val={'yes' if val_ds else 'no'})")

    if args.replay_shards_dir:
        rdir = Path(args.replay_shards_dir)
        r_train_files = sorted(rdir.glob("train_*.bin"))
        r_val_file = rdir / "val.bin"
        replay_train_ds = ShardDataset(r_train_files) if r_train_files else None
        replay_val_ds = ShardDataset([r_val_file]) if r_val_file.exists() else None
        print(
            f"Loaded replay shards from {rdir}: train={len(r_train_files)} "
            f"(val={'yes' if replay_val_ds else 'no'}, ratio={args.replay_ratio:.2f}, carry_segs={args.replay_carry_segs})"
        )

    replay_slots: set[int] = set()
    if args.sft_file and replay_train_ds is not None and args.replay_ratio > 0.0 and grad_accum > 1:
        n_replay = max(1, min(grad_accum - 1, round(grad_accum * args.replay_ratio)))
        replay_slots = {int((i + 0.5) * grad_accum / n_replay) for i in range(n_replay)}
        print(f"Replay microbatch slots: {sorted(replay_slots)}/{grad_accum} ({len(replay_slots)/grad_accum:.2f})")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_fp = (out_dir / "metrics.jsonl").open("a", encoding="utf-8")

    model.train()
    last_save_t = time.time()
    last_log_t = time.time()
    last_log_step = start_step

    for step in range(start_step, args.max_steps):
        mult = lr_factor(step, args.max_steps, warmup_steps, args.phase, args.cooldown, cosine=(loop_mode == "rtp_distill"))
        for opt, base_lrs in opt_lr_specs:
            for g, base_lr in zip(opt.param_groups, base_lrs):
                g["lr"] = base_lr * mult

        if args.phase == 2:
            if args.fixed_loops is not None:
                n_loops = args.fixed_loops
                lambda_ponder = 0.01 if loop_mode == "rtp" else 0.0
            else:
                n_loops, lambda_ponder = phase2_curriculum(step, args.max_steps)
                if loop_mode != "rtp":
                    lambda_ponder = 0.0
        elif args.phase >= 3:
            n_loops = cfg.max_loops
            lambda_ponder = 0.01 if loop_mode == "rtp" else 0.0
        else:
            n_loops, lambda_ponder = 1, 0.0

        for opt in optimizers:
            opt.zero_grad(set_to_none=True)

        lm_loss_acc = 0.0
        ponder_acc = 0.0
        loops_acc = 0.0

        for micro_idx in range(grad_accum):
            if loop_mode == "rtp_distill":
                if micro_idx in replay_slots and replay_train_ds is not None:
                    x, y = replay_train_ds.sample_batch(micro_batch, ctx_len, device)
                elif args.synthetic:
                    x, y = sample_synthetic_batch(micro_batch, ctx_len, cfg.vocab_size, device)
                else:
                    x, y = train_ds.sample_batch(micro_batch, ctx_len, device)
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    pass_h, pass_logits = model.forward_all_passes(x)
                valid = (x != 0).float()
                valid_sum = valid.sum().clamp_min(1.0)
                lp_last = F.log_softmax(pass_logits[-1].float(), dim=-1)
                p_last = lp_last.exp()
                n_k = cfg.max_loops - 1
                distill_loss = torch.zeros((), device=device, dtype=torch.float32)
                rem = torch.ones(x.size(0), x.size(1), device=device, dtype=torch.float32)
                exp_l = torch.zeros(x.size(0), x.size(1), device=device, dtype=torch.float32)
                for k in range(n_k):
                    lp_k = F.log_softmax(pass_logits[k].float(), dim=-1)
                    kl_k = (p_last * (lp_last - lp_k)).sum(dim=-1).clamp_min(0.0)
                    y_exit = torch.exp(-kl_k / args.rtp_kl_tau)
                    pred_logit = model.rtp_logit(pass_h[k].detach()).float().squeeze(-1)
                    bce = F.binary_cross_entropy_with_logits(pred_logit, y_exit, reduction="none")
                    distill_loss = distill_loss + (bce * valid).sum() / (valid_sum * float(n_k))
                    p_exit = torch.sigmoid(pred_logit.detach())
                    exp_l = exp_l + rem * p_exit * float(k + 1)
                    rem = rem * (1.0 - p_exit)
                exp_l = exp_l + rem * float(cfg.max_loops)
                (distill_loss / grad_accum).backward()
                lm_loss_acc += float(distill_loss.detach().item()) / grad_accum
                loops_acc += float(((exp_l * valid).sum() / valid_sum).item()) / grad_accum
                continue

            if loop_mode == "deep_sup" and args.phase >= 2:
                l_micro = deep_sup_depth(micro_idx, grad_accum, n_loops)
                fwd_mode = "forced"
                fwd_ponder = 0.0
                fwd_target = None
            elif loop_mode == "rtp" and args.phase >= 2:
                l_micro = n_loops
                fwd_mode = "rtp"
                fwd_ponder = lambda_ponder
                fwd_target = args.target_loops
            else:
                l_micro = n_loops
                fwd_mode = "forced"
                fwd_ponder = 0.0
                fwd_target = None

            if carry_segs > 1:
                total_len = ctx_len * carry_segs
                if args.synthetic:
                    x_all, y_all = sample_synthetic_batch(micro_batch, total_len, cfg.vocab_size, device)
                else:
                    x_all, y_all = train_ds.sample_continuous_batch(
                        micro_batch, total_len, device, boundary_pos=ctx_len
                    )
                p_states = None
                seg_loss = torch.zeros((), device=device, dtype=torch.float32)
                for s_idx in range(carry_segs):
                    lo = s_idx * ctx_len
                    hi = lo + ctx_len
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                        out = run_model(
                            x_all[:, lo:hi],
                            targets=y_all[:, lo:hi],
                            n_loops=l_micro,
                            lambda_ponder=fwd_ponder,
                            loop_mode=fwd_mode,
                            target_loops=fwd_target,
                            plastic_states=p_states,
                            use_grad_ckpt=args.grad_ckpt,
                        )
                    p_states = out["plastic_states"]
                    seg_loss = seg_loss + out["loss"].float() / float(carry_segs)
                    lm_loss_acc += out["metrics"]["lm_loss"] / float(carry_segs * grad_accum)
                    ponder_acc += out["metrics"]["ponder_loss"] / float(carry_segs * grad_accum)
                    loops_acc += out["metrics"]["loops_used"] / float(carry_segs * grad_accum)
                (seg_loss / grad_accum).backward()
            else:
                if micro_idx in replay_slots and replay_train_ds is not None:
                    r_segs = max(1, int(args.replay_carry_segs)) if cfg.enable_plastic else 1
                    r_bs = max(1, micro_batch // r_segs)
                    if r_segs > 1:
                        x_all, y_all = replay_train_ds.sample_continuous_batch(
                            r_bs, ctx_len * r_segs, device, boundary_pos=ctx_len
                        )
                        p_states = None
                        seg_loss = torch.zeros((), device=device, dtype=torch.float32)
                        for s_idx in range(r_segs):
                            lo = s_idx * ctx_len
                            hi = lo + ctx_len
                            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                                out = run_model(
                                    x_all[:, lo:hi],
                                    targets=y_all[:, lo:hi],
                                    n_loops=l_micro,
                                    lambda_ponder=fwd_ponder,
                                    loop_mode=fwd_mode,
                                    target_loops=fwd_target,
                                    plastic_states=p_states,
                                    use_grad_ckpt=args.grad_ckpt,
                                )
                            p_states = out["plastic_states"]
                            seg_loss = seg_loss + out["loss"].float() / float(r_segs)
                            lm_loss_acc += out["metrics"]["lm_loss"] / float(r_segs * grad_accum)
                            ponder_acc += out["metrics"]["ponder_loss"] / float(r_segs * grad_accum)
                            loops_acc += out["metrics"]["loops_used"] / float(r_segs * grad_accum)
                        (seg_loss / grad_accum).backward()
                        continue
                    x, y = replay_train_ds.sample_batch(micro_batch, ctx_len, device)
                elif args.synthetic:
                    x, y = sample_synthetic_batch(micro_batch, ctx_len, cfg.vocab_size, device)
                else:
                    x, y = train_ds.sample_batch(micro_batch, ctx_len, device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = run_model(
                        x,
                        targets=y,
                        n_loops=l_micro,
                        lambda_ponder=fwd_ponder,
                        loop_mode=fwd_mode,
                        target_loops=fwd_target,
                        use_grad_ckpt=args.grad_ckpt,
                    )
                    loss = out["loss"] / grad_accum
                loss.backward()
                lm_loss_acc += out["metrics"]["lm_loss"] / grad_accum
                ponder_acc += out["metrics"]["ponder_loss"] / grad_accum
                loops_acc += out["metrics"]["loops_used"] / grad_accum

        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        for opt in optimizers:
            opt.step()

        tokens_seen += eff_batch_tokens
        step_num = step + 1

        if step_num == 1 or step_num % args.log_every == 0 or step_num == args.max_steps:
            now_t = time.time()
            dt = max(1e-6, now_t - last_log_t)
            steps_delta = max(1, step_num - last_log_step)
            tok_s = (steps_delta * eff_batch_tokens) / dt
            last_log_t = now_t
            last_log_step = step_num
            rec = {
                "step": step_num,
                "tokens": tokens_seen,
                "lm_loss": round(lm_loss_acc, 4),
                "ponder": round(ponder_acc, 4),
                "loops": round(loops_acc, 2),
                "grad_norm": round(grad_norm, 3),
                "lr_mult": round(mult, 4),
                "tok_s": int(tok_s),
            }
            print(
                f"step {step_num:5d}/{args.max_steps} | tok={tokens_seen/1e6:6.2f}M | "
                f"loss={rec['lm_loss']:.4f} | loops={rec['loops']:.2f} | "
                f"gn={rec['grad_norm']:.2f} | lr*={rec['lr_mult']:.3f} | {rec['tok_s']:,} tok/s",
                flush=True,
            )
            metrics_fp.write(json.dumps(rec) + "\n")
            metrics_fp.flush()

        if val_ds is not None and (step_num % args.eval_every == 0 or step_num == args.max_steps):
            ev = evaluate(
                model,
                val_ds,
                micro_batch,
                ctx_len,
                device,
                eval_rtp=(loop_mode in ("rtp", "rtp_distill")),
                fixed_loops=args.fixed_loops,
                plastic_carry_segs=carry_segs,
            )
            if args.sft_file and replay_val_ds is not None:
                base_ev = evaluate(
                    model,
                    replay_val_ds,
                    max(1, micro_batch // 2),
                    ctx_len,
                    device,
                    eval_batches=8,
                    eval_rtp=True,
                    fixed_loops=args.fixed_loops,
                    plastic_carry_segs=(2 if cfg.enable_plastic else 1),
                )
                for k, v in base_ev.items():
                    ev[f"base_{k}"] = v
            ev["step"] = step_num
            ev["type"] = "eval"
            print("  EVAL:", " ".join(f"{k}={v:.4f}" for k, v in ev.items() if k not in ("step", "type")), flush=True)
            metrics_fp.write(json.dumps(ev) + "\n")
            metrics_fp.flush()

        now = time.time()
        should_save = (
            step_num % args.save_every_steps == 0
            or (now - last_save_t) >= args.save_every_min * 60.0
            or step_num == args.max_steps
        )
        if should_save:
            save_checkpoint(out_dir / "latest.pt", model, optimizers, step_num, tokens_seen)
            if step_num % args.save_every_steps == 0 or step_num == args.max_steps:
                save_checkpoint(out_dir / f"step_{step_num:06d}.pt", model, optimizers, step_num, tokens_seen)
            last_save_t = now
            print(f"  [saved checkpoint -> {out_dir / 'latest.pt'}]", flush=True)

    metrics_fp.close()


if __name__ == "__main__":
    main()
