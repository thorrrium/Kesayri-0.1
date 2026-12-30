"""Kesayri-Colab 0.1 — 5-part Stage 0 verification suite."""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from model import KesayriModel, ModelConfig
from train import build_optimizers


def test_1_exact_params() -> None:
    print("[1/5] Exact parameter counts...")
    expected = {
        ("mini", 1): 31_468_416,
        ("mini", 2): 31_594_369,
        ("mini", 3): 32_784_793,
        ("main", 1): 100_684_032,
        ("main", 2): 101_083_393,
        ("main", 3): 105_823_513,
    }
    for (profile, phase), exp_total in expected.items():
        cfg = ModelConfig.mini(phase) if profile == "mini" else ModelConfig.main(phase)
        with torch.device("meta"):
            m = KesayriModel(cfg)
            counts = m.count_parameters()
        assert counts["total"] == exp_total, f"{profile} p{phase}: got {counts['total']:,}, expected {exp_total:,}"
        print(
            f"  OK {profile:4s} phase={phase}: total={counts['total']:,} "
            f"(body={counts['body']:,}, emb={counts['emb']:,}, loop={counts['loop']:,}, plastic={counts['plastic']:,})"
        )


def test_2_zero_init_grafting() -> None:
    print("[2/5] Zero-init grafting equivalence...")
    torch.manual_seed(0)
    x = torch.randint(8, 32768, (2, 128))

    m1 = KesayriModel(ModelConfig.mini(phase=1)).eval()
    m2 = KesayriModel(ModelConfig.mini(phase=2)).eval()
    m3 = KesayriModel(ModelConfig.mini(phase=3)).eval()

    m2.graft_from(m1.state_dict())
    m3.graft_from(m2.state_dict())

    with torch.no_grad():
        l1 = m1(x)["logits"]
        l2_1 = m2(x, n_loops=1)["logits"]
        l2_4 = m2(x, n_loops=4)["logits"]
        l3_4 = m3(x, n_loops=4)["logits"]

    diff_12 = (l1 - l2_1).abs().max().item()
    diff_23 = (l2_4 - l3_4).abs().max().item()
    assert diff_12 < 1e-5, f"Phase 1->2 @ n_loops=1 diff too large: {diff_12}"
    assert diff_23 == 0.0, f"Phase 2->3 @ n_loops=4 diff not exact zero: {diff_23}"
    print(f"  OK Phase 1->2 (n_loops=1) max diff = {diff_12:.2e}")
    print(f"  OK Phase 2->3 (n_loops=4) max diff = {diff_23:.2e}")


def test_3_plastic_stability() -> None:
    print("[3/5] Contractive Delta memory stability (100 chunks = 6,400 tokens)...")
    torch.manual_seed(1)
    cfg = ModelConfig.mini(phase=3)
    pm = KesayriModel(cfg).plastic_pre.eval()
    state = None
    max_norm = 0.0
    with torch.no_grad():
        for _ in range(100):
            # Intentionally large inputs to stress-test contractivity.
            chunk = torch.randn(2, cfg.chunk_size, cfg.dim) * 10.0
            _, state = pm(chunk, state=state, update_memory=True)
            assert torch.isfinite(state).all(), "Non-finite Plastic memory state!"
            max_norm = max(max_norm, float(state.norm().item()))
    print(f"  OK 100 chunks finite, peak ||M||_F = {max_norm:.3f}")


def test_4_gpu_training_smoke() -> None:
    print("[4/5] Live RTX 5060 BF16 training smoke test (Mini P1 -> P2 -> P3)...")
    assert torch.cuda.is_available(), "CUDA required for GPU smoke test!"
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)

    def run_phase(phase: int, ctx_len: int, micro_bs: int, prev_sd: dict | None, grad_ckpt: bool) -> dict:
        cfg = ModelConfig.mini(phase=phase)
        model = KesayriModel(cfg).to(device)
        if prev_sd is not None:
            model.graft_from(prev_sd)
        opts, _ = build_optimizers(model, "mini", phase)
        model.train()
        losses = []
        for step in range(5):
            x = torch.randint(8, cfg.vocab_size, (micro_bs, ctx_len + 1), device=device)
            for o in opts:
                o.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(
                    x[:, :-1],
                    targets=x[:, 1:],
                    n_loops=(4 if phase >= 2 else 1),
                    lambda_ponder=(0.01 if phase >= 2 else 0.0),
                    use_grad_ckpt=grad_ckpt,
                )
            loss = out["loss"]
            assert torch.isfinite(loss), f"NaN/Inf loss in phase {phase} step {step}"
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for o in opts:
                o.step()
            losses.append(float(loss.detach().item()))
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        print(f"  OK Phase {phase} (ctx={ctx_len}, bs={micro_bs}, ckpt={grad_ckpt}): losses={[round(v,3) for v in losses]}, peak={peak_gb:.2f} GB")
        return {k: v.detach().cpu() for k, v in model.state_dict().items()}

    sd1 = run_phase(1, ctx_len=1024, micro_bs=8, prev_sd=None, grad_ckpt=False)
    torch.cuda.empty_cache()
    sd2 = run_phase(2, ctx_len=1024, micro_bs=8, prev_sd=sd1, grad_ckpt=True)
    torch.cuda.empty_cache()
    _ = run_phase(3, ctx_len=2048, micro_bs=2, prev_sd=sd2, grad_ckpt=True)

    peak_total = torch.cuda.max_memory_allocated(device) / (1024**3)
    assert peak_total < 6.5, f"Peak VRAM {peak_total:.2f} GB exceeded 6.5 GB target!"
    print(f"  OK Overall peak VRAM = {peak_total:.2f} GB (< 6.50 GB limit)")


def test_5_inference_cache_rtp_and_memory_io() -> None:
    print("[5/5] Inference KV cache equivalence, RTP early exit, and Plastic state I/O...")
    torch.manual_seed(2)
    cfg = ModelConfig.mini(phase=3)
    m = KesayriModel(cfg).eval()
    prompt = torch.randint(8, 32768, (1, 16))
    next_tok = torch.randint(8, 32768, (1, 1))
    full_seq = torch.cat([prompt, next_tok], dim=1)

    with torch.no_grad():
        full_logits = m(full_seq, n_loops=1)["logits"][:, -1, :]

        kv: dict = {}
        out_p = m(prompt, n_loops=1, kv_cache=kv, pos_offset=0, update_memory=True)
        out_n = m(next_tok, n_loops=1, kv_cache=kv, pos_offset=16, update_memory=False, plastic_states=out_p["plastic_states"])
        diff = (full_logits - out_n["logits"][:, -1, :]).abs().max().item()
        assert diff < 1e-4, f"KV cache mismatch: {diff}"

        # RTP early exit check (threshold=0.0 must exit on pass 1; threshold=1.1 must run all 4).
        out_early = m(prompt, n_loops=4, rtp_threshold=0.0, kv_cache={}, pos_offset=0)
        out_full = m(prompt, n_loops=4, rtp_threshold=1.1, kv_cache={}, pos_offset=0)
        assert out_early["metrics"]["loops_used"] == 1.0
        assert out_full["metrics"]["loops_used"] == 4.0

        # Anchored forced L4 KV cache equivalence + RTP early-exit KV alignment (CALM KV-copy).
        cfg_a = ModelConfig.mini(phase=3)
        cfg_a.loop_arch = "anchored"
        ma = KesayriModel(cfg_a).eval()
        with torch.no_grad():
            full_a = ma(full_seq, n_loops=4, loop_mode="forced", update_memory=False)["logits"][:, -1, :]
            kv_a: dict = {}
            out_pa = ma(prompt, n_loops=4, loop_mode="forced", kv_cache=kv_a, pos_offset=0, update_memory=False)
            out_na = ma(next_tok, n_loops=4, loop_mode="forced", kv_cache=kv_a, pos_offset=16, update_memory=False, plastic_states=out_pa["plastic_states"])
            diff_a = (full_a - out_na["logits"][:, -1, :]).abs().max().item()
        assert diff_a < 1e-4, f"Anchored L4 KV cache mismatch: {diff_a}"

        kv_rtp: dict = {}
        ma(prompt, n_loops=4, rtp_threshold=None, kv_cache=kv_rtp, pos_offset=0, update_memory=False)
        for step_i in range(3):
            out_e = ma(next_tok, n_loops=4, rtp_threshold=0.0, kv_cache=kv_rtp, pos_offset=16 + step_i, update_memory=False)
            assert out_e["metrics"]["loops_used"] == 1.0
        out_d = ma(next_tok, n_loops=4, rtp_threshold=1.1, kv_cache=kv_rtp, pos_offset=19, update_memory=False)
        assert out_d["metrics"]["loops_used"] == 4.0
        assert kv_rtp["mid_p3_l0"][0].size(2) == 20, f"Expected mid_p3_l0 kv_len=20, got {kv_rtp['mid_p3_l0'][0].size(2)}"
        assert torch.isfinite(out_d["logits"]).all(), "Non-finite logits after RTP early-exit KV-copy!"

        # Plastic state size & save/reload roundtrip (192 KB fp32 for Mini).
        m1, m2 = out_p["plastic_states"]
        raw_bytes = (m1.numel() + m2.numel()) * m1.element_size()
        assert raw_bytes == 192 * 1024, f"Expected 196608 bytes (192 KB), got {raw_bytes}"
        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "mem.pt"
            torch.save({"m1": m1, "m2": m2}, fp)
            blob = torch.load(fp, weights_only=True)
            assert torch.equal(blob["m1"], m1) and torch.equal(blob["m2"], m2)

    print(f"  OK KV cache max diff = {diff:.2e} (anchored L4 = {diff_a:.2e})")
    print(f"  OK RTP early exit + CALM KV-copy verified (1.0 vs 4.0 loops, mid_p3_l0 len=20)")
    print(f"  OK Plastic state roundtrip = {raw_bytes // 1024} KB (exact 192 KB)")


if __name__ == "__main__":
    test_1_exact_params()
    test_2_zero_init_grafting()
    test_3_plastic_stability()
    test_4_gpu_training_smoke()
    test_5_inference_cache_rtp_and_memory_io()
    print("\nALL 5 STAGE-0 SMOKE TESTS PASSED!")
