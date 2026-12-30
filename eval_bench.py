"""Kesayri-Colab 0.1 — 5-benchmark zero-shot log-likelihood evaluator.

Standard length-normalized multiple-choice scoring on 5 ungated benchmarks:
  HellaSwag, ARC-Easy, PIQA, SciQ, BoolQ
Directly comparable across Sango, Celestine, Flat controls, and public baselines (GPT-2, Fluorite).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from datasets import load_dataset
from tokenizers import Tokenizer

from model import KesayriModel, ModelConfig


@torch.no_grad()
def score_choice(
    model: KesayriModel,
    tok: Tokenizer,
    context: str,
    choice: str,
    n_loops: int,
    device: torch.device,
) -> float:
    """Return length-normalized average log-probability of `choice` given `context`."""
    ctx_ids = tok.encode(context).ids
    ch_ids = tok.encode(choice).ids
    if not ch_ids:
        return -1e9
    max_ctx = model.cfg.max_seq_len - len(ch_ids) - 1
    if max_ctx <= 1:
        ch_ids = ch_ids[: model.cfg.max_seq_len // 2]
        max_ctx = model.cfg.max_seq_len - len(ch_ids) - 1
    if len(ctx_ids) > max_ctx:
        ctx_ids = ctx_ids[-max_ctx:]

    full = ctx_ids + ch_ids
    inp = torch.tensor([full[:-1]], dtype=torch.long, device=device)
    tgt = torch.tensor([full[1:]], dtype=torch.long, device=device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        logits = model(inp, n_loops=n_loops, loop_mode="forced")["logits"]

    start = max(0, len(ctx_ids) - 1)
    ch_logits = logits[0, start:].float()
    ch_tgt = tgt[0, start:]
    nll = F.cross_entropy(ch_logits, ch_tgt, reduction="mean").item()
    return -nll


def eval_task(
    name: str,
    model: KesayriModel,
    tok: Tokenizer,
    n_loops: int,
    device: torch.device,
    limit: int,
) -> tuple[float, int]:
    if name == "hellaswag":
        ds = load_dataset("Rowan/hellaswag", split="validation")
        fmt = lambda r: (r["ctx"], [" " + e for e in r["endings"]], int(r["label"]))
    elif name == "arc_easy":
        ds = load_dataset("allenai/ai2_arc", "ARC-Easy", split="validation")
        def fmt(r: dict[str, Any]):
            labels = r["choices"]["label"]
            texts = r["choices"]["text"]
            ans = labels.index(r["answerKey"])
            return (f"Question: {r['question']}\nAnswer:", [" " + t for t in texts], ans)
    elif name == "piqa":
        ds = load_dataset("baber/piqa", split="validation")
        fmt = lambda r: (f"Goal: {r['goal']}\nSolution:", [" " + r["sol1"], " " + r["sol2"]], int(r["label"]))
    elif name == "sciq":
        ds = load_dataset("allenai/sciq", split="validation")
        fmt = lambda r: (
            f"Question: {r['question']}\nAnswer:",
            [" " + r["correct_answer"], " " + r["distractor1"], " " + r["distractor2"], " " + r["distractor3"]],
            0,
        )
    elif name == "boolq":
        ds = load_dataset("google/boolq", split="validation")
        fmt = lambda r: (
            f"{r['passage']}\nQuestion: {r['question']}?\nAnswer:",
            [" yes", " no"],
            0 if bool(r["answer"]) else 1,
        )
    else:
        raise ValueError(f"Unknown task: {name}")

    n_total = len(ds) if limit <= 0 else min(limit, len(ds))
    correct = 0
    for i in range(n_total):
        ctx, choices, gold = fmt(ds[i])
        scores = [score_choice(model, tok, ctx, c, n_loops, device) for c in choices]
        pred = int(max(range(len(scores)), key=lambda j: scores[j]))
        if pred == gold:
            correct += 1
    return correct / max(1, n_total), n_total


def main() -> None:
    parser = argparse.ArgumentParser(description="5-benchmark zero-shot evaluator for Kesayri-Colab 0.1")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--loops", type=int, default=4)
    parser.add_argument("--tasks", nargs="+", default=["hellaswag", "arc_easy", "piqa", "sciq", "boolq"])
    parser.add_argument("--limit", type=int, default=200, help="Examples per task (0 = full validation split)")
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(args.tokenizer)
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    cfg = ModelConfig.from_dict(ckpt["config"])
    model = KesayriModel(cfg).to(device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)
    model.graft_from(ckpt["model"])
    model.eval()
    n_loops = args.loops if cfg.enable_loop else 1

    print(f"Benchmarking {args.ckpt} | phase={cfg.phase} | loop_arch={cfg.loop_arch} | loops={n_loops} | limit={args.limit}")
    results: dict[str, Any] = {}
    accs: list[float] = []
    for task in args.tasks:
        acc, n = eval_task(task, model, tok, n_loops, device, args.limit)
        results[task] = {"accuracy": round(acc, 4), "n": n}
        accs.append(acc)
        print(f"  {task:12s}: {acc * 100:5.2f}% (n={n})")

    avg = sum(accs) / max(1, len(accs))
    results["average"] = round(avg, 4)
    print(f"  {'AVERAGE':12s}: {avg * 100:5.2f}%")

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved -> {out_p}")


if __name__ == "__main__":
    main()
