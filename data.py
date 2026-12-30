"""Kesayri-Colab 0.1 — tokenizer training, uint16 shard preparation, and fast sampler."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = [
    "<|pad|>",       # 0
    "<|eos|>",       # 1
    "<|bos|>",       # 2
    "<|user|>",      # 3
    "<|assistant|>", # 4
    "<|system|>",    # 5
    "<|memory|>",    # 6
    "<|endmemory|>", # 7
]
PAD_ID, EOS_ID, BOS_ID = 0, 1, 2

# Verified ungated pretraining mix for Celestine (106M).
CELESTINE_MIX: list[tuple[float, str, str | None, str]] = [
    (0.55, "HuggingFaceFW/fineweb-edu", "sample-10BT", "text"),
    (0.25, "HuggingFaceTB/smollm-corpus", "cosmopedia-v2", "text"),
    (0.10, "HuggingFaceTB/finemath", "finemath-4plus", "text"),
    (0.10, "codeparrot/codeparrot-clean", None, "content"),
]


def iter_hf_texts(dataset_name: str, subset: str | None, split: str = "train", text_key: str = "text") -> Iterator[str]:
    from datasets import load_dataset

    kwargs = {"split": split, "streaming": True}
    ds = load_dataset(dataset_name, subset, **kwargs) if subset else load_dataset(dataset_name, **kwargs)
    for row in ds:
        text = row.get(text_key)
        if text and isinstance(text, str):
            yield text


def iter_mixed_hf_texts(mix_spec: list[tuple[float, str, str | None, str]], seed: int = 42) -> Iterator[str]:
    """Probabilistically interleave multiple ungated HF streaming corpora by weight."""
    rng = np.random.default_rng(seed)
    iters = [iter_hf_texts(name, sub, text_key=col) for _, name, sub, col in mix_spec]
    weights = [w for w, _, _, _ in mix_spec]
    alive = list(range(len(iters)))
    while alive:
        probs = np.array([weights[i] for i in alive], dtype=np.float64)
        probs /= probs.sum()
        pick = int(rng.choice(alive, p=probs))
        try:
            yield next(iters[pick])
        except StopIteration:
            alive.remove(pick)


def iter_local_texts(path: Path) -> Iterator[str]:
    files = sorted(path.glob("*")) if path.is_dir() else [path]
    for fp in files:
        if fp.suffix == ".jsonl":
            with fp.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    text = obj.get("text")
                    if text:
                        yield text
        elif fp.suffix in (".txt", ".md"):
            yield fp.read_text(encoding="utf-8")


def cmd_train_tokenizer(args: argparse.Namespace) -> None:
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.local_path:
        print(f"Streaming up to {args.max_chars:,} chars from local path {args.local_path}...")
        src = iter_local_texts(Path(args.local_path))
    elif args.mix == "celestine":
        print(f"Streaming up to {args.max_chars:,} chars from CELESTINE_MIX (55% FineWeb-Edu, 25% Cosmopedia v2, 10% FineMath, 10% CodeParrot)...")
        src = iter_mixed_hf_texts(CELESTINE_MIX)
    else:
        print(f"Streaming up to {args.max_chars:,} chars from {args.dataset} ({args.subset})...")
        src = iter_hf_texts(args.dataset, args.subset)

    def bounded_iter() -> Iterator[str]:
        total = 0
        docs = 0
        for txt in src:
            yield txt
            total += len(txt)
            docs += 1
            if docs % 2000 == 0:
                print(f"  read {docs:,} docs ({total / 1e6:.1f} MB)...", flush=True)
            if total >= args.max_chars:
                print(f"  reached {docs:,} docs ({total / 1e6:.1f} MB).")
                break

    tokenizer = Tokenizer(models.BPE(unk_token=None))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tokenizer.train_from_iterator(bounded_iter(), trainer=trainer)
    tokenizer.save(str(out_path))

    print(f"\nSaved tokenizer -> {out_path} (vocab_size={tokenizer.get_vocab_size()})")
    print("Special tokens:", {t: tokenizer.token_to_id(t) for t in SPECIAL_TOKENS})

    samples = [
        ("English", "The Transformer architecture relies on self-attention to model long-range dependencies efficiently."),
        ("Code", "def delta_update(M, k, v, alpha=0.9, beta=0.1):\n    err = v - alpha * (k @ M)\n    return alpha * M + (k * beta).T @ err\n"),
        ("Math", "For a sequence of length n, attention costs O(n^2 d), while chunk-wise delta memory scales as O(n d^2 / C)."),
    ]
    for label, text in samples:
        enc = tokenizer.encode(text)
        ratio = len(text) / max(1, len(enc.ids))
        print(f"  [{label}] {len(text)} chars -> {len(enc.ids)} tokens ({ratio:.2f} chars/tok)")


def cmd_prepare_shards(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(args.tokenizer)
    assert tok.get_vocab_size() <= 65535, "Vocab must fit in uint16!"

    if args.local_path:
        src = iter_local_texts(Path(args.local_path))
    elif args.mix == "celestine":
        print("Using CELESTINE_MIX (55% FineWeb-Edu, 25% Cosmopedia v2, 10% FineMath, 10% CodeParrot)")
        src = iter_mixed_hf_texts(CELESTINE_MIX)
    else:
        src = iter_hf_texts(args.dataset, args.subset)

    val_buf: list[int] = []
    train_buf: list[int] = []
    val_done = False
    total_train = 0
    shard_idx = 0
    batch_texts: list[str] = []

    def flush_train(buf: list[int]) -> None:
        nonlocal shard_idx
        if not buf:
            return
        fp = out_dir / f"train_{shard_idx:03d}.bin"
        arr = np.asarray(buf, dtype=np.uint16)
        arr.tofile(fp)
        print(f"  wrote {fp} ({len(arr):,} tokens, {fp.stat().st_size / 1e6:.1f} MB)", flush=True)
        shard_idx += 1

    print(f"Preparing shards in {out_dir} (val={args.val_tokens:,}, train={args.max_tokens:,})...")
    for text in src:
        batch_texts.append(text)
        if len(batch_texts) < 256:
            continue
        encs = tok.encode_batch(batch_texts)
        batch_texts.clear()

        for enc in encs:
            ids = enc.ids + [EOS_ID]
            if not val_done:
                val_buf.extend(ids)
                if len(val_buf) >= args.val_tokens:
                    arr = np.asarray(val_buf[: args.val_tokens], dtype=np.uint16)
                    val_fp = out_dir / "val.bin"
                    arr.tofile(val_fp)
                    print(f"  wrote {val_fp} ({len(arr):,} tokens, {val_fp.stat().st_size / 1e6:.1f} MB)", flush=True)
                    leftover = val_buf[args.val_tokens :]
                    val_buf.clear()
                    val_done = True
                    train_buf.extend(leftover)
                    total_train += len(leftover)
            else:
                train_buf.extend(ids)
                total_train += len(ids)
                if len(train_buf) >= args.shard_tokens:
                    flush_train(train_buf[: args.shard_tokens])
                    train_buf = train_buf[args.shard_tokens :]
                if total_train >= args.max_tokens:
                    break
        if total_train >= args.max_tokens:
            break

    if batch_texts and total_train < args.max_tokens:
        for enc in tok.encode_batch(batch_texts):
            ids = enc.ids + [EOS_ID]
            train_buf.extend(ids)
            total_train += len(ids)

    if len(train_buf) >= 65536:
        flush_train(train_buf)
    elif train_buf:
        print(f"  skipped tiny tail buffer ({len(train_buf):,} tokens < 65,536)")
    print(f"Done. Total train tokens written: {total_train:,}")


class ShardDataset:
    """Zero-overhead numpy memmap random-window sampler over uint16 token shards."""

    def __init__(self, shard_paths: list[Path]) -> None:
        if not shard_paths:
            raise ValueError("No shard files found.")
        self.arrays = [np.memmap(str(p), dtype=np.uint16, mode="r") for p in sorted(shard_paths)]
        self.sizes = np.array([len(a) for a in self.arrays], dtype=np.int64)
        self.probs = self.sizes / self.sizes.sum()

    def sample_batch(self, batch_size: int, ctx_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        xs = np.empty((batch_size, ctx_len), dtype=np.int64)
        ys = np.empty((batch_size, ctx_len), dtype=np.int64)
        shard_choices = np.random.choice(len(self.arrays), size=batch_size, p=self.probs)
        for i, s_idx in enumerate(shard_choices):
            arr = self.arrays[s_idx]
            start = np.random.randint(0, len(arr) - ctx_len - 1)
            chunk = arr[start : start + ctx_len + 1].astype(np.int64)
            xs[i] = chunk[:-1]
            ys[i] = chunk[1:]
        x = torch.from_numpy(xs).to(device, non_blocking=True)
        y = torch.from_numpy(ys).to(device, non_blocking=True)
        return x, y

    def sample_continuous_batch(
        self,
        batch_size: int,
        total_len: int,
        device: torch.device,
        boundary_pos: int | None = None,
        rng: np.random.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample continuous windows, preferring spans with no EOS near boundary_pos."""
        xs = np.empty((batch_size, total_len), dtype=np.int64)
        ys = np.empty((batch_size, total_len), dtype=np.int64)
        if rng is None:
            shard_choices = np.random.choice(len(self.arrays), size=batch_size, p=self.probs)
        else:
            shard_choices = rng.choice(len(self.arrays), size=batch_size, p=self.probs)

        for i, s_idx in enumerate(shard_choices):
            arr = self.arrays[s_idx]
            max_start = len(arr) - total_len - 1
            best_start = 0
            for _ in range(12 if boundary_pos is not None else 1):
                start = int(np.random.randint(0, max_start)) if rng is None else int(rng.integers(0, max_start))
                best_start = start
                if boundary_pos is None:
                    break
                lo = max(0, boundary_pos - 256)
                hi = min(total_len + 1, boundary_pos + 256)
                if EOS_ID not in arr[start + lo : start + hi]:
                    break
            chunk = arr[best_start : best_start + total_len + 1].astype(np.int64)
            xs[i] = chunk[:-1]
            ys[i] = chunk[1:]
        x = torch.from_numpy(xs).to(device, non_blocking=True)
        y = torch.from_numpy(ys).to(device, non_blocking=True)
        return x, y


def sample_synthetic_batch(
    batch_size: int, ctx_len: int, vocab_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    data = torch.randint(8, vocab_size, (batch_size, ctx_len + 1), device=device, dtype=torch.long)
    return data[:, :-1], data[:, 1:]


def main() -> None:
    parser = argparse.ArgumentParser(description="Kesayri-Colab 0.1 data & tokenizer utility")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_tok = sub.add_parser("train-tokenizer", help="Train 32K ByteLevel BPE tokenizer")
    p_tok.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    p_tok.add_argument("--subset", default="sample-10BT")
    p_tok.add_argument("--mix", choices=("none", "celestine"), default="none")
    p_tok.add_argument("--local-path", default=None)
    p_tok.add_argument("--vocab-size", type=int, default=32768)
    p_tok.add_argument("--max-chars", type=int, default=40_000_000)
    p_tok.add_argument("--out", default="tokenizer/tokenizer.json")
    p_tok.set_defaults(func=cmd_train_tokenizer)

    p_sh = sub.add_parser("prepare-shards", help="Tokenize text stream into uint16 binary shards")
    p_sh.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    p_sh.add_argument("--subset", default="sample-10BT")
    p_sh.add_argument("--mix", choices=("none", "celestine"), default="none")
    p_sh.add_argument("--local-path", default=None)
    p_sh.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    p_sh.add_argument("--out-dir", default="data/shards")
    p_sh.add_argument("--val-tokens", type=int, default=2_000_000)
    p_sh.add_argument("--shard-tokens", type=int, default=50_000_000)
    p_sh.add_argument("--max-tokens", type=int, default=500_000_000)
    p_sh.set_defaults(func=cmd_prepare_shards)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
