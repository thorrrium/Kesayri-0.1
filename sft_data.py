"""Kesayri-Colab 0.1 — Phase 4 masked Character-Native SFT dataset builder (.npz).

Blends clean ungated SmolTalk QA/reasoning with profile-specific Kesayri character
dialogues (`Sango/sft/sango_seed.jsonl` or `Celestine/sft/celestine_seed.jsonl`),
filtering corporate RLHF boilerplate and per-profile anti-patterns.
Only `<|assistant|> ... <|eos|>` tokens receive cross-entropy loss (`y = -100` elsewhere).
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Tokenizer

from data import EOS_ID, PAD_ID

BANNED_PHRASES = (
    # AI-identity leaks
    "as an ai language model",
    "as a large language model",
    "as an artificial intelligence",
    "as an ai,",
    "as an ai assistant",
    "developed by openai",
    "created by openai",
    "created by anthropic",
    "trained by google",
    "i don't have personal opinions",
    "i do not have personal opinions",
    "i cannot feel emotions",
    "i am just an ai",
    # Corporate RLHF slop
    "great question",
    "that's a great question",
    "excellent question",
    "wonderful question",
    "certainly!",
    "absolutely!",
    "of course!",
    "i'd be happy to",
    "i would be happy to",
    "happy to help",
    "glad to help",
    "feel free to ask",
    "feel free to reach out",
    "let me know if you have any",
    "let me know if you need",
    "hope this helps",
    "i hope this helps",
    "if you have any further questions",
    "is there anything else i can help",
    "here's a breakdown",
    "here is a breakdown",
    "in summary,",
    "in conclusion,",
    "delve into",
    "it's important to note",
    "it is important to note",
)

SMOLTALK_BANNED_PHRASES = (
    "\\boxed",
    "\\frac",
    "the answer is:",
    "step-by-step",
    "step 1:",
    "as follows:",
    "certainly,",
    "how can i help you today",
    "how may i assist you today",
    "how can i assist you today",
)

SERVILE_OPENING_RE = re.compile(r"^\s*(sure|certainly|absolutely|of course|definitely)[!,.:]", re.IGNORECASE)
LIST_LINE_RE = re.compile(r"^\s*([-*•]|\d+[.)])\s+")
CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
STRETCHED_RE = re.compile(r"([a-zA-Z])\1\1")
ALL_CAPS_RE = re.compile(r"\b[A-Z]{4,}\b")

ALLOWED_CAPS = {
    "HTTP",
    "HTTPS",
    "JSON",
    "HTML",
    "CUDA",
    "VRAM",
    "FIFO",
    "LIFO",
    "SIMD",
    "LLVM",
    "WASM",
    "POSIX",
    "ASCII",
    "UUID",
    "REGEX",
    "PYTORCH",
    "OPENAI",
    "NONE",
    "TRUE",
    "FALSE",
    "NULL",
    "SELECT",
    "FROM",
    "WHERE",
    "JOIN",
    "TODO",
    "ROPE",
    "BPE",
    "GQA",
    "SFT",
    "RLHF",
    "LLM",
    "GPU",
    "CPU",
    "RAM",
    "API",
    "SQL",
    "CSS",
    "XML",
    "YAML",
    "TOML",
}

LAZY_BRUSHOFFS = (
    "don't care",
    "do not care",
    "not my problem",
    "figure it out",
    "google it",
    "whatever.",
    "leave me alone",
    "go away",
    "who cares",
    "not worth my time",
    "ask someone else",
)

DEFAULT_CHAR_FILES = {
    "sango": "Sango/sft/sango_seed.jsonl",
    "celestine": "Celestine/sft/celestine_seed.jsonl",
}


def check_assistant_text(
    text: str,
    profile: str = "neutral",
    is_char_data: bool = False,
    max_assistant_chars: int | None = None,
) -> str | None:
    """Return None if assistant text passes anti-slop & profile rules, else a short reason string."""
    low = text.lower()
    for p in BANNED_PHRASES:
        if p in low:
            return "banned_phrase"

    if SERVILE_OPENING_RE.match(text):
        return "servile_opening"

    if not is_char_data:
        for p in SMOLTALK_BANNED_PHRASES:
            if p in low:
                return "smoltalk_slop"
        list_lines = sum(1 for line in text.splitlines() if LIST_LINE_RE.match(line))
        if list_lines >= 3:
            return "bullet_wall"
        max_len = (
            max_assistant_chars
            if max_assistant_chars is not None
            else (650 if profile == "sango" else (1200 if profile == "celestine" else 2200))
        )
        if len(text) > max_len:
            return "too_long"

    prose = CODE_BLOCK_RE.sub(" ", text)

    if profile == "sango":
        if "!!" in prose or prose.count("!") > 2:
            return "sango_exclamation"
        if STRETCHED_RE.search(prose):
            return "sango_stretched"
        bad_caps = [w for w in ALL_CAPS_RE.findall(prose) if w not in ALLOWED_CAPS]
        if bad_caps:
            return "sango_caps"
    elif profile == "celestine":
        prose_low = prose.lower()
        if len(prose.split()) < 14 and any(b in prose_low for b in LAZY_BRUSHOFFS):
            return "celestine_lazy_brushoff"

    return None


def is_clean_assistant(
    text: str,
    profile: str = "neutral",
    is_char_data: bool = False,
    max_assistant_chars: int | None = None,
) -> bool:
    return check_assistant_text(
        text,
        profile=profile,
        is_char_data=is_char_data,
        max_assistant_chars=max_assistant_chars,
    ) is None


def encode_dialogue(
    tok: Tokenizer,
    messages: list[dict[str, str]],
    memory: str | None = None,
    ctx_len: int = 2048,
    profile: str = "neutral",
    is_char_data: bool = False,
    stats: Counter[str] | None = None,
    max_assistant_chars: int | None = None,
    max_turns: int | None = None,
) -> tuple[list[int], list[int]] | None:
    """Encode a conversation into (input_ids, target_ids) with -100 masking on non-assistant tokens."""
    role_tok = {
        "system": tok.token_to_id("<|system|>"),
        "user": tok.token_to_id("<|user|>"),
        "assistant": tok.token_to_id("<|assistant|>"),
    }
    mem_open = tok.token_to_id("<|memory|>")
    mem_close = tok.token_to_id("<|endmemory|>")

    ids: list[int] = []
    labels: list[int] = []
    has_assistant = False

    if memory:
        m_ids = [mem_open] + tok.encode(memory.strip()).ids + [mem_close]
        ids.extend(m_ids)
        labels.extend([-100] * len(m_ids))

    if not is_char_data and any(
        msg.get("role") == "system" and (msg.get("content") or "").strip() for msg in messages
    ):
        if stats is not None:
            stats["smoltalk_system_roleplay"] += 1
        return None

    if not is_char_data and max_turns is not None and max_turns > 0:
        messages = list(messages[:max_turns])
        while messages and messages[-1].get("role") != "assistant":
            messages.pop()

    for msg in messages:
        role = msg.get("role", "")
        content = (msg.get("content") or "").strip()
        if role not in role_tok or not content:
            continue
        if role == "assistant":
            reason = check_assistant_text(
                content,
                profile=profile,
                is_char_data=is_char_data,
                max_assistant_chars=max_assistant_chars,
            )
            if reason is not None:
                if stats is not None:
                    stats[reason] += 1
                return None
        content_ids = tok.encode(content).ids + [EOS_ID]
        turn_ids = [role_tok[role]] + content_ids
        ids.extend(turn_ids)
        if role == "assistant":
            # Train on assistant content + EOS (not the role tag itself).
            labels.extend([-100] + content_ids)
            has_assistant = True
        else:
            labels.extend([-100] * len(turn_ids))

    if not has_assistant or len(ids) < 8:
        if stats is not None:
            stats["too_short_or_no_assistant"] += 1
        return None

    # Standard causal shift: x = ids[:-1], y = labels[1:].
    x = ids[:-1][:ctx_len]
    y = labels[1:][:ctx_len]
    if all(v == -100 for v in y):
        if stats is not None:
            stats["all_masked"] += 1
        return None
    if len(x) < ctx_len:
        pad_n = ctx_len - len(x)
        x = x + [PAD_ID] * pad_n
        y = y + [-100] * pad_n
    return x, y


def load_char_examples(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    items = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            items.append(json.loads(line))
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Build masked SFT .npz for Kesayri-Colab 0.1 Phase 4")
    parser.add_argument("--profile", choices=("neutral", "sango", "celestine"), default="neutral")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--char-file", default=None)
    parser.add_argument("--out", default=None)
    parser.add_argument("--ctx-len", type=int, default=2048)
    parser.add_argument("--max-assistant-chars", type=int, default=None, help="Override max assistant reply length (chars) for non-char data")
    parser.add_argument("--max-turns", type=int, default=None, help="Keep at most first N messages (ending on assistant) for non-char data")
    parser.add_argument("--max-examples", type=int, default=20000)
    parser.add_argument("--val-examples", type=int, default=200)
    parser.add_argument("--char-ratio", type=float, default=0.45, help="Fraction of batch drawn from character dialogues")
    parser.add_argument("--smoltalk-subset", default="all")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validate-only", action="store_true", help="Validate character JSONL against profile rules and exit")
    args = parser.parse_args()

    char_file_str = args.char_file if args.char_file is not None else DEFAULT_CHAR_FILES.get(args.profile, "")
    tok = Tokenizer.from_file(args.tokenizer)
    char_raw = load_char_examples(Path(char_file_str)) if char_file_str else []
    char_stats: Counter[str] = Counter()
    char_encoded: list[tuple[list[int], list[int]]] = []
    for idx, ex in enumerate(char_raw, start=1):
        pair = encode_dialogue(
            tok,
            ex.get("messages", []),
            memory=ex.get("memory"),
            ctx_len=args.ctx_len,
            profile=args.profile,
            is_char_data=True,
            stats=char_stats,
            max_assistant_chars=args.max_assistant_chars,
            max_turns=args.max_turns,
        )
        if pair is not None:
            char_encoded.append(pair)
        elif args.validate_only:
            print(f"  REJECTED line {idx}")

    rejected_char = len(char_raw) - len(char_encoded)
    print(
        f"Character dialogues ({args.profile}): {len(char_encoded)}/{len(char_raw)} usable "
        f"from {char_file_str or '(none)'} (rejected={rejected_char})"
    )
    if char_stats:
        print("  char rejection breakdown:", dict(char_stats))

    if args.validate_only:
        return

    if not args.out:
        parser.error("--out is required unless --validate-only is set")

    rng = np.random.default_rng(args.seed)
    target_total = args.max_examples + args.val_examples
    target_char = int(target_total * args.char_ratio) if char_encoded else 0
    target_general = target_total - target_char

    if char_encoded and target_char > len(char_encoded) * 10:
        print(
            f"[WARNING] Oversampling {len(char_encoded)} unique character dialogues to {target_char:,} "
            f"({target_char / len(char_encoded):.1f}x)! Expand the character dataset before real Phase 4 SFT."
        )

    general_encoded: list[tuple[list[int], list[int]]] = []
    if target_general > 0:
        from datasets import load_dataset

        subsets = [s.strip() for s in args.smoltalk_subset.split(",") if s.strip()]
        if not subsets:
            subsets = ["all"]
        gen_stats: Counter[str] = Counter()
        skipped = 0
        base_quota = target_general // len(subsets)
        rem_quota = target_general % len(subsets)
        for s_idx, subset_name in enumerate(subsets):
            quota = base_quota + (1 if s_idx < rem_quota else 0)
            if quota <= 0:
                continue
            print(f"Streaming up to {quota:,} clean SmolTalk ({subset_name}) examples (profile={args.profile})...")
            ds = load_dataset("HuggingFaceTB/smoltalk", subset_name, split="train", streaming=True)
            kept_sub = 0
            for row in ds:
                msgs = row.get("messages")
                if not msgs or not isinstance(msgs, list):
                    continue
                pair = encode_dialogue(
                    tok,
                    msgs,
                    ctx_len=args.ctx_len,
                    profile=args.profile,
                    is_char_data=False,
                    stats=gen_stats,
                    max_assistant_chars=args.max_assistant_chars,
                    max_turns=args.max_turns,
                )
                if pair is None:
                    skipped += 1
                    continue
                general_encoded.append(pair)
                kept_sub += 1
                if len(general_encoded) % 1000 == 0:
                    print(f"  kept {len(general_encoded):,} (filtered {skipped:,})...", flush=True)
                if kept_sub >= quota:
                    break
            print(f"  subset {subset_name}: kept {kept_sub:,}/{quota:,}")
        print(f"  done: kept {len(general_encoded):,}, filtered {skipped:,} | reasons={dict(gen_stats)}")

    combined: list[tuple[tuple[list[int], list[int]], bool]] = [(p, False) for p in general_encoded]
    if target_char > 0:
        if target_char <= len(char_encoded):
            idxs = rng.permutation(len(char_encoded))[:target_char]
        else:
            reps = target_char // len(char_encoded)
            rem = target_char % len(char_encoded)
            parts = [rng.permutation(len(char_encoded)) for _ in range(reps)]
            if rem > 0:
                parts.append(rng.permutation(len(char_encoded))[:rem])
            idxs = np.concatenate(parts)
        for i in idxs:
            combined.append((char_encoded[int(i)], True))

    perm = rng.permutation(len(combined))
    combined = [combined[int(i)] for i in perm]

    n_val = min(args.val_examples, max(1, len(combined) // 10))
    val_items = combined[:n_val]
    train_items = combined[n_val:]

    train_x = np.asarray([p[0][0] for p in train_items], dtype=np.uint16)
    train_y = np.asarray([p[0][1] for p in train_items], dtype=np.int32)
    val_x = np.asarray([p[0][0] for p in val_items], dtype=np.uint16)
    val_y = np.asarray([p[0][1] for p in val_items], dtype=np.int32)

    is_char_mask = np.asarray([p[1] for p in train_items], dtype=bool)
    char_asst_toks = int((train_y[is_char_mask] != -100).sum()) if is_char_mask.any() else 0
    gen_asst_toks = int((train_y[~is_char_mask] != -100).sum()) if (~is_char_mask).any() else 0
    tot_asst_toks = max(1, char_asst_toks + gen_asst_toks)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, train_x=train_x, train_y=train_y, val_x=val_x, val_y=val_y)
    active_frac = float((train_y != -100).mean()) * 100.0
    print(
        f"Saved SFT dataset -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) | "
        f"profile={args.profile} train={len(train_x):,} val={len(val_x):,} | assistant_token_share={active_frac:.1f}%"
    )
    print(
        f"  supervised token split: char={char_asst_toks:,} ({100.0*char_asst_toks/tot_asst_toks:.1f}%) | "
        f"general={gen_asst_toks:,} ({100.0*gen_asst_toks/tot_asst_toks:.1f}%)"
    )


if __name__ == "__main__":
    main()
