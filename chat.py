"""Kesayri-Colab 0.1 — interactive CLI chat with depth dial & persistent Plastic memory."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

from data import EOS_ID
from model import KesayriModel, ModelConfig


def sample_next_token(
    logits: torch.Tensor,
    temperature: float,
    top_p: float,
    rep_penalty: float = 1.0,
    generated_ids: list[int] | None = None,
) -> int:
    logits = logits.float().clone()
    if rep_penalty > 1.0 and generated_ids:
        for tid in set(generated_ids[-64:]):
            val = logits[tid]
            logits[tid] = val / rep_penalty if val > 0 else val * rep_penalty
    if temperature <= 0.0:
        return int(torch.argmax(logits).item())
    logits = logits / temperature
    probs = F.softmax(logits, dim=-1)
    if 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cumsum = torch.cumsum(sorted_probs, dim=-1)
        remove = cumsum - sorted_probs > top_p
        sorted_probs[remove] = 0.0
        sorted_probs /= sorted_probs.sum()
        choice = torch.multinomial(sorted_probs, num_samples=1)
        return int(sorted_idx[choice].item())
    return int(torch.multinomial(probs, num_samples=1).item())


def load_model(ckpt_path: Path, device: torch.device) -> KesayriModel:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ModelConfig.from_dict(ckpt["config"])
    model = KesayriModel(cfg).to(device=device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)
    model.graft_from(ckpt["model"])
    model.eval()
    return model


@torch.no_grad()
def generate_reply(
    model: KesayriModel,
    prompt_ids: list[int],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    loops_mode: str,
    rtp_threshold: float,
    plastic_states: tuple[torch.Tensor | None, torch.Tensor | None],
    device: torch.device,
    rep_penalty: float = 1.1,
) -> tuple[list[int], tuple[torch.Tensor | None, torch.Tensor | None], float]:
    cfg = model.cfg
    n_loops = cfg.max_loops if loops_mode == "rtp" else int(loops_mode)
    use_rtp = rtp_threshold if (loops_mode == "rtp" and cfg.enable_loop) else None

    kv_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    inp = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    short_prompt = len(prompt_ids) < cfg.chunk_size
    # Prefill prompt with full max_loops so every loop pass has populated KV entries before RTP decode.
    # Avoid writing tiny partial chunks (< chunk_size) into Plastic memory during short-prompt prefill.
    out = model(
        inp,
        n_loops=n_loops,
        rtp_threshold=None,
        kv_cache=kv_cache,
        plastic_states=plastic_states,
        pos_offset=0,
        update_memory=(not short_prompt),
        return_pre_plastic=(cfg.enable_plastic and short_prompt),
    )
    plastic_states = out["plastic_states"]
    next_tok = sample_next_token(out["logits"][0, -1], temperature, top_p, rep_penalty=rep_penalty)
    gen_ids = [next_tok]
    loops_sum = out["metrics"]["loops_used"]
    pos = len(prompt_ids)

    pre_buf: list[torch.Tensor] = []
    post_buf: list[torch.Tensor] = []
    if cfg.enable_plastic and short_prompt:
        p1, p2 = out["plastic_inputs"]
        pre_buf.append(p1)
        post_buf.append(p2)

    for _ in range(max_new_tokens - 1):
        if next_tok == EOS_ID or pos >= cfg.max_seq_len - 1:
            break
        cur = torch.tensor([[next_tok]], dtype=torch.long, device=device)
        out = model(
            cur,
            n_loops=n_loops,
            rtp_threshold=use_rtp,
            kv_cache=kv_cache,
            plastic_states=plastic_states,
            pos_offset=pos,
            update_memory=False,
            return_pre_plastic=cfg.enable_plastic,
        )
        if cfg.enable_plastic:
            p1, p2 = out["plastic_inputs"]
            pre_buf.append(p1)
            post_buf.append(p2)
            if sum(t.size(1) for t in pre_buf) >= cfg.chunk_size:
                m1, m2 = plastic_states
                m1 = model.plastic_pre.commit_chunk(torch.cat(pre_buf, dim=1), m1)
                m2 = model.plastic_post.commit_chunk(torch.cat(post_buf, dim=1), m2)
                plastic_states = (m1, m2)
                pre_buf.clear()
                post_buf.clear()

        loops_sum += out["metrics"]["loops_used"]
        next_tok = sample_next_token(out["logits"][0, -1], temperature, top_p, rep_penalty=rep_penalty, generated_ids=gen_ids)
        gen_ids.append(next_tok)
        pos += 1

    if cfg.enable_plastic and pre_buf:
        m1, m2 = plastic_states
        m1 = model.plastic_pre.commit_chunk(torch.cat(pre_buf, dim=1), m1)
        m2 = model.plastic_post.commit_chunk(torch.cat(post_buf, dim=1), m2)
        plastic_states = (m1, m2)

    avg_loops = loops_sum / max(1, len(gen_ids))
    return gen_ids, plastic_states, avg_loops


def build_prompt_ids(
    tok: Tokenizer,
    user_text: str,
    history: list[tuple[str, str]],
    memory_note: str | None,
    max_prompt_tokens: int,
    raw: bool,
    max_turns: int = 0,
) -> list[int]:
    if raw:
        return tok.encode(user_text).ids[-max_prompt_tokens:]
    t_user = tok.token_to_id("<|user|>")
    t_asst = tok.token_to_id("<|assistant|>")
    t_mopen = tok.token_to_id("<|memory|>")
    t_mclose = tok.token_to_id("<|endmemory|>")

    prefix: list[int] = []
    if memory_note:
        prefix = [t_mopen] + tok.encode(memory_note.strip()).ids + [t_mclose]
    suffix = [t_user] + tok.encode(user_text.strip()).ids + [EOS_ID, t_asst]

    if max_turns > 0:
        history = history[-max_turns:]

    budget = max(0, max_prompt_tokens - len(prefix) - len(suffix))
    turns_enc: list[list[int]] = []
    for u, a in history:
        turns_enc.append([t_user] + tok.encode(u.strip()).ids + [EOS_ID, t_asst] + tok.encode(a.strip()).ids + [EOS_ID])

    kept_rev: list[list[int]] = []
    used = 0
    for enc in reversed(turns_enc):
        if used + len(enc) > budget:
            break
        kept_rev.append(enc)
        used += len(enc)

    ids = list(prefix)
    for enc in reversed(kept_rev):
        ids.extend(enc)
    ids.extend(suffix)
    return ids


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Interactive chat for Kesayri-Colab 0.1")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    parser.add_argument("--loops", default="rtp", help="1, 2, 3, 4, or rtp")
    parser.add_argument("--rtp-threshold", type=float, default=0.55)
    parser.add_argument("--temp", type=float, default=0.65)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--rep-penalty", type=float, default=1.1, help="Repetition penalty (1.0 disables)")
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--max-turns", type=int, default=0, help="Keep at most last N history turns in prompt (0 = unlimited)")
    parser.add_argument("--name", default="Sango", help="Display name printed before assistant replies")
    parser.add_argument("--raw", action="store_true", help="Send raw text without <|user|>/<|assistant|> tags (for base P1-P3)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(args.tokenizer)
    model = load_model(Path(args.ckpt), device)

    loops_mode = args.loops
    temperature = args.temp
    plastic_states: tuple[torch.Tensor | None, torch.Tensor | None] = (None, None)
    history: list[tuple[str, str]] = []
    memory_note: str | None = None
    max_prompt_tokens = max(64, model.cfg.max_seq_len - args.max_new_tokens - 16)

    print(
        f"Loaded {args.ckpt} | phase={model.cfg.phase} | device={device} | loops={loops_mode} | thr={args.rtp_threshold}\n"
        "Commands: /loops 1|2|3|4|rtp  /temp <v>  /mem <text|off>  /clear  /save_mem <f>  /load_mem <f>  /reset_mem  /quit"
    )

    while True:
        try:
            user_text = input("\nYou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_text:
            continue
        if user_text == "/quit":
            break
        if user_text.startswith("/loops "):
            val = user_text.split(maxsplit=1)[1].strip()
            if val in ("1", "2", "3", "4", "rtp"):
                loops_mode = val
                print(f"[loops = {loops_mode}]")
            else:
                print("[use 1, 2, 3, 4, or rtp]")
            continue
        if user_text.startswith("/temp "):
            temperature = float(user_text.split(maxsplit=1)[1])
            print(f"[temp = {temperature}]")
            continue
        if user_text == "/clear":
            history.clear()
            print("[chat history cleared]")
            continue
        if user_text.startswith("/mem "):
            val = user_text.split(maxsplit=1)[1].strip()
            if val.lower() in ("off", "none", "clear"):
                memory_note = None
                print("[memory note cleared]")
            else:
                memory_note = val
                print(f"[memory note set: {memory_note}]")
            continue
        if user_text == "/reset_mem":
            plastic_states = (None, None)
            print("[plastic memory cleared]")
            continue
        if user_text.startswith("/save_mem "):
            if not model.cfg.enable_plastic or plastic_states[0] is None:
                print("[no active plastic memory to save]")
            else:
                fp = Path(user_text.split(maxsplit=1)[1].strip())
                torch.save({"m1": plastic_states[0].cpu(), "m2": plastic_states[1].cpu()}, fp)
                print(f"[saved memory -> {fp} ({fp.stat().st_size / 1024:.1f} KB)]")
            continue
        if user_text.startswith("/load_mem "):
            fp = Path(user_text.split(maxsplit=1)[1].strip())
            blob = torch.load(fp, map_location=device, weights_only=True)
            plastic_states = (blob["m1"].to(device), blob["m2"].to(device))
            print(f"[loaded memory <- {fp}]")
            continue

        prompt_ids = build_prompt_ids(
            tok,
            user_text,
            history,
            memory_note,
            max_prompt_tokens,
            args.raw,
            max_turns=args.max_turns,
        )
        gen_ids, plastic_states, avg_loops = generate_reply(
            model,
            prompt_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=temperature,
            top_p=args.top_p,
            loops_mode=loops_mode,
            rtp_threshold=args.rtp_threshold,
            plastic_states=plastic_states,
            device=device,
            rep_penalty=args.rep_penalty,
        )
        reply = tok.decode([t for t in gen_ids if t != EOS_ID]).strip()
        if not args.raw:
            history.append((user_text, reply))
        print(f"{args.name} [{avg_loops:.2f} loops]> {reply}")


if __name__ == "__main__":
    main()
