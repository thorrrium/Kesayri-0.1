# Kesayri 0.1 — From-Scratch Dual-Axis LLMs (`Sango 33M` & `Celestine 106M`)

> **Language / Язык:** **English** · [Русский](README.ru.md)

Clean, standalone PyTorch implementation of two decoder-only language models trained **from scratch** (custom tokenizer, data pipeline, training loop, zero borrowed weights) around two orthogonal **Kesayri** architectural axes:

1. **Axis 1 — Anchored Recurrent Depth (`1..4` passes) + Self-Supervised `RTP`**
   - Shared `Middle` stack re-injected with `Prelude` (`loop_arch="anchored"`, no collapsing sigmoid loop gates).
   - Trained with depth-biased deep supervision (`deep_sup`), followed by smooth KL-distilled early exit (`rtp_distill`, `F.rms_norm` in `rtp_logit()`).
   - Inference-time **`CALM KV-copy`**: when a token exits early at pass `k`, its newly appended `K, V` are copied into skipped passes `k+1..max_l-1` so KV cache lengths and RoPE positions stay exact.
2. **Axis 2 — Contractive Chunk-wise `Plastic Delta Memory ×2`**
   - Fast-weight associative matrix memory (`C = 64` chunk updates, unit-normalized keys, contractive decay) grafted via zero-init `res_gate`.
   - Trained across consecutive segments (`--plastic-carry-segs 2`, `4096` continuous context) with persistent session serialization (`192 KB` for `Sango`, `768 KB` for `Celestine`).

Detailed engineering logs (in Russian, including failures, bugs caught, and unedited outputs):
- [`Celestine/PRACTICE_LOG_CELESTINE.md`](Celestine/PRACTICE_LOG_CELESTINE.md)
- [`Sango/PRACTICE_LOG_SANGO.md`](Sango/PRACTICE_LOG_SANGO.md)

**Weights & Downloads:**
- **Hugging Face (raw `.pt`, tokenizers & full mirror):** [huggingface.co/mnnlllw/Kesayri-0.1](https://huggingface.co/mnnlllw/Kesayri-0.1)
- **GitHub Release (`v0.1.0`):** [github.com/thorrrium/Kesayri-0.1/releases/tag/v0.1.0](https://github.com/thorrrium/Kesayri-0.1/releases/tag/v0.1.0)
- **GitHub Repository:** [github.com/thorrrium/Kesayri-0.1](https://github.com/thorrrium/Kesayri-0.1)

---

## Models

| Metric | `Sango` (33M PoC) | `Celestine` (106M Main) |
| :--- | :---: | :---: |
| Total parameters | `32,857,753` (`18.9M` body) | **`106,116,889`** (`75.5M` body) |
| Architecture | `2 Prelude + 4 Middle + 2 Coda` | `2 Prelude + 8 Middle + 2 Coda` |
| Tokenizer | `BPE-32 768` (`FineWeb-Edu`) | `BPE-32 768` (`CELESTINE_MIX`) |
| Pretrain corpus | `0.665B` tokens (`FineWeb-Edu`) | **`6.45B` tokens** (`55% FineWeb-Edu`, `25% Cosmopedia v2`, `10% FineMath 4plus`, `10% CodeParrot-clean`) |
| Training hardware | Local `RTX 5060 8 GB` | Colab `A100-SXM4-40GB` (`P1–P3b`) + `L4` (`P4` & evals) |
| Base `val_loss` (`L1 → L4`) | `3.56 → 3.55` (`ppl ≈ 35.1`) | **`2.4590 → 2.4314` (`ppl ≈ 11.37`)** |
| `RTP` Pareto `Δ` vs random exit | `−0.0021` (`thr=0.60`) | **`−0.0069 .. −0.0074`** (`thr=0.55–0.65`) |
| `Plastic` `Bnd[0:128]` (`same vs cold/wrong`) | `+0.0047 / +0.0046` | **`+0.0127 / +0.0116`** (post-SFT `v2`) |
| Local inference (`RTX 5060`, BF16) | `< 0.4 GB` VRAM | **`643.5 MB` peak VRAM, `19–22 tok/s`** |

---

## Zero-Shot Benchmarks (`Celestine 106M`, base `p3b_rtp`, `n=500`)

Length-normalized multiple-choice evaluation via [`eval_bench.py`](eval_bench.py):

| Benchmark | `L=1` | `L=4` | `L1 → L4` |
| :--- | :---: | :---: | :---: |
| **HellaSwag** | **38.00%** | 36.20% | `−1.80%` |
| **ARC-Easy** | 41.80% | **42.60%** | **`+0.80%`** |
| **PIQA** | **63.60%** | **63.60%** | `0.00%` |
| **SciQ** (closed-book, no `support`) | **53.40%** | **53.40%** | `0.00%` |
| **SciQ** (`lm-eval` format w/ `support`) | 67.60% | **69.00%** | **`+1.40%`** |
| **BoolQ** | **60.40%** | 60.20% | `−0.20%` |
| **Average (closed-book)** | **`51.44%`** | `51.20%` | `−0.24%` |
| **Average (`lm-eval` w/ `support`)** | `54.28%` | **`54.32%`** | **`+0.04%`** |

Honest comparison:
- Comfortably above `GPT-2 (124M)` and competitive with `GPT-2 Medium (355M)` / `OPT-350M` / `BLOOM-560M` at a fraction of the parameters.
- Trails `PRoX-AI Fluorite (151M, 8B)` (~`56.0%`) by ~`1.7%` (`Fluorite` uses `~1.77×` more training FLOPs and includes `SciQ` in SFT; `Celestine` has zero `SciQ` overlap).
- Note: a matched `Flat + Cooldown` control (`p1_flat/latest.pt` → `15%` WSD cooldown) has not yet been run due to remaining Colab CU budget.

---

## Results & Charts

![Three-Phase Pretraining Trajectory](assets/charts/01_training_trajectory.png)

![Axis 1: Anchored Recurrent Depth & RTP](assets/charts/02_axis1_loop_and_rtp.png)

![Axis 2: Contractive Plastic Delta Memory](assets/charts/03_axis2_plastic_memory.png)

![Zero-Shot Benchmarks](assets/charts/04_zero_shot_benchmarks.png)

---

## Honest Limitations

- Both architectural axes are **measurably working** (`L1 > L2 > L3 > L4`, `RTP` strictly beats random early exit, `Plastic` boosts cross-boundary loss over both `cold` and `wrong_doc`).
- **Open-ended chat quality** on `Celestine` is still rough compared to heavily post-trained models:
  1. `106M` (`75.5M` body) on `6.45B` tokens naturally hits a capacity/pretrain ceiling on nuanced multi-turn chat and multi-digit arithmetic (e.g., `17 * 6`).
  2. Our final SFT (`celestine_dialogues.jsonl`, `1,437` clean self-authored dialogues = `~78K` assistant tokens) is intentionally clean (no `SmolTalk` persona leaks) but **too small** to fully suppress echo/role-confusion on out-of-distribution emotional prompts. A larger clean SFT mix (`30K–100K` dialogues) on top of the `p3b_rtp` base is the natural next step.
- **Recommended decoding** for `106M`: low temperature (`--temp 0.20`) with `--rep-penalty 1.18` sharply reduces off-topic drift.

---

## Quickstart

### 1. Install & verify
```bash
python -m venv .venv
# activate .venv, then:
pip install -r requirements.txt
python smoke_test.py
```
`smoke_test.py` checks exact parameter counts, zero-init grafting equivalence (`0.00e+00`), 100-chunk contractive memory stability, BF16 training (`P1 → P2 → P3`), KV cache equivalence, `CALM KV-copy` early exit, and `Plastic` save/load roundtrip.

### 2. Interactive chat
Place weights in `Celestine/checkpoints/celestine_final.pt`, then:
```bash
python chat.py \
  --ckpt Celestine/checkpoints/celestine_final.pt \
  --tokenizer Celestine/tokenizer/tokenizer.json \
  --name Celestine \
  --loops rtp \
  --rtp-threshold 0.65 \
  --temp 0.20 \
  --rep-penalty 1.18 \
  --max-turns 4
```
In-chat commands: `/loops 1|2|3|4|rtp`, `/temp <v>`, `/mem <text|off>`, `/clear`, `/save_mem <f>`, `/load_mem <f>`, `/reset_mem`, `/quit`.

### 3. Benchmarks
```bash
python eval_bench.py \
  --ckpt Celestine/checkpoints/celestine_base_645b.pt \
  --tokenizer Celestine/tokenizer/tokenizer.json \
  --loops 4 --limit 500
```

### 4. Reproducing training
- Full Colab notebook: [`Celestine/colab_celestine.ipynb`](Celestine/colab_celestine.ipynb)
- Core scripts:
  - [`model.py`](model.py) — architecture (`Anchored Loop`, `RTP`, `PlasticDeltaMemory`, `CALM KV-copy`)
  - [`data.py`](data.py) — `BPE-32768` tokenizer training & `uint16` shard streaming (`CELESTINE_MIX`)
  - [`train.py`](train.py) — native `torch.optim.Muon` + fused `AdamW`, `WSD`, `deep_sup`, `rtp_distill`, replay Phase 4
  - [`sft_data.py`](sft_data.py) — masked SFT dataset builder with strict anti-slop filtering & no-replacement sampling
  - [`eval_bench.py`](eval_bench.py) — 5-benchmark zero-shot evaluator
  - [`chat.py`](chat.py) — CLI chat with depth dial & persistent `Plastic` memory

---

## Repository Structure

```text
.
├── model.py, data.py, train.py, sft_data.py, eval_bench.py, chat.py, smoke_test.py
├── ARCHITECTURE.md
├── CHARACTERS.md
├── IDEAS_AND_CONTEXT.md
├── Celestine/
│   ├── README_CELESTINE.md
│   ├── PRACTICE_LOG_CELESTINE.md
│   ├── colab_celestine.ipynb
│   ├── tokenizer/tokenizer.json
│   └── sft/ (celestine_seed.jsonl, celestine_dialogues.jsonl)
└── Sango/
    ├── PRACTICE_LOG_SANGO.md
    ├── checkpoints/*_metrics.jsonl
    └── sft/ (sango_seed.jsonl, sango_dialogues.jsonl)
```

## Weights

Checkpoints (`.pt`) are excluded from git via `.gitignore` and hosted on **Hugging Face** ([`mnnlllw/Kesayri-0.1`](https://huggingface.co/mnnlllw/Kesayri-0.1)) and **GitHub Releases** ([`v0.1.0`](https://github.com/thorrrium/Kesayri-0.1/releases/tag/v0.1.0)):
- `celestine/celestine_final.pt` (~405 MB) — Phase 4b `Celestine` chat checkpoint (`6.45B` pretrain + `1,437`-dialogue clean SFT + `RTP` refresh)
- `celestine/celestine_base_645b.pt` (~405 MB) — Phase 3b `Celestine` base checkpoint (`p3b_rtp/latest.pt`, for benchmarks & custom SFT)
- `celestine/tokenizer.json` — `BPE-32768` tokenizer (`CELESTINE_MIX`)
- `sango/sango_chat_v5.pt` (~125 MB) — Phase 4b `Sango` chat checkpoint (`v5`)
- `sango/sango_final_665m.pt` (~125 MB) — Phase 3b `Sango` base checkpoint (`0.665B` `FineWeb-Edu`)
- `sango/tokenizer.json` — `BPE-32768` tokenizer (`FineWeb-Edu`)

Download directly from Hugging Face:
```bash
python -c "
from huggingface_hub import hf_hub_download
hf_hub_download(repo_id='mnnlllw/Kesayri-0.1', filename='celestine/celestine_final.pt', local_dir='hf_weights')
hf_hub_download(repo_id='mnnlllw/Kesayri-0.1', filename='celestine/tokenizer.json', local_dir='hf_weights')
"
```

## License

MIT License — see [LICENSE](LICENSE).
