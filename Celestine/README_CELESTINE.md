# Celestine — KESAYRI · 106M (`106.12M` параметров)

*Селестин — небесный. Кристаллическая структура, глубина, ясность.*  
Связанные документы: [CHARACTERS.md](../CHARACTERS.md) · [IDEAS_AND_CONTEXT.md](../IDEAS_AND_CONTEXT.md) · [ARCHITECTURE.md](../ARCHITECTURE.md) · [Sango/PRACTICE_LOG_SANGO.md](../Sango/PRACTICE_LOG_SANGO.md).

---

## Состав папки
- `tokenizer/tokenizer.json` — финальный `BPE-32 768` на миксе **`CELESTINE_MIX`** (`55% FineWeb-Edu`, `25% Cosmopedia v2`, `10% FineMath`, `10% CodeParrot`).
- `sft/celestine_dialogues.jsonl` — **`1,437` проверенных уникальных английских диалогов** (`100%` своя LIMA-база, `0% SmolTalk`, `0` чужих имён, `0` корпоративного мусора, `213` с `<|memory|>`, `447` многоходовых, `avg 175.5` симв./реплика, `celestine=19`). Бэкап ранней версии: `sft/celestine_dialogues_564_backup.jsonl`.
- `sft/celestine_seed.jsonl` — исходные `15` ручных эталонных диалогов **характера `Celestine`** (якорь стиля). См. [CHARACTERS.md](../CHARACTERS.md).
- `colab_celestine.ipynb` — готовый ноутбук для **Google AI Pro Colab (`A100` / `L4`)** с автосохранением на Google Drive каждые `25 мин` и 2-минутным замером скорости до старта.
- `checkpoints/celestine_final.pt` — финальные обученные веса **`Celestine (106.12M, 6.45B)`** (`424.5 MB`, `P1 5.0B → P2 0.9B → P3 0.55B → P3b → P4 v3b step 300 → P4b final`).
- `PRACTICE_LOG_CELESTINE.md` — полный честный журнал обучения, багов, замеров осей и 5 бенчмарков (`lm-eval` средний **`54.32%`**, `L=4`).

## Статус: **ЗАВЕРШЕНА** (запуск локально за `0 CU`)
```powershell
cd f:\Kesayri-all
.\celestine
```
*(По умолчанию: `temp=0.20`, `rep_penalty=1.18`, `rtp thr=0.65`, `max_turns=4`, `643.5 MB` VRAM, `~19–22 tok/s` на `RTX 5060`.)*

## Проверенный рецепт (из `Sango 33M`)
1. **Фаза 1 · `Flat Base`** (`100.68M`): `2 Prelude + 8 Middle + 2 Coda`, `RoPE θ=50 000`, `QK-Norm`, `SwiGLU`, `F.rms_norm`, нативный `torch.optim.Muon` + fused `AdamW`, `WSD`.
2. **Фаза 2 · `Anchored Loop + deep_sup 1..4`** (`101.38M`, `+0.69%`): `Prelude` re-injection (`loop_arch="anchored"`), **без** `loop_gates`, спокойный `AdamW` на `middle_film`/`pass_emb` (`0.2×`, `wd=0.01`) и `loop_inject` (`0.33×`).
3. **Фаза 3 · `Plastic Delta ×2`** (`106.12M`, `+5.40%` к `P1`): `F.rms_norm(y)`, `w_o std=0.02`, `w_beta.bias=0.0`, **`--plastic-carry-segs 2`** (`2 × 2048 = 4096`), `WSD` cooldown + контроль `same_doc vs wrong_doc vs cold`.
4. **Фаза 3b · `smooth rtp_distill`** (`769` парам.): `F.rms_norm` в `rtp_logit()`, `LR = 1e-3`, `tau = 0.010`.
5. **Фаза 4 · `Character-Native SFT`** (`pure AdamW --sft-lr 1.0e-4`, `--max-steps 600`, `plastic` `0.05× wd=0.0`, `rtp_head` заморожен, нетренированные спецтокены `[2..7]` инициализируются в масштаб обученных): `sft_data.py --profile celestine --smoltalk-subset everyday-conversations,smol-magpie-ultra --char-ratio 0.50 --max-examples 6000` (исключает `openhermes-100k`, `systemchats-30k`, `apigen-80k`, `longalign` и математический слоп!) смешивает чистые диалоги с `celestine_dialogues.jsonl` (`~5.5×` без переобучения). Обязателен pretrain replay (`--replay-shards-dir ... --replay-ratio 0.15 --replay-carry-segs 2`) и двойная валидация на `val.bin`.
6. **Фаза 4b · `Post-SFT rtp_distill refresh`**: короткий прогон `rtp_distill` на смеси SFT + replay (`--replay-ratio 0.50`, маска `x != 0`), а на инференсе в `chat.py` — `--rtp-threshold 0.60 --rep-penalty 1.1` (с `CALM KV-copy` в `model.py`). В ячейке 6 ноутбука добавлена пост-SFT проверка осей (`L1..L4`, свип `RTP` `0.55/0.65/0.75`, `Plastic`).

## Бюджеты Colab A100
| Профиль | `P1` | `P2` (`anchored`) | `P3` (`Plastic`) | `P4` (`SFT`) | Итого токенов | Оценка `A100` | Оценка `CU` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Standard`** | `3.0B` | `0.9B` | `0.55B` | `50M` | **`~4.5B`** | `~9–11 ч` | **`~75–95 CU`** |
| **`Extended`** | `4.0B` | `1.2B` | `0.8B` | `100M` | **`~6.1B`** | `~13–15 ч` | **`~105–130 CU`** |

## Как запускать в Colab
1. Загрузи в Google Drive (`/MyDrive/Kesayri-Colab-0.1/`):
   - **Взять:** корневые `.py` (`model.py`, `data.py`, `train.py`, `sft_data.py`, `eval_bench.py`, `chat.py`, `smoke_test.py`) + папку `Celestine/` (`colab_celestine.ipynb`, `tokenizer/tokenizer.json`, `sft/celestine_dialogues.jsonl`).
   - **Не грузить:** `.venv/`, `Sango/data/`, `Sango/runs/`, `Sango/checkpoints/`, `Sango/sft/`.
2. Открой `Celestine/colab_celestine.ipynb` в Colab, выбери runtime **`A100 GPU`**.
3. Выполняй ячейки сверху вниз — **сначала обязательно пройдёт 2-минутный тест скорости `--compile`**, по нему можно точно сверить `CU` перед запуском `P1`.
4. После `P4b` ячейка 6 проверит оси (`L1..L4`, `RTP` Pareto `0.55/0.65/0.75`, `Plastic`) и прогонит 5 бенчмарков (`HellaSwag`, `ARC-Easy`, `PIQA`, `SciQ`, `BoolQ`) на `L=1` и `L=4`.
