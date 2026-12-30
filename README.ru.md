# Kesayri 0.1 — Двухосевые LLM с нуля (`Sango 33M` и `Celestine 106M`)

> **Язык / Language:** [English](README.md) · **Русский**

Чистая, автономная PyTorch-реализация двух decoder-only языковых моделей, обученных **полностью с нуля** (свои BPE-токенизаторы, стриминг данных, цикл обучения, ноль заимствованных весов) вокруг двух ортогональных архитектурных осей **Kesayri**:

1. **Ось 1 — Anchored Recurrent Depth (`1..4` прохода) + самообучаемый `RTP`**
   - Общий стек `Middle` повторно получает `Prelude` (`loop_arch="anchored"`, без схлопывающихся сигмоидных гейтов).
   - Обучается с глубоким надзором по глубине (`deep_sup`), затем доучивается плавной KL-дистилляцией раннего выхода (`rtp_distill`, `F.rms_norm` в `rtp_logit()`).
   - На инференсе работает **`CALM KV-copy`**: при раннем выходе токена на проходе `k` его новые `K, V` копируются в пропущенные проходы `k+1..max_l-1`, поэтому длины KV-кэша и позиции RoPE остаются точными.
2. **Ось 2 — Сжимающаяся чанковая `Plastic Delta Memory ×2`**
   - Ассоциативная быстрая матричная память (обновления чанками по `C = 64`, нормированные ключи, сжимающееся затухание), привитая через `res_gate` с нулевой инициализацией.
   - Обучается на подряд идущих сегментах (`--plastic-carry-segs 2`, `4096` непрерывного контекста) с сохранением состояния сессии (`192 KB` для `Sango`, `768 KB` для `Celestine`).

Подробные инженерные журналы (включая провалы, пойманные баги и неотредактированные ответы моделей):
- [`Celestine/PRACTICE_LOG_CELESTINE.md`](Celestine/PRACTICE_LOG_CELESTINE.md)
- [`Sango/PRACTICE_LOG_SANGO.md`](Sango/PRACTICE_LOG_SANGO.md)

**Веса и загрузки:**
- **Hugging Face (сырые `.pt`, токенизаторы и полное зеркало):** [huggingface.co/mnnlllw/Kesayri-0.1](https://huggingface.co/mnnlllw/Kesayri-0.1)
- **GitHub Release (`v0.1.0`):** [github.com/thorrrium/Kesayri-0.1/releases/tag/v0.1.0](https://github.com/thorrrium/Kesayri-0.1/releases/tag/v0.1.0)
- **Репозиторий GitHub:** [github.com/thorrrium/Kesayri-0.1](https://github.com/thorrrium/Kesayri-0.1)

---

## Модели

| Метрика | `Sango` (33M PoC) | `Celestine` (106M Main) |
| :--- | :---: | :---: |
| Всего параметров | `32,857,753` (`18.9M` body) | **`106,116,889`** (`75.5M` body) |
| Архитектура | `2 Prelude + 4 Middle + 2 Coda` | `2 Prelude + 8 Middle + 2 Coda` |
| Токенизатор | `BPE-32 768` (`FineWeb-Edu`) | `BPE-32 768` (`CELESTINE_MIX`) |
| Корпус претрейна | `0.665B` токенов (`FineWeb-Edu`) | **`6.45B` токенов** (`55% FineWeb-Edu`, `25% Cosmopedia v2`, `10% FineMath 4plus`, `10% CodeParrot-clean`) |
| Железо обучения | Локальная `RTX 5060 8 GB` | Colab `A100-SXM4-40GB` (`P1–P3b`) + `L4` (`P4` и замеры) |
| Базовый `val_loss` (`L1 → L4`) | `3.56 → 3.55` (`ppl ≈ 35.1`) | **`2.4590 → 2.4314` (`ppl ≈ 11.37`)** |
| `RTP` Pareto `Δ` vs случайный выход | `−0.0021` (`thr=0.60`) | **`−0.0069 .. −0.0074`** (`thr=0.55–0.65`) |
| `Plastic` `Bnd[0:128]` (`same vs cold/wrong`) | `+0.0047 / +0.0046` | **`+0.0127 / +0.0116`** (пост-SFT `v2`) |
| Локальный инференс (`RTX 5060`, BF16) | `< 0.4 GB` VRAM | **`643.5 MB` пик VRAM, `19–22 tok/s`** |

---

## Zero-Shot бенчмарки (`Celestine 106M`, база `p3b_rtp`, `n=500`)

Нормированная по длине оценка multiple-choice через [`eval_bench.py`](eval_bench.py):

| Бенчмарк | `L=1` | `L=4` | `L1 → L4` |
| :--- | :---: | :---: | :---: |
| **HellaSwag** | **38.00%** | 36.20% | `−1.80%` |
| **ARC-Easy** | 41.80% | **42.60%** | **`+0.80%`** |
| **PIQA** | **63.60%** | **63.60%** | `0.00%` |
| **SciQ** (closed-book, без `support`) | **53.40%** | **53.40%** | `0.00%` |
| **SciQ** (формат `lm-eval` с `support`) | 67.60% | **69.00%** | **`+1.40%`** |
| **BoolQ** | **60.40%** | 60.20% | `−0.20%` |
| **Среднее (closed-book)** | **`51.44%`** | `51.20%` | `−0.24%` |
| **Среднее (`lm-eval` с `support`)** | `54.28%` | **`54.32%`** | **`+0.04%`** |

Честное сравнение:
- Уверенно выше `GPT-2 (124M)` и на уровне / выше `GPT-2 Medium (355M)`, `OPT-350M` и `BLOOM-560M` при значительно меньшем числе параметров.
- Отстаёт примерно на `~1.7%` от `PRoX-AI Fluorite (151M, 8B)` (~`56.0%`), у которой `~1.77×` больше вычислительного бюджета и `SciQ` входит в SFT (у `Celestine` — `0%` пересечения со `SciQ`).
- Контрольный прогон `Flat + Cooldown` (`p1_flat/latest.pt` → `15%` WSD cooldown) пока не выполнен из-за остатка Colab CU.

---

## Результаты и графики

![Трёхфазная траектория претрейна](assets/charts/01_training_trajectory.png)
*Траектория `val_loss` модели `Celestine 106M` на `2.23B → 6.45B` токенов (`P1 Flat Base → P2 Anchored Loop → P3 Plastic Delta ×2 + cooldown`).*

![Ось 1: Anchored Recurrent Depth и RTP](assets/charts/02_axis1_loop_and_rtp.png)
*Ось 1: монотонная лесенка глубины `L1 → L4` и Pareto-кривая адаптивного раннего выхода `RTP` против случайного выхода на том же бюджете.*

![Ось 2: Сжимающаяся Plastic Delta Memory](assets/charts/03_axis2_plastic_memory.png)
*Ось 2: каузальный контроль на границе сегмента `Bnd[0:128]` (`same_doc` против `cold` и `wrong_doc`) и рост эффекта от `Sango 33M` к `Celestine 106M` (`×2.7`).*

![Zero-Shot бенчмарки](assets/charts/04_zero_shot_benchmarks.png)
*Точность на 5 стандартных zero-shot бенчмарках (`celestine_base_645b.pt`, `n=500`, `L=1` против `L=4`).*

---

## Честные ограничения

- Обе архитектурные оси **измеримо работают** (`L1 > L2 > L3 > L4`, `RTP` строго обходит случайный ранний выход, `Plastic` улучшает лосс на границе относительно и `cold`, и `wrong_doc`).
- **Качество открытого диалога** у `Celestine` всё ещё сырое по сравнению с крупными дообученными моделями:
  1. На `106M` (`75.5M` body) и `6.45B` токенов неизбежно упираемся в потолок ёмкости и претрейна на сложных многоходовых диалогах и многозначной арифметике (например, `17 * 6`).
  2. Финальный SFT (`celestine_dialogues.jsonl`, `1,437` чистых авторских диалогов = `~78K` токенов ассистента) полностью свободен от утечек ролёвок `SmolTalk`, но **слишком мал**, чтобы полностью убрать эхо и путаницу ролей на нестандартных эмоциональных репликах. Следующий логичный шаг — более крупный чистый SFT-микс (`30K–100K` диалогов) поверх `celestine_base_645b.pt`.
- **Рекомендуемый декодинг** для `106M`: низкая температура (`--temp 0.20`) с `--rep-penalty 1.18` заметно снижает уход от темы.

---

## Быстрый старт

### 1. Установка и проверка
```bash
python -m venv .venv
# активируйте .venv, затем:
pip install -r requirements.txt
python smoke_test.py
```
`smoke_test.py` проверяет точное число параметров, эквивалентность `zero-init` прививки (`0.00e+00`), устойчивость памяти на 100 чанках, обучение в BF16 (`P1 → P2 → P3`), эквивалентность KV-кэша, ранний выход `CALM KV-copy` и сохранение/загрузку `Plastic`.

### 2. Интерактивный чат
Скачайте веса с [Hugging Face](https://huggingface.co/mnnlllw/Kesayri-0.1) или из [GitHub Release `v0.1.0`](https://github.com/thorrrium/Kesayri-0.1/releases/tag/v0.1.0) и распакуйте в `Celestine/checkpoints/` (или `Sango/checkpoints/`):

```bash
# Celestine 106M
python chat.py \
  --ckpt Celestine/checkpoints/celestine_final.pt \
  --tokenizer Celestine/tokenizer/tokenizer.json \
  --name Celestine \
  --loops rtp \
  --rtp-threshold 0.65 \
  --temp 0.20 \
  --rep-penalty 1.18 \
  --max-turns 4

# Sango 33M
python chat.py \
  --ckpt Sango/checkpoints/sango_chat_v5.pt \
  --tokenizer Sango/tokenizer/tokenizer.json \
  --name Sango \
  --loops rtp \
  --rtp-threshold 0.65 \
  --temp 0.65 \
  --rep-penalty 1.18 \
  --max-turns 3
```
Команды внутри чата: `/loops 1|2|3|4|rtp`, `/temp <v>`, `/mem <text|off>`, `/clear`, `/save_mem <f>`, `/load_mem <f>`, `/reset_mem`, `/quit`.

### 3. Бенчмарки
```bash
python eval_bench.py \
  --ckpt Celestine/checkpoints/celestine_base_645b.pt \
  --tokenizer Celestine/tokenizer/tokenizer.json \
  --loops 4 --limit 500
```

### 4. Воспроизведение обучения
- Полный ноутбук Colab: [`Celestine/colab_celestine.ipynb`](Celestine/colab_celestine.ipynb)
- Основные скрипты:
  - [`model.py`](model.py) — архитектура (`Anchored Loop`, `RTP`, `PlasticDeltaMemory`, `CALM KV-copy`)
  - [`data.py`](data.py) — обучение `BPE-32768` токенизатора и стриминг `uint16` шардов (`CELESTINE_MIX`)
  - [`train.py`](train.py) — нативный `torch.optim.Muon` + fused `AdamW`, `WSD`, `deep_sup`, `rtp_distill`, replay в Phase 4
  - [`sft_data.py`](sft_data.py) — сборщик masked SFT-датасета со строгой фильтрацией и сэмплированием без повторов
  - [`eval_bench.py`](eval_bench.py) — оценка на 5 zero-shot бенчмарках
  - [`chat.py`](chat.py) — CLI-чат с переключателем глубины и постоянной `Plastic`-памятью

---

## Структура репозитория

```text
.
├── model.py, data.py, train.py, sft_data.py, eval_bench.py, chat.py, smoke_test.py
├── ARCHITECTURE.md
├── CHARACTERS.md
├── IDEAS_AND_CONTEXT.md
├── assets/charts/ (01..04.png)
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

## Веса

Чекпоинты (`.pt`) исключены из git через `.gitignore` и размещены на **Hugging Face** ([`mnnlllw/Kesayri-0.1`](https://huggingface.co/mnnlllw/Kesayri-0.1)) и в **GitHub Releases** ([`v0.1.0`](https://github.com/thorrrium/Kesayri-0.1/releases/tag/v0.1.0)):
- `celestine/celestine_final.pt` (~405 MB) — чат-чекпоинт `Celestine` (Phase 4b: `6.45B` претрейна + `1,437` чистых диалогов + `RTP`)
- `celestine/celestine_base_645b.pt` (~405 MB) — базовый чекпоинт `Celestine` (Phase 3b `p3b_rtp/latest.pt`, для бенчмарков и своего SFT)
- `celestine/tokenizer.json` — `BPE-32768` токенизатор (`CELESTINE_MIX`)
- `sango/sango_chat_v5.pt` (~125 MB) — чат-чекпоинт `Sango` (Phase 4b `v5`)
- `sango/sango_final_665m.pt` (~125 MB) — базовый чекпоинт `Sango` (`0.665B` `FineWeb-Edu`)
- `sango/tokenizer.json` — `BPE-32768` токенизатор (`FineWeb-Edu`)

Скачать напрямую с Hugging Face:
```bash
python -c "
from huggingface_hub import hf_hub_download
hf_hub_download(repo_id='mnnlllw/Kesayri-0.1', filename='celestine/celestine_final.pt', local_dir='hf_weights')
hf_hub_download(repo_id='mnnlllw/Kesayri-0.1', filename='celestine/tokenizer.json', local_dir='hf_weights')
"
```

## Лицензия

MIT License — см. [LICENSE](LICENSE).
