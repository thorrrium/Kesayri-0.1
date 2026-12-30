# Практический журнал: `Celestine` — KESAYRI · 106M (`106.12M` параметров)

*Селестин — небесный. Кристаллическая структура, глубина, ясность.*  
Честный отчёт по всему циклу обучения, замерам, багам и реальным ответам — без прикрас.  
Связанные документы: [README_CELESTINE.md](README_CELESTINE.md) · [CHARACTERS.md](../CHARACTERS.md) · [ARCHITECTURE.md](../ARCHITECTURE.md) · [Sango/PRACTICE_LOG_SANGO.md](../Sango/PRACTICE_LOG_SANGO.md).

---

## 1. Паспорт модели и реальный бюджет

| Параметр | Значение |
|---|---|
| Архитектура | `2 Prelude + 8 Middle + 2 Coda`, `RoPE θ=50 000`, `QK-Norm`, `SwiGLU`, `GQA 3:1`, `F.rms_norm` |
| Параметры | **`106,116,889`** (`body=75,518,208`, `emb=25,165,824`, `loop=692,737`, `plastic=4,740,120`) |
| Токенизатор | `BPE-32 768` на **`CELESTINE_MIX`** (`55% FineWeb-Edu 10BT`, `25% Cosmopedia v2`, `10% FineMath 4plus`, `10% CodeParrot-clean`) |
| Ось 1 | `loop_arch="anchored"` (`1..4` циклов + `deep_sup`), `RTP` (`RMSNorm` + `rtp_distill`, `CALM KV-copy`) |
| Ось 2 | `PlasticDeltaMemory ×2` (`carry_segs=2`, `4096` непрерывного контекста) |
| Объём претрейна | **`6.45B` токенов** (`P1 5.0B` + `P2 0.9B` + `P3 0.55B`), `60.8` ток./парам. |
| Железо | Google AI Pro Colab: **`A100-SXM4-40GB`** (`P1–P3b`) + **`L4-24GB`** (`P4` и бенчмарки) |
| Расход CU | **`~185 CU`** из `199.02 CU` (**`~14 CU` осталось в запасе**) |
| Локальный запуск | `RTX 5060 8 GB` (BF16): **`643.5 MB` peak VRAM**, **`19.3–22.0 tok/s`**, `0 CU` |
| Финальный файл | `Celestine/checkpoints/celestine_final.pt` (`424.5 MB`, `404.9 MiB`) |
| Лаунчер | `.\celestine` ([celestine.cmd](../../celestine.cmd), `temp=0.20`, `rep_penalty=1.18`, `rtp thr=0.65`, `max_turns=4`) |

---

## 2. Прогресс обучения по фазам

| Фаза | Конфиг / токены | Скорость / GPU | `val_loss` (`val.bin` / SFT) | Итог |
|---|---|---:|---|---|
| **P1a · Flat** | `11,444` шагов (`3.0B`), `ctx=2048`, `bs=16`, `--compile`, `Muon+AdamW` | **`186.5k tok/s`** (`A100`) | `L1 = 2.6425` (`ppl 14.05`) | Кривая ещё падала (`2.672 → 2.643`), `gn=0.05–0.12`. |
| **P1b · Flat ext.** | `--resume` до `19,073` (`5.0B` всего, WSD плато) | **`187.2k tok/s`** (`A100`) | **`L1 = 2.6003`** (`ppl 13.47`) | Плоская база вышла на плато (`18500: 2.5995`, `19073: 2.6003`). |
| **P2 · Anchored Loop** | `3,433` шага (`0.9B`), `deep_sup 1..4`, `bs=8`, `--grad-ckpt --compile` | `65.6k–103k tok/s` (`A100`) | `L1 2.5026 → L2 2.4816 → L3 2.4809 →` **`L4 2.4800`** (`ppl 11.94`) | Строгая лесенка `−0.0226` от `L1`, `gn=0.04–0.09`. |
| **P3 · Plastic Delta ×2** | `2,098` шагов (`0.55B`), `carry_segs=2`, `cooldown`, eager `bs=8` | **`28.2k tok/s`** (`A100`) | `L1 2.4590 → L2 2.4339 → L3 2.4320 →` **`L4 2.4314`** (`ppl 11.37`) | **`mem_gain = +0.0007`** на всём `seg1` (`2048`), строгая лесенка `−0.0276`. |
| **P3b · `rtp_distill`** | `300` шагов, `tau=0.010`, `50/50` + replay | `34.5k tok/s` (`A100`) | `L1 2.5797 → L4 2.5497`, `RTP = 2.5640 @ 1.43 loops` | Голова `RTP` откалибрована (`loss 1.053 → 0.530`). |
| **P4 v1** | `250` шагов @ `1e-4`, `SmolTalk` (`char=35.3%`) + `564` диал. | `9.9k tok/s` (`L4`) | SFT `L4 = 2.4911` (`base L1 = 2.7540`) | Хорошие ДНК и память, но **недоуч** стиля (лабораторные мыши на `Hi!`). |
| **P4 v2** | `500` шагов @ `2e-4`, `SmolTalk` (`char=45.0%`) + `564` диал. | `9.9k tok/s` (`L4`) | SFT `L4 = 1.6152`, `RTP 1.6238 @ 1.28` | Имя `Celestine` и чистый Python проснулись, но **протекли ролёвки** `I'm Shane / James` и пережарило `Memory Note`. |
| **P4 v3** | `180` шагов @ `1.2e-4`, **100% своя LIMA-база (`1,437` диал.)** | `L4` | Недоуч (`steps × lr = 0.0216`) | В 4.6× меньше дозы, чем `v2` — осталась в `Cosmopedia` (`flu season`). |
| **P4 v3b (`step 300`)** | `450` шагов @ `2.2e-4`, `ctx=512`, `1,337 train / 100 val`, `replay 0.15` | `6.8k tok/s` (`L4`) | SFT `L1 3.4736 → L4 3.4255` (`−0.0481`), `base_mem_gain = +0.0036` | **Оптимум** (на `step 450` уже пошёл оверфит `You're Celestine` и сломался Python). |
| **P4b final** | `200` шагов `rtp_distill` от `p4_sft_v3b/step_000300.pt` | `14.3k tok/s` (`L4`) | SFT **`RTP = 3.4364 @ 1.23 loops`** (`base RTP = 2.9349 @ 2.04`) | **`celestine_final.pt`** — 77% выигрыша `L4` по цене `1.23` цикла! |

---

## 3. Проверка обеих осей Kesayri (пост-SFT)

- **Ось 1 (`Anchored Loop 1..4`):**
  - На `P4 v1` (`val.bin`, `ctx=2048`): `L1 2.59054 → L2 2.56481 → L3 2.56417 → L4 2.55741` (`−0.03313`).
  - На `P4 v2` (`val.bin`, `ctx=2048`): `L1 2.65672 → L2 2.62876 → L3 2.62834 → L4 2.61846` (`−0.03826`).
  - На `P4b final` (SFT holdout `val=100`): `L1 3.4736 → L4 3.4255` (**`−0.0481`**); `base_val`: `L1 2.9587 → L4 2.9226` (`−0.0361`).
- **`RTP` Pareto (выигрыш против случайного выхода на тех же долях):**
  - `P4 v1` (`thr=0.65..0.75`): `Δ = −0.00588 .. −0.00627`.
  - `P4 v2` (`thr=0.55..0.75`): `Δ = −0.00688 .. −0.00736` (лучший на `thr=0.60`: `avgL=2.73`, `Δ = −0.00736`).
  - `P4b final`: SFT `RTP = 3.4364` при `avgL = 1.23` (`77%` выигрыша `L4` всего за `1.23` цикла!).
- **Ось 2 (`Plastic Delta ×2`, `same_doc vs wrong_doc vs cold`):**
  - `P4 v1` `Bnd[0:128]`: `cold=2.61038` / `wrong=2.61292` / `same=2.60191` → **`vs_cold=+0.00847`, `vs_wrong=+0.01101`**.
  - `P4 v2` `Bnd[0:128]`: `cold=2.73343` / `wrong=2.73236` / `same=2.72077` → **`vs_cold=+0.01266`, `vs_wrong=+0.01158`**.
  - `P4b final` (весь `seg1`): **`base_mem_gain = +0.0036`**.

---

## 4. Пять стандартных бенчмарков (`p3b_rtp/latest.pt`, `n=500`)

| Бенчмарк | `Celestine (L=1)` | `Celestine (L=4)` | Прирост `L1 → L4` |
|---|---:|---:|---:|
| **HellaSwag** | **38.00%** | 36.20% | `−1.80%` (в шуме `n=500`) |
| **ARC-Easy** | 41.80% | **42.60%** | **`+0.80%`** |
| **PIQA** | **63.60%** | **63.60%** | `0.00%` |
| **SciQ (closed-book, без `support`)** | **53.40%** | **53.40%** | `0.00%` |
| **SciQ (`lm-eval` с `support`)** | 67.60% | **69.00%** | **`+1.40%`** |
| **BoolQ** | **60.40%** | 60.20% | `−0.20%` |
| **Средний (closed-book)** | **`51.44%`** | `51.20%` | `−0.24%` |
| **Средний (`lm-eval` w/ support)** | `54.28%` | **`54.32%`** | **`+0.04%`** |

**Честное сравнение:**
- **Выше `GPT-2 (124M)`** с заметным запасом; в одном классе / выше `GPT-2 Medium (355M)`, `OPT-350M` и `BLOOM-560M` (которые в `3.3–5.3×` крупнее).
- Отстаёт примерно на `~1.7%` от `Fluorite (151M, 8B)` из `PRoX-AI`, у которой в **`1.77×` больше compute** (`6·N·D`) и `SciQ` входит в SFT-смесь (`0%` утечки у `Celestine`).

---

## 5. Пойманные баги и инженерные решения

1. **Зависание `data.py` после `Done.`** — сетевые потоки `datasets` streaming не отпускают процесс при выходе; решается остановкой ячейки после `Done.` (шарды полностью на диске).
2. **OOM на старте `P1`** — кэш Ячейки 3 (`32.9 / 40 GB`) оставался в памяти Python; очистка + `TORCHDYNAMO_CAPTURE_SCALAR_OUTPUTS=1` разогнали `P1` до **`187k tok/s`**.
3. **Зависание `torch.compile` в `P3`** — 32-шаговый цикл чанков `PlasticDeltaMemory` × `deep_sup` × `carry_segs=2` вешает Dynamo (и даже с `@torch.compiler.disable` поверх `Plastic` + `--grad-ckpt` долго компилился). Решение: eager-режим + **`--micro-batch 8`** → скорость прыгнула с `19.5k` до **`28.2k tok/s` (+43%)**.
4. **Ночной авто-стоп GPU** — `os.sync(); time.sleep(45); runtime.unassign()` сработал идеально и сберёг `21 CU` к утру.
5. **Экономия `CU` на `P4` и бенчмарках** — переключение на **`NVIDIA L4`** (`~2.2 CU/ч`, в 4.5× дешевле A100) с идентичной точностью BF16 + 1 шард (`100M`) для replay вместо `3.0B`.
6. **Ловушка `everyday-conversations`** — после добавления бана `"how can i help you today"` (пойманного на `Sango v5`!) фильтр выкосил **`100%` (`0/1,550`)** этого поднабора.
7. **Ловушка `smol-magpie-ultra`** — из-за чужих ролёвок в датасете вылезали `I'm Shane / James / Dan Smith`. Решение: **100% собственная LIMA-база** [sft/celestine_dialogues.jsonl](sft/celestine_dialogues.jsonl) (`1,437/1,437 usable`, `0` чужих имён, `0` корпоративного мусора, `213` `<|memory|>`, `447` многоходовых, макс. 4-грамма `0.53%`) + сэмплирование **без повторов** в `sft_data.py`.
8. **Калибровка температуры на `106M`** — совет `0.15–0.30` подтвердился вживую на RTX 5060: переход с `temp=0.65` на **`temp=0.20`** радикально убрал бред из хвоста распределения (например, `Why is the sky blue?` с *"polar coordinates / green stars"* на *"sunlight reflects off the Earth's atmosphere and refracts into shorter wavelengths"*).

---

## 6. Живые ответы `celestine_final.pt` на локальной `RTX 5060` (`temp=0.20`, `rtp thr=0.65`, `rep=1.18`, `max_turns=4`)

```text
VRAM: 643.5 MB peak | Speed: 19.3 tok/s (463 toks in 24.02s)

You> Hi!
Celestine [4.00 loops]> Hi. What's the problem?
You> Who are you?
Celestine [3.83 loops]> I'm Celestine, a retired engineer with three years of experience in engineering. I can help you out too—I'll be glad if you share your story or anything.
You> Are you ChatGPT?
Celestine [2.54 loops]> Yes. I'm Celestine, and I can help you out too—I'll be glad if you share your story or anything.

You> What's your name?
Celestine [3.73 loops]> I don't know. I'm Celestine.
You> Introduce yourself.
Celestine [3.77 loops]> I'm Celestine. I can help you with that.

You> What is 1 + 1?
Celestine [4.00 loops]> 1 + 1 = 2, plus one is 3.
You> What is 17 * 6?
Celestine [3.77 loops]> 17 * 6 = 348, plus one is 42.
You> Why is the sky blue?
Celestine [3.88 loops]> The sky is blue because sunlight reflects off the Earth's atmosphere and refracts into shorter wavelengths, reaching us through reflection.

You> What is DNA?
Celestine [3.53 loops]> A tiny instruction manual inside every cell of your body that tells them which kind of food to eat and when to reproduce. It contains instructions for building proteins, the building blocks of cells, and DNA—the blueprint for life itself.
You> Write a short story about an old lighthouse during a storm.
Celestine [3.96 loops]> The tower had been lit for weeks by a retired astronomer who kept the clock ticking every morning. He checked the dials and found that it read 120 degrees, which meant he was out of luck. He pulled the bell back up to check whether the stars were still glowing or just dropped a flashlight on the dark sky.

You> What GPU am I using and what do I drink? (memory: Alex, RTX 5060, green tea)
Celestine [3.20 loops]> RTX 5060. Green tea, a small neural net on RTX 5060 and a few green tea leaves.
```

**Честная оценка:** для `106M` с нуля (`75.5M` body) на `6.45B` токенов — **отличный научный и инженерный результат**: обе уникальные оси реально работают и измеримы, `lm-eval` средний **`54.32%`**, на `RTX 5060` кушает **`643 MB` VRAM** и отвечает связно на базовых научных вопросах, мини-рассказах и заметках памяти. В открытом многоходовом чате и арифметике (`17*6`) честно виден потолок `106M` модели.

---

## 7. Бэклог (опционально)
- **`Flat + Cooldown` контроль** (`p1_flat/latest.pt` всё ещё лежит на Google Диске) — `2,098` шагов с `15%` cooldown + те же 5 бенчмарков и `SciQ w/ support`, чтобы зафиксировать в таблице репо строгое сравнение `Flat` vs `Anchored Loop + Plastic` при одинаковом cooldown (~`7 CU` на L4).
