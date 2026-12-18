# Graded verification и selective audit: motif-interval против bin-baseline

Смена постановки после того, как бинарный `strong` оказался редким. Вместо
одного «прошла/не прошла» карточка получает уровень проверки 0–5, а система
может **отказываться от выдачи** по рабочему (доступному без held-out)
confidence. Только официальные TRAIN-разбиения; официальный TEST не читался.
Exploratory, не подтверждающий тест.

Протокол:
[card_graded_selective_protocol_2026-12-19.md](../../artifacts/card_graded_selective_protocol_2026-12-19.md).
Отчёт:
[report.json](../../artifacts/card_graded_selective_2026_12_19/report.json).
Скрипт: [analyze_graded_selective.py](../../scripts/analyze_graded_selective.py).
Baseline-прогоны на тех же split'ах:
`artifacts/card_graded_selective_2026_12_19/baseline/`.

## Определения

- **Уровни:** L0 — отказ; L1 — рабочий flip; L2 — + held-out transport;
  L3 — + калиброванная specificity (N=100, random flip rate ≤0.10, wrong-class
  clear); L4 — + minimality, seam, noise (= `strong_except_delay`); L5 — +
  delay unchanged (= `strong_with_delay`).
- **Working confidence:**
  `W = mean([specificity_calibrated_ranking, seam_working_pass, minimal,
  min(noise_ranking_both_flip/4, 1)]) ∈ [0,1]` — только рабочие доноры, без
  held-out/delay. Селекция: выдавать карточку, только если `W ≥ τ`.
- Сравнение: motif-interval `ranked_cal` против calibrated `current12`
  bin-метода `ranked_cal` на **одних и тех же 11 TRAIN-наборах (660 пар)**.

## Уровни и сильные карточки (660 пар)

| Метрика | Motif `ranked_cal` | Bin-baseline `ranked_cal` | Разность |
|---|---:|---:|---:|
| L0 refusal | 354 | 318 | +36 |
| L1 issued only | 165 | 194 | −29 |
| L2 transport | 68 | 107 | −39 |
| L3 specificity | 33 | 19 | +14 |
| **L4 strong_except_delay** | **34** | **21** | **+13** |
| **L5 strong_with_delay** | **6** | **1** | **+5** |
| Всего L4+ | **40/660 = 6,06%** | **22/660 = 3,33%** | **+2,73 п.п.** |
| Средний уровень | 0,858 | 0,839 | +0,018 |

Парный анализ по 660 парам:
- `strong_except_delay`: **+2,73 п.п.**, bootstrap 95% CI [0,91; 4,55];
  McNemar: gained 28, lost 10, **p = 0,0051**;
- `strong_with_delay`: +0,76 п.п., CI [0,00; 1,52];
- средний уровень: +0,018, CI [−0,068; 0,102] (не значимо — сдвиг в основном
  в хвосте L4/L5, а не в среднем).

## Selective issuance (рабочий confidence W)

| τ | Метод | Coverage (от 660) | Precision L4+ | Recall L4+ | Precision L5 | AP (L4+) |
|---:|---|---:|---:|---:|---:|---:|
| все issued | motif | 46,4% | 13,1% | 6,1% | 2,0% | **0,476** |
| все issued | baseline | 51,8% | 6,4% | 3,3% | 0,3% | 0,321 |
| 0,75 | motif | 37,0% | **16,4%** | 6,1% | 2,5% | — |
| 0,75 | baseline | 33,9% | 9,8% | 3,3% | 0,4% | — |
| 1,00 | motif | 12,7% | **47,6%** | **6,1%** | **7,1%** | — |
| 1,00 | baseline | 6,7% | 38,6% | 2,6% | 2,3% | — |

При строгой выдаче (`W=1`) motif даёт **47,6% precision** на **12,7%**
покрытия (recall 6,1%) против 38,6% precision на 6,7% покрытия (recall 2,6%)
у baseline: почти вдвое выше покрытие при более высокой точности. Average
precision для предсказания L4+ по W: **0,476 против 0,321**.

Важно: выигрыш относится к `ranked_cal`. У `first_fit` motif хуже baseline
(17/660 против 21/660), то есть селектор по рабочим признакам критичен.

## Ограничения

- Только TRAIN-разбиения; метод и метрики выбирались exploratory; нет
  официального TEST и нет внешней экспертной оценки.
- Precision даже при `W=1` ниже 50% (47,6%), coverage 12,7% — практическая
  выдача всё ещё осторожная.
- `strong_with_delay` редок (6/660); delay-устойчивые карточки в основном
  единичные пары.
- Нужна независимая проверка на свежих данных/официальном TEST после
  фиксации протокола и оценка полезности карточек человеком.

## Вывод

Смена постановки на graded/selective дала более внятный результат:
motif-interval `ranked_cal` статистически значимо превосходит калиброванный
bin-baseline по `strong_except_delay` (40 против 22 из 660, McNemar
p=0,005), а selective-политика на рабочем confidence даёт 47,6% precision
при 12,7% покрытия против 38,6% при 6,7%. Это остаётся exploratory, но уже
не единичный сигнал: есть парное сравнение, уровни проверки и
risk-coverage-кривая. Официальный TEST не читался.
