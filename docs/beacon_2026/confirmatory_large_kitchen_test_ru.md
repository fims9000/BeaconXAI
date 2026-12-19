# Подтверждающий one-shot запуск на LargeKitchenAppliances official TEST (19 Dec 2026)

Статус: **протокол заморожен и закоммичен до открытия TEST** (коммит
`dec25c5`); official LargeKitchenAppliances TEST открыт один раз
(`2026-12-19T08:17:19Z` – `08:19:46Z`) и считается сожжённым. Протокол:
[confirmatory_large_kitchen_test_protocol_2026-12-19.md](../../artifacts/confirmatory_large_kitchen_test_protocol_2026-12-19.md),
SHA-256 `9850b35c622cb76c5dde839466fe9b18522bcdc04b7543739f78beef338547fe`.

> **Erratum (19 Dec 2026):** протокол использовал legacy-режим
> `explain_best_target` (ранжирование по `verification_level`, включающему
> held-out `transport_pass`). Числа ниже — performance pre-registered
> issuance policy, а не несмещённая оценка независимого held-out transport;
> см. [selection_leakage_correction_ru.md](selection_leakage_correction_ru.md).
Скрипт: [run_confirmatory_large_kitchen_test.py](../../scripts/run_confirmatory_large_kitchen_test.py).
Отчёт: `artifacts/confirmatory_large_kitchen_test_2026_12_19/report.json`.

## Замороженная постановка

- Official TRAIN 375 окон (3 класса по 125; T=720, C=1) → stratified 70/30
  seed 20261274: `tr` 262 / `va` 113; `tr` → `fit` 183 / `donor` 79 (seed
  20261275); модель обучается на `fit`, донорский банк `donor` не виден
  модели.
- Official TEST 375 окон открыт один раз; frozen cap selection: по 20 окон
  на класс (label-based RNG 20261274+c) → **60 кейсов** (20+20+20).
- **Primary `logreg_flat`:** `SklearnWindowAdapter(LogisticRegression(
  C=1.0,max_iter=500,random_state=0), scale=True)` на flatten `[720]`,
  lengths `(5,7,9,12,16,20,24)`.
- Secondary (exploratory): `extra_trees_current12` (primary lengths);
  `extra_trees_adaptive` (prespecified adaptive lengths
  `(36,58,79,115,158,216)`); `mlp_flat` (primary lengths).
- BeaconConfig: budget 25, n_random 100, specificity threshold 0.10,
  ranked_cal, max_intervals 1, taper 2, max_changed_fraction 0.35,
  noise_std_fraction 0.10, noise_repeats 5, delay_fraction 0.10;
  per-case seed `20261274+case_index`; `explain_best_target`.

## Primary endpoints (заморожены до TEST)

1. **L3+ valid portable card rate ≥ 30%** и exact binomial p<0.05 против
   p=0.20.
2. **Selective precision L3+ ≥ 80% at coverage ≥ 25%** для top
   `k=ceil(0.25*n)=15` кейсов по W (unissued W=-1), coverage 15/60=25%.

## Результаты primary `logreg_flat`

- TRAIN val accuracy 0.425, donor 0.418; **TEST accuracy на 60
  сбалансированных кейсах 0.533** (3 класса, 20/class; accuracy = macro
  recall на этом подмножестве).
- Issued: **44/60 (73.3%)**; уровни L0–L5: `{0:16, 1:3, 2:15, 3:4, 4:17,
  5:5}`.
- **L3+ valid portable: 26/60 = 43.3%**, Wilson 95% CI [31.6%, 55.9%],
  exact binomial p против p=0.20 = **3.43e-5** → **criterion 1 PASS**.
- **L4+ strong_except_delay: 22/60 = 36.7%**; **L5+ strong_with_delay:
  5/60 = 8.3%**.
- Selective **top-25% (k=15)**: 15 hits из 15, **precision 100.0%**
  (Wilson [79.6%, 100.0%]), recall 57.7% → **criterion 2 PASS**.
- Selective **W=1**: selected 23/60, coverage 38.3%, hits 22,
  **precision 95.7%** (Wilson [79.0%, 99.2%]), recall L3+ 84.6% —
  замороженный критерий выполнен и по W=1 с большим запасом.
- Per-class L3+/L4+/L5+: class0 = 6/4/1 из 20; class1 = 11/9/3;
  class2 = 9/9/1. Заметна гетерогенность: class0 выдал 10/20 отказов.
- Причины статусов primary: `delay_failed` 17, `no_working_interval` 16,
  `non_specific` 15, `full_verified` 5, `transport_failed` 3, `noise_failed`
  3, `seam_failed` 1.
- Стоимость: в среднем 12 588 окон-вызовов и 0.20 c на карточку.

## Secondary модели (exploratory, без права менять primary вывод)

| Модель / конфиг | TEST acc | Issued | L3+ | L4+ | L5+ | Top-25% L3+ | W=1 L3+ |
|---|---:|---:|---:|---:|---:|---|---|
| **logreg_flat (primary)** | 0.533 | 44/60 | **26 (43.3%)** | **22 (36.7%)** | 5 (8.3%) | **100.0% @ 25%** | 95.7% @ 38.3% |
| extra_trees_current12 (5..24) | 0.717 | 46/60 | 32 (53.3%) | 13 (21.7%) | 1 (1.7%) | 86.7% @ 25% | 86.7% @ 25% |
| extra_trees_adaptive (36..216) | 0.717 | 51/60 | 15 (25.0%) | 10 (16.7%) | 1 (1.7%) | 53.3% @ 25% | 47.4% @ 31.7% |
| mlp_flat | 0.500 | 47/60 | 14 (23.3%) | 7 (11.7%) | 4 (6.7%) | 73.3% @ 25% | 72.7% @ 18.3% |

- На этом TEST снова подтверждено, что accuracy не определяет качество
  карточек: LogReg имеет accuracy 0.533, но L3+ 43.3% и top-25% precision
  100%; ExtraTrees точнее (0.717), но L4+ только 21.7%.
- **Adaptive lengths не подтвердились на TEST**: secondary `extra_trees_adaptive`
  дал L3+ 15/60 (25.0%) и L4+ 10/60 (16.7%) против development 34/60 и
  21/60; это честный отрицательный результат для адаптивной длины на этом
  наборе (несмотря на сильный development). Primary решение от этого не
  меняется.
- ExtraTrees primary lengths на TEST дал L3+ 53.3%, L4+ 21.7%, top-25%
  precision 86.7%, но L5+ лишь 1/60.

## Честные ограничения

- Primary accuracy LogReg низкая (0.533 на 60 сбалансированных кейсах);
  донорский пул мал (79 окон, 3 класса), а карточки валидны относительно
  модели, а не относительно истины.
- n=60; top-25% precision 15/15 даёт Wilson lower 79.6% (чуть ниже 80%);
  L3+ rate 43.3% имеет CI [31.6%,55.9%] — нижняя граница чуть выше
  замороженного порога 30%, но неопределённость существенна.
- L5+ delay-strong только 8.3% у primary и 1.7% у ET; delay остаётся
  слабым местом на T=720.
- Secondary adaptive config провалился на TEST, хотя был силён на TRAIN;
  это подчёркивает риск выбора конфига по development и важность
  замороженного TEST.
- Official TEST LargeKitchenAppliances сожжён; другие слабые T=720 наборы
  (RefrigerationDevices, ScreenType) в donor-isolated TRAIN всё ещё
  провальны (2–5/60 strong); внешняя человеческая оценка отсутствует.

## Итог

Третий независимый замороженный one-shot TEST (LargeKitchenAppliances,
3 класса, T=720) с primary `logreg_flat` прошёл оба co-primary критерия:
**L3+ = 43.3%** (p=3.4e-5 против p=0.20; Wilson [31.6%;55.9%]),
**top-25% selective precision = 100.0% при coverage 25%** (W=1: 95.7% при
coverage 38.3%), **L4+ 36.7%**, **L5+ 8.3%**. Вместе с ElectricDevices
(MLP, 140 окон: L3+ 55.7%, L4+ 49.3%, L5+ 16.4%, W=1 84.1% @ 58.6%) и
Wafer (LogReg, 40 окон: L3+ 57.5%, L4+ 57.5%, L5+ 30.0%, top-25% 80.0%)
получены **три независимых подтверждающих положительных результата** на
разных наборах, длинах (96/152/720), числе классов (7/2/3) и primary-
моделях (MLP/LogReg), при сохранённых отрицательных результатах
(Refrigeration/ScreenType TRAIN, adaptive ET на LargeKitchen TEST,
PPAG TEST abort, v1 occlusion negative, и др.).
