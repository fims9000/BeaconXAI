# Подтверждающий one-shot запуск на Wafer official TEST (19 Dec 2026)

Статус: **протокол заморожен и закоммичен до открытия TEST** (коммит
`5563af9`); official Wafer TEST открыт один раз, запуск
`2026-12-19T07:56:46Z` – `07:57:08Z`, и считается сожжённым. Протокол:
[confirmatory_wafer_test_protocol_2026-12-19.md](../../artifacts/confirmatory_wafer_test_protocol_2026-12-19.md),
SHA-256 `23bd1943b6a82c4e8b96250790afb0e17101d190a72c03246f7a9bf1148daa4c`.

> **Erratum (19 Dec 2026):** протокол использовал legacy-режим
> `explain_best_target` (ранжирование по `verification_level`, включающему
> held-out `transport_pass`). Числа ниже — performance pre-registered
> issuance policy, а не несмещённая оценка независимого held-out transport;
> см. [selection_leakage_correction_ru.md](selection_leakage_correction_ru.md).
Скрипт: [run_confirmatory_wafer_test.py](../../scripts/run_confirmatory_wafer_test.py).
Отчёт: `artifacts/confirmatory_wafer_test_2026_12_19/report.json`.

## Замороженная постановка

- Official Wafer TRAIN 1000 окон (2 класса: 903/97; T=152, C=1) →
  stratified 70/30 seed 20261321: `tr` 700 / `va` 300; `tr` → `fit` 490 /
  `donor` 210 (seed 20261322); модель обучается на `fit`, донорский банк
  `donor` модель не видела.
- Official TEST 6164 окна открыт один раз; замороженное правило выбора:
  по 20 окон на класс (cap 20; фактически 20+20=**40 кейсов**,
  RNG `default_rng(20261321+c)`). Истинные метки — только для стратификации
  и диагностики, не для карточек.
- **Primary model `logreg_flat`:** `SklearnWindowAdapter(LogisticRegression(
  C=1.0,max_iter=500,random_state=0), scale=True)` на flatten `[152]`.
- Secondary: `extra_trees_current12` (12 window features) и `mlp_flat`
  (MLP 64, early_stopping) — те же split/доноры/конфиг.
- `BeaconExplainer`: lengths `(5,7,9,12,16,20,24)`, budget 25, n_random 100,
  specificity 0.10, ranked_cal, max_intervals 1, taper 2,
  max_changed_fraction 0.35, noise_std_fraction 0.10, noise_repeats 5,
  delay_fraction 0.10; per-case seed `20261321+case_index`;
  `explain_best_target`.

## Primary endpoints (заморожены до TEST)

1. **L3+ valid portable card rate ≥ 30%** и односторонний exact binomial
   против p=0.20 (p<0.05).
2. **Selective precision L3+ ≥ 80% at coverage ≥ 25%** для заранее
   зафиксированной политики: top `k=ceil(0.25*n)=10` кейсов по W
   (рабочий confidence, unissued W=-1); coverage = 10/40 = 25%.

## Результаты primary `logreg_flat`

- TRAIN val accuracy 0.957, donor 0.952; **TEST accuracy на 40 сбалансированных
  кейсах 0.775** (20/class, т.е. macro recall).
- Issued: **37/40 (92.5%)**; уровни L0–L5:
  `{0:3, 1:5, 2:9, 3:0, 4:11, 5:12}`.
- **L3+ valid portable: 23/40 = 57.5%**, Wilson 95% CI [42.2%, 71.5%],
  exact binomial p против p=0.20 = **2.03e-7** → **criterion 1 PASS**.
- **L4+ strong_except_delay: 23/40 = 57.5%** (в этом прогоне level 3 = 0,
  поэтому L3+ совпадает с L4+); **L5+ strong_with_delay: 12/40 = 30.0%**
  — самая высокая delay-доля среди подтверждающих запусков.
- Selective **top-25% (k=10)**: выбраны 10/40, **8 hits, precision 8/10 =
  80.0%** (Wilson [49.0%, 94.3%], recall 34.8%) → **criterion 2 PASS** по
  замороженному point-правилу (ровно 80.0%); CI очень широкий из-за n=10.
- Selective **W=1** (secondary): selected 31/40, coverage 77.5%, hits 23,
  **precision 74.2%** (Wilson [56.8%, 86.3%]), recall 100% — ниже 80%.
  Это показывает, что критерий 2 выполнен именно благодаря ограниченной
  top-25% политике, а не высокому покрытию W=1.
- Per-class L3+/L4+: class0 = 11/20 L3+, 11/20 L4+, 4/20 L5+;
  class1 = 12/20 L3+, 12/20 L4+, 8/20 L5+.
- Причины отказов/статусов: `full_verified` 12, `delay_failed` 11,
  `non_specific` 9, `transport_failed` 5, `no_working_interval` 3.
- Стоимость: в среднем 2925 окон-вызовов модели и 0.054 с на карточку.

## Secondary модели (exploratory, без права менять primary вывод)

| Модель | TEST acc | Issued | L3+ | L4+ | L5+ | Top-25% L3+ | W=1 L3+ |
|---|---:|---:|---:|---:|---:|---|---|
| **logreg_flat (primary)** | 0.775 | 37/40 | **23 (57.5%)** | **23 (57.5%)** | **12 (30.0%)** | 80.0% @ 25% | 74.2% @ 77.5% |
| extra_trees_current12 | 0.975 | 34/40 | 9 (22.5%) | 5 (12.5%) | 0 (0%) | 30.0% @ 25% | 27.8% @ 45.0% |
| mlp_flat | 1.000 | 19/40 | 13 (32.5%) | 13 (32.5%) | 7 (17.5%) | 80.0% @ 25% | 81.3% @ 40.0% |

- На Wafer снова воспроизводится разрыв «accuracy ≠ counterfactual validity»:
  ExtraTrees имеет TEST accuracy 0.975 и MLP 1.000, но дают лишь 9/40 и 13/40
  L3+; LogReg с accuracy 0.775 даёт 23/40 L3+ и 12/40 L5+. MLP secondary
  при этом также проходит по L3+ (32.5%) и top-25% precision (80.0%).
- W=1 у MLP secondary даёт 81.3% precision при coverage 40%, но всего 19
  issued карточек (coverage 47.5%); primary остаётся LogReg.

## Честные ограничения

- **n=40** (по 20 на класс), поэтому все доверительные интервалы широкие;
  criterion 2 precision ровно 80.0% = 8/10, Wilson lower 49.0% < 80%.
  Протокол заранее ограничил выборку 20 окнами на класс и не заменял n.
- Primary accuracy 0.775 на сбалансированной подвыборке (macro recall);
  val accuracy 0.957 считалась при естественном дисбалансе TRAIN (903/97),
  эти метрики не полностью сопоставимы.
- Карточки валидны относительно конкретной модели (LogReg), а не истины;
  Wafer — бинарный набор с сильным дисбалансом TRAIN; донорский пул
  меньшинства мал (~21 окно на split).
- TEST Wafer сожжён; повторный запуск/тюнинг на нём запрещён. Ранее
  ProximalPhalanxOutlineAgeGroup TEST был сожжён аварийно прерванным
  протоколом (class0 < 20 окон, карточки не считались) — см.
  [burned_tests.md](../../artifacts/burned_tests.md).
- Внешняя человеческая оценка и сравнение с TS counterfactual baseline
  (Native Guide/DiscoX/FastPACE) на равном бюджете по-прежнему не сделаны.

## Итог

На втором независимом official TEST (Wafer) с другой primary-моделью
(LogReg flat) и другой длиной ряда (T=152) замороженный one-shot протокол
снова прошёл оба co-primary критерия: **L3+ = 57.5%** (p=2.0e-7 против 0.20)
и **top-25% selective precision = 80.0% при coverage 25%**, с
**strong_with_delay = 30.0%**. Вместе с ElectricDevices TEST (`mlp_flat`,
L3+ 55.7%, L4+ 49.3%, L5+ 16.4%, W=1 precision 84.1% @ coverage 58.6%)
это даёт два подтверждающих положительных результата на разных наборах и
классах моделей; ограничения по слабым multiclass-наборам T=720
(RefrigerationDevices, ScreenType), широкие CI и отсутствие внешней
экспертной оценки сохраняются.
