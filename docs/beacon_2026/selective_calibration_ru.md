# Независимая selective-калибровка и критическая проверка W / target selection (19 Dec 2026, TRAIN-only)

Exploratory; official TRAIN only; `official_test_arrays_read: false`;
сожжённые TEST не читались. Все новые файлы:
`artifacts/selective_calibration_2026_12_19/` (15 donor-isolated TRAIN-блоков,
900 карточек/строк; подробные `report.json`, `risk_coverage_metrics.csv`,
`posthoc_report.json`, `posthoc_pretransport.json`, `features/`).

## Цель

Проверить, можно ли заменить композит `W` (working-gate confidence) на
независимую cross-fitted уверенность, которая предсказывает L3+ valid
portable / L4+ strong до попадания в гейты, и поднять selective precision
≥80% при coverage ≥25% на слабых T=720 (ScreenType, RefrigerationDevices).

## Критическая находка: leakage в `explain_best_target`

`explain_best_target` ранжировал альтернативные цели по
`verification_level`, который включает held-out `transport_pass`. То есть
held-out доноры использовались и для выбора цели, и для отчёта о transport.
При строгом выборе цели только по working-признакам (`pretransport_card`)
результаты на weak T=720 падают ниже 80% @ 25%; ни одна модель не достигает
цели. См. подробный erratum:
[selection_leakage_correction_ru.md](selection_leakage_correction_ru.md).
Исправление: `explain_best_target(..., selection="working")` (новый default)
и CLI `--target-selection working`.

## Цикличность W

Среди 786 issued карточек в 15 TRAIN-блоках:

- 463 карточки имеют W=1; у них `noise_stable=1`, `minimal=1`,
  `spec_rank=1`, `seam_work=1` в **100%** случаев, `spec_final=1` в 94.2%,
  `seam_pass=1` в 98.9%;
- L4+ rate у W=1 — **70.2%**, у W<1 — **0.9%** (общий issued L4+ rate 41.7%);
- причина: для одиночного интервала `minimal` всегда true, а
  `min(noise_ranking_both_flip/4,1)=1` алгебраически эквивалентно
  `noise_stable=1` (≥4/5); W кодирует три из четырёх L4-гейтов и сильно
  коррелирует с четвёртым (specificity).

## Результаты (до pretransport-поправки, all-target как в старых отчётах)

- **ScreenType LogReg adaptive6_b25** (сильнейший положительный сигнал):
  независимый `SC-core` (12 признаков без гейтов) на seed-stratified top-25%
  L3+ даёт **0.867 (13/15, Wilson [0.621;0.963])**, pooled 0.867, AP 0.804,
  nested 0.867 @ 0.25; W baseline — 0.667 seed-stratified / 0.733 pooled.
  `SC-full` на L4+ даёт **0.933 (14/15, [0.702;0.988])** at top-25%;
  nested 0.750 @ 0.333.
  Положительный результат **хорошо переносится LODO** (SC-core/full: 0.80/0.93
  L3+, 0.80/0.80 L4+).
- **RefrigerationDevices MLP adaptive6/mixed_b50**: независимая уверенность
  **проваливает** ≥80% @ 25%: SC-core L3 0.400/0.467, L4 0.400/0.400; W
  baseline 0.667/0.600. LODO максимум 0.667 L3 / 0.733 L4. Oracle-гейты
  (диагностика) дают 0.867–0.933, т.е. потолок есть, но независимые признаки
  его не достигают.
- ScreenType MLP и Refrigeration LogReg также проваливают ≥80%.
- **Retention:** SC-core сохраняет ED LogReg/MLP, Wafer LogReg, LK LogReg
  short7 L3, но обваливает L4+ на LK LogReg short7 (0.400 против W 0.867),
  LK ET adaptive6 (0.533 против 0.867), ED ET. Гибрид `W+SC-core` сохраняет
  W лучше (ED MLP L4 1.0, ED LogReg L4 1.0, LK LogReg short7 L4 0.933,
  LK ET adaptive L4 0.867), но Refrigeration не лечит.
- `GateProxy`/`OracleGates` модели достигают 1.000 на ScreenType L3/L4
  (GateProxy) vs 0.867/0.933 у независимого SC; это подтверждает, что
  значительная часть сигнала — пересечение с гейтами, а не независимая
  уверенность.
- **Post-hoc entropy**-варианты (явно помечены как selection-biased) дают
  0.733 adaptive6 и 0.800 mixed_b50 в fixed seed-top25, но проваливают
  nested policy/raw pooled ранг и pretransport; не предлагаются как
  валидированная замена.

## После строгого pre-transport выбора цели (`pretransport_card`)

- ScreenType LogReg adaptive6: W top25 L3 0.600, SC-core 0.600, SC-full
  0.667, W+SC-core 0.733; L4 SC-core 0.667, SC-full 0.600, W+SC-core 0.733 —
  **ни один не ≥80% @ 25%**.
- Refrigeration MLP mixed_b50: W 0.533, SC-core 0.333, W+SC 0.267 — провал.
- Сводные label rate падают: ED MLP 0.767→0.600, ED LogReg 0.583→0.450,
  ED ET 0.317→0.217, LK LogReg 0.483→0.400, LK ET adaptive 0.567→0.433,
  ScreenType LogReg 0.483→0.433, Refrigeration 0.417→0.383;
  Wafer LogReg 0.583 не изменился.
- При pretransport лучшие top25 на ED/Wafer/LK development остаются
  разумными у отдельных моделей (ED MLP SC-core 1.0 L3 / W+SC 0.933 L4;
  Wafer LogReg SC-full 0.933; LK LogReg W 0.8 L3 / W+SC 0.867 L4), но это
  post-hoc feature choices; clean confirmatory TEST ещё не проводился.

## Вывод и рекомендации

- **Замораживать** как независимый кандидат для будущего untouched TEST:
  `SC-core` (12 non-gate признаков, L2 logistic, nested inner-LOSO C,
  seed-stratified top-25%/nested coverage) рядом с `W` и `W+SC-core`;
  **не** замораживать GateProxy/Oracle; `W+entropy_after` — только
  system exploratory challenger.
- **Строгое утверждение «независимая confidence даёт 80%@25%» на weak T=720
  остаётся отрицательным** после pretransport-поправки. Положительный
  ScreenType-сигнал (0.867/0.933) зависит от выбора цели через
  verification_level и поэтому не является подтверждающим.
- Перед любым новым TEST нужно: (1) использовать `selection="working"` или
  фиксированную цель; (2) зарезервировать независимые confirmation-доноры;
  (3) заморозить `SC-core` и политику на TRAIN; (4) открыть свежий unburned
  TEST с заранее рассчитанным n/Wilson lower bound.
- Старые три TEST сохраняются как frozen protocol/policy-level результаты с
  явной erratum-оговоркой; не переоткрывать их.
