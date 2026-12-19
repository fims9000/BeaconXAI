# Donor-isolated и model-agnostic результаты (19 Dec 2026, exploratory)

Только официальные TRAIN-разбиения; официальный TEST не читался. Все цифры
ниже — development/exploratory, 5 split-seed'ов переиспользуют один и тот же
official TRAIN pool, поэтому не являются подтверждающими.

## Что исправлено по red-team

В v1-бенчмарке «held-out» доноры транспорта брались из того же `tr`, на
котором обучалась модель, т.е. проверялась узнаваемость запомненных доноров.
В donor-isolated протоколе:
- stratified 70/30 official TRAIN → `tr` / `va`;
- stratified 70/30 `tr` → `fit_idx` (только обучение модели) и
  `donor_idx` (банк доноров и калибровочные статистики `BeaconExplainer`,
  модель их никогда не видела);
- `va` не видна модели и используется только для оценки;
- 12 validation cases на split, 5 seeds.

Протоколы:
[donor_isolated_protocol_2026-12-19.md](../../artifacts/donor_isolated_protocol_2026-12-19.md),
[donor_isolated_multiclass_protocol_2026-12-19.md](../../artifacts/donor_isolated_multiclass_protocol_2026-12-19.md),
[model_agnostic_protocol_2026-12-19.md](../../artifacts/model_agnostic_protocol_2026-12-19.md).
Скрипты: [run_donor_isolated_benchmark.py](../../scripts/run_donor_isolated_benchmark.py),
[run_model_agnostic_benchmark.py](../../scripts/run_model_agnostic_benchmark.py).

## ElectricDevices, donor-isolated, ExtraTrees current12

Отчёт: `artifacts/donor_isolated_benchmark_2026_12_19/report.json`.
Модель `FeatureExtraTrees(300)` на 12 window features, val accuracy 0.82.

- issued 53/60 (88.3%), L0–L5: {0:7, 1:8, 2:26, 3:10, 4:8, 5:1};
- **L3+ (valid portable = transport + specificity): 19/60 = 31.7%**;
- **L4+ strong_except_delay: 9/60 = 15.0%**;
- **L5 strong_with_delay: 1/60 = 1.7%**;
- selective W=1: L3+ precision 83.3% @ coverage 20.0%,
  L4+ 75.0% @ 20.0%; top-25% coverage (k=15) by W:
  L3+ 80.0% precision (12/19 recall), L4+ 60.0% precision (9/9 recall);
- extended odd lengths 3..31: L3+ 15/60, L4+ 9/60, L5+ 2/60;
  W=1 L4+ 90.0% @ coverage 16.7%.

Вывод: donor isolation снизил strong rate относительно v1 (13→9/60), но
L3+ остаётся на нижней границе 30–50%; selective 80% достигается только для
L3+ на coverage 25% (при определении W-ранжирования) или W=1 при coverage
20%; для строгого L4+ цель 80% @ coverage≥25% не выполнена (максимум 60%,
т.к. всего 9 strong из 60).

## LargeKitchen / Refrigeration / ScreenType (donor-isolated, primary lengths)

Отчёты под `artifacts/donor_isolated_benchmark_2026_12_19/<dataset>/report.json`.

| Набор | Val acc | Issued | L3+ valid portable | L4+ strong | L5+ delay | W=1 L4+ |
|---|---:|---:|---:|---:|---:|---|
| LargeKitchenAppliances | 0.715 | 52/60 | 34/60 (56.7%) | **19/60 (31.7%)** | 0 | 76.0% @ 41.7% |
| RefrigerationDevices | 0.710 | 20/60 | 3/60 (5.0%) | 2/60 (3.3%) | 0 | 40.0% @ 8.3% |
| ScreenType | 0.574 | 28/60 | 5/60 (8.3%) | 5/60 (8.3%) | 1/60 | 33.3% @ 25.0% |

LargeKitchen подтверждает L4+ 31.7% strong, но W=1 precision 76% (чуть ниже
80). RefrigerationDevices и ScreenType — честный провал: модель на 12 общих
window features слабая (accuracy 0.57–0.71), а длины 5–24 занимают <4% от
T=720, поэтому замена интервала почти не меняет глобальные признаки и карточки
часто отказывают с `no_working_interval` (40/60 и 32/60). Попытка
масштабировать длины (доли T: 0.05–0.30) на одном split подняла issued
(Refrigeration 2→3, ScreenType 7→11 из 12), но strong остался 0–2/12.
Это ограничение постановки/субстрата, а не доказательство универсальности.

## Model-agnostic ElectricDevices (donor-isolated, 60 пар/модель)

Отчёт: `artifacts/model_agnostic_benchmark_2026_12_19/report.{json,md}`.
Три класса моделей на одинаковых split'ах/кейсах и одинаковом конфиге
`BeaconExplainer` (lengths 5..24, budget 25, N=100, threshold 0.10, ranked_cal,
all-target):

| Модель | Val acc | Issued | L3+ valid portable | L4+ strong | L5+ delay | W=1 L3+ | W=1 L4+ | Top-25% L4+ |
|---|---:|---:|---:|---:|---:|---|---|---|
| ExtraTrees current12 | 0.820 | 53/60 | 19/60 (31.7%) | 9/60 (15.0%) | 1/60 | 83.3% @ 20.0% | 75.0% @ 20.0% | 60.0% |
| LogReg flat | 0.528 | 57/60 | **35/60 (58.3%)** | **30/60 (50.0%)** | 2/60 | 85.7% @ 58.3% | **85.7% @ 58.3%** | 93.3% |
| MLP flat | 0.679 | 59/60 | **46/60 (76.7%)** | **42/60 (70.0%)** | **14/60 (23.3%)** | 95.5% @ 73.3% | **95.5% @ 73.3%** | 93.3% |

LogReg flat: `SklearnWindowAdapter(LogisticRegression(C=1.0))` на
flatten `[96]`; MLP flat: `SklearnWindowAdapter(MLPClassifier((64,), early_stopping))`.
Оба адаптера добавлены в `beaconxai/adapters.py`.

Ключевые наблюдения:
- **API и механизм работают на 3 классах моделей**, но доля валидных карточек
  радикально зависит от локальной чувствительности модели к замене интервала,
  а не от её accuracy: ET точнее (0.82), но глобальные 12 признаков почти не
  реагируют на короткий интервал (strong 15%); LogReg менее точен (0.53), но
  линейно чувствителен к локальным изменениям (strong 50%); MLP даёт 70%
  strong и 23% delay-strong.
- На LogReg flat и MLP flat впервые одновременно выполнены цели на
  ElectricDevices development: ≥30–50% сильных/валидных переносимых карточек
  и selective precision ≥80% при coverage ≥25% (W=1 даёт 85.7%/95.5%
  precision при coverage 58.3%/73.3%).
- Но `strong_with_delay` остаётся редким у LogReg (2/60) и средним у MLP
  (14/60); на слабых multiclass-наборах с T=720 текущий механизм не проходит.
- Selective W — рабочий композит гейтов (specificity_ranking, seam_working,
  minimal, noise_ranking); он не включает transport, но частично коррелирует с
  L3/L4 через specificity. Это не независимая калиброванная уверенность;
  для подтверждения нужен frozen-протокол на untouched TEST.

## Дополнительные development-наборы: PPAG и Wafer (TRAIN-only)

Протоколы:
[ppag_model_agnostic_protocol_2026-12-19.md](../../artifacts/ppag_model_agnostic_protocol_2026-12-19.md),
[wafer_model_agnostic_protocol_2026-12-19.md](../../artifacts/wafer_model_agnostic_protocol_2026-12-19.md).

- **LargeKitchenAppliances** (3 класса, T=720, 375 TRAIN; seeds
  20261274..78; 60 пар/модель; protocol
  [в каталоге отчёта](../../artifacts/model_agnostic_large_kitchen_2026_12_19/protocol.md)):
  primary lengths 5..24: `logreg_flat` val/donor acc 0.460/0.423:
  issued 50/60, **L3+ 29/60 (48.3%), L4+ 23/60 (38.3%), L5+ 7/60 (11.7%)**,
  AP L3+ 0.780, W=1 L3+ precision **80.0%** [62.7;90.5] @ coverage 50.0%,
  top-25% precision **93.3%**; `extra_trees_current12` acc 0.704:
  L3+ 34/60 (56.7%), L4+ 19/60 (31.7%), L5+ 0, W=1 L3+ 76.0% @ 41.7%,
  top-25% 73.3%; `mlp_flat` acc 0.435: L3+ 25/60 (41.7%), L4+ 12/60
  (20.0%), W=1 precision 92.9% но coverage 23.3%. Secondary adaptive
  длины `(36,58,79,115,158,216)` (доли T 0.05–0.30): ET L3+ 34/60,
  **L4+ 21/60 (35.0%)**, W=1 L4+ precision **87.0%** @ coverage 38.3%,
  top-25% 93.3%; LogReg L4+ 19/60, W=1 61.3%; MLP L4+ 7/60.
  RESULT: LargeKitchen development теперь даёт сильные L3+/L4+ и selective
  ≥80% для LogReg primary (W=1 L3+ 80.0% @ 50%, top25 93.3%) и ET adaptive
  (W=1 L4+ 87.0% @ 38.3%). Затем был заморожен и выполнен отдельный
  подтверждающий one-shot TEST LargeKitchen (см.
  [confirmatory_large_kitchen_test_ru.md](confirmatory_large_kitchen_test_ru.md)):
  primary LogReg прошёл оба критерия (L3+ 43.3%, top25% precision 100%); адаптивные
  длины ET на TEST не подтвердились (L3+ 15/60, L4+ 10/60 — negative result).
- **ProximalPhalanxOutlineAgeGroup** (3 класса, T=80, 400 TRAIN; seeds
  20261301..05; 60 пар/модель):
  ET current12 val acc 0.838: issued 54/60, **L3+ 37/60 (61.7%), L4+ 35/60
  (58.3%), L5+ 11/60 (18.3%)**, W=1 L3+/L4+ precision **97.2% @ coverage
  60.0%**, top-25% precision 93.3%. LogReg flat: L3+ 26/60, L4+ 14/60,
  L5+ 9/60, W=1 87.5% @ 26.7%. MLP flat: L3+ 32/60, L4+ 5/60, W=1 coverage
  всего 8.3%. Один seed (20261301) был подсмотрен при обобщении скрипта,
  результат exploratory. Отчёт:
  `artifacts/model_agnostic_ppag_2026_12_19/report.json`.
  Frozen one-shot TEST-протокол PPAG был заморожен, но при открытии TEST
  аварийно прервался до оценки карточек: class0 имел <20 TEST-окон
  (протокол не подменял n). TEST помечен сожжённым в
  [burned_tests.md](../../artifacts/burned_tests.md); см.
  `artifacts/confirmatory_ppag_test_2026_12_19/aborted_report.json`.
- **Wafer** (2 класса, TRAIN 903/97, T=152, 1000 TRAIN; seeds
  20261321..25; 60 пар/модель): LogReg flat val acc 0.954: issued 53/60,
  **L3+ 35/60 (58.3%), L4+ 35/60 (58.3%), L5+ 20/60 (33.3%)**,
  top-25% selective L3+ **93.3%**, W=1 79.5% @ coverage 73.3%.
  ET current12: acc 0.991, L3+ 21/60, L4+ 19/60, L5+ 0, но W=1 precision
  47.5%; MLP flat: acc 0.982, L3+ 10/60, L4+ 10/60, L5+ 3/60, W=1 76.9%
  @ coverage 21.7%. Отчёт: `artifacts/model_agnostic_wafer_2026_12_19/report.json`.
  Wafer TEST затем прошёл в замороженном one-shot протоколе (см.
  [confirmatory_wafer_test_ru.md](confirmatory_wafer_test_ru.md)).

## Weak T=720 exploration (Refrigeration/ScreenType; TRAIN-only)

Протокол/скрипт/отчёт:
[protocol.md](../../artifacts/weak_t720_exploration_2026_12_19/protocol.md),
[summary.md](../../artifacts/weak_t720_exploration_2026_12_19/summary.md),
`artifacts/weak_t720_exploration_2026_12_19/` (73 runs, 31 five-seed блоков;
official TEST не читался). Проверялись adaptive/mixed длины (доли T кратные
0.05–0.30, mixed short+long), budget 25/50, max_intervals 2 и три модели.

- **RefrigerationDevices**: MLP flat `mixed_b50` / adaptive — **L3+ 25/60
  (41.7%), L4+ 24/60 (40.0%), L5+ 7/60 (11.7%)**; но selective W=1 L4+
  precision 0.600 @ coverage 0.667 (top25 0.533), т.е. selective ≥80% не
  достигнут. LogReg adaptive: L3+ 11/60, L4+ 10/60; ET остаётся слабым
  (2/60 L4+, 35/60 no_working_interval).
- **ScreenType**: LogReg flat adaptive6 — **L3+ 29/60 (48.3%), L4+ 28/60
  (46.7%), L5+ 11/60 (18.3%)**; selective W=1 L4+ 0.718 @ coverage 0.650
  (top25 0.733) — снова <80%. MLP adaptive: L3+ 20/60, L4+ 18/60; ET weak
  (4/60 L4+).
- **LargeKitchenAppliances**: ET adaptive6 development L3+ 34/60, L4+ 21/60,
  W=1 L4+ 0.870 @ 0.383, top25 0.933 — но в отдельном замороженном
  confirmatory TEST adaptive ET **не подтвердился** (L3+ 15/60, L4+ 10/60;
  см. [confirmatory_large_kitchen_test_ru.md](confirmatory_large_kitchen_test_ru.md)).
  Primary LaReg short7 прошёл TEST (L3+ 43.3%, top25 100%).
- Multi-interval `max_intervals=2, beam_width=15` не улучшил strong-карточки
  (Refrigeration 23/20/6 vs 22/21/6; ScreenType 28/26/10 vs 29/28/11) и дал
  `not_minimal`; budget 50 немного помог Refrigeration MLP (24 strong),
  ScreenType LogReg без прироста counts.
- Вывод: на Refrigeration/ScreenType adaptive длины + flat-модели поднимают
  долю сильных карточек до 40–47% на TRAIN, но selective precision ≥80%
  при coverage ≥25% после 5 seed не достигается; official TEST этих наборов
  не открывались. Это частичный положительный сдвиг по validity с
  сохраняющимся отрицательным результатом по selective risk.

## Что это значит для ворот

- **ED development (LogReg/MLP flat):** сильные/портативные карточки 50–77%,
  selective ≥80% при coverage ≥25% — ворота Phase 1 на этом наборе пройдены.
- **ET current12 / LargeKitchen:** L3+ 31.7–56.7%, L4+ 15–31.7%, selective
  для L3+ 80% на ED; L4+ selective ниже 80%.
- **Refrigeration/ScreenType:** провал; нужен другой субстрат/механизм
  (адаптивные длины, локально-чувствительные модели, multi-interval/event
  alignment) — не маскировать.
- **Model-agnostic:** API и пайплайн работают на 3 классах, но вердикт зависит
  от модели; это надо явно писать в отчёте и не заявлять «работает везде».
- **Подтверждающий TEST** ещё не открывался.
