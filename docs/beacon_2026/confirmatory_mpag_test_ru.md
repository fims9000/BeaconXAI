# Clean leak-free подтверждающий TEST на MiddlePhalanxOutlineAgeGroup (19 Dec 2026): оба co-primary критерия PASS

Статус: протокол заморожен и закоммичен до открытия TEST (коммит `3d4ccb7`;
исправление script-импорта `ca80c2c` и serialization-фикса `ca4eb67` до
финального запуска, протокол/модель/порог не менялись). Official
MiddlePhalanxOutlineAgeGroup TEST открыт один раз для финального прогона
(`2026-12-19T15:25:16Z` – `15:26:43Z`) и считается сожжённым. Протокол:
[confirmatory_mpag_test_protocol_2026-12-19.md](../../artifacts/confirmatory_mpag_test_protocol_2026-12-19.md),
SHA-256 `304069b76b6d5bc0dc1b247f475c2ca319865a963cebab040280255362d9bb34`.
Скрипт: [run_confirmatory_mpag_test.py](../../scripts/run_confirmatory_mpag_test.py).
Отчёт: `artifacts/confirmatory_mpag_test_2026_12_19/report.json`.

## Постановка (frozen до TEST)

- Dataset: UCR/UEA `MiddlePhalanxOutlineAgeGroup`, 3 класса, T=80, C=1;
  public metadata TRAIN 400, TEST 154. Datasets в одной bone-age серии с
  ранее использованными Phalanges/PPOC/PPAG, но собственный TEST не
  открывался; unburned проверен.
- Splits: TRAIN 70/30 seed `20262101` → tr 280 / va 120; tr 70/30 seed
  `20262102` → fit 196 / donor 84; модель обучена только на `fit`, донорский
  банк не виден модели.
- Model: `FeatureExtraTrees(300, seed=20261219)` на 12 window features;
  config `short7_b25`: lengths `(5,7,9,12,16,20,24)`, budget25, n_random100,
  specificity threshold0.10, ranked_cal, max_intervals1, beam_width15,
  `candidate_selection="length_balanced"` (новый default), явный
  leak-free `selection="working"`; per-case seed `20262101+case_index`.
- TEST sample: по 20 окон на класс (RNG 20262101+c) → **60 кейсов**
  (20/20/20); abort rule если класс <8 или n<48 не сработал.
- Frozen selective policy: `selective_model_short7.json` SHA-256
  `31c869f2…c7dcdc` (12 независимых working-only SC-core features → L2
  logistic C=0.03 → isotonic calibration → threshold 0.50 + pre-specified
  top-up до `ceil(0.25*n)`); фиксирована по TRAIN feature file SHA-256
  `4915b25a…03bc3`; на TEST не переобучалась.

## Результаты primary (extra_trees_current12 / short7_b25)

- TEST accuracy на 60 сбалансированных кейсах: **0.500** (val 0.758,
  donor 0.762); accuracy низкая, карточки валидны относительно модели.
- Issued: **44/60 (73.3%)**; уровни L0–L5: `{0:16, 1:12, 2:3, 3:14, 4:5,
  5:10}`.
- **Criterion 1 PASS:** L3+ valid portable **29/60 = 48.3%**, Wilson
  [36.2%; 60.7%], exact binomial p = **8.15e-7** против p=0.20.
- **Criterion 2 PASS:** frozen SC-core policy selected **21/60 (coverage
  35.0%)**, L3+ hits 19 → **precision 19/21 = 90.5%**, Wilson [71.1%;
  97.3%], recall 65.5%, top-up added 0. Both co-primary criteria passed.
- L4+ `strong_except_delay`: **15/60 = 25.0%**; L5+ `strong_with_delay`:
  **10/60 = 16.7%** (выше development 15%).
- Secondary selective: W=1 selected 17/60 (28.3% coverage), hits 15,
  precision **88.2%** (Wilson [65.7%;96.7%]); raw SC-core top-25% (k=15)
  precision **93.3%** (14/15); raw threshold 0.6: 19/22 = 86.4%; Brier 0.188,
  log-loss 0.550, ROC AUC 0.805 среди issued.
- Per-class L3+ (из 20): class0 11, class1 10, class2 8; L4+ 7/5/3; L5+ 5/4/1.
- Failure reasons: `no_working_interval` 16, `noise_failed` 14,
  `transport_failed` 12, `full_verified` 10, `delay_failed` 5, `non_specific` 3.
- Стоимость: в среднем 2650 вызовов-окон модели и 0.696 с/карточка.
- Secondary config `mixed_b25` (descriptive only): L3+ 30/60 = 50.0%,
  L4+ 15/60 = 25.0%, L5+ 10/60 = 16.7%; W=1 15/17 = 88.2% @ 28.3%.

## Техническая оговорка о запуске

Было два неудачных старта скрипта до финального прогона, все с тем же
замороженным протоколом:
1. первый упал на отсутствующем импорте `train_test_split` **до** вызова
   `_load_official_test` (TEST не открывался);
2. второй открыл TEST и посчитал карточки primary-конфига, но упал на
   сериализации summary (`ExplanationCard` vs dict) **до** записи отчёта и
   без просмотра/использования card-outcomes;
3. третий, после исправления только этой ошибки сериализации, завершил
   замороженный протокол без изменений модели/порогов/политики.
Официальный TEST считается сожжённым; протокол и модель не менялись.

## Честные ограничения

- n=60; L3+ rate Wilson lower 36.2% (>30%), но selective precision Wilson
  lower **71.1% < 80%** — point-критерий выполнен, консервативная нижняя
  граница ниже 80%.
- TEST accuracy 0.500 (3 класса, 20/class; chance ~33%): карточки
  подтверждают чувствительность модели, а не правильность её предсказаний.
- L4+ 25.0% ниже неформального ориентира 30–50%; L5+ 16.7% умеренный;
  per-class L4+ class2 только 3/20.
- Development: 60 карточек переиспользуют 36 уникальных TRAIN-окон; policy
  features/C/isotonic/threshold выбраны на той же TRAIN-разработке; isotonic
  обучен на 53 issued карточках; p-value/критерии frozen до TEST, но
  development-оценки оптимистичны.
- Bone-age family уже встречалась в других данных (раскрыто в протоколе);
  это не полностью независимая предметная область.
- Отдельно: старые три TEST (ED/Wafer/LargeKitchen) остаются policy-level с
  erratum по target-selection leakage; SyntheticControl TEST провалил
  criterion 2 (W=1 67.4%); MPAG — **первый clean leak-free one-shot TEST с
  обоими PASS** по замороженным co-primary критериям.

## Вывод

На clean leak-free протоколе с заранее замороженной калиброванной
selective-политикой (SC-core logistic+isotonic) получен первый **полностью
положительный подтверждающий результат**: L3+ valid portable **48.3%**
(p=8.15e-7 против p=0.20) и selective precision **90.5% при coverage 35%**
(19/21). Ограничения (n=60, широкие CI, accuracy 0.5, L4+ 25%, семейство
bone-age, отсутствие human eval/внешней репликации) сохраняются и должны
быть указаны в статье; TEST сожжён, повторный тюнинг запрещён.
