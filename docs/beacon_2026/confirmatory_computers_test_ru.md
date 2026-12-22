# Clean leak-free one-shot TEST на Computers (21 Dec 2026): criterion 1 PASS, criterion 2 FAIL; k=4 не превзошёл k=2

Статус: **протокол заморожен и закоммичен до открытия TEST** (коммит
`a875473`); official Computers TEST открыт один раз
(`2026-12-21T12:44:37Z`) и считается сожжённым. Протокол:
[confirmatory_computers_k4_test_protocol_2026-12-21.md](../../artifacts/confirmatory_computers_k4_test_protocol_2026-12-21.md),
SHA-256 `80d70a29b71d8ad2451e9cf8d102686d0de29ab51d6c8dddf5cb81459ed1692a`.
Скрипт: [run_confirmatory_computers_k4_test.py](../../scripts/run_confirmatory_computers_k4_test.py)
(SHA-256 `f96372977398d01fe9b5afed5d40b6f7f238f585af55e2bf1a7c8ec44209c811`).
Отчёт: `artifacts/confirmatory_computers_k4_test_2026_12_21/report.json`.

## Что было заморожено и почему именно этот блок

- Протокол проверяет **multi-donor consensus k=4 vs k=2** на Computers
  `logreg_flat` / `mixed_b25` (public metadata TRAIN 250, TEST 250, T=720,
  C=1, K=2). Fixed second-best target (для бинарного Computers — единственный
  альтернативный класс), `candidate_selection="length_balanced"`, budget cap
  30000 окон модели на кейс.
- **Post-hoc выбор блока раскрыт:** Computers/logreg/mixed выбран после
  exploratory TRAIN-сравнения 5 combos × 5 seeds × 12 cases (300 парных
  кейсов на k; overall k=3 отрицателен, k=4 дал условный прирост transport/
  precision: issued 169 vs 203, L3+ 111 vs 99, L4+ 73 vs 67, transport/issued
  84.6% vs 63.5%). На Computers/logreg/mixed k=4 дал dev L3+ 37/60 vs
  32/60, L4+ 33 vs 31, transport/issued 39/47 vs 33/50 и SC6 cross-fit
  14/15 в обоих CV. Это независимый one-shot тест одного замороженного
  post-hoc-выбранного блока, а не multiplicity-adjusted подтверждение по
  всем 5 combos. Family overlap: UCR DEVICE с уже сожжёнными ScreenType /
  LargeKitchenAppliances / ElectricDevices; собственный TEST Computers до
  этого не открывался.
- TRAIN split: 70/30 seed 20262101 → tr 175 / va 75; 70/30 of tr seed
  20262102 → fit 122 (модель) / donor 53 (банк и калибровка); модель видит
  только `fit`. Модель: `SklearnWindowAdapter(LogisticRegression(C=1.0,
  max_iter=500, random_state=0), scale=True)`.
- Config: lengths `(5,7,9,12,16,20,24,36,58,79,115,158,216)`, budget 25,
  n_random 100, specificity threshold 0.10, `ranked_cal`, max_intervals 1,
  beam_width 15, max_changed_fraction 0.35, taper 2, noise `0.10×5`,
  delay 0.10, `candidate_selection="length_balanced"`; per-case seed
  `20262101 + case_index`.
- Sample rule: по 30 TEST-окон на класс через RNG `20261221 + c`
  (n=60, классы 30/30); abort при class<20 или n<48.
- Co-primary endpoints: (1) L3+ rate ≥50%, one-sided exact binomial p<0.05
  против H0 p=0.30 и transport pass среди issued ≥75%; (2) frozen
  `SC6_rankavg` top-25% (15/60) L3+ precision ≥80% при coverage ≥25%.
- **Preflight перед открытием TEST:** `--mode train-preflight` только на
  official TRAIN воспроизвёл 24 архивные строки seed 20262101
  (12 validation cases × k=2/4) с 0 field mismatches и точно совпал с
  frozen SC6 reference arrays (47 issued k=4 TRAIN rows). Loader self-test
  подтвердил запрет `split="test"` в обычном TRAIN-пути; TEST был открыт
  один раз после проверки protocol/artifact SHA и чистоты git tree.

## Результат clean one-shot TEST (n=60, 30/class)

Модель на выбранных 60 TEST-окнах: accuracy **0.4667** (28/60; val 0.4667,
donor 0.3396). Карточки проверяют чувствительность этой слабой модели к
замене интервала, а не истинную причинность.

| Механизм | Issued | L3+ | L4+ | L5+ | Transport среди issued | SC6 top-25% L3+ | W top-25% L3+ | mean calls | max calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **k=4 (primary)** | 55/60 | **41/60 = 68.3%** | 38/60 = 63.3% | 8/60 = 13.3% | **49/55 = 89.1%** | 11/15 = **73.3%** | 10/15 = 66.7% | 17731 | 29784 |
| k=2 baseline | 56/60 | 40/60 = 66.7% | 35/60 = 58.3% | 18/60 = 30.0% | 45/56 = 80.4% | **13/15 = 86.7%** | 7/15 = 46.7% | 13901 | 23242 |

- **Criterion 1 PASS:** L3+ **41/60 = 68.3%**, Wilson [55.8%; 78.7%],
  exact binomial p = **1.05e-9** против H0 p=0.30 (p=7.30e-16 против 0.20);
  transport pass среди issued **49/55 = 89.1%** (Wilson [78.2%; 94.9%]) —
  ≥75%. L4+ 38/60 (63.3%), L5+ 8/60 (13.3%); уровни L0–L5:
  `{0:5, 1:6, 2:8, 3:3, 4:30, 5:8}`. Issued 55/60; причины: 30
  `delay_failed`, 8 `full_verified`, 8 `non_specific`, 6 `transport_failed`,
  5 отказов `no_working_interval`, 2 `seam_failed`, 1 `noise_failed`
  (сумма 60).
- **Criterion 2 FAIL:** frozen `SC6_rankavg` выбрал 15/60 issued-карточек
  (coverage 25.0%), L3+ hits **11/15 = 73.3%** (Wilson [48.0%; 89.1%]) —
  ниже порога 80%; L4+ 9/15 = 60.0%, L5+ 2/15 = 13.3%. **Co-primary
  подтверждение не получено: criterion 1 PASS, criterion 2 FAIL (выполнены
  не оба критерия) → подтверждающего положительного результата по
  замороженному протоколу нет.**
- **Главный вторичный отрицательный факт:** baseline k=2 на тех же TEST-
  кейсах дал L3+ 40/60 (66.7%), L4+ 35/60, **L5+ 18/60 (30.0%)** и по
  замороженному SC6 top-25%/L3+ **13/15 = 86.7%** (выше k=4). Парные
  различия k=4 vs k=2: L3+ 40→41 (discordant 6/7, exact McNemar p=1.0),
  L4+ 35→38 (6/9, p=.607), **L5+ 18→8 (13/3, номинальный p=.021, хуже;
  secondary, без multiplicity-поправки)**, transport
  среди both-issued 45→49 (3/7, p=.344), specificity 49→46 (5/2, p=.453),
  delay-unchanged среди both-issued **27→11 (17/1, p=.000145, хуже)**.
  k=4 не показал значимого прироста L3+ над k=2; абсолютный criterion 1
  основан на общей BEACON-валидности, а не на доказанном преимуществе k=4.
- **Стоимость k=4:** mean calls 17731 vs 13901 (+27.6%), max 29784 vs
  23242, budget skips 18 vs 0, mean audited candidates 21.55 vs 23.08,
  mean seconds 0.415 vs 0.367 (+13%); donor-insufficient 0 в обоих,
  truncated rows 0, все строки в пределах 30000 окон. W=1 thresholds:
  k=4 38/50 = 76.0% @ 83.3%, k=2 38/53 = 71.7% @ 88.3%; W top-25% L4+:
  k=4 10/15, k=2 6/15 (L5+ 4/15 в обоих).
- Per true class k=4 vs k=2: class0 L3+ 20/30 vs 16/30, class1 21/30 vs
  24/30; L5+ k=4 4/4 vs k=2 7/11. Отказы/issued: 28/27 vs 29/27.

## Честный вывод

- **Clean TEST не подтвердил замороженную selective-гипотезу:** criterion 1
  прошёл с сильным запасом (68.3% L3+, 89.1% transport среди issued), но
  criterion 2 провалился (73.3% < 80%). Более того, замороженный SC6-скор,
  построенный на k=4 TRAIN, на TEST лучше ранжировал k=2-карточки (86.7%),
  а не k=4; перенос selective-политики не подтверждён.
- **k=4 не следует внедрять как default или как замену k=2:** на TEST он
  дал лишь +1 L3+ и +3 L4+ при −10 L5+, ухудшении delay-unchanged и росте
  calls на 27.6%; парные различия L3+/L4+/transport не значимы. Это
  отрицательный результат для adoption-гипотезы k=4; условный TRAIN-сигнал
  не перенёсся в измеримое преимущество на clean TEST. Соответственно
  default остаётся `k=2` / текущий `BeaconExplainer`; **в код пакета
  multi-donor k=4 не интегрирован**.
- Оговорки: n=60 (широкие Wilson CI), один замороженный TRAIN split/seed,
  accuracy 0.4667 (карточки валидируют чувствительность слабой модели, не
  корректность предсказания), post-hoc выбор блока из 5 combos, family
  overlap DEVICE, отсутствие human evaluation. Никакой post-TEST подгонки
  порогов/политики не делалось.
- TEST Computers сожжён и записан в
  [burned_tests.md](../../artifacts/burned_tests.md). Общая сводка
  exploratory multi-donor результатов:
  [multidonor_consensus_ru.md](multidonor_consensus_ru.md).
- **Техническая оговорка к отчёту:** в `report.json` вложенные secondary-
  поля `frozen_SC6_rankavg.top25_L4` и `selective_W.top25_pooled_L4`
  используют общий helper, поэтому их имена `L3_hits`/`L4_hits` фактически
  кодируют соответственно L4+/L5+ counts для того же top-25 набора.
  Корректные primary и L4+ значения находятся в
  `primary_criteria.criterion2_selective_SC6.top25` (`L3_hits=11`,
  `L4_hits=9`, `L4_precision=0.60`) и пересчитываются из `primary_rows`;
  co-primary критерии и выводы это не затрагивает. Скрипт и отчёт
  заморожены после TEST и не переписывались.
