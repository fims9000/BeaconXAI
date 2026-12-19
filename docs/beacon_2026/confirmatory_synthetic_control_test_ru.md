# Clean leak-free one-shot TEST на SyntheticControl (19 Dec 2026): criterion 1 PASS, criterion 2 FAIL

Статус: **протокол заморожен и закоммичен до открытия TEST** (коммит
`1fcc7db`); official SyntheticControl TEST открыт один раз
(`2026-12-19T13:36:14Z` – `13:39:56Z`) и считается сожжённым. Протокол:
[confirmatory_synthetic_control_test_protocol_2026-12-19.md](../../artifacts/confirmatory_synthetic_control_test_protocol_2026-12-19.md),
SHA-256 `e24e64a323395b0bb8c62d21221def698843c6e02b08533ab19c5f7bc2d17c00`.
Скрипт: [run_confirmatory_synthetic_control_test.py](../../scripts/run_confirmatory_synthetic_control_test.py).
Отчёт: `artifacts/confirmatory_synthetic_control_test_2026_12_19/report.json`.

## Что было заморожено

- Official SyntheticControl TRAIN 300 окон (6 классов по 50; T=60, C=1),
  unburned TEST 300 (public metadata; zero repo mentions, absent burned list).
- Split seeds 20262101 (70/30 TRAIN → tr 210 / va 90) и 20262102 (70/30 tr →
  fit 147 / donor 63); модель видит только `fit`, донорский банк `donor`
  не видит.
- Primary `logreg_flat` (`LogisticRegression(C=1.0, max_iter=500,
  random_state=0)` + StandardScaler на flatten `[60]`), config `mixed_b25`:
  lengths `(3,5,7,9,10,12,13,16,18,20,24)`, budget 25, n_random 100,
  specificity threshold 0.10, ranked_cal, max_intervals 1, **explicit
  leak-free `selection="working"`** и pinned
  `candidate_selection="margin_top"` (историческая политика, на которой
  получен development; новый default `length_balanced` не подменялся).
- Sample rule: по 20 TEST-окон на класс (RNG 20262101+c) → 120 кейсов;
  abort если класса <20 или n<116.
- Co-primary endpoints: (1) L3+ rate ≥30% и one-sided exact binomial p<0.05
  против p=0.20; (2) selective W=1 L3+ precision ≥80% при coverage ≥25%.

## Development, на котором протокол замораживался

SyntheticControl TRAIN, 5 seeds (60 пар), leak-free target selection:
L3+ 39/60 = 65.0%, L4+ 39/60 = 65.0%, L5+ 5/60 = 8.3%, W=1 selective L3+
39/46 = 84.8% @ coverage 76.7%, pooled top-25% 12/15 = 80.0%
(seed-stratified 13/15 = 86.7%), val accuracy 0.847. Seed 20262101 был
1-seed screen и включён в 5-seed блок.

## Результат clean one-shot TEST (primary `logreg_mixed`)

- **Primary model accuracy на 120 TEST-кейсах: 0.892** (val 0.867);
  issuer 104/120; уровни L0–L5: `{0:16, 1:30, 2:14, 3:3, 4:52, 5:5}`.
- **Criterion 1 PASS:** L3+ **60/120 = 50.0%**, Wilson [41.2%; 58.8%],
  exact binomial p = **2.26e-13** против p=0.20.
- **Criterion 2 FAIL:** W=1 selected 86/120, coverage **71.7%**, hits 58,
  **precision 58/86 = 67.4%** (Wilson [57.0%; 76.4%]) — ниже порога 80%.
  **Оба co-primary критерия не выполнены → подтверждающего положительного
  результата по замороженному протоколу нет.**
- L4+ `strong_except_delay`: **57/120 = 47.5%**; L5+ `strong_with_delay`:
  **5/120 = 4.2%**.
- Вторичный (НЕ primary) top-25% L3+ (k=30): 25/30 = **83.3%**
  (Wilson [66.4%; 92.7%]) — выглядит положительно, но политика top-25% не
  была замороженной primary и не может заменить проваленный W=1 критерий
  post-hoc.
- Per-class L3+: class0 16, c1 12, c2 13, c3 2, c4 12, c5 5 из 20 — сильная
  гетерогенность (class3 — 10 отказов, только 2 L3+).
- Secondary configs: logreg_short7 L3+ 59/120 (49.2%), W=1 65.9% @ 70.8%;
  mlp_mixed L3+ 57/120 (47.5%), W=1 64.6% @ 65.8%; et12_mixed L3+ 27/120
  (22.5%), W=1 30.3% @ 55.0%, но accuracy ET 0.617 vs logreg 0.892.

## Честный вывод

- **Leak-free target selection** и новая независимая площадка подтвердили
  высокую долю valid portable карточек (L3+ 50%, L4+ 47.5%) и высокую
  accuracy primary-модели (0.892), но **замороженная selective-политика W=1
  не подтвердилась**: 67.4% вместо development 84.8%. Development-оптимизм
  W=1 на 60 парах не перенёсся на 120 TEST-кейсов.
- Это **чистый отрицательный/частичный результат** после исправления
  target-selection leakage; менять порог/политику на TEST нельзя.
- Ранее полученные positive TEST на ED/Wafer/LargeKitchen остаются
  policy-level с erratum (см. [selection_leakage_correction_ru.md](selection_leakage_correction_ru.md));
  SyntheticControl TEST теперь тоже сожжён и записан в
  [burned_tests.md](../../artifacts/burned_tests.md).
- Что делать дальше: не подбирать порог/политику под SyntheticControl TEST.
  Для нового подтверждения нужен новый unburned датасет и **заранее
  откалиброванная/замороженная** selective-политика с реалистичным
  покрытием; top-25% политика требует отдельного проспективного протокола
  на новом наборе; W-композит следует заменить/откалибровать на отдельном
  calibration split. Универсального подтверждённого selective-механизма на
  данный момент нет.
