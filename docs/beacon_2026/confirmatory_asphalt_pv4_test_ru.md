# Clean one-shot TEST на AsphaltRegularityUni (22 Dec 2026): criterion 1 PASS узко, criterion 2 FAIL для PV4

Статус: **протокол заморожен и закоммичен до открытия TEST** (коммит
`5d2f3f2`), TEST открыт один раз (`2026-12-22T22:05Z`) и считается
сожжённым. Протокол:
[confirmatory_asphalt_pv4_test_protocol_2026-12-22.md](../../artifacts/confirmatory_asphalt_pv4_test_protocol_2026-12-22.md),
SHA-256 `e643dadbc73b49500cdb096c3387481454c2b9c5cdf26804001fe9e7c582a8bd`;
скрипт: [run_confirmatory_asphalt_pv4_test.py](../../scripts/run_confirmatory_asphalt_pv4_test.py)
(SHA `6a465445…786f`); reference:
[confirmatory_asphalt_pv4_reference_2026-12-22.json](../../artifacts/confirmatory_asphalt_pv4_reference_2026-12-22.json)
(SHA `97be9cac…ce28`); отчёт:
[report.json](../../artifacts/confirmatory_asphalt_pv4_test_2026_12_22/report.json)
(SHA `37919387…0e47`).

## Данные, rectifier и раскрытие

`AsphaltRegularityUni` (aeon `tsc_zenodo`, univariate; TRAIN 751, классы
deteriorated 370 / regular 381; исходные длины неравные: min/median/max
95/335/4201). Как и в TRAIN screen/dev, все серии (TRAIN и TEST) справа
дополняются нулями и/или обрезаются до фиксированного `T_cap=1500`
(сигналы mean-zero; нуль — естественный baseline). Датасет не использовался
и не сжигался ранее (`audit_108.json`/`remaining_unburned.json`,
`burned_tests.md`, `test_usage_audit_2026_12_22.md`).

1-seed screen ET дал 6/12 L3 и 4/12 L4 и прошёл strong-rule; logreg также
6/12 L3, 6/12 L4. TRAIN-only dev (ET/mixed_b25, три 5-seed набора, 60 карт
каждый, 180 всего): base L3+ 89/180 = 49.4%, L4+ 25+20+31 = 76/180 = 42.2%.
Fixed top-25% (45 selected): H1/H5 42/45 = 93.3% L3+, H4 41/45 LOSO (40/45
WG), **PV4 40/45 = 88.9% LOSO / 38/45 = 84.4% WG** (L4+ 32/45 = 71.1%),
SC6 36/45 = 80.0%, W 31/45 = 68.9%, shortest 31/45. PV4 выбран primary,
поскольку его три признака (`dist_work_ratio_target_pool`,
`cand_margin_std`, `donor_p_target_work_mean`) строго pre-verification на
уровне фич (без W/post-edit геометрии); все выборы — post-hoc на TRAIN;
остаётся residual target-selection conditioning (`explain_best_target`
ранжирует цели по ключу с W), что раскрыто в протоколе.

## Pipeline и результат

ET/mixed_b25, длины `(5,7,9,12,16,20,24,75,120,165,240,330,450)`, splits
seed 20262101 → 525/226, donor seed 20262102 → fit 367 / donor 158;
preflight 12 строк / 0 mismatches, val 0.9867, donor 0.9937. TEST sampling:
cap 40/class, RNG `20261222+c`, public TEST counts 370/381 → selected 40/40,
n=80; accuracy **0.9875**, issued 74/80. L3+ **27/80 = 33.75%** (Wilson
[24.3%;44.6%], p=0.00276 vs 0.20) — **criterion 1 PASS узко**; L4+ 24/80 =
30.0%, L5+ 7/80 = 8.75%. **Criterion 2 FAIL**: PV4 top-25% 20/80 (coverage
25%), L3+ **12/20 = 60.0%** (Wilson [38.7%;78.1%]), L4+ 9/20 = 45%, L5+ 0.
Per-class L3+: class0 20/40 = 50.0%, class1 7/40 = 17.5%.

## Вывод и ограничения

Dev PV4 88.9%/84.4% не перенёсся на TEST (60.0%) — сильный optimistic-dev
провал и отрицательный результат для pre-verification PV4 на этом датасете.
PV4 не содержит W/post-edit признаков, но residual target-selection
conditioning остаётся; «leak-free» = нет утечки TEST-меток/подгонки под TEST.
Дополнительно: n=80, ragged T_cap=1500 preprocessing, class imbalance
(370/381). TEST сожжён, post-hoc тюнинга не было. См.
[burned_tests.md](../../artifacts/burned_tests.md) и
[audit_benchmark_ru.md](audit_benchmark_ru.md).
