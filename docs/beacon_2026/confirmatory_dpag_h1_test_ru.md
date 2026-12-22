# Clean leak-free one-shot TEST на DistalPhalanxOutlineAgeGroup с H1 selective-политикой (22 Dec 2026): criterion 1 PASS, criterion 2 FAIL (11/14)

Статус: **протокол заморожен и закоммичен до открытия TEST** (коммит
`cf01aa2`); official DistalPhalanxOutlineAgeGroup TEST открыт один раз
(`2026-12-22`) и считается сожжённым. Протокол:
[confirmatory_dpag_h1_test_protocol_2026-12-22.md](../../artifacts/confirmatory_dpag_h1_test_protocol_2026-12-22.md),
SHA-256 `4fe7f0b9627859280433d1529585e98540b6038daaa7e2f7c84be7f040b9969a`.
Скрипт: [run_confirmatory_dpag_h1_test.py](../../scripts/run_confirmatory_dpag_h1_test.py).
Отчёт: `artifacts/confirmatory_dpag_h1_test_2026_12_22/report.json`.

## Что было заморожено

- Dataset DistalPhalanxOutlineAgeGroup: TRAIN 400, public TEST 139, T=80, C=1,
  K=3 (bone-age family; own TEST unburned, family overlap раскрыт).
- Primary: `logreg_flat` / `mixed_b25`, lengths
  `(4,5,6,7,9,12,13,16,18,20,24)`, budget 25, `length_balanced`,
  `selection="working"`; splits seed 20262101/20262102 -> fit 196 / donor 84.
- Selective policy H1: `rankavg(W, dist_work_ratio_target_pool)` с
  TRAIN-only ECDF reference (50 issued dev cards), top-25% fixed coverage.
  H1 был выбран в `selective_v3_2026_12_22` (15/42 блоков, 12/21 eligible,
  оба LOSO/WG); на DPAG dev 13/15=86.7% в обоих режимах. Selection bias
  раскрыт в протоколе.
- TEST sample: cap 20/class (получилось 15/20/20 = 55 кейсов),
  RNG 20261222+c; abort rule min 8/class, total 48.
- Co-primary: (1) L3+ rate ≥30% и exact binomial p<0.05 vs 0.20; (2) H1
  top-25% L3+ precision ≥80% при coverage ≥25%.
- TRAIN preflight 12 строк seed 20262101: 0 mismatches.

## Результат

Модель на выбранных 55 TEST-окнах: accuracy **0.636** (val 0.800, donor 0.726).
- **Criterion 1 PASS:** L3+ **25/55 = 45.5%** (Wilson [33.0%; 58.5%],
  p=1.78e-5 против 0.20). L4+ 12/55 (21.8%), L5+ 5/55 (9.1%); уровни
  `{0:7, 1:17, 2:6, 3:13, 4:7, 5:5}`; issued 48/55.
- **Criterion 2 FAIL:** H1 top-25% выбрал 14/55 (coverage 25.45%), L3+
  hits **11/14 = 78.6%** (Wilson [52.4%; 92.4%]) — ниже 80% на один хит;
  L4+ 11/14, L5+ 5/14. Secondary W top-25% дал те же 11/14.
- Per true class L3+: class0 8/15, class1 6/20, class2 11/20.
- Failure reasons: `transport_failed` 17, `noise_failed` 13,
  `delay_failed` 7, `no_working_interval` 7, `non_specific` 6,
  `full_verified` 5.

## Вывод

Clean TEST подтвердил абсолютную validity L3+ (45.5%, criterion 1 PASS), но
**не подтвердил selective-политику H1**: 11/14 = 78.6% < 80% (criterion 2
FAIL, один хит). Это честный отрицательный результат для H1 на DPAG; TEST
сожжён, никакой post-TEST подгонки не было. Ограничения: n=55, bone-age
family overlap, H1 использует W (working-gate proxy, частичная цикличность),
dev 60 карт переиспользуют TRAIN-окна, post-hoc выбор датасета/политики.
См. [burned_tests.md](../../artifacts/burned_tests.md).
