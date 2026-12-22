# Clean leak-free one-shot TEST на PowerCons с short-mask selective-политикой (22 Dec 2026): criterion 1 PASS, criterion 2 FAIL (22/30)

Статус: **протокол заморожен и закоммичен до открытия TEST** (коммит
`ac00d7f`); official PowerCons TEST открыт один раз (`2026-12-22`) и
считается сожжённым. Протокол:
[confirmatory_powercons_shortmask_test_protocol_2026-12-22.md](../../artifacts/confirmatory_powercons_shortmask_test_protocol_2026-12-22.md),
SHA-256 `ec04d3178a3f3794580ce6ee09771543d8b845c7671168bff3c0888479ae998b`.
Скрипт: [run_confirmatory_powercons_test.py](../../scripts/run_confirmatory_powercons_test.py).
Отчёт: `artifacts/confirmatory_powercons_test_2026_12_22/report.json`.

## Что было заморожено

- Dataset PowerCons (UCR DEVICE, TrainSize=180, public TEST=180, T=144,
  C=1, K=2, balanced TRAIN 90/90); zero pre-existing repo mentions; own TEST
  unburned; family overlap с burned/used DEVICE datasets раскрыт.
- Primary: `logreg_flat` / `mixed_b25`, canonical lengths для T=144
  `(5,7,9,12,16,20,23,24,32,43)`, budget 25, `length_balanced`,
  `selection="working"`; splits 20262101/20262102 -> fit 88 / donor 38.
- Selective policy S1: top-25% по самому короткому интервалу
  (`interval_len_frac` ascending; эквивалентно `total_samples`), без
  обученных коэффициентов. На TRAIN dev 60 карт: 13/15=86.7%; на
  расширенном 120-карточном dev: 26/30=86.7% (L3+ 79/120=65.8%, L4+
  78/120=65.0%). Selection disclosure: policy/датасет выбраны после
  TRAIN-анализа.
- TEST sample: cap 60/class -> 60/60 = 120 кейсов, RNG 20261222+c; abort
  min 20/class, total 80.
- Co-primary: (1) L3+ rate ≥30% и exact binomial p<0.05 vs 0.20; (2) S1
  top-25% L3+ precision ≥80% при coverage ≥25%.
- TRAIN preflight 24 строки seed 20262101: 0 mismatches.

## Результат

Модель на выбранных 120 TEST-окнах: accuracy **0.983** (val 0.870,
donor 1.000).
- **Criterion 1 PASS:** L3+ **68/120 = 56.7%** (Wilson [47.7%; 65.2%],
  p=1.11e-18 против 0.20). L4+ 63/120 (52.5%), L5+ 30/120 (25.0%);
  уровни `{0:7, 1:20, 2:25, 3:5, 4:33, 5:30}`; issued 113/120.
- **Criterion 2 FAIL:** S1 top-25% выбрал 30/120 (coverage 25%), L3+
  hits **22/30 = 73.3%** (Wilson [55.6%; 85.8%]) — ниже 80%; L4+ 21/30
  (70.0%), L5+ 14/30 (46.7%). Secondary W top-25% дал 19/30 = 63.3%.
- Per true class L3+: class0 28/60, class1 40/60 (L5+ 2 vs 28).
- Failure reasons: `delay_failed` 33, `full_verified` 30,
  `non_specific` 25, `transport_failed` 20, `no_working_interval` 7,
  `noise_failed` 3, `seam_failed` 2.

## Вывод

PowerCons дал сильную абсолютную validity (L3+ 56.7%, L4+ 52.5%, L5+ 25%),
но **замороженная short-mask selective-политика не перенеслась**: dev
86.7% → TEST 73.3% (criterion 2 FAIL). Это отрицательный результат для S1 и
очередной пример optimistic dev selective-оценки; TEST сожжён, post-TEST
подгонки не было. Ограничения: policy/датасет выбраны post-hoc на TRAIN,
180 TRAIN окон переиспользованы, family overlap DEVICE, n=120.
См. [burned_tests.md](../../artifacts/burned_tests.md).
