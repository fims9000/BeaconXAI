# Clean one-shot TEST на FloodModeling2_disc (23 Dec 2026): оба критерия FAIL

Статус: протокол заморожен `4b473ba` до открытия TEST; TEST открыт один раз
(`2026-12-23T08:16Z`) и сожжён. Протокол:
[confirmatory_flood2_sc6_test_protocol_2026-12-22.md](../../artifacts/confirmatory_flood2_sc6_test_protocol_2026-12-22.md)
(SHA `d36004...`), отчёт:
[report.json](../../artifacts/confirmatory_flood2_sc6_test_2026_12_22/report.json)
(SHA `72e3a8...`), reference `c9c000...`, скрипт `725882...`.

`FloodModeling2_disc` (TRAIN 466; классы 425/41; T=266; sibling FloodModeling1/3,
раскрыто) — unburned own TEST. Screen не прошёл strong rule, сбалансированный
3-set dev был exploratory deviation. Dev 180 карт: issued 132; L3+ 70/180 =
38.9%, L4+ 59/180 = 32.8%; class0 L3+ 2/90 vs class1 68/90; SC6 top-25%
42/45 = 93.3% LOSO/WG, L4+ 37/45; H4 43/45 LOSO, shortest 44/45 L3.

Pipeline: ET/mixed_b25, lengths `(5,7,9,12,13,16,20,21,24,29,43,59,80)`,
splits 326/140 → 228/98, preflight 12/0, val 0.9714, donor 0.9388.
TEST sampling cap 40/class: public TEST class counts **186/15** → selected
**40/15 = 55** (minority class only 15; abort rules были ≥2 классов и total≥40).
Accuracy 0.9273, issued 28/55.

- **Criterion 1 FAIL:** L3+ **12/55 = 21.8%** (Wilson [12.9;34.4],
  p=0.420 vs 0.20); L4+ 12/55 = 21.8%, L5+ 1/55 = 1.8%.
- **Criterion 2 FAIL:** SC6 top-25% 14/55 (coverage 25.5%), L3+ **11/14 =
  78.6%** (Wilson [52.4;92.4]); L4+ 11/14.
- Per-class: class0 L3+ **0/40**, class1 **12/15**; issued class0 14/40,
  class1 14/15.

Вывод: отрицательный результат — класс-1 сигнал не спас абсолютную validity
из-за class0 0/40 и малого TEST minority (15 окон); dev 93.3% → TEST 78.6%.
SC6 gate-conditioned (как Flood1/3), post-hoc TRAIN выбор и sibling-family
раскрыты; TEST сожжён, тюнинга не было. Это также показывает риск
cap-стратификации при сильном дисбалансе TEST. См.
[burned_tests.md](../../artifacts/burned_tests.md) и
[audit_benchmark_ru.md](audit_benchmark_ru.md).
