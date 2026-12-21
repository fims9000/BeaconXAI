# Multi-donor consensus в BEACON: условное улучшение transport/selective (21 Dec 2026, TRAIN-only)

Exploratory, только official TRAIN; `official_test_arrays_read: false`.
Артефакты: `artifacts/multidonor_consensus_2026_12_20/`
([protocol.md](../../artifacts/multidonor_consensus_2026_12_20/protocol.md),
[summary.md](../../artifacts/multidonor_consensus_2026_12_20/summary.md),
[report.json](../../artifacts/multidonor_consensus_2026_12_20/report.json),
[algorithm_spec.md](../../artifacts/multidonor_consensus_2026_12_20/algorithm_spec.md)).

## Механизм

Вместо 2 рабочих доноров (`k=2`) требовать переключения целевого класса на
`k=3/4` рабочих донорах до аудита/выдачи; held-out доноры `pool[k:k+2]`
остаются строго независимыми; `length_balanced`, фиксированная вторая
альтернатива (leak-free), все рабочие гейты/контроли обобщены на k доноров.
5 combos × 5 seeds × 12 cases = 300 парных кейсов на k (900 строк).

## Результаты pooled (300 парных кейсов на k)

| Метод | Issued | L3+ | L4+ | L5+ | Transport/issued | W≥1 L3 | W top25 L3 | SC6 top25 L3 LOSO/WG | mean calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| k=2 | 203 | 99 (33.0%) | 67 (22.3%) | 28 | 63.5% | 65.4% | 66.7% | 66.7% / 68.0% | 6482 |
| k=3 | 177 | 95 (31.7%) | 62 (20.7%) | 22 | 72.9% | 63.6% | 65.3% | 64.0% / 65.3% | 7165 |
| **k=4** | 169 | **111 (37.0%)** | **73 (24.3%)** | 23 | **84.6%** | **76.8%** | **78.7%** (seed 84.0%) | **80.0% / 81.3%*** | 7878 |

\*Pooled SC6 смешивает блоки; per-block проходят оба CV: k=2 — 1 combo
(Computers logreg), k=4 — Computers logreg (14/15 = 93.3%) + MPAG WG (12/15);
L4+ selective остаётся ~58.7%.

Paired k=4 vs k=2:
- L3+ 99→111 (16/28 discordant, p=.096); L4+ 67→73 (p=.392);
- issued 203→169 (−16.7% relative, p=1.2e-10);
- transport среди both-issued 125→143 (11/29, p=.0064);
- donor-insufficient отказов 8→57; budget skips 0→5268; +21.6% calls;
  L5+ 28→23; delay pass падает.
- На 4/5 combos k=4 улучшил L3+/L4+ (Computers logreg 32→37/31→33;
  MPAG 16→21/7→9; DPAG 21→23/1→3; Computers MLP 28→29/27→28;
  ProximalPhalanxTW — разреженный donor pool, 42/60 отказов).

## Вывод

`k=3` — отрицательный результат. `k=4` — **условное улучшение**
transport/selective precision ценой покрытия/доноров/бюджета, не замена
default k=2. Самый сильный сигнал — **Computers / logreg_flat / mixed_b25**:
k=4 dev L3+ 37/60=61.7%, L4+ 33/60, transport 39/47=83.0%, SC6 cross-fit
14/15=93.3% в обоих CV. Для него был заморожен и открыт один clean one-shot
Computers TEST: **criterion 1 PASS** (L3+ 41/60=68.3%, transport среди
issued 49/55=89.1%), **criterion 2 FAIL** (SC6 top-25% 11/15=73.3% <80%);
k=2 baseline дал L3+ 40/60 и SC6 13/15=86.7%, а k=4 потерял L5+ (8 vs 18)
и delay-unchanged (11 vs 27 among both-issued), +27.6% calls. Итог:
**k=4 adoption-гипотеза не подтверждена**, TEST сожжён; см.
[confirmatory_computers_test_ru.md](confirmatory_computers_test_ru.md).
