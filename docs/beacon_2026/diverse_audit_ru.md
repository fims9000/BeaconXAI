# Diversity-aware working-only аудит кандидатов: исправление negative result (19 Dec 2026, TRAIN-only)

Exploratory, только official TRAIN; `official_test_arrays_read: false`.
Протокол: [protocol.md](../../artifacts/diverse_audit_2026_12_19/protocol.md).
Скрипты: `run_diverse_audit.py`, `make_summary.py`; отчёты:
`artifacts/diverse_audit_2026_12_19/report.json`,
[screening_report.json](../../artifacts/diverse_audit_2026_12_19/screening_report.json),
[summary.md](../../artifacts/diverse_audit_2026_12_19/summary.md).

## Постановка

Повторён equal-budget harness из competitor-сравнения: 5 seeds
`20261219..20261223`, 12 кейсов/split = 60 пар на combo, всего 180 пар:
ElectricDevices `logreg_flat`/`mlp_flat`, Wafer `logreg_flat`; одинаковые
split'ы, модели, donor banks, фиксированная цель (вторая альтернатива),
одинаковые гейты `_audit_selected`, cap 5000 окон модели на кейс. Контроли
воспроизвели старый отчёт точно: 0 расхождений на 180 строках для
`margin_top25` vs `beacon_fixed` и `random_matched` vs
`random_geometry_matched`.

Сравнивались только working-only политики выбора ≤25 кандидатов для полного
аудита (held-out транспорт/гейты в выборе не участвуют):

- `margin_top25` — старый BEACON: top-25 по минимальному рабочему margin;
- `random_matched` — случайные 25 рабочих успешных кандидатов;
- `length_balanced` — round-robin по длинам интервалов, внутри каждой длины
  лучший по рабочему margin;
- `geometry_strata` — round-robin по длине × 4 temporal-стратам.

Обнаружение: все 6 политик предварительно смотрели на seed 20261219 (36 пар;
`Amendment A1`), затем `length_balanced` и `geometry_strata` были
зафиксированы до финального 5-seed прогона; seed 20261219 включён в финал,
per-seed результаты показаны. Это exploratory, не подтверждающий тест.

## Pooled результаты (180 пар)

| Политика | Raw/issued | L3+ | L4+ | L5+ | Mean calls | Max calls | Median samples | Median rel-L2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `margin_top25` | 150/180 | 74 (41.1%) | 63 (35.0%) | 10 (5.6%) | 2654 | 4516 | 16 | 0.629 |
| `random_matched` | 150/180 | 82 (45.6%) | 65 (36.1%) | 12 (6.7%) | 2786 | 4504 | 16 | 0.616 |
| **`length_balanced`** | 150/180 | **90 (50.0%)** | **76 (42.2%)** | **15 (8.3%)** | 2971 | 4926 | **12** | **0.615** |
| `geometry_strata` | 150/180 | 88 (48.9%) | 74 (41.1%) | 15 (8.3%) | 2971 | 4922 | 12 | 0.614 |

Парные discordance (ref-only / method-only):

- `length_balanced` vs `margin_top25`: L3+ **74→90, 0/16**; L4+ **63→76,
  0/13**; L5+ **10→15, 0/5** — **ни одного регресса** на 180 парах.
- `length_balanced` vs `random_matched`: L3+ **82→90, 4/12**; L4+ **65→76,
  2/13**; L5+ **12→15, 0/3**.
- `geometry_strata` vs `margin_top25`: L3+ **74→88, 0/14**; L4+ **63→74,
  0/11**; L5+ **10→15, 0/5**.

По комбинациям `length_balanced` улучшил L3+/L4+ относительно
`margin_top25` на всех трёх:
- ED LogReg 20→28 / 16→21;
- ED MLP 26→28 / 22→24;
- Wafer LogReg 28→34 / 25→31 (L5+ 8→11).

На 113 «информативных» кейсах (`n_working_success > 25`) прирост сохраняется:
L3+ 50→66, L4+ 48→61, L5+ 5→10, также 0 регрессов против margin.

## Почему помогает

`margin_top25` переконцентрирован на длинных интервалах: L=24 выбран 45/150
раз, L=20 — 26, L=16 — 24, а L=5 — только 3. У таких длинных интервалов
хуже specificity: specificity pass 65.3%, wrong-class any 19.3%, mean
random flip rate 0.099. У `length_balanced`: specificity pass 80.0%,
wrong-class 11.3%, random flip 0.077; короче выбранные интервалы (median 12
vs 16) и ниже proximity error. `ranked_cal` селектор уже ставит
specificity/working seam/noise выше margin, поэтому diversity-аудит даёт ему
больше нередандантных кандидатов, проходящих specificity; transport pass
немного ниже (76.0% vs 79.3%), но выигрыш specificity/selector перекрывает.
Все вычислительные выборы — working-only; held-out гейты не использовались.

## Внедрение в код

`BeaconConfig` получил `candidate_selection: str = "length_balanced"`
(альтернатива `"margin_top"` для legacy/воспроизведения старых отчётов).
`BeaconExplainer.explain` теперь по умолчанию выбирает кандидатов
length-balanced round-robin по длинам (сигнатура длин маски), внутри длины —
по рабочему margin; лимит `budget` сохранён. CLI добавлен
`--candidate-selection length_balanced|margin_top`. `replay_card` для старых
карточек без поля `candidate_selection` восстанавливает legacy
`"margin_top"`, чтобы архивные replay не ломались.

## Ограничения

- Exploratory TRAIN-only; seed 20261219 подсмотрен при выборе политик
  (`Amendment A1`), хотя на остальных 4 seed'ах `length_balanced` тоже
  выигрывает у margin.
- Фиксированная цель (вторая альтернатива), не all-target/working-only
  target selection; univariate datasets; T=96/152; `taper=2`; CPU/sklearn.
- Выигрыш в этом harness — +16 L3+ / +13 L4+ на 180 парах (41.1→50.0%,
  35.0→42.2%); это алгоритмическое улучшение, но **не подтверждающий TEST**.
  Требуется проверка на независимых TRAIN-сплитах, weak T=720 и новом
  unburned TEST с leak-free target selection.
- Selective W-метрики остаются смешанными: AP/SELECTIVE не выросли заметно
  (top25 L4+ precision 71.1% у margin vs 71.1% у length_balanced; W>=1 L4+
  69.1% @ 61.1% vs 70.0% @ 50%); diversity улучшает validity, но не решает
  проблему калиброванной confidence.
