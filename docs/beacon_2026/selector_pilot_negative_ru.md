# Post-audit selector: пилот по сохранённым candidate-level артефактам (22 Dec 2026, TRAIN-only)

Exploratory, только сохранённые TRAIN-only JSON; `official_test_arrays_read: false`,
aeon-данные не загружались. Артефакты:
`artifacts/selector_pilot_2026_12_22/`
([protocol.md](../../artifacts/selector_pilot_2026_12_22/protocol.md),
[summary.md](../../artifacts/selector_pilot_2026_12_22/summary.md),
[report.json](../../artifacts/selector_pilot_2026_12_22/report.json),
[run_selector_pilot.py](../../artifacts/selector_pilot_2026_12_22/run_selector_pilot.py)).

## Что проверяли

Есть ли смысл менять post-audit selector `BeaconExplainer._select_candidate`
(`ranked_cal`) на другой working-only порядок кандидатов, не используя
held-out transport/final specificity/seam/noise/delay. Использованы четыре
сохранённых отчёта с полным списком кандидатов (по 60 пар; всего 4418
кандидатов):
- `card_motif_intervals_2026_12_19` (ElectricDevices, 807 кандидатов);
- `card_local_multiscale_2026_12_19` (ElectricDevices, 1767);
- `card_raw_et_2026_12_19` (ElectricDevices, 895);
- `card_boundary_external_phalanges_2026_12_19` (PhalangesOutlinesCorrect,
  949).

Reproduction сохранённых выборов/оракулов: 0 расхождений. Схемы различаются
(top-25 budget vs all working-success, rate≤0.10 vs zero-flip controls,
single vs local refinement) — это caveat, а не общий эксперимент.

## Результаты (из 60 пар; ranked_cal / first_fit / oracle L3+/L4+/L5+)

| Артефакт | ranked_cal | first_fit | oracle | oracle gap |
|---|---:|---:|---:|---:|
| motif_intervals | 11/8/1 | 2/0/0 | 12/8/1 | 1/0/0 |
| local_multiscale | 5/1/1 | 0/0/0 | 5/1/1 | 0/0/0 |
| raw_et | 5/2/0 | 4/1/0 | 7/2/0 | 2/0/0 |
| phalanges robust | 3/2/0 | 4/2/0 | 9/6/0 | 6/4/0 |

- На всех трёх ElectricDevices-артефактах `ranked_cal` уже совпадает с
  oracle по L4+/L5+; оставшиеся L3+ gaps — 1/0/2 пары, и ни один из девяти
  заранее заданных working-only вариантов не улучшает L4+.
- Номинальный L4+ gap есть только на Phalanges robust (local refinement):
  лучший вариант (`seam_margin_first`/`no_spec`) даёт L4+ 3/60 vs 2/60
  (+1/−0, exact McNemar p=1.0, bootstrap CI широкий), L3+ 5/60 vs 3/60, но
  oracle остаётся 9/6/0. Контроли там zero-flip с ~8–10 random draws, а
  пропущенные кандидаты в основном отличаются held-out transport/final
  seam/final specificity, которые working-only селектор использовать не может.
- Pooled descriptive (240 разнородных пар): ranked_cal 24/13/2 vs oracle
  33/17/2 (gap 9/4/0); ни один вариант не поднимает pooled L4+ выше 13.
- Endpoint sensitivity: калиброванные oracle L4+/L5+ на local_multiscale и
  raw_et частично схлопываются при переходе к zero-flip controls (см.
  summary/report); L5+ нигде не растёт.

## Вывод

Пилот **не поддерживает широкий редизайн post-audit selector**: текущий
`ranked_cal` близок к oracle по L4+/L5+ там, где есть ElectricDevices
candidate-пулы, а оставшиеся gaps в основном обусловлены held-out гейтами.
Единственный слабый условный сигнал — Phalanges-подобные local-refinement
пулы (1 пара L4+), недостаточный для внедрения и требующий отдельного
TRAIN-only протокола. Никакой новый TEST не открывался; код пакета не
менялся. Это ещё один сохранённый negative result для reliability/audit
benchmark.
