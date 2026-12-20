# Улучшение аудита кандидатов сверх `length_balanced`: отрицательный результат (20 Dec 2026, TRAIN-only)

Exploratory, только official TRAIN; `official_test_arrays_read: false`.
Артефакты: `artifacts/candidate_audit_improvement_2026_12_20/`
([protocol.md](../../artifacts/candidate_audit_improvement_2026_12_20/protocol.md),
[summary.md](../../artifacts/candidate_audit_improvement_2026_12_20/summary.md),
[report.json](../../artifacts/candidate_audit_improvement_2026_12_20/report.json)).

## Что проверяли

На том же равнобюджетном harness (180 пар: ED logreg/mlp + Wafer logreg,
фиксированная вторая альтернатива, cap 5000 окон модели, общие гейты,
working-only выбор кандидатов) после успеха `length_balanced` проверялись
новые working-only политики:

- `short_weighted_invsqrt` — вес длины 1/sqrt(L), приоритет коротких
  интервалов;
- `stable_short_invsqrt` — дополнительный prefilter по стабильности на
  дополнительных рабочих донорах (не held-out);
- ещё 8 политик screening (position diversity, targetprob, stable blends,
  length penalty и др.) на seed 20261219; две лучшие заморожены в Amendment
  A1 до финального 5-seed прогона.

## Результаты (180 пар)

| Метод | Issued | L3+ | L4+ | L5+ | Mean/max calls |
|---|---:|---:|---:|---:|---:|
| `margin_top25` | 150 | 74 | 63 | 10 | 2654 / 4516 |
| `random_matched` | 150 | 82 | 65 | 12 | 2786 / 4504 |
| `length_balanced` | 150 | 90 | 76 | 15 | 2971 / 4926 |
| `short_weighted_invsqrt` | 150 | 90 | 77 | 15 | 2971 / 4926 |
| `stable_short_invsqrt` | 150 | 89 | 76 | 15 | 3024 / 4926 |

Контроли воспроизведены точно: 0/180 расхождений с предыдущими отчётами.
Paired-контраст `short_weighted_invsqrt` vs `length_balanced`: L3+ 90→90
(1/1 discordant), L4+ 76→77 (0/1), L5+ 15→15; единственный +1 L4+ получен
на screening seed 20261219, на 20261220 потерян 1 L3+, остальные seed'ы
равны. `stable_short_invsqrt` добавил ~52 вызова/кейс без прироста.
Gate pass rates, W-селективность и длины почти не изменились.

## Вывод

**Подтверждённого улучшения сверх `length_balanced` нет.** Рекомендация:
оставить `length_balanced` default; не внедрять length-prioritized или
extra-donor prefilter по этим данным. Это ещё один сохранённый negative
result в audit benchmark.
