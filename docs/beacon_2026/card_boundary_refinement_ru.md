# ElectricDevices: выравнивание границ выбранных масок на уровне отсчётов

Продолжение серии отрицательных проверок сетки/сглаживания/coalescing и
transport-proxy. Только официальный TRAIN `ElectricDevices`; официальный
TEST не читался. Это post-hoc exploratory с внутренней проверкой на новых
split'ах, а не подтверждающий тест.

Основной протокол:
[card_boundary_refinement_protocol_2026-12-18.md](../../artifacts/card_boundary_refinement_protocol_2026-12-18.md),
поправка о контроле специфичности:
[card_boundary_refinement_amendment_A1_2026-12-19.md](../../artifacts/card_boundary_refinement_amendment_A1_2026-12-19.md).
Отчёт:
[report.json](../../artifacts/card_boundary_refinement_2026_12_18/report.json),
чувствительность к interval-контролю:
[report_interval_controls.json](../../artifacts/card_boundary_refinement_2026_12_18/report_interval_controls.json).
Скрипт: [run_card_boundary_refinement.py](../../scripts/run_card_boundary_refinement.py).
Внутренняя репликация на новых split'ах:
[протокол](../../artifacts/card_boundary_replication_protocol_2026-12-19.md),
[report.json](../../artifacts/card_boundary_replication_2026_12_19/report.json),
[скрипт](../../scripts/run_card_boundary_replication.py).
Валидатор: [validate_card_design_reports.py](../../scripts/validate_card_design_reports.py).

## Постановка

Идея: границы маски были зафиксированы на равномерной сетке из 10 бинов;
сдвиг/подрезка границ на 1–2 отсчёта может убрать неспецифичные или шумовые
эффекты, не меняя число интервалов. Для каждой из 28 issued-пар baseline
абляции (`seed=20261219…20261223`) взяты два выбранных baseline-маски
(`first_fit` и `ranked`), переведены в интервалы `[t0,t1)`, и построено
локальное облако кандидатов: исходные маски плюс сдвиги начала/конца одного
интервала на −2…+2 отсчёта (не одновременно 0), длина ≥4, без перекрытий,
в пределах окна. Кандидаты, переключившие оба фиксированных рабочих донора,
прошли полный аудит: held-out transport, wrong-class доноры, 10 random
k-bin контролей (как в baseline), minimality, seam q99/range, шум и delay
unchanged/equivariant. Ранжирование использует только рабочие данные.
Первый прогон использовал random interval-контроли, что изменило контроль
специфичности относительно baseline (original strong 1/2 вместо 2/3);
поправка A1 вернула baseline k-bin контроли, после чего оригинальные маски
воспроизвели baseline-гейты точно (`original_masks_reproduce_baseline_gates`).
Report с interval-контролями сохранён как чувствительность.

Селекторы:
- `original_first_fit`, `original_ranked` — исходные маски под тем же аудитом;
- `refined_first_fit` — минимальный по `(mask_size, total_changed_samples,
  intervals)` рабочий кандидат;
- `refined_ranked` — рабочий ключ
  `(specificity_ranking_pass, seam_working_pass, minimal,
    noise_ranking_both_flip, min_target_margin_working, -mask_size,
    -total_changed_samples)`;
- `local_oracle` — любой локальный кандидат с `strong_except_delay`.

## Основные split'ы (seeds 20261219…20261223, 60 пар, 28 issued)

| Селектор | `strong_except_delay` / 60 | Strong-пары | Парный Δ vs исходного [95% CI] | `strong_with_delay` |
|---|---:|---|---:|---:|
| `original_first_fit` | 2 | (20261220,4), (20261222,442) | — | 0 |
| `original_ranked` | 3 | (20261220,4), (20261221,167), (20261222,442) | — | 0 |
| `refined_first_fit` | 1 | (20261222,442) | −1,7 п.п. [−5,0; 0,0] vs orig ff | 0 |
| `refined_ranked` | **4** | (20261220,4), (20261221,167), (20261222,442), (20261222,700) | **+1,7 п.п. [0,0; +5,0]** vs orig ranked | 0 |
| `local_oracle` | **5** | + (20261219,436) | — | 1 (pair 436) |

- `refined_ranked` меняет маску в 20 из 28 issued-пар, сохраняет все 3 старые
  strong-пары и добавляет одну: (20261222,700), где исходный ranked
  `[38,48],[67,76]` был non-specific (2 wrong-class flips), а подрезка
  первого интервала до `[39,46]` даёт specificity/noise/transport/seam PASS.
- `refined_first_fit` ухудшается (2→1): правило «самый короткий кандидат»
  чрезмерно сжимает маски (средняя длина 13,25 против 16,36/17,89 отсчёта),
  например в (20261220,4) выбирает `[88,94]` вместо сильной `[86,96]` и
  проваливает transport/specificity. Меньшая правка не значит более сильная.
- `refined_ranked` улучшает транспорт-долю среди issued 46,4%→53,6%, seam
  75,0%→85,7%; `strong_with_delay` остаётся 0/60. Локальный oracle содержит
  5/60 strong и 1/60 delay-strong.
- В локальном пуле 943 кандидата: 78 `strong_except_delay`, 4
  `strong_with_delay`.

### Чувствительность к определению random-контроля

При interval-контролях (случайные интервалы той же длины, а не k-bin из
10-биновой сетки) исходные маски дают 1/60 (`first_fit`) и 2/60 (`ranked`),
`refined_ranked` — 2/60 (без прироста относительно `original_ranked`),
`local_oracle` — 4/60. То есть величина прироста зависит от семейства
random-контроля; основной результат использует именно baseline k-bin
контроль, чтобы сравнение с исходной абляцией было парным. Это важное
ограничение, а не скрытая деталь.

## Внутренняя репликация: новые split'ы (seeds 20261224…20261228, 60 пар, 32 issued)

Протокол репликации зафиксирован после наблюдения основных split'ов, но
использует новые seed'ы внутренних 70/30 split'ов TRAIN: baseline-аудит всех
175 масок заново определяет issued-пары и исходные маски, затем применяется
та же замороженная процедура refinement. Это не свежий набор данных и не
подтверждающий тест (объекты TRAIN частично перекрываются между split'ами).

| Селектор | `strong_except_delay` / 60 | Strong-пары | Парный Δ vs исходного [95% CI] | `strong_with_delay` |
|---|---:|---|---:|---:|
| `original_first_fit` | 1 | (20261227,4) | — | 0 |
| `original_ranked` | 1 | (20261227,4) | — | 0 |
| baseline all-175 oracle | 1 | (20261227,4) | — | 0 |
| `refined_first_fit` | 0 | — | −1,7 п.п. [−5,0; 0,0] vs orig ff | 0 |
| `refined_ranked` | **3** | (20261226,2), (20261227,4), (20261228,156) | **+3,3 п.п. [0,0; +8,3]** vs orig ranked | 0 |
| `local_oracle` | **4** | + (20261226,5) | — | 0 |

- Направление реплицируется: `refined_ranked` снова лучше `original_ranked`
  (1→3, gained 2, lost 0), снова без потерь; `refined_first_fit` снова хуже
  (1→0). Приросты в двух из пяти новых split'ов.
- Механизмы те же: в (20261226,2) исходная ranked-маска была not-minimal, а
  расширение первого интервала `[19,28]→[18,29]` делает её minimal/strong; в
  (20261228,156) сдвиг второго интервала `[67,76]→[69,77]` убирает
  non-specificity.
- В локальном пуле 1035 кандидатов: 20 `strong_except_delay`, 0
  `strong_with_delay`; baseline all-175 oracle здесь 1/60, локальный oracle
  4/60.

## Сводка по 10 split'ам (120 пар, только exploratory)

| Селектор | Суммарно strong_ex / 120 |
|---|---:|
| `original_first_fit` | 3 |
| `original_ranked` | 4 |
| `refined_first_fit` | 1 |
| `refined_ranked` | **7** |
| baseline all-175 oracle | 5 (4 + 1) |
| `local_oracle` (локальные окрестности выбранных масок) | **9** (5 + 4) |

`refined_ranked` получил +3 strong-пары и не потерял ни одной (4→7 из 120);
это первый exploratory положительный сигнал после серии отрицательных
результатов по моделям, сетке, сглаживанию, coalescing и proxy. Однако
выборка мала (3 добавленные пары), 95% CI парных разностей касаются нуля,
а при требовании обоих контролей специфичности на основных split'ах прирост
исчезает (2 vs 2); два свежих внешних набора (OSULeaf, PPAG) не имели
strong-кандидатов, а на третьем (PhalangesOutlinesCorrect) primary
robust-endpoint был нейтрален (2 vs 2), хотя secondary bin-селектор дал
2→3. Подробно: [card_boundary_external_ru.md](card_boundary_external_ru.md).
Итог: сигнал остаётся exploratory и чувствительным к контрольному
распределению; заявлять подтверждённое улучшение рано. `strong_with_delay`
остаётся 0/60 у всех селекторов на внешних наборах. Последующий
стабилизированный re-audit с 30 random-масками убрал прирост: primary
endpoint дал 4→3 из 180 пар, а число strong-кандидатов в main упало 78→4
([card_boundary_stabilized_ru.md](card_boundary_stabilized_ru.md)). Официальный
TEST не читался.
