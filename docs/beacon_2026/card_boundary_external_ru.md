# ElectricDevices boundary refinement: dual-control проверка и внешние TRAIN-наборы

Продолжение [card_boundary_refinement_ru.md](card_boundary_refinement_ru.md).
Цель — проверить ограничения предыдущего exploratory-сигнала: он мал,
зависит от семейства random-контроля специфичности, а `strong_with_delay`
оставался 0/60. Все проверки используют только официальные TRAIN-массивы;
официальный TEST не читался. Это exploratory-проверки, не подтверждающий
тест.

## 1. Dual-control на ElectricDevices (объединение двух уже сохранённых отчётов)

В основном отчёте specificity проверялась random k-bin масками из 10-биновой
сетки (baseline control), в sensitivity-отчёте — случайными интервалами той
же длины. Кандидаты в обоих отчётах совпадают; определено строгое требование
`strong_dual` = прохождение обоих контролей специфичности при тех же
остальных гейтах. Результат на 28 issued-парах:

| Селектор | `strong` (bin control) | `strong_dual` (оба контроля) |
|---|---:|---:|
| `original_first_fit` | 2 | 1 |
| `original_ranked` | 3 | 2 |
| `refined_first_fit` | 1 | 0 |
| `refined_ranked` | 4 | 2 |
| `local_oracle` | 5 | 3 |

То есть при требовании обоих контролей специфичности **прирост boundary
refinement на ElectricDevices исчезает**: 2/60 против 2/60 у
`original_ranked`. Это фиксирует, что основной положительный сигнал
существенно зависит от выбора контрольного распределения; его нельзя
представлять как устойчивое улучшение.

## 2. Внешняя проверка на свежих TRAIN-наборах

Протоколы и отчёты:
- OSULeaf: [протокол](../../artifacts/card_boundary_external_protocol_2026-12-19.md),
  [отчёт](../../artifacts/card_boundary_external_osuleaf_2026_12_19/report.json);
- PPAG: [протокол](../../artifacts/card_boundary_external_ppag_protocol_2026-12-19.md),
  [отчёт](../../artifacts/card_boundary_external_ppag_2026_12_19/report.json);
- PhalangesOutlinesCorrect:
  [протокол](../../artifacts/card_boundary_external_phalanges_protocol_2026-12-19.md),
  [отчёт](../../artifacts/card_boundary_external_phalanges_2026_12_19/report.json);
- общий скрипт: [run_card_boundary_external.py](../../scripts/run_card_boundary_external.py);
- валидатор: [validate_card_design_reports.py](../../scripts/validate_card_design_reports.py).

Во всех трёх случаях: 5 новых split'ов TRAIN, `current12:ExtraTrees`, 12
validation-объектов на split (60 пар), baseline-аудит всех 175 масок,
замороженная локальная boundary refinement, полный аудит и **два
co-primary контроля специфичности** (k-bin и interval-length). Основная
заранее зафиксированная точка — `refined_ranked_robust` vs `original_ranked`
на `strong_robust` (прохождение обоих контролей). Ни один TEST не читался.

| Набор | TRAIN-окон / классы / длина | Issued | Baseline all-175 oracle (bin) | Local oracle robust | Primary robust: orig ranked → refined robust | Bin-selector robust: orig ranked → refined bin | Комментарий |
|---|---:|---:|---:|---:|---:|---:|---|
| OSULeaf | 200 / 6 / 427 | 28/60 | 0 | 0 | 0 → 0 | 0 → 0 | 23/1099 seam PASS, 39/1099 noise PASS; нет headroom |
| PPAG | 400 / 3 / 80 | 24/60 | 0 | 0 | 0 → 0 | 0 → 0 | 210/653 transport, 547 seam, 272 noise, но совместных нет |
| PhalangesOutlinesCorrect | 1800 / 2 / 80 | 32/60 | 3 | 6 | **2 → 2** (gained 1, lost 1) | **2 → 3** (gained 1, lost 0) | есть headroom; primary не подтверждён |

Детали Phalanges:
- baseline all-175 oracle: 3 strong-пары;
- локальный oracle: 6 (`bin`/`robust`), 7 (`interval`) — boundary refinement
  действительно расширяет множество сильных кандидатов;
- primary endpoint `refined_ranked_robust` vs `original_ranked` на
  `strong_robust`: 2/60 против 2/60, gained `(20261241,2)`, lost
  `(20261242,0)`, Δ 0,0 п.п. [−5,0; +5,0]. **Не подтверждено.**
- secondary `refined_ranked_bin` дал 3/60 против 2/60 при всех трёх
  финальных endpoint'ах (`bin`, `interval`, `robust`), gained 1 (пара
  `(20261241,2)`), lost 0, Δ +1,7 п.п. [0,0; +5,0]. Это согласуется по знаку
  с ElectricDevices (3→4 и 1→3), но selector не был primary и остаётся
  exploratory.
- `strong_with_delay` = 0/60 у всех селекторов и oracle на всех трёх внешних
  наборах; delay unchanged rate у Phalanges 0,375–0,406, но ни одна
  комбинация с strong не проходит.

## 3. Итоговая оценка

- **Подтверждённого улучшения нет.** На свежем Phalanges primary
  robust-endpoint дал 2/60 против 2/60 (swap одной пары); два других свежих
  набора вообще не имели strong-кандидатов (oracle 0), поэтому на них
  boundary refinement не мог проявиться. На ElectricDevices при dual-control
  прирост также исчезает (2 vs 2).
- **Что остаётся сигналом:** при baseline k-bin контроле и селекторе
  `refined_ranked_bin` — 3→4 на основных split'ах ElectricDevices, 4→7
  суммарно по 10 внутренним split'ам и 2→3 на Phalanges (всего 6→10 из 180
  пар, 0 потерь в этих трёх сравнениях). Это повторяющийся, но малый и
  зависящий от контроля сигнал; `refined_ranked_robust` его не удерживает.
- **Delay-ограничение не решено:** `strong_with_delay` остаётся 0/60 на всех
  внешних наборах и 0/60 у селекторов ElectricDevices; только локальный
  oracle на основных split'ах даёт 1/60.
- Следующий корректный шаг — заранее выбрать одно контрольное распределение
  (или существенно увеличить пул random-контролей и зафиксировать его до
  просмотра данных), после чего проверить процедуру на новом наборе с
  достаточным headroom; либо признать boundary refinement вторичным
  exploratory-инструментом и сосредоточиться на внешней экспертной оценке и
  сравнении с другими XAI-методами. Стабилизированный re-audit с 30
  random-масками уже показал, что прежний сигнал не воспроизводится: primary
  endpoint 4→3 из 180 пар, strong-кандидатов в main 78→4
  ([card_boundary_stabilized_ru.md](card_boundary_stabilized_ru.md)).
  Официальный TEST не читался.
