# Motif-interval карточки: положительный сдвиг на TRAIN-наборах

Продолжение поиска нового метода после слабых результатов prototype donor,
линейных моделей и локальной/сырой ExtraTrees. Только официальные
TRAIN-массивы; официальный TEST не читался. Exploratory, не подтверждающий
тест.

Протокол разработки:
[card_motif_intervals_protocol_2026-12-19.md](../../artifacts/card_motif_intervals_protocol_2026-12-19.md),
репликация:
[card_motif_intervals_replication_protocol_2026-12-19.md](../../artifacts/card_motif_intervals_replication_protocol_2026-12-19.md),
внешняя проверка:
[card_motif_intervals_external_protocol_2026-12-19.md](../../artifacts/card_motif_intervals_external_protocol_2026-12-19.md).
Скрипт: [run_card_motif_intervals.py](../../scripts/run_card_motif_intervals.py).
Валидатор: [validate_method_search_reports.py](../../scripts/validate_method_search_reports.py),
[тесты](../../tests/test_method_search_reports.py).

## Метод

Вместо фиксированной сетки из 10 бинов карточка ищет **один непрерывный
интервал на уровне отсчётов** с длиной из заранее заданного набора
`L ∈ {5, 7, 9, 12, 16, 20, 24}` и произвольным началом (586 масок на пару,
cap ≤ 35%). Все интервалы проверяются на двух фиксированных рабочих
донорах; успешные ранжируются по минимальному рабочему margin, и **top-25**
на пару проходят полный аудит:

- held-out transport на двух независимых донорах;
- wrong-class zero-flip;
- seam q99/range, noise (5 seeds), delay unchanged/equivariant;
- **калиброванная specificity**: 100 случайных интервалов той же длины
  (финальный контроль) и 100 с другим seed (рабочий контроль ранжирования),
  порог random flip rate ≤ 0.10;
- селекторы: `first_fit` (самый короткий интервал) и `ranked_cal`
  (рабочая калиброванная specificity, seam-working, noise, margin, длина);
  oracle по 25 проверенным кандидатам.

## Результаты (все 11 TRAIN-наборов, 60 пар каждый = 660 пар)

| Набор | Issued | `first_fit` strong_ex | `ranked_cal` strong_ex | Oracle | `ranked_cal` strong_with_delay |
|---|---:|---:|---:|---:|---:|
| ElectricDevices main (`19…23`) | 35 | 0 | **8** | 8 | **1** |
| ElectricDevices replication (`24…28`) | 43 | 1 | **2** | 4 | 0 |
| PhalangesOutlinesCorrect | 29 | 4 | **3** | 5 | 0 |
| ProximalPhalanxOutlineCorrect | 9 | 0 | **1** | 1 | **1** |
| RefrigerationDevices | 21 | 1 | **3** | 4 | **1** |
| OSULeaf | 37 | 0 | **0** | 0 | 0 |
| ProximalPhalanxOutlineAgeGroup | 24 | 0 | **1** | 1 | **1** |
| LargeKitchenAppliances (fresh) | 45 | 7 | **17** | 20 | 0 |
| SmallKitchenAppliances (fresh) | 22 | 3 | **3** | 4 | **1** |
| ScreenType (fresh) | 25 | 1 | **2** | 4 | **1** |
| SemgHandMovementCh2 (fresh) | 16 | 0 | **0** | 1 | 0 |
| **Всего 660 пар** | **306** | **17** | **40** | **52** | **6** |

Четыре последних набора не использовались в прежних экспериментах проекта
(только TRAIN; TEST не читался): на них `ranked_cal` дал **22/240** strong
против 11/240 у `first_fit` и 29/240 oracle, а `strong_with_delay` = 2/240.
LargeKitchenAppliances дал 17/60 strong — самый высокий результат в проекте.

Сравнение с прежним лучшим калиброванным bin-методом (`current12` на 175
биновых масках) на первых пяти наборах (300 пар):

| Метод | `ranked_cal` strong_ex | `first_fit` strong_ex | Oracle |
|---|---:|---:|---:|
| `current12` bin masks (calibrated) | 6/300 | 5/300 | 8/300 |
| **Motif intervals (calibrated)** | **17/300** | **6/300** | **22/300** |

Чувствительность к порогу random flip rate на всём пуле 660 пар (пересчёт
без вызовов модели;
[threshold_sensitivity.json](../../artifacts/card_motif_intervals_2026_12_19/threshold_sensitivity.json)):

| Порог | `first_fit` | `ranked_cal` | Oracle |
|---:|---:|---:|---:|
| 0.00 | 8 | 11 | 17 |
| 0.05 | 15 | 32 | 43 |
| **0.10 (зафиксирован)** | **17** | **40** | **52** |
| 0.15 | 17 | 42 | 57 |
| 0.20 | 18 | 43 | 60 |

Критерий устойчив в диапазоне 0.05–0.20: `ranked_cal` сохраняет ≥32/660
strong; нулевой порог даёт 11/660, т.е. motif-интервалы частично проходят
и строгий контроль, но калиброванный порог раскрывает основную часть
карточек.

Ключевые наблюдения:

- **Крупный положительный сдвиг:** 40/660 strong_ex у `ranked_cal` (6,1%),
  17/660 у `first_fit`, 52/660 oracle; на 5 общих наборах 17/300 против
  6/300 у прежнего калиброванного bin-метода. На ElectricDevices main —
  8/60 против 2/60 у baseline и 0/60 у `first_fit` на мотив-интервалах; на
  свежих LargeKitchenAppliances — 17/60.
- **Появились delay-устойчивые карточки:** `strong_with_delay` = 6/660 у
  `ranked_cal` (ElectricDevices main, PPOC, RefrigerationDevices, PPAG,
  SmallKitchenAppliances, ScreenType по 1) и 3/660 у `first_fit`, тогда как
  у всех прежних селекторов было 0/300. Это первый реальный прогресс по
  delay-ограничению; всё ещё редко (~1% пар).
- Метод особенно выигрывает на длинах 9–24 отсчёта: сильные карточки
  в main имеют маски вроде `[85,94)`, `[50,62)`, `[70,94)`, `[76,96)`.
- OSULeaf и SemgHandMovementCh2 дали 0 strong у селекторов из-за
  seam/noise/transport (на OSULeaf 71/835 seam pass; на SemgHand 1 oracle);
  это ограничение набора/оператора, не специфичности.
- `first_fit` местами обходит `ranked_cal` (Phalanges 4 против 3;
  SmallKitchenAppliances 3 против 3 при большем delay), поэтому селектор не
  универсально оптимален.

## Ограничения и статус

- Всё только официальный TRAIN, внутренние 70/30 split'ы; официальный TEST
  не читался. Результаты exploratory: наборы и длина/бюджет выбирались в
  ходе исследования, поэтому это не подтверждающий тест.
- Размер эффекта скромный в абсолютных числах (40 strong-карточек на 660
  пар), но это кратный рост относительно прежнего метода и первые
  delay-устойчивые strong-карточки.
- Четыре свежих набора дали 22/240 strong у `ranked_cal` против 11/240 у
  `first_fit`; один из них (LargeKitchenAppliances) дал 17/60.
- `ranked_cal` не всегда лучше `first_fit` (Phalanges, SmallKitchen);
  бюджет top-25 по margin — эвристика, требуется проверка других бюджетов.
- Нужна независимая проверка на новых данных и/или официальном
  подтверждающем протоколе (после фиксации метода), а также оценка карточек
  экспертом. Заявлять превосходство над другими XAI-методами пока нельзя.

Артефакты: `artifacts/card_motif_intervals_2026_12_19/`.
