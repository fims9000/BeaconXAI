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

## Результаты (все 7 TRAIN-наборов, 60 пар каждый)

| Набор | Issued | `first_fit` strong_ex | `ranked_cal` strong_ex | Oracle | `ranked_cal` strong_with_delay |
|---|---:|---:|---:|---:|---:|
| ElectricDevices main (`19…23`) | 35 | 0 | **8** | 8 | **1** |
| ElectricDevices replication (`24…28`) | 43 | 1 | **2** | 4 | 0 |
| PhalangesOutlinesCorrect | 29 | 4 | **3** | 5 | 0 |
| ProximalPhalanxOutlineCorrect | 9 | 0 | **1** | 1 | **1** |
| RefrigerationDevices | 21 | 1 | **3** | 4 | **1** |
| OSULeaf | 37 | 0 | **0** | 0 | 0 |
| ProximalPhalanxOutlineAgeGroup | 24 | 0 | **1** | 1 | **1** |
| **Всего 420 пар** | **198** | **6** | **18** | **23** | **4** |

Сравнение с прежним лучшим калиброванным методом (`current12` на 175
биновых масках) на первых пяти наборах (300 пар):

| Метод | `ranked_cal` strong_ex | `first_fit` strong_ex | Oracle |
|---|---:|---:|---:|
| `current12` bin masks (calibrated) | 6/300 | 5/300 | 8/300 |
| **Motif intervals (calibrated)** | **17/300** | **6/300** | **22/300** |

Ключевые наблюдения:

- **Впервые получен крупный положительный сдвиг:** 18/420 strong_ex у
  `ranked_cal` (4,3%) против 6/300 (2,0%) у прежнего метода на общих пяти
  наборах; oracle 23/420. На ElectricDevices main — 8/60 против 2/60 у
  калиброванного baseline и 0/60 у `first_fit` на мотив-интервалах.
- **Появились delay-устойчивые карточки:** `strong_with_delay` = 4/420
  (ElectricDevices main, PPOC, RefrigerationDevices, PPAG по 1), тогда как
  у всех прежних селекторов было 0/300. Это первый реальный прогресс по
  delay-ограничению; всё ещё редко (1% пар).
- Метод особенно выигрывает на длинах 9–24 отсчёта: сильные карточки
  в main имеют маски вроде `[85,94)`, `[50,62)`, `[70,94)`, `[76,96)`.
- OSULeaf снова 0 strong из-за seam/noise (71/835 seam pass, 100/835 noise);
  это ограничение самого набора/оператора, не специфичности.
- `first_fit` на Phalanges обходит `ranked_cal` (4 против 3), поэтому
  селектор не универсально оптимален; `ranked_cal` лучше в 5 из 7 наборов,
  равен/хуже в двух.

## Ограничения и статус

- Всё только официальный TRAIN, внутренние 70/30 split'ы; официальный TEST
  не читался. Результаты exploratory: наборы и длина/бюджет выбирались в
  ходе исследования, поэтому это не подтверждающий тест.
- Размер эффекта скромный в абсолютных числах (18 strong-карточек на 420
  пар), но это кратный рост относительно прежнего метода и первые
  delay-устойчивые strong-карточки.
- `ranked_cal` не всегда лучше `first_fit` (Phalanges); бюджет top-25 по
  margin — эвристика, требует проверки на других бюджетах/порогах.
- Нужна независимая проверка на свежих данных и/или официальном
  подтверждающем протоколе (после фиксации метода), а также оценка карточек
  экспертом. Заявлять превосходство над другими XAI-методами пока нельзя.

Артефакты: `artifacts/card_motif_intervals_2026_12_19/`.
