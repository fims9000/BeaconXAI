# Стабилизированный контроль специфичности: boundary refinement не подтверждается

Продолжение [card_boundary_refinement_ru.md](card_boundary_refinement_ru.md)
и [card_boundary_external_ru.md](card_boundary_external_ru.md). Только
официальные TRAIN-массивы; официальный TEST не читался. Post-hoc
exploratory re-audit, не подтверждающий тест.

## Зачем

Положительный сигнал boundary refinement на ElectricDevices (4/60 vs 3/60 и
3/60 vs 1/60) был получен при **10 случайных масках** в контроле
специфичности и зависел от семейства контроля (bin vs interval): при
dual-control он исчезал (2 vs 2), а внешние наборы дали смешанный результат.
10 случайных масок — шумная оценка: кандидат с небольшой вероятностью
случайного переключения часто проходит такой контроль по удаче.

Протокол:
[card_boundary_stabilized_protocol_2026-12-19.md](../../artifacts/card_boundary_stabilized_protocol_2026-12-19.md).
Скрипт: [run_card_boundary_stabilized.py](../../scripts/run_card_boundary_stabilized.py).
Валидатор: [validate_card_design_reports.py](../../scripts/validate_card_design_reports.py).

## Метод

Сохранённые локальные пулы кандидатов для:
1. ElectricDevices main (`seeds=20261219…23`);
2. ElectricDevices replication (`seeds=20261224…28`);
3. PhalangesOutlinesCorrect (`seeds=20261239…43`)

пере-аудированы с **30 случайными масками** вместо 10 (те же seed'ы RNG,
первые 10 вложены в прежние контроли) для двух семейств одновременно:
bin (k случайных бинов из 10-биновой сетки) и interval (случайные
непересекающиеся интервалы с сохранением числа и точных длин). Остальные
гейты (transport, minimality, seam, noise, wrong-class, delay) взяты из
исходных отчётов; модель, split'ы и рабочие доноры восстановлены и
проверены. OSULeaf и PPAG не пере-аудировались: их локальный oracle был 0
при обоих 10-draw контролях, а прохождение 30-draw вложено в первые 10.

Селекторы: `original_first_fit`, `original_ranked`, `refined_first_fit`,
`refined_ranked_bin30`, `refined_ranked_interval30`,
`refined_ranked_dual30` (рабочий ключ с соответствующей specificity
ранжирования), локальные oracle. **Primary endpoint (заранее задан):**
`refined_ranked_interval30` vs `original_ranked` на `strong_interval30`.

## Результаты

### ElectricDevices main (60 пар, 28 issued)

| Endpoint | original_ranked | refined_ranked_interval30 (primary) | refined_ranked_bin30 | refined_ranked_dual30 | local oracle |
|---|---:|---:|---:|---:|---:|
| `strong_bin30` | 1 | 0 | 1 | 0 | 2 |
| `strong_interval30` (primary) | **2** | **1** | 1 | 1 | 2 |
| `strong_dual30` | 1 | 0 | 1 | 0 | 1 |

Primary: **2→1**, gained 0 / lost 1 (пара \((20261221,167)\)), Δ −1,7 п.п.
[−5,0; 0,0]. `strong_with_delay` = 0 у всех селекторов и oracle.

### ElectricDevices replication (60 пар, 32 issued)

| Endpoint | original_ranked | refined_ranked_interval30 (primary) | refined_ranked_bin30 | refined_ranked_dual30 | local oracle |
|---|---:|---:|---:|---:|---:|
| `strong_bin30` | 1 | 1 | 2 | 1 | 2 |
| `strong_interval30` (primary) | **1** | **0** | 1 | 0 | 2 |
| `strong_dual30` | 1 | 0 | 1 | 0 | 2 |

Primary: **1→0**, lost 1. `strong_with_delay` = 0 везде.

### PhalangesOutlinesCorrect (60 пар, 32 issued)

| Endpoint | original_ranked | refined_ranked_interval30 (primary) | refined_ranked_bin30 | refined_ranked_dual30 | local oracle |
|---|---:|---:|---:|---:|---:|
| `strong_bin30` | 2 | 2 | 2 | 3 | 5 |
| `strong_interval30` (primary) | **1** | **2** | 1 | 1 | 3 |
| `strong_dual30` | 1 | 1 | 1 | 1 | 2 |

Primary: **1→2**, gained 1 (пара \((20261242,0)\)), lost 0, Δ +1,7 п.п.
[0,0; +5,0]. `strong_with_delay` = 0 везде.

### Сводно по primary endpoint (interval30)

| Набор | original_ranked | refined_ranked_interval30 | Δ |
|---|---:|---:|---:|
| ElectricDevices main | 2 | 1 | −1 |
| ElectricDevices replication | 1 | 0 | −1 |
| PhalangesOutlinesCorrect | 1 | 2 | +1 |
| **Всего 180 пар** | **4** | **3** | **−1** |

## Вывод

- При стабилизированном контроле (30 случайных масок) прежний
  положительный сигнал boundary refinement на ElectricDevices **не
  воспроизводится**: primary endpoint ухудшается на обоих наборах внутренних
  split'ов (2→1 и 1→0); единственный плюс — +1 на Phalanges, что не
  компенсирует два минуса (суммарно 4→3 из 180).
- Число strong-кандидатов резко падает при увеличении пула random-масок:
  например, в локальном пуле main ElectricDevices `strong_bin10=78`
  кандидатов против `strong_bin30=4`. Это прямо показывает, что ранее
  найденные «сильные» кандидаты часто проходили 10-draw контроль случайно;
  положительный сигнал был артефактом малого контрольного пула/RNG.
- `strong_with_delay` остаётся **0** во всех наборах, эндпоинтах и
  селекторах.
- Итоговая честная позиция: boundary refinement не является подтверждённым
  улучшением; строгий `strong`-критерий с малым числом random-контролей
  нестабилен. Для будущих работ нужно заранее фиксировать больший пул
  случайных контролей (или аналитический/точный контроль) и не использовать
  результаты 10-draw как свидетельство пользы метода. Официальный TEST не
  читался.
