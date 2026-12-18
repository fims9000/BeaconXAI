# ElectricDevices: transport-proxy в ранжировании по дополнительным донорам

Продолжение [абляции селектора](card_audit_ablation_ru.md). Только
официальный TRAIN `ElectricDevices`; официальный TEST не читался.
Exploratory-проверка, не подтверждающая.

Протокол:
[card_proxy_ranking_protocol_2026-12-18.md](../../artifacts/card_proxy_ranking_protocol_2026-12-18.md).
Результаты:
[report.json](../../artifacts/card_proxy_ranking_2026_12_18/report.json).
Скрипт: [run_card_proxy_ranking.py](../../scripts/run_card_proxy_ranking.py).
Валидатор: [validate_card_design_reports.py](../../scripts/validate_card_design_reports.py).

## Постановка

На 60 парах и 915 flip-кандидатах исходной модели `current12:ExtraTrees`
(те же рабочие доноры 0,1 и held-out 2,3) добавлены два дополнительных
TRAIN-донора того же целевого класса: 5-й и 6-й ближайшие к source
(`proxy1`, `proxy2`). Они не входят в рабочие/held-out и используются только
для ранжирования или фильтрации кандидатов; финальные strong-гейты и
held-out transport не меняются. Это даёт селектору 5–6 TRAIN-доноров вместо 4;
стоимость — 1830 дополнительных оконных оценок, в среднем 30,5 на все 60 пар
(65,4 на issued-пару).

## Диагностика proxy

Среди 915 flip-кандидатов:

| Proxy | Прошло proxy | Transport PASS, если proxy PASS | Transport PASS, если proxy FAIL | TP/FP/FN/TN | Strong-кандидатов прошло proxy |
|---|---:|---:|---:|---:|---:|
| `proxy1` (1 донор) | 538 (58,8%) | **68,8%** | 52,0% | 370/168/196/181 | 12/12 |
| `proxy2` (оба донора) | 238 (26,0%) | **76,5%** | 56,7% | 182/56/384/293 | 10/12 |

У proxy есть сигнал: прохождение `proxy2` повышает долю held-out transport
с 56,7% до 76,5%. Но сигнал неполный: 56 ложных проходов и 384 пропуска
transport-кандидатов при пороге «оба донора».

## Селекторы

| Селектор | Selected | `strong_except_delay` / 60 | Strong-пары | Delayed strong / 60 |
|---|---:|---:|---|---:|
| `baseline_first_fit` | 28 | 2 | (20261220,4), (20261222,442) | 0 |
| `baseline_ranked` | 28 | 3 | (20261220,4), (20261221,167), (20261222,442) | 0 |
| `ranked_proxy1_after` | 28 | 3 | те же 3 | 0 |
| `ranked_proxy1_first` | 28 | 3 | те же 3 | 0 |
| `ranked_proxy1_margin` | 28 | 3 | те же 3 | 0 |
| `ranked_proxy2_after` | 28 | 3 | те же 3 | 0 |
| `ranked_proxy2_first` | 28 | 3 | те же 3 | 0 |
| `filtered_proxy1_first_fit` | 20 | 3 | те же 3 | 0 |
| `filtered_proxy1_ranked` | 20 | 3 | те же 3 | 0 |
| `filtered_proxy2_first_fit` | 16 | 2 | (20261221,167), (20261222,442) | 0 |
| `filtered_proxy2_ranked` | 16 | 2 | те же 2 | 0 |

- Все proxy-ранжирования дают ровно **3/60** strong — столько же, сколько
  baseline `ranked`, и те же три пары; изменения касаются только не-strong
  пар (например, transport_failed ↔ non_specific). Прирост 0 п.п. во всех
  парных bootstrap-сравнениях.
- Фильтрация по `proxy1` повышает точность выбора: 3 strong из 20 выбранных
  против 3 из 28 у baseline, но 8 пар уходят в отказ (`refusal_proxy_filter`),
  поэтому по знаменателю 60 прироста нет. `proxy2`-фильтр теряет одну
  strong-пару (остаётся 2/60).
- Oracle по proxy-отфильтрованным кандидатам: `proxy1` — 4/60 (как baseline),
  `proxy2` — 3/60. Оставшаяся oracle-пара baseline (20261219, 436) не
  различается proxy: все её кандидаты проходят `proxy1`, а сильные
  кандидаты в основном проходят и `proxy2`; её held-out transport зависит от
  конкретных held-out доноров, а не от proxy-соседей.

## Вывод

- Transport-proxy по дополнительным донорам **не увеличил** число строгих
  карточек: baseline `ranked` уже выбирает 3 из 4 oracle-пар, а proxy
  меняет только не-strong выбор. Фильтрация proxy полезна для precision
  (3/20 против 3/28), но не для recall/strong-count и стоит потери покрытия.
- Вместе с отрицательными результатами по сетке/сглаживанию/coalescing это
  означает: текущее пространство масок и доноров в основном исчерпано;
  селекторные и proxy-улучшения не поднимают потолок. Следующий шаг — либо
  содержательное выравнивание границ по сигналу/событию, либо внешняя
  проверка/экспертная оценка, а не дальнейший перебор score. Официальный TEST
  не читался.
