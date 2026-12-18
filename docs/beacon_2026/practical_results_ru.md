# Практические результаты BEACON: исполняемые контрфактические карточки

Краткая практическая записка к [статье](article_ru.md) и [реестру исследований](README.md). Здесь собрано то, что человек получает на выходе и как это проверить.

## 1. Что человек получает

Не график важности признаков, а **исполняемую карточку контрфактического вмешательства**. Для пары классов `A→B` она содержит:

- временные интервалы, которые заменяются фрагментами донора класса `B`;
- конкретные train-индексы рабочих и независимых проверочных доноров;
- вероятности классов до и после вмешательства;
- исходы на рабочих донорах (по ним шёл поиск) и на held-out донорах (независимая проверка);
- минимальность: какие интервалы нельзя убрать без потери переключения;
- specificity: донор другого класса и случайные маски того же размера;
- проверки границ: скачки на швах относительно TRAIN q99 и выход значений за диапазон TRAIN;
- устойчивость: шум `0.1σ` (5 seed'ов) и сдвиг на 10 % длины с заполнением края;
- средние изменения по каналам в исходных единицах;
- число оценок окон модели;
- итоговый вердикт: можно ли считать карточку устойчивой, или она показывает неспецифичную/непереносимую чувствительность.

Карточка сохраняется в трёх видах: `card.md` (читаемый отчёт), `card.json` (машиночитаемые поля) и `card_overview.png` (сигнал, интервалы, донор и вероятности до/после). Скрипт `scripts/replay_counterfactual_card.py` заново строит модель и проверяет утверждения карточки как PASS/FAIL.

## 2. Проверенные примеры

### Epilepsy (демонстрация, исторический набор; только TRAIN)

- Переход `epilepsy→sawing`, маска `[0,20)`, `[20,41)`, `[123,144)`.
- Рабочие доноры переключают модель, held-out — нет.
- Минимальность и negative controls на рабочих донорах пройдены; шум и задержка ломают переключение.
- Это демонстрация формата, а не fresh holdout.

### Cricket (свежий многоканальный набор; только TRAIN, 108 окон, 6 каналов, 12 классов)

Validation accuracy модели ExtraTrees на `current12` = 1.000 (набор насыщен). Собраны три карточки:

| Карточка | Переход | Маска | Рабочие / held-out | Итог |
|---|---|---|---|---|
| `full_verified` | `3.0→7.0` | `[598,718)` | 2/2, 2/2 | transport PASS; random masks 0/10; noise 1.0; delay FAIL; seam q99 выше TRAIN |
| `transport_failed` | `1.0→9.0` | `[0,119)`, `[239,359)` | 2/2, 1/2 | transport FAIL; random masks 1/10; noise 0.0; delay FAIL |
| `refusal` | `1.0→12.0` | — | — | 0/175 масок не переключили рабочих доноров |

Пакет: [counterfactual_card_pack_2026_12_18/README.md](../../artifacts/counterfactual_card_pack_2026_12_18/README.md).

### ElectricDevices (трудный и крупный набор; только TRAIN, 8926 окон, 7 классов, длина 96)

Модель `current12:ExtraTrees`: accuracy 0.840, balanced accuracy 0.785. Карточки содержательнее, потому что качество не насыщено:

| Карточка | Переход | Маска | Рабочие / held-out | Проверки и вердикт |
|---|---|---|---|---|
| `full_verified` | `1→5` | `[28,38)` | 2/2, 2/2 | minimality PASS, random 0/10, noise 1.0, seam PASS, но wrong-class donor тоже переключает → **specificity FAIL**; delay FAIL; не считать классово-специфичным правилом |
| `transport_failed` | `1→4` | `[9,19)` | 2/2, 1/2 | wrong-class не переключает, но random masks переключают 7/9; transport FAIL; delay FAIL |
| `refusal` | `1→6` | — | — | 0/175 масок; лучшее p целевого класса 0.207/0.277; объяснение не выдумывается |

Пакет: [counterfactual_card_pack_electric_devices_2026_12_18/README.md](../../artifacts/counterfactual_card_pack_electric_devices_2026_12_18/README.md).

### JapaneseVowels_eq (свежий многоканальный набор; только TRAIN, 270 окон, 12 LPC-каналов, длина 25, 9 классов)

Validation accuracy модели ExtraTrees на `current12` = 0.975; это не насыщенные 1.0. Собраны три карточки, все replay PASS:

| Карточка | Переход | Маска | Рабочие / held-out | Проверки и вердикт |
|---|---|---|---|---|
| `full_verified` | `8→1` | `[22,25)` | 2/2, 2/2 | minimality PASS, random 0/10, noise 1.0; но wrong-class donor тоже переключает → specificity FAIL; seam q99 FAIL; delay FAIL |
| `transport_failed` | `8→4` | `[22,25)` | 2/2, 1/2 | wrong-class PASS, random 0/10, noise 1.0, delay PASS; held-out transport FAIL; seam q99 FAIL |
| `refusal` | `1→6` | — | — | 0/175 масок; лучшее p целевого класса 0.130/0.097; объяснение не выдумывается |

Пакет: [counterfactual_card_pack_japanese_vowels_2026_12_18/README.md](../../artifacts/counterfactual_card_pack_japanese_vowels_2026_12_18/README.md).

Все карточки обоих пакетов проходят replay (`PASS`). Официальный TEST не читался.

## 2.1. Распределённый аудит карточек

Первый шаг от отдельных примеров к метрике: 180 пар `A→B` (3 набора × 5 split'ов TRAIN × 12 validation-объектов) по протоколу
[counterfactual_card_audit_protocol_2026-12-18.md](../../artifacts/counterfactual_card_audit_protocol_2026-12-18.md). Подробный отчёт — в [card_audit_benchmark_ru.md](card_audit_benchmark_ru.md).

| Набор | Пар | Issued | Refusal | Transport failed | Non-specific | Seam inadmissible | `strong_except_delay` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cricket | 60 | 45 | 15 | 22 | 9 | 13 | 0 |
| JapaneseVowels_eq | 60 | 15 | 45 | 5 | 7 | 3 | 0 |
| ElectricDevices | 60 | 28 | 32 | 15 | 9 | 0 | 2 |
| Всего | 180 | 88 | 92 | 42 | 25 | 16 | 2 |

`strong_except_delay` = issued + transport + minimality + specificity + seam/range + noise; delay в него не входит. `strong_with_delay` (дополнительно неизменная маска после сдвига 10%) = **0/180**. По воронке: issued 88/180, transport 46/88, minimality 46/46, specificity 21/46, seam/range 5/21, noise 2/5, `strong_except_delay` 2/180 (2/88); среди issued delay PASS 5/88 = 5.7%.

### 2.2. Абляция селектора, oracle и delay-режимы (ElectricDevices, 60 пар)

[Протокол](../../artifacts/card_audit_ablation_protocol_2026-12-18.md), [результаты](../../artifacts/card_audit_ablation_2026_12_18/report.json), [отчёт](card_audit_ablation_ru.md). Для всех 175 масок сохранены метрики кандидатов:

| Выбор | Issued | `strong_except_delay` / все пары | / issued | `strong_with_delay` |
|---|---:|---:|---:|---:|
| `first_fit` | 28/60 | 2/60 (3.3%) | 2/28 (7.1%) | 0/60 |
| `ranked` (только рабочие доноры) | 28/60 | 3/60 (5.0%) | 3/28 (10.7%) | 0/60 |
| `oracle_except_delay` | 28/60 | 4/60 (6.7%) | 4/28 (14.3%) | — |
| `oracle_with_delay` | 28/60 | — | — | 1/60 (1.7%) |

Delay-режимы среди 28 выданных пар: неподвижная маска 3.6% (`first_fit`) / 10.7% (`ranked`); маска+сигнал сдвинуты вместе **57.1% / 50.0%**; `recompute_first_fit` 32.1% в обоих случаях (пересчёт не зависит от селектора). Первый прогон абляции дал `first_fit` 1/60 из-за других seed'ов random/noise-контролов; после выравнивания с аудитом он воспроизводит старые 2/60; `ranked` использует отдельные seed'ы от финального аудита (Amendment A1).

### 2.3. Парное сравнение моделей на тех же 60 парах

[Протокол](../../artifacts/card_audit_model_ablation_protocol_2026-12-18.md), [поправка A1](../../artifacts/card_audit_model_ablation_amendment_A1_2026-12-18.md), [результаты](../../artifacts/card_audit_model_ablation_2026_12_18/report.json), [отчёт](card_audit_model_ablation_ru.md). Цель `B`, split'ы и ID target-доноров зафиксированы по `current12`; при уже предсказанной `B` пара помечается `baseline_already_target` (по 2 у новых моделей).

| Модель | Issued | `first_fit` strong_ex / 60 | `ranked` strong_ex / 60 | oracle_ex / 60 | oracle_with_delay / 60 |
|---|---:|---:|---:|---:|---:|
| `current12:ExtraTrees` | 28 | 2 (7.1% issued) | 3 (10.7%) | 4 (6.7%) | 1 (1.7%) |
| `catch24:ExtraTrees` (balanced) | 24 | 2 (8.3%) | 0 | 2 (3.3%) | 0 |
| `catch24` unweighted (чувствительность) | 23 | 1 (4.3%) | 1 (4.3%) | 1 (1.7%) | 0 |
| `minirocket` | 30 | 0 | 0 | 0 | 0 |

`catch24` balanced сохраняет счёт `first_fit` 2/60, но это другие пары (пересечения с двумя strong-парами `current12` нет), а oracle падает 4/60 → 2/60. `minirocket` чаще выдаёт пару (30/60), но ни один кандидат не проходит specificity/noise. Все три новые модели дают `strong_with_delay` 0/60. Улучшение balanced accuracy не переносится на выход строгих карточек.

### 2.4. Сетка масок, сглаживание, coalescing и transport-proxy (ElectricDevices, 60 пар)

[Сетка/сглаживание и coalescing](card_design_ablation_ru.md), [transport-proxy](card_proxy_ranking_ru.md). Только TRAIN, те же 60 пар и модель `current12`:

| Вариант | Issued | `first_fit` strong / 60 | `ranked` strong / 60 | oracle_ex / 60 | oracle_with_delay / 60 |
|---|---:|---:|---:|---:|---:|
| baseline (10 бинов, 175 масок, taper 2) | 28 | 2 | 3 | 4 | 1 |
| taper 4 / taper 6 | 21 / 17 | 0 / 0 | 0 / 0 | 1 / 1 | 0 / 0 |
| 12 бинов, 3 бина (298 масок) | 25 | 0 | 0 | 0 | 0 |
| 12 бинов, 4 бина (793 маски) | 27 | 0 | 0 | 0 | 0 |
| coalesced `t2` (склейка соседних бинов) | **40** | 2 | 3 | 3 | 1 |
| coalesced `t4` | 36 | 2 | 1 | 3 | 0 |
| `ranked` + proxy1/proxy2 (5–6-й донор) | 28 | — | 3 | — | 0 |
| `filtered_proxy1` first_fit/ranked | 20 | 3 / 3 | — | — | 0 |
| `filtered_proxy2` first_fit/ranked | 16 | 2 / 2 | — | — | 0 |

Дробление сетки и широкий taper не дали ни одной strong-карточки; coalescing `t2` повышает issued на +20,0 п.п. [8,3; 31,7], но strong не растёт; proxy предсказывает held-out transport (68,8% у proxy1 и 76,5% у proxy2 против 52,0–56,7% при fail), однако ранжирование выбирает те же 3 strong-пары, а фильтр proxy1 даёт 3 strong из 20 ценой 8 отказов. Все `strong_with_delay` = 0/60.

### 2.5. Выравнивание границ выбранных масок (первый exploratory положительный сигнал)

[Протокол](../../artifacts/card_boundary_refinement_protocol_2026-12-18.md), [поправка A1](../../artifacts/card_boundary_refinement_amendment_A1_2026-12-19.md), [основной отчёт](../../artifacts/card_boundary_refinement_2026_12_18/report.json), [репликация](../../artifacts/card_boundary_replication_2026_12_19/report.json), [подробный отчёт](card_boundary_refinement_ru.md). Локально сдвигаются начало/конец одного интервала выбранной маски на −2…+2 отсчёта; всё остальное (модель, доноры, гейты, baseline k-bin random-контроли) фиксировано.

| Split'ы | `original_ranked` strong / 60 | `refined_ranked` strong / 60 | Δ [95% CI] | `refined_first_fit` | local oracle |
|---|---:|---:|---:|---:|---:|
| основные (`20261219…23`, 28 issued) | 3 | **4** | +1,7 п.п. [0,0; +5,0], gained 1 / lost 0 | 1 | 5 |
| новые внутренние (`20261224…28`, 32 issued) | 1 | **3** | +3,3 п.п. [0,0; +8,3], gained 2 / lost 0 | 0 | 4 |
| суммарно 10 split'ов (120 пар) | 4 | **7** | +2,5 п.п. без формального CI | 1 | 9 |

`refined_ranked` не потерял ни одной strong-пары и добавил 3: (20261222,700), (20261226,2), (20261228,156). В первых двух случаях подрезка/расширение границ убирает non-specificity или not-minimal; в третьем сохраняется исходная сильная карточка. `refined_first_fit` (самая короткая маска) стабильно хуже: чрезмерное сжатие ломает transport. Все `strong_with_delay` = 0/60; при interval-контроле специфичности прирост исчезает (2/60 vs 2/60), поэтому результат остаётся exploratory и требует внешней проверки. Официальный TEST не читался.

### 2.6. Dual-control и внешние TRAIN-наборы

[Протоколы и отчёты](card_boundary_external_ru.md). При требовании обоих контролей специфичности на ElectricDevices прирост исчезает: `original_ranked` 2/60 vs `refined_ranked` 2/60. Внешние свежие TRAIN-наборы:

| Набор | Issued | Baseline oracle | Local oracle robust | Primary robust orig→refined robust | Secondary bin orig→refined bin |
|---|---:|---:|---:|---:|---:|
| OSULeaf | 28/60 | 0 | 0 | 0→0 | 0→0 |
| PPAG | 24/60 | 0 | 0 | 0→0 | 0→0 |
| PhalangesOutlinesCorrect | 32/60 | 3 | 6 | **2→2** (gained1/lost1) | **2→3** (gained1/lost0) |

OSULeaf и PPAG не имели strong-кандидатов (нет headroom); на Phalanges primary robust-endpoint **не подтвердил** улучшение, хотя локальный oracle вырос 3→6 и secondary bin-селектор дал 2→3. `strong_with_delay` = 0/60 на всех внешних наборах. Итог: boundary refinement — exploratory-инструмент с контроль-зависимым сигналом, не подтверждённое улучшение; TEST не читался.

### 2.7. Стабилизированный контроль (30 random-масок)

[Протокол](../../artifacts/card_boundary_stabilized_protocol_2026-12-19.md), [отчёт](card_boundary_stabilized_ru.md). При увеличении пула random-контролей с 10 до 30 (два семейства: bin и interval) primary endpoint `refined_ranked_interval30` vs `original_ranked`:

| Набор | original_ranked | refined_ranked_interval30 | Δ |
|---|---:|---:|---:|
| ElectricDevices main | 2 | 1 | −1 |
| ElectricDevices replication | 1 | 0 | −1 |
| PhalangesOutlinesCorrect | 1 | 2 | +1 |
| **Всего 180 пар** | **4** | **3** | **−1** |

Число strong-кандидатов в локальном пуле main упало с 78 (10-draw bin) до 4 (30-draw bin): прежний положительный сигнал был артефактом малого контрольного пула. `strong_with_delay` = 0 везде. Финальный вывод: boundary refinement не подтверждён; для будущих проверок нужен заранее зафиксированный больший пул random-контролей.

### 2.8. Поиск нового метода: prototype donor, линейные модели, калиброванная специфичность

[Подробный отчёт](card_new_methods_ru.md). Вместо косметики масок проверены три новых направления:

- **Prototype-donor (mean K=10):** issued 28→29, flip-кандидатов 915→1292, transport 566→917, но specificity interval30 падает 21→3, minimality 159→169, noise 374; strong 2→0 у обоих селекторов и oracle. Отрицательно.
- **LogisticRegression:** `current12:LR` (BA 0.602) — 21 issued, 0 strong везде; `catch24:LR` (BA 0.738) — 18 issued, 0 из 664 кандидатов проходят interval30 specificity, 0 strong. Отрицательно.
- **Калиброванная специфичность (N=100, random flip rate ≤0.10):** `first_fit`/`ranked_cal`/oracle:

| Набор | `first_fit` | `ranked_cal` | oracle | zero-tolerance 100 |
|---|---:|---:|---:|---:|
| ElectricDevices main | 1 | **2** | 3 | 0 |
| ElectricDevices replication | 1 | **1** | 1 | 0 |
| PhalangesOutlinesCorrect | 2 | **2** | 3 | 0 |
| ProximalPhalanxOutlineCorrect (fresh) | 0 | **0** | 0 | 0 |
| RefrigerationDevices (fresh) | 1 | **1** | 1 | 0 |
| **Всего 300 пар** | **5** | **6** | **8** | **0** |

Калиброванная specificity — частично положительный и статистически более адекватный результат: 6/300 strong у `ranked_cal`, 8/300 oracle против 0/300 у zero-tolerance; на свежих наборах 1/120. Порог 0.10 зафиксирован заранее; чувствительность: 0.05→4/300, 0.10→6/300, 0.15→9/300, 0.20→10/300, 0.30→11/300 у `ranked_cal` (first_fit: 3/5/6/6/6). Эффект мал, `strong_with_delay` = 0/300, требуется независимая проверка на новых данных. Дополнительно проверены local-multiscale ExtraTrees (2/180 strong_ex, 1/180 strong_with_delay — не реплицировался) и raw-timepoint ExtraTrees (2/60 main, delay 0) — слабые/нейтральные результаты. Официальный TEST не читался.

### 2.9. Motif-interval карточки — положительный сдвиг

[Протокол](../../artifacts/card_motif_intervals_protocol_2026-12-19.md), [репликация](../../artifacts/card_motif_intervals_replication_protocol_2026-12-19.md), [внешняя проверка](../../artifacts/card_motif_intervals_external_protocol_2026-12-19.md), [подробный отчёт](card_motif_intervals_ru.md). Одиночные непрерывные интервалы на уровне отсчётов длин 5/7/9/12/16/20/24; все проверяются на рабочих донорах, top-25 по margin проходят полный аудит с калиброванной specificity N=100 rate ≤0.10.

| Набор (60 пар) | Issued | `first_fit` strong | `ranked_cal` strong | Oracle | `ranked_cal` strong_with_delay |
|---|---:|---:|---:|---:|---:|
| ElectricDevices main | 35 | 0 | **8** | 8 | **1** |
| ElectricDevices replication | 43 | 1 | **2** | 4 | 0 |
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

На 5 общих наборах (300 пар) motif-метод дал **17/300** strong у `ranked_cal` против **6/300** у прежнего калиброванного bin-метода (oracle 22/300 против 8/300). Четыре свежих набора дали 22/240 против 11/240 у `first_fit`, LargeKitchenAppliances — 17/60. Впервые появились delay-устойчивые strong-карточки: **6/660** против 0/300 ранее. Порог 0.05/0.10/0.15/0.20 даёт 32/40/42/43. Ограничения: только TRAIN, exploratory; `ranked_cal` не всегда лучше `first_fit` (Phalanges 3 против 4); OSULeaf и SemgHandMovementCh2 0 у селекторов; нужна независимая проверка и экспертная оценка. Официальный TEST не читался.

### 2.10. Graded verification и selective audit

[Протокол](../../artifacts/card_graded_selective_protocol_2026-12-19.md), [отчёт](../../artifacts/card_graded_selective_2026_12_19/report.json), [подробно](card_graded_selective_ru.md). Вместо одного бинарного strong введены уровни L0–L5 и отказ от выдачи по рабочему confidence `W`. Pair-matched сравнение на 660 парах:

| Метрика | Motif `ranked_cal` | Bin-baseline `ranked_cal` | Разность |
|---|---:|---:|---:|
| Уровни L0/L1/L2/L3 | 354/165/68/33 | 318/194/107/19 | — |
| L4 strong_except_delay | 34 | 21 | +13 |
| L5 strong_with_delay | 6 | 1 | +5 |
| **Всего L4+** | **40/660 (6,06%)** | **22/660 (3,33%)** | **+2,73 п.п., CI [0,91; 4,55], McNemar p=0,0051** |
| Средний уровень | 0,858 | 0,839 | +0,018 (CI [−0,068; 0,102]) |

Selective policy: при `W=1` motif выдаёт 47,6% precision L4+ при coverage 12,7% (recall 6,1%) против 38,6% precision при 6,7% coverage (recall 2,6%) у baseline; average precision 0,476 против 0,321. У `first_fit` motif хуже (17 vs 21), поэтому селектор критичен. Это exploratory TRAIN-результат с парным статтестом и risk-coverage; официальный TEST не читался, нужна внешняя проверка.

## 3. Улучшение на трудном наборе

На `ElectricDevices` проверены фиксированные признаки на пяти стратифицированных 70/30 split'ах официального TRAIN (`seed=20261219…20261223`), post-hoc exploratory:

| Признаки: модель | Balanced accuracy, mean ± sd |
|---|---:|
| `current12:ExtraTrees` | 0.768 ± 0.008 |
| `catch24:ExtraTrees` | **0.851 ± 0.007** |
| `current12:LogisticRegression` | 0.602 ± 0.006 |
| `catch24:LogisticRegression` | **0.738 ± 0.007** |
| `local_multiscale:ExtraTrees` | 0.764 ± 0.005 |
| `local_multiscale:LogisticRegression` | 0.719 ± 0.004 |

- `catch24:ET` vs `current12:ET`: **+8.32 п.п.**, 5/5 split'ов.
- `catch24:LR` vs `current12:LR`: **+13.56 п.п.**, 5/5 split'ов.
- `local_multiscale` прироста не дал (−0.38 п.п.).

Это улучшение признакового baseline на внутренней validation, а не подтверждённое преимущество интерпретируемой модели правил и не официальный TEST.

## 4. Как этим пользоваться

1. Взять обученную модель и официальный TRAIN/validation (без TEST).
2. Запустить сборку карточек:
   ```bash
   python -u scripts/build_counterfactual_card_pack.py \
     --dataset electric_devices \
     --out artifacts/counterfactual_card_pack_electric_devices_2026_12_18 \
     --aeon-cache /tmp/opencode/aeon_cache
   ```
3. Открыть `cards/*/card.md` и `card_overview.png`; проверить replay:
   ```bash
   python scripts/replay_counterfactual_card.py \
     artifacts/counterfactual_card_pack_electric_devices_2026_12_18/cards/full_verified/card.json \
     --aeon-cache /tmp/opencode/aeon_cache
   ```
4. Использовать карточку для решения: является ли чувствительность модели специфичной, переносимой, устойчивой; нужна ли ручная проверка, переобучение или ограничение применения.

## 5. Ограничения

- Карточки — audit-артефакты; они не меняют предсказание модели и не доказывают причинность или физическую допустимость.
- На ElectricDevices и Cricket не было реальной оценки экспертом; выводы о полезности для человека пока не проверены.
- Прямого сравнения с SHAP/LIME/другими контрфактическими методами на равном бюджете нет.
- `catch24`-улучшение post-hoc и не проверено на официальном TEST; оно также не повысило число строгих карточек (oracle 2/60 против 4/60 у `current12`).
- Стабилизированный контроль с 30 random-масками убрал эффект boundary refinement: 4→3 из 180 пар, strong-кандидатов 78→4 в main.
- Поиск новых методов: prototype-donor и LogisticRegression дали 0 strong; калиброванная specificity (random flip rate ≤0.10, N=100) даёт 6/300 strong у `ranked_cal`, 8/300 oracle против 0/300 у zero-tolerance (на свежих наборах 1/120), но эффект мал, зависит от порога и требует независимой проверки.
- Адаптация под сдвиг не строилась; `strong_with_delay` = 0/60 на внешних наборах, в стабилизированном аудите и в калиброванном методе (0/300).
