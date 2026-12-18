# ElectricDevices: парное сравнение моделей в аудите карточек

Продолжение [абляции селектора, oracle и delay-режимов](card_audit_ablation_ru.md).
Использован только официальный TRAIN `ElectricDevices`; официальный TEST не
читался. Протокол:
[card_audit_model_ablation_protocol_2026-12-18.md](../../artifacts/card_audit_model_ablation_protocol_2026-12-18.md),
поправка о `class_weight`:
[card_audit_model_ablation_amendment_A1_2026-12-18.md](../../artifacts/card_audit_model_ablation_amendment_A1_2026-12-18.md).
Результаты:
[report.json](../../artifacts/card_audit_model_ablation_2026_12_18/report.json),
первый прогон без `class_weight`:
[report_initial_unweighted.json](../../artifacts/card_audit_model_ablation_2026_12_18/report_initial_unweighted.json).
Скрипт: [run_model_ablation_electric.py](../../scripts/run_model_ablation_electric.py),
валидатор: [validate_model_ablation_report.py](../../scripts/validate_model_ablation_report.py).

## Постановка

Те же **60 пар** (`5 split'ов × 12 validation-объектов`), что и в абляции:
те же seed'ы, validation-позиции, запрошенная цель `B` (вторая по вероятности
альтернатива исходной модели `current12:ExtraTrees`) и те же ID рабочих и
held-out target-доноров. Меняется только аудируемая модель.

| Модель | Описание |
|---|---|
| `current12:ExtraTrees` | исходная модель аудита: 12 оконных признаков, 300 деревьев, `class_weight=None` |
| `catch24_extra_trees` | Catch22+mean/std (24 признака), 300 деревьев, `max_features="sqrt"`, `min_samples_leaf=1`, `class_weight="balanced"`, `random_state=20261219`; точно совпадает с моделью в [catch24-проверке](electric_devices_catch24_ru.md) |
| `catch24_extra_trees_unweighted` | те же Catch24-признаки и гиперпараметры, но `class_weight=None`; чувствительность к дисбалансу и сравнение с unweighted baseline |
| `minirocket` | `aeon` `MiniRocketClassifier`, 2000 ядер, 32 максимальные дилатации, `class_weight="balanced"`, `random_state=20261219` |

Для каждой модели проверены все **175 масок** на двух рабочих донорах, затем
все успешные flip-кандидаты прошли полный протокол: held-out transport,
specificity (wrong-class доноры своей модели + random-маски), minimality,
seam/range, noise, три delay-режима. Wrong-class пулы доноров строятся по
предсказаниям соответствующей модели; ранжирование использует только рабочие
данные и отдельные seed'ы контролов (Amendment A1). Если новая модель уже
предсказывает запрошенную `B` в исходной точке, пара помечается
`baseline_already_target`, не считается issued и исключается из strong-счёта
(у всех трёх новых моделей таких пар по 2 из 60). Статусы: issued / refusal /
`baseline_already_target`.

Ограничение дизайна: цель `B` и target-доноры зафиксированы по исходной
модели, поэтому это парное сравнение качества карточек для одного и того же
запроса, а не выбор собственной top-2 альтернативы каждой модели.

## Основные результаты

| Модель | Issued | `first_fit` strong_ex / 60 | / issued | `ranked` strong_ex / 60 | / issued | oracle_ex / 60 | oracle_with_delay / 60 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `current12:ExtraTrees` | 28/60 | 2 (3,3%) | 2/28 (7,1%) | 3 (5,0%) | 3/28 (10,7%) | 4 (6,7%) | 1 (1,7%) |
| `catch24_extra_trees` (balanced) | 24/60 | 2 (3,3%) | 2/24 (8,3%) | 0 (0%) | 0/24 | 2 (3,3%) | 0 |
| `catch24_extra_trees_unweighted` | 23/60 | 1 (1,7%) | 1/23 (4,3%) | 1 (1,7%) | 1/23 (4,3%) | 1 (1,7%) | 0 |
| `minirocket` | 30/60 | 0 | 0/30 | 0 | 0/30 | 0 | 0 |

Статусы: у `catch24_extra_trees` — 24 issued, 34 refusal, 2
`baseline_already_target`; у unweighted — 23/35/2; у MiniRocket — 30/28/2.
У `current12` все 60 пар имеют определённую `B`, поэтому 28 issued и 32 refusal.

Парные bootstrap-разности против `current12` (2000 ресэмплов пар, seed
20261219; exploratory, без поправки на множественные сравнения):

| Модель | Δ issued, п.п. [95% CI] | Δ strong `first_fit` | Δ strong `ranked` | Δ oracle_ex | Δ oracle_with_delay |
|---|---:|---:|---:|---:|---:|
| `catch24` balanced | −6,7 [−21,7; +6,7] | 0,0 [−6,7; +6,7] | −5,0 [−11,7; 0,0] | −3,3 [−10,0; +3,3] | −1,7 [−5,0; 0,0] |
| `catch24` unweighted | −8,3 [−21,7; +5,0] | −1,7 [−8,3; +3,3] | −3,3 [−8,3; 0,0] | −5,0 [−11,7; 0,0] | −1,7 [−5,0; 0,0] |
| `minirocket` | +3,3 [−13,3; +20,0] | −3,3 [−8,3; 0,0] | −5,0 [−11,7; 0,0] | −6,7 [−13,3; −1,7] | −1,7 [−5,0; 0,0] |

## Какие именно пары strong

| Модель | `first_fit` strong-пары (seed, pos; маска) | Oracle-пары |
|---|---|---|
| `current12:ExtraTrees` | (20261220, 4) `[9]`; (20261222, 442) `[0,5]` | (20261219, 436), (20261220, 4), (20261221, 167), (20261222, 442) |
| `catch24` balanced | (20261221, 167) `[0,3,8]`; (20261221, 5) `[0,9]` | (20261221, 167), (20261221, 5) |
| `catch24` unweighted | (20261221, 167) `[0,3,8]` | (20261221, 167) |
| `minirocket` | — | — |

`catch24` balanced сохраняет счёт `first_fit` 2/60, но это **другие пары**:
пересечения с двумя strong-парами `current12` нет. Из oracle-пар исходной
модели сохраняется только (20261221, 167), теряются три и добавляется одна
новая — (20261221, 5); oracle-потолок падает 4/60 → 2/60. У `ranked` на
balanced `catch24` — 0/60, хотя в его двух oracle-парах есть 9 strong-кандидатов.
Причина видна по выбранным маскам: ранжирование по рабочему margin выбирает
`[2,3,8]` (margin 0,037) вместо strong `[0,3,8]` (0,007) и `[8,9]` (0,237)
вместо strong `[0,9]` (0,127); оба выбранных кандидата падают на held-out
transport. Рабочий margin не предсказывает перенос между донорами.

## Кандидаты и oracle по гейтам

| Модель | Issued | Flip-кандидатов | На все 60 | На issued | Transport | Specificity | Minimality | Seam | Noise | Strong_ex | Strong_delay |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `current12` | 28 | 915 | 15,25 | 32,68 | 566 | 52 | 159 | 736 | 378 | 12 | 1 |
| `catch24` balanced | 24 | 1069 | 17,82 | 44,54 | 528 | 36 | 204 | 919 | 181 | 9 | 0 |
| `catch24` unweighted | 23 | 1135 | 18,92 | 49,35 | 533 | 34 | 181 | 956 | 195 | 3 | 0 |
| `minirocket` | 30 | 494 | 8,23 | 16,47 | 227 | 16 | 183 | 339 | 79 | 0 | 0 |

Пороги по отдельным гейтам на issued-парах (есть ли хотя бы один кандидат):

| Модель | Issued | Transport | Specificity | Seam | Noise | Strong_ex | Strong_delay |
|---|---:|---:|---:|---:|---:|---:|---:|
| `current12` | 28 | 19 | 12 | 21 | 14 | 4 | 1 |
| `catch24` balanced | 24 | 16 | 12 | 19 | 8 | 2 | 0 |
| `catch24` unweighted | 23 | 17 | 12 | 19 | 9 | 1 | 0 |
| `minirocket` | 30 | 24 | 7 | 20 | 9 | 0 | 0 |

У `catch24` balanced больше flip-кандидатов (1069 против 915), но меньше
проходящих specificity (36 против 52) и особенно noise (181 против 378):
более точная модель не сделала кандидаты устойчивее к шуму. Именно noise и
specificity остаются главными ограничителями oracle. У MiniRocket много
выданных пар (30/60) и много transport-кандидатов (227), но почти нет
specificity/noise-проходов и ни одного strong-кандидата.

## Delay-режимы

Доли среди issued-пар соответствующей модели; знаменатели разные (28, 24, 23,
30), поэтому сравнивать доли между моделями нужно осторожно.

| Модель | Issued | `first_fit`: неизменная / эквивариантная / `recompute_first_fit` | `ranked`: неизменная / эквивариантная / `recompute_first_fit` |
|---|---:|---:|---:|
| `current12` | 28 | 3,6% / 57,1% / 32,1% | 10,7% / 50,0% / 32,1% |
| `catch24` balanced | 24 | 12,5% / 33,3% / 16,7% | 16,7% / 37,5% / 16,7% |
| `catch24` unweighted | 23 | 21,7% / 39,1% / 34,8% | 34,8% / 39,1% / 34,8% |
| `minirocket` | 30 | 40,0% / 56,7% / 56,7% | 33,3% / 63,3% / 56,7% |

`strong_with_delay` при этом равен 0/60 у всех трёх новых моделей (у
`current12` его даёт только oracle — 1/60). Высокие delay-доли MiniRocket не
означают сильных карточек: ни один его кандидат не проходит specificity/noise.
У `catch24` balanced delay-показатели ниже, чем у `current12` при его issued;
основной вывод прежний: чувствительность к сдвигу нельзя исправить только
выбором модели или ранжированием в текущем пространстве масок.

## Вывод

- Улучшение качества классификатора **не переносится автоматически** на
  выход строгих карточек: `catch24:ExtraTrees` поднял balanced accuracy
  `ExtraTrees` на +8,32 п.п. (5/5 split'ов в отдельной проверке), но в парном
  аудите дал `first_fit` 2/60 (другие пары) и oracle 2/60 против 4/60 у
  `current12`; `ranked` упал 3/60 → 0/60. MiniRocket с 30 issued дал 0/60
  strong. Это отрицательный/уточняющий результат, а не подтверждение пользы
  смены модели.
- Последующие проверки пространства масок и proxy-ранжирования также не
  подняли strict-выход: 12 бинов и taper 4/6 дали 0 strong; coalescing поднял
  issued 28→40, но strong остался 2/3 при oracle 3/60; transport-proxy по
  5–6-му донору предсказывает held-out transport, но все proxy-ранжирования
  дают те же 3/60 strong, а фильтр proxy1 — 3/20 при потере 8 пар
  ([сетка/сглаживание](card_design_ablation_ru.md),
  [proxy](card_proxy_ranking_ru.md)).
- Следовательно, текущее пространство масок/доноров и селектор в основном
  исчерпаны: нужен новый механизм выравнивания границ/событий либо внешняя
  проверка/экспертная оценка, а не дальнейший перебор score. Всё exploratory,
  только официальный TRAIN; официальный TEST не читался.
