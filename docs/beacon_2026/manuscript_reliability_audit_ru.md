# Проверяемые контрфактические карточки для временных рядов: протокол верификации, selective risk/coverage и опыт честной репликации

**Черновик рукописи (обновлён 23 Dec 2026).** Все числа ниже взяты из
сохранённых артефактов; clean TEST-серия 22 Dec (DPAG, PowerCons,
ProximalPhalanxTW, MiddlePhalanxTW, FloodModeling1_disc,
FloodModeling3_disc, AsphaltRegularityUni, FloodModeling2_disc) открывалась
по отдельным замороженным протоколам и все эти TEST сожжены. Практические рекомендации и чек-листы
вынесены в [practitioner_guide_ru.md](practitioner_guide_ru.md). См. сводный
отчёт [audit_benchmark_ru.md](audit_benchmark_ru.md) и
`artifacts/audit_benchmark_2026_12_19/`.

## Аннотация

Объяснения чёрных моделей временных рядов в виде карт важности (SHAP, LIME,
TimeSHAP, saliency) полезны для исследования, но не являются проверяемыми
рецептами вмешательства: они не говорят, какие реальные фрагменты данных
заменить и сохранится ли эффект на новых донорах. Мы рассматриваем
контрфактические объяснения как **исполняемые карточки** — набор временных
интервалов и фрагментов TRAIN-доноров другого класса — и исследуем не
столько генерацию переключения, сколько **надёжность и выборочную выдачу**
таких карточек. Предлагаем donor-isolated протокол (банк доноров отделён от
обучения модели), многоступенчатую верификацию (held-out transport,
калиброванная specificity по случайным интервалам, seam/range, шум, сдвиг),
градуированные уровни L0–L5, replay и selective-политику. На исходных десяти
замороженных leak-free one-shot TEST-протоколах получены четыре формально
прошедших оба point-критерия результата; три дополнительных внешних протокола (MIT-BIH Arrhythmia: L3+ 9/80 = 11.25%,
selective 5/20 = 25.0%; Apnea-ECG: L3+ 7/60 = 11.67%, selective 3/15 = 20.0%;
UCI 287: L3+ 42/200 = 21.0%, selective 20/50 = 40.0%) провалили оба критерия,
поэтому с их учётом оба критерия прошли 4 из 13 завершённых протоколов: MPAG (L3+ 48.3%, selective 90.5%
при coverage 35%; Wilson lower selective 71.1% <80%, accuracy 0.50) с
SC-core isotonic политикой, MiddlePhalanxTW (L3+ 64.8%, H4 top-25% 32/32 =
100% при coverage 25%, Wilson lower 89.3%, accuracy 0.50) с H4
`decomp_T_W` политикой, FloodModeling1_disc (L3+ 60.0%, SC6 top-25%
19/20 = 95.0% при coverage 25%, Wilson lower 76.4%, accuracy 0.925) и
FloodModeling3_disc (L3+ 47.5%, SC6 top-25% 19/20 = 95.0%, accuracy 0.9125) с
gate-conditioned SC6 политикой; ещё девять протоколов отрицательны (включая внешние MIT-BIH, Apnea-ECG и UCI 287) (включая
AsphaltRegularityUni/PV4: L3+ 33.8%, PV4 top-25% 12/20 = 60.0%; и
FloodModeling2_disc/SC6: оба критерия FAIL, L3+ 21.8%, SC6 11/14 = 78.6%): SyntheticControl (L3+ 50.0%, W=1 precision 67.4%),
Computers с multi-donor consensus k=4 (L3+ 68.3%, frozen SC6 top-25%
73.3%; baseline k=2 имел SC6 86.7% и L5+ 30.0% против 13.3%), DPAG (L3+
45.5%, H1 top-25% 11/14 = 78.6%) и PowerCons (L3+ 56.7%, short-mask
top-25% 22/30 = 73.3%); ProximalPhalanxTW TEST аварийно остановлен до
оценки (class0=2 окна <5). Попытка внешней репликации замороженного
selective-рецепта на четырёх других unburned-датасетах дала **0/24**
прошедших gate блоков. На 42 чистых development-блоках точность модели не
имеет положительной связи с контрфактической валидностью (accuracy vs L4+:
Spearman −0.27, Pearson −0.57; включая clean TEST, n=57: −0.14 и −0.23).
Сравнение при одинаковом лимите 5000 окон на кейс (но не равных
фактических вызовах: в среднем 599–915 у прокси против 2654 у legacy
BEACON) с прокси Native-Guide/SHAP/LIME показывает, что высокая сырая
переключаемость не означает переносимости: verified L4+ у прокси
0.6–10% против 35% у BEACON (legacy margin); новый default
`length_balanced` даёт 42.2%. Основной вклад работы — не «новый
SOTA-метод объяснений», а **протокол аудита и негативный/позитивный массив
свидетельств**, показывающий, какие контрфактические объяснения временных
рядов действительно проверяемы.

## 1. Введение

Контрфактические объяснения (CF) для классификаторов временных рядов обычно
строятся как минимальное возмущение исходного ряда, переводящее модель в
другой класс. Существующие методы (Native Guide, DiscoX, CoMTE, FastPACE)
оптимизируют валидность, разреженность, близость и/или скорость поиска.
Однако в прикладных задачах недостаточно найти *какое-то* возмущение:
нужно понимать, что именно заменено, на каком основании, сохранится ли
эффект при замене донора или небольшом шуме/сдвиге, и можно ли это
воспроизвести.

Мы исходили из трёх вопросов:

1. Можно ли построить локальное контрфактическое объяснение временного ряда
   из **реальных TRAIN-фрагментов** другого класса и проверить его как
   исполняемый артефакт?
2. Насколько такие объяснения **переносимы** (transport) и **специфичны**
   (не срабатывают ли случайные интервалы или доноры «не тех» классов)?
3. Можно ли выдавать объяснения **selectively** — только когда доказательств
   достаточно, — и честно отказывать в остальных случаях?

Практический результат — библиотека/CLI `BeaconExplainer`: карточка содержит
интервалы, индексы доноров, вероятности до/после, гейты, уровень L0–L5,
рабочую уверенность W, число вызовов модели и может быть воспроизведена
через replay (PASS/FAIL). Однако главный научный результат оказался
методологическим: **высокая accuracy модели не гарантирует существования
валидных локальных контрфактических карточек**, а замороженная
selective-политика не реплицируется автоматически на новые данные.

## 2. Связанные работы и позиционирование

- **Native Guide** (Delaney et al., 2020, 2021) использует реальный пример
  альтернативного класса и модифицирует исходный ряд (в оригинале — через
  CAM/DBA/подпоследовательности). Идея donor-based CF не нова; BEACON
  добавляет donor-isolation, интервальную маску, многоступенчатую
  верификацию, selective risk и replay-карточку. Donor-isolation также
  отделяет аудит от риска linkage/membership inference, известного для
  CF, привязанных к обучающим примерам (Pawelczyk et al., 2023; Goethals
  et al., 2023).
- **DiscoX** (Bahri et al., 2024) заменяет аномальные подпоследовательности
  ближайшими подпоследовательностями целевого класса (discord-based CF).
  Пересечение — замена подпоследовательностей донорами; отличие — протокол
  проверки обобщаемости вмешательства, а не новый метод discord-поиска.
- **CoMTE** (Ates et al., 2021) строит многомерные CF через покомпонентное
  возмущение и целевой «distractor». Наши данные одномерные; CoMTE — важный
  будущий baseline для многоканальных рядов.
- **FastPACE** (Refoyo et al., 2026), Multi-SpaCE (Refoyo, Luengo, 2024),
  Glacier (Wang et al., 2024) нацелены на быстрый/локально ограниченный
  валидный поиск CF; их планировщик использует тысячи вызовов модели, и
  `cf_max_plan_calls` не равен числу обращений к классификатору. Прямое
  сравнение требует общего счётчика model calls; в нашей работе официальные
  реализации с метерингом не запускались, используются только прокси.
- **Оценка TS-CF 2023–2026.** Li et al. (2026, *Counterfactual Explanation
  Bake-Off*) сравнивают 16 методов/вариантов на 20 наборах UCR по validity,
  proximity, sparsity и plausibility и не находят доминирующего метода;
  Kan et al. (2024) сравнивают 6 методов на 20 одномерных и 10 многомерных
  наборах с тремя классификаторами, добавляют consistency и generation time
  и фиксируют зависимость качества CF от классификатора; Ntekouli et al.
  (2025) предлагают трёхуровневую рамку оценки многомерных CF. Chukwu et al.
  (2025) отдельно отмечают чувствительность TS-CF к стохастическому шуму и
  необходимость human-centered и temporal-coherence оценки. Эти работы
  оценивают качество сгенерированного CF на одном разбиении, но не проверяют
  held-out transport, калиброванную specificity к случайным интервалам,
  seam/noise/delay-гейты, право на отказ и selective-выдачу.
- **TimeSHAP** (Bento et al., 2021), TSX/saliency и **KernelSHAP/LIME**
  дают атрибуции важности, но не исполняемое вмешательство и не проверку
  переносимости. Наша Shapley-карта (`explain_segments(method="shapley")`)
  показывает паритет с KernelSHAP 512 на 12 TRAIN-кейсах и не заявляется как
  новый attribution-метод.
- **Selective classification / conformal / risk–coverage** дают язык отказа и
  покрытия (Geifman, El-Yaniv, 2017; Hendrickx et al., 2024; Pugnana et al.,
  2024; Traub et al., 2024); мы переносим selective-выдачу на объяснения.
  Формальные гарантии дают conformal risk control (Angelopoulos et al.,
  2024) и Learn-then-Test (Angelopoulos et al., 2025), но требуют
  exchangeability/контроля потерь и не покрывают автоматически риск
  невалидной карточки; для временных рядов exchangeability нарушается
  (Barber et al., 2023). Текущая политика BEACON основана на эмпирической
  калибровке (logistic + isotonic) и W, а не на формальной
  conformal-гарантии.
- **Selective/abstaining explanations и human evaluation.** Отказ от
  объяснения при низком качестве изучается для атрибуций (Stradiotti et al.,
  2025), а human-evaluation рамки XAI развиты (Rong et al., 2024; Kim et
  al., 2024). Пользовательские исследования CF дают смешанную картину:
  region-based CF могут улучшать понимание (VanNostrand et al., 2024), но
  CF не обязательно повышают forward-simulation accuracy для TS (Håvardstun
  et al., 2024), а over-reliance сохраняется (Lee, Chew, 2023). Поэтому
  BEACON не заявляет человеческую понятность или полезность карточек;
  human evaluation остаётся отдельным будущим шагом.

## 3. Метод

### 3.1. Постановка

Даны обученная модель `f`, окно `x` (`[T,C]`), предсказанный класс `A` и
альтернативный класс `B`. Банк доноров отделён от обучающей выборки модели:
официальный TRAIN делится на `fit` (обучение `f`) и `donor` (доноры и
калибровка), а validation/query-окна не видны модели. Для каждого `B`
ищутся одиночные непрерывные интервалы из сетки длин (по умолчанию 5–24,
ограничение 35% длины ряда), замена которых фрагментами доноров класса `B`
переключает `f(x)` в `B`.

**Важно:** карточка валидна относительно конкретной модели `f` и оператора
замены; она не доказывает причинность, физическую реализуемость или
правильность предсказания.

### 3.2. Гейты и уровни

Для кандидатов, переключивших модель на обоих рабочих донорах (`issued`):

1. **transport_pass** — переключение сохраняется на двух held-out донорах
   того же класса (не использованных в поиске; в исправленных протоколах
   модель их также не видела при обучении);
2. **specificity_calibrated** — ни один wrong-class донор не переключает
   модель в `B`, и доля переключений на N=100 случайных интервалах той же
   геометрии ≤0.10 (отдельный seed для ранжирования и финальной проверки);
3. **minimal** — для многокомпонентных масок;
4. **seam/range** — скачки на границах не выше TRAIN q99, значения в
   пределах TRAIN min/max;
5. **noise_stable** — переключение сохраняется при ≥4 из 5 повторов
   гауссова шума (0.10 train std);
6. **delay_pass_unchanged** — маска остаётся успешной после сдвига окна и
   доноров на 10% длины.

Уровни: L0 — отказ, L1 — только рабочие доноры, L2 — + transport,
L3 — + specificity (**valid portable**), L4 — `strong_except_delay`
(дополнительно minimal + seam + noise), L5 — `strong_with_delay`
(дополнительно delay unchanged). Рабочая уверенность W — композит рабочих
гейтов; она используется для selective-выдачи, но не является независимой
калиброванной вероятностью.

### 3.3. Leak-free выбор цели

В ранних all-target экспериментах `explain_best_target` ранжировал
альтернативные цели по `verification_level`, включающему held-out transport;
это создавало selection bias (см. erratum
[selection_leakage_correction_ru.md](selection_leakage_correction_ru.md)).
Исправленный режим по умолчанию `selection="working"` ранжирует цели только
по working-признакам (issued, W, target probability after/before, класс) и не
использует held-out гейты. Все clean-результаты ниже получены с этим
режимом.

### 3.4. Selective-политика

Для MPAG-протокола заморожена политика: 12 независимых working-only
признаков (вероятности/маргины до и после, рабочий margin, статистики
кандидатов, геометрия интервала, расстояния до доноров) → median imputation
+ z-score → L2 `LogisticRegression(C=0.03)` → изотоническая калибровка →
порог 0.50 с top-up до покрытия ≥25%. Признаки не включают гейты, W,
random-flip rate, seam/noise/transport/delay. Гиперпараметры и признаки
зафиксированы на TRAIN и не менялись после TEST.

### 3.5. Diversity-aware аудит кандидатов

В равнобюджетном сравнении старый отбор top-25 по рабочему margin не
превзошёл случайный отбор (`random_geometry_matched`). Поэтому введён
`length_balanced`: round-robin по длинам интервалов, внутри каждой длины —
лучший рабочий margin. Это working-only политика; на 180 TRAIN-парах она
дала +16 L3+ и +13 L4+ без регрессов относительно margin.

## 4. Протокол оценки и массив свидетельств

Мы различаем три уровня доказательств:

1. **Clean leak-free one-shot TEST** — протокол заморожен и закоммичен до
   открытия TEST, target selection только working; TEST сжигается.
2. **Historical policy-level TEST** — ED/Wafer/LargeKitchen; использовали
   legacy target selection с verification_level; числа корректны как
   performance политики, но не как несмещённое подтверждение transport.
3. **Development TRAIN** — donor-isolated 5 seeds × 12 кейсов; exploratory.

Все сожжённые TEST перечислены в
[burned_tests.md](../../artifacts/burned_tests.md). Сводный read-only
benchmark объединяет 82 строки из 10+ отчётов
(`scripts/build_audit_benchmark_report.py`).

## 5. Результаты

### 5.1. Clean leak-free один-shot TEST

| Набор | Primary | n | Accuracy | L3+ | L4+ | L5+ | Selective | Итог |
|---|---|---:|---:|---:|---:|---:|---|---|
| MiddlePhalanxOutlineAgeGroup | ET current12 / short7 / length_balanced | 60 | 0.500 | **48.3%** | 25.0% | 16.7% | SC-core iso **90.5% @ 35.0%** | **оба критерия PASS** |
| SyntheticControl | logreg_flat / mixed / margin_top | 120 | 0.892 | 50.0% | 47.5% | 4.2% | W=1 67.4% @ 71.7% | criterion 1 PASS, **criterion 2 FAIL** |
| Computers | logreg_flat / mixed / consensus k=4 | 60 | 0.467 | **68.3%** | 63.3% | 13.3% | frozen SC6 top-25% 73.3% @ 25% | criterion 1 PASS, **criterion 2 FAIL**; baseline k=2 L3+ 66.7%, SC6 86.7%, L5+ 30.0% |
| DistalPhalanxOutlineAgeGroup | logreg_flat / mixed / H1 top-25 | 55 | 0.636 | 45.5% | 21.8% | 9.1% | H1 top-25% 78.6% @ 25.5% (11/14) | criterion 1 PASS, **criterion 2 FAIL** |
| PowerCons | logreg_flat / mixed / short-mask top-25 | 120 | 0.983 | 56.7% | 52.5% | 25.0% | short-mask top-25% 73.3% @ 25% (22/30) | criterion 1 PASS, **criterion 2 FAIL** |
| MiddlePhalanxTW | ET current12 / mixed / H4 top-25 | 128 | 0.500 | **64.8%** | 43.8% | 15.6% | H4 top-25% **100% @ 25%** (32/32) | **оба критерия PASS** |
| FloodModeling1_disc | ET current12 / mixed / SC6 top-25 | 80 | 0.925 | **60.0%** | 57.5% | 16.3% | SC6 top-25% **95.0% @ 25%** (19/20) | **оба критерия PASS** (gate-conditioned SC6 caveat) |
| FloodModeling3_disc | ET current12 / mixed / SC6 top-25 | 80 | 0.9125 | **47.5%** | 42.5% | 2.5% | SC6 top-25% **95.0% @ 25%** (19/20) | **оба критерия PASS** (sibling-family replication; gate-conditioned caveat) |
| AsphaltRegularityUni | ET current12 / mixed / PV4 top-25 | 80 | 0.9875 | **33.8%** | 30.0% | 8.8% | PV4 top-25% 60.0% @ 25% (12/20) | criterion 1 PASS narrowly, **criterion 2 FAIL** |
| FloodModeling2_disc | ET current12 / mixed / SC6 top-25 | 55 | 0.9273 | **21.8%** | 21.8% | 1.8% | SC6 top-25% 78.6% @ 25.5% (11/14) | **оба критерия FAIL** (public TEST 186/15; class0 0/40) |

На MPAG оба co-primary критерия выполнены: L3+ 29/60 (Wilson [36.2%;60.7%],
p=8.15e-7 vs p=0.20); selective 19/21 = 90.5% (Wilson [71.1%;97.3%]) при
coverage 35%. На SyntheticControl validity подтверждена (L3+ 50%, L4+
47.5%, accuracy 0.892), но замороженная W-политика подвела (67.4%).
На Computers (протокол `a875473`, preflight 24 TRAIN-строки/0 mismatches,
post-hoc выбор блока из exploratory 5 combos × 5 seeds раскрыт) criterion 1
прошёл: L3+ 41/60 = 68.3%, transport среди issued 49/55 = 89.1%; criterion 2
провалился: frozen SC6 top-25% 11/15 = 73.3%. Baseline k=2 на тех же TEST-
кейсах дал L3+ 40/60, SC6 top-25% 13/15 = 86.7%, L5+ 18/60 против 8/60 и
меньше calls (13901 против 17731); парные различия L3+ не значимы (p=1.0),
а delay-unchanged хуже у k=4 (27→11 among both-issued, p=0.00015). Это
отрицательный результат для adoption k=4 и для selective-переноса.
На DPAG (протокол `cf01aa2`, n=55) validity прошла (L3+ 25/55 = 45.5%,
p=1.78e-5), но H1 top-25% дал 11/14 = 78.6% (criterion 2 FAIL, не хватило
1 hit); на PowerCons (протокол `ac00d7f`, n=120) L3+ 68/120 = 56.7%
(p=1.11e-18), но frozen short-mask top-25% дал 22/30 = 73.3% (dev 86.7%).
На **MiddlePhalanxTW** (протокол `3f53037`, preflight 24/0, n=128,
`extra_trees_current12`/`mixed_b25`, 6 классов cap 30/class) оба критерия
выполнены: L3+ 83/128 = 64.8% (Wilson [56.2%;72.6%], p=3.97e-28 vs 0.20);
H4 top-25% выбрал 32/128 (coverage 25%), L3+ **32/32 = 100%** (Wilson
[89.3%;100%]), L4+ 32/32, L5+ 14/32; overall L4+ 56/128 = 43.8%, L5+
20/128 = 15.6%, accuracy 0.500; W top-25% secondary 26/32 = 81.3%.
На **FloodModeling1_disc** (протокол `c2615a1`, preflight 12/0, n=80,
`extra_trees_current12`/`mixed_b25`, 2 класса cap 40/class; public TEST
151/51) оба критерия выполнены: L3+ 48/80 = 60.0% (Wilson [49.0%;70.0%],
p=5.83e-15 vs 0.20), L4+ 46/80 = 57.5%, L5+ 13/80 = 16.3%; SC6 top-25%
20/80 (coverage 25%), L3+ **19/20 = 95.0%** (Wilson [76.4%;99.1%]), L4+
18/20, L5+ 3/20; accuracy 0.925. SC6 использует post-edit/gate-conditioned
признаки (`p_target_after`, `margin_top1_top2_after`, `interval_len_frac`,
selected-mask geometry), `ranked_cal` максимизирует gate tuple → criterion 2
— gate-conditioned composite selection частично «по построению»; top-25%
состоит на 18/20 из класса 1 (class1 L3+ 34/40 vs class0 14/40);
«leak-free» = нет утечки TEST-меток; criterion 1 не затронут. Erratum по W
24/45 (L3+ W 27/45, L4+ 24/45) —
`artifacts/confirmatory_flood_sc6_test_protocol_erratum_1_2026-12-22.md`,
review PASS — `artifacts/review_flood_positive_2026_12_22.md`.
На **FloodModeling3_disc** (протокол `4314c70`, n=80, accuracy 0.9125,
sibling-репликация FloodModeling1_disc, раскрыто) оба критерия выполнены:
L3+ 38/80 = 47.5% (Wilson [36.9%;58.3%], p=3.10e-8 vs 0.20), L4+ 34/80 =
42.5%, L5+ 2/80 = 2.5%; SC6 top-25% 20/80, L3+ **19/20 = 95.0%** (Wilson
[76.4%;99.1%]), L4+ 16/20; SC6 top-25% 20/20 class 1 (class-enrichment
caveat); review PASS, erratum. На **AsphaltRegularityUni** (протокол
`5d2f3f2`, frozen ragged rectifier T_cap=1500, n=80, accuracy 0.9875)
criterion 1 прошёл узко: L3+ 27/80 = 33.75% (Wilson [24.3%;44.6%],
p=0.00276), L4+ 24/80 = 30.0%, L5+ 7/80 = 8.75%; criterion 2 **FAIL**:
PV4 (pre-verification признаки без W/post-edit) top-25% 20/80, L3+ 12/20 =
60.0% (Wilson [38.7%;78.1%]), L4+ 9/20 — dev 88.9% LOSO / 84.4% WG не
перенёсся; остаётся residual target-selection conditioning; TEST сожжён.
На **FloodModeling2_disc** (протокол `4b473ba`, n=55 из-за public TEST
class counts 186/15, accuracy 0.9273) **оба критерия FAIL**: L3+ 12/55 =
21.8% (class0 0/40, class1 12/15; p=0.420), L4+ 21.8%, L5+ 1.8%; SC6
top-25% 11/14 = 78.6% (dev 93.3% → 78.6%). ProximalPhalanxTW TEST (протокол
`e8fea92`) был открыт и аварийно остановлен pre-registered sampling rule
(class0=2 окна <5) без метрик.

Дополнительный внешний протокол **MIT-BIH Arrhythmia** (AAMI 4 класса,
DS1 TRAIN / DS2 TEST, запись 202 исключена; gate-blind target/candidate
selection и TRAIN-fitted gate-blind logistic policy; протокол и код
заморожены и закоммичены до TEST) **FAIL по обоим критериям**: criterion 1
L3+ 9/80 = 11.25% (одностор. p = 0.987; Wilson [6.0%; 20.0%]), criterion 2
selective 5/20 = 25.0% при coverage 25%; issued 77, L4+ 0, L5+ 0;
record-clustered bootstrap 95% CI 3.5–15.5% для L3+ и 6.7–39.1% для
selective precision; comparators random 3/20, rankavg 4/20, W top-25%
5/20. TEST сожжён; без тюнинга и повторов. В исходные 10 строк benchmark и
корреляции не включён (`artifacts/external_mitbih_2026_12_25/test_report.json`).

Второй внешний протокол **Apnea-ECG** (бинарная пер-минутная апноэ-задача,
record-level split 20/15, T=1500 @25 Hz, min_mask_fraction=0.10 и
pre-edit saliency, заморожен до TEST) также **FAIL по обоим критериям**:
criterion 1 L3+ 7/60 = 11.67% (p = 0.969; Wilson [5.8%; 22.2%]), criterion 2
selective 3/15 = 20.0%; issued 50, L4+ 3, L5+ 2; причины: transport 33,
non_specific 10, no_working_interval 10, noise 4, delay 1; длины масок 150–450
(ниже 150 нет); comparators random 1/15, rankavg 1/15, W top-25% 2/15;
record-clustered bootstrap 4.7–19.4% (L3+) и 0–38.5% (selective). TEST сожжён,
без тюнинга/повторов; в исходные 10 строк benchmark и корреляции не включён
(`artifacts/external_apnea_2026_12_25/test_report.json`).

Третий внешний протокол **UCI 287** (chest accelerometer, Standing vs Walking,
subject-disjoint 15 участников, T=80, val-selected конфигурация) также **FAIL**:
criterion 1 L3+ 42/200 = 21.0% (p = 0.389; Wilson [15.9%; 27.2%]), criterion 2
selective 20/50 = 40.0%; issued 131/200, L4+ 36, L5+ 7; val L3+ 32% упал до 21%
на held-out субъектах {11,14,15}; subject-clustered bootstrap 14.7–26.7%. TEST
сожжён; в исходные 10 строк benchmark и корреляции не включён
(`artifacts/external_uci287_2026_12_26/test_report.json`).

Новая версия гейта **pooled-transport v2** (m=8 held-out target-доноров из ≥2
записей, pass ≥4/8; выбрана на fold 9, это НЕ оригинальный 2/2 L3+) была
проверена одним one-shot TEST на PTB-XL fold 10 (beat-level T=80): **PARTIAL
positive** — criterion 1 пройден: L3+^pool 105/200 = 52.5% (p = 2.29e-24),
issued 153/200, pooled transport 120/153, specificity 138/153; criterion 2
провален (3/50 = 6.0%) из-за дефекта скоринга политики (unissued score −1.0
выше отрицательных issued-логитов). Fold 10 сожжён, без тюнинга/повторов
(`artifacts/external_ptbxl_fold10_pool_2026_12_26/test_report.json`).

Внешний one-shot TEST на **CinC 2017** (Normal vs AF, record-disjoint split, pooled m=8/k=4, fixed margin policy) реплицировал criterion 1: L3+^pool **103/200 = 51.5%** (p = 4.35e-23), issued 173/200, transport 132/173, specificity 144/173; criterion 2 — 33/50 = 66.0% (ниже 80%). TEST сожжён (`artifacts/external_cinc2017_2026_12_26/test_report.json`).

### 5.2. Accuracy ≠ counterfactual validity

На 42 clean development-блоках (7 уникальных датасетов: 30 next_clean +
24 replication блока, 12 дублей удалено; 3 модели, 2 конфига):

| Связь | n | Spearman ρ | p | Pearson r | p |
|---|---:|---:|---:|---:|---:|
| accuracy vs L3+ | 42 | −0.039 | 0.805 | −0.180 | 0.255 |
| accuracy vs L4+ | 42 | −0.270 | 0.084 | **−0.573** | **7.4e-5** |
| accuracy vs L4+ (+ 10 primary clean TEST) | 52 | −0.085 | 0.549 | −0.185 | 0.188 |
| accuracy vs L3+ (+ clean TEST) | 57 | −0.103 | 0.446 | −0.230 | 0.085 |
| accuracy vs L4+ (+ clean TEST) | 57 | −0.137 | 0.309 | −0.226 | 0.091 |

Оговорка о зависимости строк: в n=57 входят 42 dev-блока (7 датасетов,
строки которых делят окна/модели) и 15 clean-TEST строк из десяти протоколов
(повторные варианты на одних и тех же TEST-окнах: SyntheticControl ×4,
MPAG ×2, Computers k4/k2 ×2, DPAG ×1, PowerCons ×1, MiddlePhalanxTW ×1,
FloodModeling1_disc ×1, FloodModeling3_disc ×1, AsphaltRegularityUni ×1,
FloodModeling2_disc ×1). При использовании только десяти primary clean-TEST
строк (n=52) Spearman ρ = −0.085 (p≈.549), Pearson r = −0.185 (p≈.188);
p-значения без кластерной поправки описательные, а не подтверждение
«закона».

Средние по семействам: ET current12 accuracy 0.777 / L4+ 0.164; LogReg
0.729 / 0.189 (max 0.517); MLP 0.690 / 0.155. Примеры: Computers logreg
(acc 0.461) L4+ 51.7% против ET (acc 0.771) 21.7%; ED/Wafer TEST-контрасты
(ET acc 0.550 L4+ 2.1% против MLP 0.493/49.3%; ET 0.975/12.5% против
LogReg 0.775/57.5%) — historical policy-level с target-selection erratum и
приведены только как иллюстрация. Вывод: точность классификатора не
является положительным прокси для локальной контрфактической объяснимости
(не «закон» об отрицательной связи).

### 5.3. Внешняя репликация MPAG-рецепта — отрицательная

Тот же замороженный SC-core рецепт (C=0.03, 12 признаков, isotonic,
threshold 0.50+topup) проверен на 4 unburned-датасетах (ProximalPhalanxTW,
Computers, DistalPhalanxOutlineAgeGroup, SemgHandSubjectCh2), 24 блока × 60
карточек: **0/24 прошли gate** (L3+ ≥30% и selective ≥80% @ coverage ≥25%
в LOSO и window-grouped CV). В window-grouped CV максимум 78.1% (25/32,
DistalPhalanxOutlineAgeGroup/ET/short7, не хватило 1 hit; L4+ при этом
всего 5%). У Computers/logreg strong validity (L3+ 53.3%, L4+ 51.7%), но
selective 66.7% (порог 80%). В рамках этой репликации новые TEST не
открывались.

### 5.4. Прокси конкурентов и diversity-аудит

На 180 TRAIN-парах с одинаковым лимитом 5000 окон модели на кейс (не
равными фактическими вызовами: средние calls BEACON 2654, NG 497, SHAP
915, LIME 599) и общими гейтами: прокси
Native-Guide-occlusion/SHAP-интервалы/LIME-интервалы дают raw flip
180/176/148 из 180, но verified L4+ только 16 (8.9%), 18 (10.0%) и 1 (0.6%)
против 63 (35.0%) у legacy `beacon_fixed` (`margin_top`). Основные провалы —
transport и noise stability.
`random_geometry_matched` даёт 65 L4+ против 63 у margin; `length_balanced`
— 76 L4+ и 90 L3+ против 63/74 у margin (0 регрессов). Это показывает, что
ценность даёт gate/audit pipeline и diversity-аудит, а не «умное» margin
ранжирование; официальные TS-CF реализации с метерингом не запускались.

### 5.5. Отрицательные результаты

- SyntheticControl TEST criterion 2 FAIL; DPAG H1 11/14 = 78.6% FAIL;
  PowerCons short-mask 22/30 = 73.3% FAIL; ProximalPhalanxTW TEST abort
  (class0=2 окна) без метрик; 0/24 репликаций;
- Computers TEST consensus k=4: criterion 1 PASS, criterion 2 FAIL (SC6
  73.3% <80%); k=4 не превзошёл k=2 (L3+ 40→41, L5+ 18→8, delay-unchanged
  27→11, +27.6% calls), baseline k=2 имел SC6 86.7%;
- multi-donor consensus TRAIN: k=3 отрицателен; k=4 дал условный прирост
  transport/selective ценой coverage/доноров/calls и не подтвердился на TEST;
- универсальная selective-политика на 42 clean блоках: SC12 recipe 1/42,
  лучший простой SC6_rankavg 8/42 (38.1% eligible); улучшение
  candidate-audit сверх `length_balanced` не найдено; локальный субстрат
  (bin/FFT/Local + MiniRocket) не улучшил одновременно accuracy и validity;
- post-audit selector pilot на 4 сохранённых кандидатных артефактах (240
  пар): `ranked_cal` уже совпадает с oracle по L4+/L5+ на трёх
  ElectricDevices-пулах; на Phalanges best working-only вариант даёт лишь
  +1 L4+ пару при шумных контролях — широкий редизайн не поддержан;
- weak T=720 (Refrigeration/ScreenType): validity поднята до 40–47% L4+, но
  selective <80%;
- adaptive lengths ET на LargeKitchen TEST: 15/60 L3+, 10/60 L4+ против
  34/60 и 21/60 на TRAIN;
- boundary refinement отозван (4→3/180 после 30 контролей);
- prototype-donor, linear current12, local-multiscale, raw ET — 0–2 strong;
- v1 occlusion хуже SHAP/LIME; интерпретируемые модели BEACON-C/R/CD и
  описания классов не превзошли baseline;
- PPAG TEST сожжён аварийным abort-протоколом (0 карточек);
  ProximalPhalanxTW TEST сожжён abort'ом (class0=2 окна <5, 0 карточек).
- Fresh searches 4–8 по оставшимся unburned-датасетам не нашли нового
  сильного кандидата: CricketX dev L3+ 14/60 = 23.3%, лучшая selective H4
  8/15 = 53.3%; ECG200 borderline (logreg L3+ 28.3%, top-25 max 12/15=80%);
  остальные слабые/недоступны через aeon 1.5/Zenodo.
- Exploratory strictly pre-verification selective study: PV4
  (`rankavg(dist_work_ratio_target_pool, cand_margin_std,
  donor_p_target_work_mean)`) даёт 12/42 блоков (12/21 eligible = 57.1% в
  обоих режимах) и MTW dev 84/90 = 93.3%, но L4+ precision 63/90 против
  89/90 у H4 и остаётся residual target-selection цикличность; не
  confirmatory (артефакты `artifacts/preverification_selective_2026_12_22/`).

### 5.6. Gate-blind prospective triage audit (TRAIN-only)

На 42 clean development-блоках и 24 сохранённых dev-файлах проведён read-only аудит prospective triage (`artifacts/prospective_triage_audit_2026_12_24/`, без нового TEST). Primary contrast `H4−PV4` top-25% L3+ на 42 блоках LOSO = −0.003 (95% CI пересекает 0), при этом вторичный (post-hoc) L4+-контраст положителен (+0.089 blocks, +0.184 dev); LODO не нашёл жизнеспособной gate-blind политики (PV4 1/7 пригодных датасетов; лучший V2_logistic_L4 3/7 при пороге ≥6/8, но пригодных датасетов было только 7); split-CRC при α=.20 нарушает exchangeability/vacuity (non-empty violation 0.31–0.72; empty folds 63–94% blocks); class-conditional gap велик (Flood1 class0 0.30 vs class1 0.82), Mondrian вакуумен (0.52–0.56 zero-selected class cells). Дополнительный pre-search аудит (`artifacts/presearch_triage_audit_2026_12_24/`) проверил, можно ли отказаться до поиска донора по G0 pre-edit признакам: все шесть pre-specified scores не прошли правило на сохранённых артефактах (LODO 0/8 датасетов; лучший dev mean L3 0.522/0.549 против PV4 0.681/0.667; сокращение calls vs PV4 0.9–18.0% при потере 15.9–28.7 pp precision); тест post-hoc по выбору score/sign и сохраняет residual target-selection provenance — «pre-search» означает только feature-level G0 наблюдаемость (`explain_best_target(selection="working")`), поэтому pre-search отказ на этих артефактах не поддержан. Третий TRAIN-only аудит (`artifacts/confidence_tier_audit_2026_12_24/`) построил CP95 tiers по сохранённым gate-booleans: realised precision 100% по построению (метки — функции тех же гейтов), LODO L3+ Δ = 0.000, L4+ cp_level matched@25% Δ = −0.079, tiers сильно демотируют карточки (dev L4+ 678→154); вердикт MEASUREMENT_CAUTION_NOT_A_METHOD. Аудит exploratory, перекрывается с dev-данными и не заменяет новый TEST; его ценность — воспроизводимый evaluation-протокол, показывающий отсутствие prospective gate-blind viability без новых данных.

## 6. Обсуждение и ограничения

1. **Четыре clean положительных TEST из тринадцати завершённых протоколов + один
   aborted** (MPAG, n=60; MiddlePhalanxTW, n=128; FloodModeling1_disc, n=80;
   FloodModeling3_disc, n=80), все с post-hoc выбранными TRAIN кандидатами; MPAG/MTW — bone-age
   family, Flood3 — sibling Flood1; MPAG Wilson lower selective precision
   71.1% <80%, MTW — 89.3% для 32/32, Flood1 — 76.4% для 19/20, Flood3 —
   76.4% для 19/20; accuracy 0.50/0.50/0.925/0.9125. SyntheticControl,
   Computers consensus k=4, DPAG, PowerCons, AsphaltRegularityUni/PV4
   (dev 88.9%→TEST 60%), FloodModeling2_disc (оба FAIL; public TEST
   minority 15) и 0/24 репликации показывают, что рецепт не универсален. MiddlePhalanxTW имел сильный class imbalance (class5 дал
   7/30 L3+) и n=128; FloodModeling1_disc — n=80 и top-25% на 18/20 из
   класса 1; FloodModeling3_disc — top-25% 20/20 из класса 1 (class1 L3+
   30/40 vs class0 8/40).
2. **W/H4 и SC6 — post-verification композит, частично цикличен**: W — среднее
   четырёх audit-гейтов (`specificity_calibrated_ranking`,
   `seam_working_pass`, `minimal`, `min(noise_ranking_both_flip/4,1)`), а
   `ranked_cal` уже максимизирует тот же gate tuple при выборе маски; H4
   предсказывает training-fold `transport_pass` из 5 working-признаков и
   добавляет rank(W). Поэтому criterion 2 MiddlePhalanxTW (top-25% 32/32
   L3+ и L4+) — post-verification gate-composite selection, частично «по
   построению», а не prospective pre-verification triage. «Leak-free»
   означает отсутствие TEST-label leakage/подгонки под TEST; criterion 1
   (L3+ 64.8%) не затронут. Для FloodModeling1_disc SC6 использует
   post-edit/gate-conditioned признаки (`p_target_after`,
   `margin_top1_top2_after`, `interval_len_frac`, selected-mask geometry),
   поэтому criterion 2 (19/20) также gate-conditioned composite selection
   частично «по построению» (плюс class-1 enrichment). Калиброванная
   политика работает на MPAG, MiddlePhalanxTW, FloodModeling1_disc и
   FloodModeling3_disc, но не на SyntheticControl/Computers/DPAG/PowerCons/
   AsphaltRegularityUni-PV4/weak T=720/репликации; PV4 без W/гейтов дал
   60% на свежем TEST при dev 88.9%/84.4%, подчёркивая optimistic-dev риск. В
   замороженном протоколе MTW была опечатка в TRAIN counts
   (16/109/58/20/17/180 вместо 57/84/43/30/25/160); она не повлияла на
   sampling/метрики (erratum `artifacts/confirmatory_mtw_h4_test_protocol_erratum_1_2026-12-22.md`);
   для Flood erratum фиксирует W 24/45 (L4+) vs L3+ 27/45 и PV4 WG 31/45
   (`artifacts/confirmatory_flood_sc6_test_protocol_erratum_1_2026-12-22.md`).
3. **Target-selection leakage** в старых all-target протоколах найден и
   исправлен; старые ED/Wafer/LK TEST — policy-level, не clean confirmation.
4. **Низкая accuracy primary-моделей** на ряде наборов (MPAG 0.5,
   LargeKitchen 0.533) — карточки валидны относительно модели, а не истины.
5. **Нет human evaluation, нет официальных TS-CF baselines с метерингом,
   нет формальной conformal-гарантии selective risk.**
6. **Технические ретраи MPAG**: два сбоя скрипта до финального прогона
   (первый до загрузки TEST; второй после расчёта карточек, но до записи/
   просмотра результатов); протокол/модель/порог не менялись, TEST сожжён.

## 7. Заключение

Ценность работы не в заявлении о новом универсальном методе объяснений, а в
том, что она показывает:

1. как строго проверять контрфактические интервальные объяснения временных
   рядов (donor-isolation, transport, калиброванная specificity, seam/noise/
   delay, L0–L5, replay);
2. как selective risk/coverage и калиброванная уверенность могут работать
   (MPAG с SC-core iso; MiddlePhalanxTW с H4 decomp_T_W; FloodModeling1/3_disc
   с gate-conditioned SC6) и как они ломаются на новых данных
   (SyntheticControl, Computers k=4, DPAG, PowerCons, AsphaltRegularityUni/PV4,
   0/24 репликаций);
3. что accuracy модели не является положительным предиктором
   контрфактической объяснимости в этих данных (и не гарантирует её);
4. какие именно отрицательные результаты и ограничения нужно сохранять,
   чтобы область не обманывала себя красивыми heatmap.

Будущая работа: формальные selective-гарантии (conformal/risk control),
официальные TS-CF baseline с метерингом запросов, многоканальные данные,
человеческая оценка карточек и попытка нового механизма только после
фиксации протокола на новых данных.

## Воспроизводимость

- Сводный benchmark: `scripts/build_audit_benchmark_report.py`,
  `artifacts/audit_benchmark_2026_12_19/`, `docs/beacon_2026/audit_benchmark_ru.md`.
- Clean TEST: `docs/beacon_2026/confirmatory_mpag_test_ru.md`,
  `confirmatory_synthetic_control_test_ru.md`,
  `confirmatory_computers_test_ru.md`,
  `confirmatory_dpag_h1_test_ru.md`, `confirmatory_powercons_test_ru.md`,
  `confirmatory_mtw_h4_test_ru.md`, `confirmatory_flood_sc6_test_ru.md`,
  `confirmatory_flood3_sc6_test_ru.md`, `confirmatory_asphalt_pv4_test_ru.md`,
  `confirmatory_flood2_sc6_test_ru.md`;
  протоколы и отчёты в
  `artifacts/confirmatory_*_2026_12_19/`,
  `artifacts/confirmatory_computers_k4_test_2026_12_21/`,
  `artifacts/confirmatory_dpag_h1_test_2026_12_22/`,
  `artifacts/confirmatory_powercons_test_2026_12_22/`,
  `artifacts/confirmatory_proximal_h4_test_2026_12_22/`,
  `artifacts/confirmatory_mtw_h4_test_2026_12_22/`,
  `artifacts/confirmatory_flood_sc6_test_2026_12_22/`,
  `artifacts/confirmatory_flood3_sc6_test_2026_12_22/`,
  `artifacts/confirmatory_asphalt_pv4_test_2026_12_22/`,
  `artifacts/confirmatory_flood2_sc6_test_2026_12_22/`.
- Реестр сожжённых TEST и аудит старых TEST:
  `artifacts/burned_tests.md`, `artifacts/test_usage_audit_2026_12_22.md`.
- Multi-donor / локальный субстрат / улучшения selective-политики:
  `docs/beacon_2026/multidonor_consensus_ru.md`,
  `local_substrate_negative_ru.md`, `selective_policy_improvement_negative_ru.md`,
  `candidate_audit_improvement_negative_ru.md`,
  `selector_pilot_negative_ru.md`.
- Репликация: `docs/beacon_2026/replication_negative_ru.md`,
  `artifacts/replication_candidate_2026_12_19/`.
- Конкуренты/аудит: `docs/beacon_2026/competitor_baselines_ru.md`,
  `diverse_audit_ru.md`.
- API/CLI/replay: `docs/beacon_2026/api_cli_ru.md`, `beaconxai/`,
  `scripts/beacon_explain.py`.
- Практическое руководство и чек-листы:
  `docs/beacon_2026/practitioner_guide_ru.md`.
- Тесты: `pytest -q` — 643 passed; последний коммит см. `git log`.

## Литература (основная)

1. Delaney E., Greene D., Keane M. T. Instance-based Counterfactual
   Explanations for Time Series Classification. ICCBR 2021, DOI:
   10.1007/978-3-030-86957-1_3; arXiv:2009.13211.
2. Bahri O., Li P., Filali Boubrahimi S., Hamdi S. M. Discord-based
   counterfactual explanations for time series classification. DMKD, 2024,
   38:3347–3371. DOI: 10.1007/s10618-024-01028-9.
3. Refoyo M., Boleas Y., Luengo D. FastPACE: Fast PlAnning of Counterfactual
   Explanations for time series classification. DMKD, 2026. DOI:
   10.1007/s10618-026-01242-7.
4. Ates E., Aksar B., Leung V. J., Coskun A. K. Counterfactual Explanations
   for Multivariate Time Series. 2021. arXiv:2102.09486.
5. Bento J., Saleiro P., Ribeiro M. TimeSHAP: Explaining Recurrent Models
   through Sequence Perturbations. KDD, 2021. DOI: 10.1145/3447548.3467166.
6. Li P. et al. Counterfactual Explanation Bake-Off: A Review and Experimental
   Evaluation for Time Series Classification. Machine Learning 115:114, 2026.
   DOI: 10.1007/s10994-026-07056-4.
7. Lundberg S., Lee S.-I. A Unified Approach to Interpreting Model
   Predictions. NeurIPS, 2017.
8. Ribeiro M. T., Singh S., Guestrin C. "Why Should I Trust You?": Explaining
   the Predictions of Any Classifier. KDD, 2016.
9. Dau H. A. et al. The UCR Time Series Archive. 2018. arXiv:1810.07758.
10. Kan S., Rezaei M., Liu H. Benchmarking Counterfactual Interpretability in
    Deep Learning Models for Time Series Classification. 2024.
    arXiv:2408.12666.
11. Ntekouli M., Bombassei De Bona F., Gjoreski M., Spanakis G. Evaluating
    the Quality of Counterfactual Explanations in Multivariate Time-Series.
    UbiComp Companion, 2025. DOI: 10.1145/3714394.3756321.
12. Chukwu O., Schouten G., Tabak M., Pechenizkiy M. Counterfactual
    Explanations for Time Series Should be Human-Centered and Temporally
    Coherent in Interventions. 2025. arXiv:2512.14559.
13. Wang Z. et al. Glacier: guided locally constrained counterfactual
    explanations for time series classification. Machine Learning
    113:4639–4669, 2024. DOI: 10.1007/s10994-023-06502-x.
14. Refoyo M., Luengo D. Multi-SpaCE: Multi-Objective Subsequence-based Sparse
    Counterfactual Explanations for Multivariate Time Series Classification.
    2024. arXiv:2501.04009.
15. Pawelczyk M., Lakkaraju H., Neel S. On the Privacy Risks of Algorithmic
    Recourse. AISTATS, PMLR 206:9680–9696, 2023.
16. Goethals S., Sörensen K., Martens D. The Privacy Issue of Counterfactual
    Explanations: Explanation Linkage Attacks. ACM TIST, 2023. DOI:
    10.1145/3608482.
17. Geifman Y., El-Yaniv R. Selective Classification for Deep Neural Networks.
    NeurIPS, 2017. arXiv:1705.08500.
18. Hendrickx K., Perini L., Van der Plas D., Meert W., Davis J. Machine
    learning with a reject option: a survey. Machine Learning
    113:3073–3110, 2024. DOI: 10.1007/s10994-024-06534-x.
19. Pugnana A., Perini L., Davis J., Ruggieri S. Deep Neural Network
    Benchmarks for Selective Classification. DMLR 1(17):1–58, 2024.
    arXiv:2401.12708.
20. Traub L. et al. Overcoming Common Flaws in the Evaluation of Selective
    Classification Systems. NeurIPS, 2024. arXiv:2407.01032.
21. Angelopoulos A. N., Bates S., Fisch A., Lei L., Schuster T. Conformal Risk
    Control. ICLR, 2024. arXiv:2208.02814.
22. Angelopoulos A. N., Bates S., Candès E. J., Jordan M. I., Lei L. Learn
    then Test: Calibrating Predictive Algorithms to Achieve Risk Control.
    Ann. Appl. Stat. 19(2):1641–1662, 2025. DOI: 10.1214/24-AOAS1998.
23. Barber R. F., Candès E. J., Ramdas A., Tibshirani R. J. Conformal
    prediction beyond exchangeability. Ann. Stat. 51(2), 2023. DOI:
    10.1214/23-AOS2276.
24. Stradiotti L., Pesenti E., Teso S., Davis J. Knowing What You Cannot
    Explain: Learning to Reject Low-Quality Explanations. 2025/2026.
    arXiv:2507.12900.
25. Rong Y. et al. Towards Human-Centered Explainable AI: A Survey of User
    Studies for Model Explanations. IEEE TPAMI 46(4):2104–2122, 2024. DOI:
    10.1109/TPAMI.2023.3331846.
26. Kim S., Maathuis M. H., Sent D. Human-centered evaluation of explainable
    AI applications: a systematic review. Frontiers in AI 7:1456486, 2024.
    DOI: 10.3389/frai.2024.1456486.
27. VanNostrand P. M., Hofmann D. M., Ma L., Rundensteiner E. A. Actionable
    Recourse for Automated Decisions: Examining the Effects of Counterfactual
    Explanation Type and Presentation on Lay User Understanding. FAccT, 2024.
    DOI: 10.1145/3630106.3658997.
28. Lee M. H., Chew C. J. Understanding the Effect of Counterfactual
    Explanations on Trust and Reliance on AI for Human-AI Collaborative
    Clinical Decision Making. CSCW, 2023. DOI: 10.1145/3610218.
29. Håvardstun J. et al. XAI for Time Series Classification: Evaluating the
    Benefits of Model Inspection for End-Users. xAI, 2024. URL:
    https://xai.w.uib.no/files/2024/05/XAI-for-Time-Series-Classification.pdf.
