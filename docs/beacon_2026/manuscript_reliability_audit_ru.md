# Проверяемые контрфактические карточки для временных рядов: протокол верификации, selective risk/coverage и опыт честной репликации

**Черновик рукописи (обновлён 21 Dec 2026).** Все числа ниже взяты из
сохранённых артефактов; новый clean TEST Computers открыт 21 Dec по
замороженному протоколу и сожжён. См. сводный отчёт
[audit_benchmark_ru.md](audit_benchmark_ru.md) и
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
градуированные уровни L0–L5, replay и selective-политику. На трёх
замороженных leak-free one-shot TEST получен один полностью положительный
результат (MiddlePhalanxOutlineAgeGroup: L3+ 48.3%, selective 90.5% при
coverage 35%) и два отрицательных по selective-критерию: SyntheticControl
(L3+ 50.0%, W=1 precision 67.4%) и Computers с multi-donor consensus k=4
(L3+ 68.3%, frozen SC6 top-25% 73.3%; baseline k=2 имел SC6 86.7% и L5+
30.0% против 13.3%). Попытка внешней репликации замороженного
selective-рецепта на четырёх других unburned-датасетах дала **0/24**
прошедших gate блоков. На 42 чистых development-блоках точность модели не
имеет положительной связи с контрфактической валидностью (accuracy vs L4+:
Spearman −0.27, Pearson −0.57; включая clean TEST, n=50: −0.31 и −0.50).
Равнобюджетное сравнение с прокси Native-Guide/SHAP/LIME показывает, что
высокая сырая переключаемость не означает переносимости: verified L4+ у
прокси 0.6–10% против 35% у BEACON. Основной вклад работы — не «новый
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

- **Native Guide** (Delaney et al., 2020) использует реальный пример
  альтернативного класса и модифицирует исходный ряд (в оригинале — через
  CAM/DBA/подпоследовательности). Идея donor-based CF не нова; BEACON
  добавляет donor-isolation, интервальную маску, многоступенчатую
  верификацию, selective risk и replay-карточку.
- **DiscoX** (Bahri et al., 2024) заменяет аномальные подпоследовательности
  ближайшими подпоследовательностями целевого класса (discord-based CF).
  Пересечение — замена подпоследовательностей донорами; отличие — протокол
  проверки обобщаемости вмешательства, а не новый метод discord-поиска.
- **CoMTE** (Ates et al., 2021) строит многомерные CF через покомпонентное
  возмущение и целевой «distractor». Наши данные одномерные; CoMTE — важный
  будущий baseline для многоканальных рядов.
- **FastPACE** (Refoyo et al., 2026) и Multi-SpaCE нацелены на быстрый
  валидный поиск CF; их планировщик использует тысячи вызовов модели, и
  `cf_max_plan_calls` не равен числу обращений к классификатору. Прямое
  сравнение требует общего счётчика model calls; в нашей работе официальные
  реализации с метерингом не запускались, используются только прокси.
- **TimeSHAP** (Bento et al., 2021), TSX/saliency и **KernelSHAP/LIME**
  дают атрибуции важности, но не исполняемое вмешательство и не проверку
  переносимости. Наша Shapley-карта (`explain_segments(method="shapley")`)
  показывает паритет с KernelSHAP 512 на 12 TRAIN-кейсах и не заявляется как
  новый attribution-метод.
- **Selective classification / conformal / risk–coverage** дают язык отказа и
  покрытия; мы переносим selective-выдачу на объяснения. Текущая политика
  основана на эмпирической калибровке (logistic + isotonic), а не на
  формальной conformal-гарантии.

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
benchmark объединяет 75 строк из 10+ отчётов
(`scripts/build_audit_benchmark_report.py`).

## 5. Результаты

### 5.1. Clean leak-free один-shot TEST

| Набор | Primary | n | Accuracy | L3+ | L4+ | L5+ | Selective | Итог |
|---|---|---:|---:|---:|---:|---:|---|---|
| MiddlePhalanxOutlineAgeGroup | ET current12 / short7 / length_balanced | 60 | 0.500 | **48.3%** | 25.0% | 16.7% | SC-core iso **90.5% @ 35.0%** | **оба критерия PASS** |
| SyntheticControl | logreg_flat / mixed / margin_top | 120 | 0.892 | 50.0% | 47.5% | 4.2% | W=1 67.4% @ 71.7% | criterion 1 PASS, **criterion 2 FAIL** |
| Computers | logreg_flat / mixed / consensus k=4 | 60 | 0.467 | **68.3%** | 63.3% | 13.3% | frozen SC6 top-25% 73.3% @ 25% | criterion 1 PASS, **criterion 2 FAIL**; baseline k=2 L3+ 66.7%, SC6 86.7%, L5+ 30.0% |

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

### 5.2. Accuracy ≠ counterfactual validity

На 42 clean development-блоках (5+4 датасета, 3 модели, 2 конфига;
дедуплицировано):

| Связь | n | Spearman ρ | p | Pearson r | p |
|---|---:|---:|---:|---:|---:|
| accuracy vs L3+ | 42 | −0.039 | 0.805 | −0.180 | 0.255 |
| accuracy vs L4+ | 42 | −0.270 | 0.084 | **−0.573** | **7.4e-5** |
| accuracy vs L3+ (+ clean TEST) | 50 | −0.154 | 0.286 | −0.337 | 0.0168 |
| accuracy vs L4+ (+ clean TEST) | 50 | **−0.311** | **0.0277** | **−0.495** | **2.5e-4** |

Средние по семействам: ET current12 accuracy 0.777 / L4+ 0.164; LogReg
0.729 / 0.189 (max 0.517); MLP 0.690 / 0.155. Примеры: Computers logreg
(acc 0.461) L4+ 51.7% против ET (acc 0.771) 21.7%; ED TEST ET acc 0.550
L4+ 2.1% против MLP acc 0.493 L4+ 49.3%; Wafer TEST ET acc 0.975 L4+ 12.5%
против LogReg acc 0.775 L4+ 57.5%. Вывод: точность классификатора не
является прокси для локальной контрфактической объяснимости.

### 5.3. Внешняя репликация MPAG-рецепта — отрицательная

Тот же замороженный SC-core рецепт (C=0.03, 12 признаков, isotonic,
threshold 0.50+topup) проверен на 4 unburned-датасетах (ProximalPhalanxTW,
Computers, DistalPhalanxOutlineAgeGroup, SemgHandSubjectCh2), 24 блока × 60
карточек: **0/24 прошли gate** (L3+ ≥30% и selective ≥80% @ coverage ≥25%
в LOSO и window-grouped CV). В window-grouped CV максимум 78.1% (25/32,
DistalPhalanxOutlineAgeGroup/ET/short7, не хватило 1 hit; L4+ при этом
всего 5%). У Computers/logreg strong validity (L3+ 53.3%, L4+ 51.7%), но
selective 66.7%. TEST не открывались.

### 5.4. Прокси конкурентов и diversity-аудит

На 180 TRAIN-парах с равным бюджетом 5000 окон модели и общими гейтами:
прокси Native-Guide-occlusion/SHAP-интервалы/LIME-интервалы дают raw flip
180/176/148 из 180, но verified L4+ только 16 (8.9%), 18 (10.0%) и 1 (0.6%)
против 63 (35.0%) у BEACON. Основные провалы — transport и noise stability.
`random_geometry_matched` даёт 65 L4+ против 63 у margin; `length_balanced`
— 76 L4+ и 90 L3+ против 63/74 у margin (0 регрессов). Это показывает, что
ценность даёт gate/audit pipeline и diversity-аудит, а не «умное» margin
ранжирование. Официальные TS-CF реализации с метерингом не запускались.

### 5.5. Отрицательные результаты

- SyntheticControl TEST criterion 2 FAIL; 0/24 репликаций;
- Computers TEST consensus k=4: criterion 1 PASS, criterion 2 FAIL (SC6
  73.3% <80%); k=4 не превзошёл k=2 (L3+ 40→41, L5+ 18→8, delay-unchanged
  27→11, +27.6% calls), baseline k=2 имел SC6 86.7%;
- multi-donor consensus TRAIN: k=3 отрицателен; k=4 дал условный прирост
  transport/selective ценой coverage/доноров/calls и не подтвердился на TEST;
- универсальная selective-политика на 42 clean блоках: SC12 recipe 1/42,
  лучший простой SC6_rankavg 8/42 (38.1% eligible); улучшение
  candidate-audit сверх `length_balanced` не найдено; локальный субстрат
  (bin/FFT/Local + MiniRocket) не улучшил одновременно accuracy и validity;
- weak T=720 (Refrigeration/ScreenType): validity поднята до 40–47% L4+, но
  selective <80%;
- adaptive lengths ET на LargeKitchen TEST: 15/60 L3+, 10/60 L4+ против
  34/60 и 21/60 на TRAIN;
- boundary refinement отозван (4→3/180 после 30 контролей);
- prototype-donor, linear current12, local-multiscale, raw ET — 0–2 strong;
- v1 occlusion хуже SHAP/LIME; интерпретируемые модели BEACON-C/R/CD и
  описания классов не превзошли baseline;
- PPAG TEST сожжён аварийным abort-протоколом (0 карточек).

## 6. Обсуждение и ограничения

1. **Один clean положительный TEST из трёх протоколов** (MPAG, n=60,
   bone-age family overlap, accuracy 0.5, Wilson lower selective precision
   71.1% <80%); SyntheticControl, Computers consensus k=4 и 0/24 репликации
   показывают, что рецепт не универсален. Computers TEST был post-hoc
   выбранным блоком (раскрыто), accuracy 0.467 и n=60.
2. **W цикличен**: W=1 кодирует 3 из 4 L4-гейтов; независимая калибровка
   работает на MPAG, но не на SyntheticControl/Computers/weak T=720/
   репликации.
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
   (MPAG) и как они ломаются на новых данных (SyntheticControl, Computers
   k=4, 0/24 репликаций);
3. что accuracy модели не предсказывает контрфактическую объяснимость;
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
  `confirmatory_computers_test_ru.md`; протоколы и отчёты в
  `artifacts/confirmatory_*_2026_12_19/` и
  `artifacts/confirmatory_computers_k4_test_2026_12_21/`.
- Multi-donor / локальный субстрат / улучшения selective-политики:
  `docs/beacon_2026/multidonor_consensus_ru.md`,
  `local_substrate_negative_ru.md`, `selective_policy_improvement_negative_ru.md`,
  `candidate_audit_improvement_negative_ru.md`.
- Репликация: `docs/beacon_2026/replication_negative_ru.md`,
  `artifacts/replication_candidate_2026_12_19/`.
- Конкуренты/аудит: `docs/beacon_2026/competitor_baselines_ru.md`,
  `diverse_audit_ru.md`.
- API/CLI/replay: `docs/beacon_2026/api_cli_ru.md`, `beaconxai/`,
  `scripts/beacon_explain.py`.
- Тесты: `pytest -q` — 582 passed; последний коммит см. `git log`.

## Литература (основная)

1. Delaney E., Greene D., Keane M. T. Instance-based Counterfactual
   Explanations for Time Series Classification. 2020. arXiv:2009.13211.
2. Bahri O., Li P., Filali Boubrahimi S., Hamdi S. M. Discord-based
   counterfactual explanations for time series classification. DMKD, 2024.
3. Refoyo M., Boleas Y., Luengo D. FastPACE: Fast PlAnning of Counterfactual
   Explanations for time series classification. DMKD, 2026.
4. Ates E., Aksar B., Leung V. J., Coskun A. K. Counterfactual Explanations
   for Multivariate Time Series. 2021. arXiv:2102.09486.
5. Bento J., Saleiro P., Ribeiro M. TimeSHAP: Explaining Recurrent Models
   through Sequence Perturbations. KDD, 2021.
6. Li P. et al. Counterfactual Explanation Bake-Off: A Review and Experimental
   Evaluation for Time Series Classification. Machine Learning, 2026.
7. Lundberg S., Lee S.-I. A Unified Approach to Interpreting Model
   Predictions. NeurIPS, 2017.
8. Ribeiro M. T., Singh S., Guestrin C. "Why Should I Trust You?": Explaining
   the Predictions of Any Classifier. KDD, 2016.
9. Dau H. A. et al. The UCR Time Series Archive. 2018. arXiv:1810.07758.
