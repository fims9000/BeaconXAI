# BEACON-XAI: практическое руководство для практиков и исследователей

Дата: 22 декабря 2026. Это консолидация сохранённых документов и артефактов
репозитория в формате практического руководства. Новые данные и official TEST
не загружались, модели и отчёты не пересчитывались; все числа взяты из
указанных источников. См. раздел [«Источники»](#10-источники) в конце.

## 0. Кратко: что можно утверждать, а что нельзя

- **BEACON — это аудитор обученной модели, а не классификатор и не источник
  причинно-следственной истины.** Карточка проверяет, меняет ли замена
  заданных временных интервалов реальными фрагментами TRAIN-доноров класса `B`
  ответ конкретной модели на конкретном окне. Валидность здесь —
  **model-relative** (относительно модели, окна и конкретной правки).
- **Четыре clean leak-free подтверждающих TEST прошли оба замороженных
  co-primary критерия: MiddlePhalanxOutlineAgeGroup (MPAG, n=60, SC-core
  isotonic), MiddlePhalanxTW (n=128, H4 `decomp_T_W`), FloodModeling1_disc
  (n=80, SC6 top-25) и FloodModeling3_disc (n=80, SC6 top-25, sibling-Flood1).** MPAG: L3+ 48.3%, selective 90.5% @ 35.0%; accuracy
  0.500, Wilson lower 71.1% < 80%, два script-ретрая. MTW: L3+ 64.8%, H4
  top-25% 32/32 = 100% @ 25% (Wilson lower 89.3%), accuracy 0.500, 6 классов
  cap 30/class. Flood: L3+ 60.0%, SC6 top-25% 19/20 = 95.0% @ 25% (Wilson
  lower 76.4%), accuracy 0.925, n=80, public TEST 151/51 → 40/40. Flood3:
  L3+ 47.5%, SC6 top-25% 19/20 = 95.0% @ 25% (Wilson lower 76.4%), L4+ 16/20,
  accuracy 0.9125, n=80, public TEST 126/58 → 40/40; SC6 top-25% 20/20 из
  класса 1. Все — с post-hoc выбранными TRAIN кандидатами; TEST сожжены. Важно: MTW/H4
  (через W) и Flood/SC6 (post-edit/gate-conditioned features) — критерий 2
  частично gate-conditioned composite selection, «leak-free» = нет утечки
  TEST-меток; criterion 1 не затронут (см. §4.5).
- **SyntheticControl, Computers (consensus k=4), DPAG, PowerCons и
  AsphaltRegularityUni/PV4 прошли criterion 1, но провалили selective
  criterion 2** (67.4%, 73.3%, 78.6%, 73.3%, 60.0% соответственно при пороге
  80%; Asphalt dev 88.9%/84.4% → TEST 60%); **FloodModeling2_disc/SC6
  провалил оба критерия** (L3+ 21.8%, SC6 78.6%; public TEST 186/15). ProximalPhalanxTW TEST сожжён аварийным abort'ом
  (class0=2 окна <5, 0 карточек). Внешняя репликация
  MPAG-рецепта: **0/24** TRAIN-блоков; новые TEST не открывались.
- **k=4 не превзошёл k=2 на clean Computers TEST** и в пакет не внедрён;
  default остаётся `k=2` / текущий `BeaconExplainer`.
- **Три ранних TEST (ElectricDevices, Wafer, LargeKitchenAppliances) —
  policy-level результаты с erratum** по target-selection leakage: формально
  они прошли замороженные co-primary критерии по point-оценкам, но корректны
  как performance замороженной issuance policy, а не как несмещённая оценка
  независимого held-out transport.
- **Нет человеческой оценки полезности карточек и нет официальных TS-CF
  baseline** (Native Guide / DiscoX / FastPACE / CoMTE) на равном бюджете;
  SOTA-заявления не делаются.
- **`W` — композит рабочих гейтов, а не независимо калиброванная вероятность.**
  Independent confidence на слабых T=720 после строгого pre-transport выбора
  цели не достигла 80% @ 25%.

Подробные таблицы и оговорки — ниже.

## 1. Что такое карточка BEACON и что означает её валидность

Исходный BEACON — аудитор обученной модели. Для предсказания `A` и
альтернативного класса `B` он ищет маску временных интервалов, замена которых
реальными фрагментами TRAIN-доноров класса `B` меняет ответ модели на `B`.
Два донора рабочие (по ним идёт поиск), ещё два — независимая проверка
переноса (held-out). Считаются охват, переносимость, условная переносимость,
стоимость в вызовах модели и отказы; используются контроли согласованных
размеров масок, геометрии, фиксированной панели из восьми масок и отказ при
отсутствии подтверждения ([OVERVIEW_ru.md](OVERVIEW_ru.md), §1).

Практический выход — **исполняемая контрфактическая карточка**. В ней есть
([practical_results_ru.md](practical_results_ru.md), §1;
[api_cli_ru.md](api_cli_ru.md)):

- временные интервалы, которые заменяются фрагментами донора класса `B`;
- конкретные TRAIN-индексы рабочих и независимых проверочных доноров;
- вероятности классов до и после вмешательства;
- исходы на рабочих донорах (по ним шёл поиск) и на held-out донорах;
- минимальность: какие интервалы нельзя убрать без потери переключения;
- specificity: донор другого класса и случайные маски того же размера;
- проверки границ: скачки на швах относительно TRAIN q99 и выход значений за
  диапазон TRAIN;
- устойчивость: шум `0.1σ` (5 seed'ов) и сдвиг на 10% длины с заполнением
  края;
- средние изменения по каналам в исходных единицах;
- число оценок окон модели и итоговый вердикт.

Карточка сохраняется в `card.json` (полные поля), `card.md` (читаемое
резюме) и `card.png` (график окна с подсвеченными интервалами); при
`--attribution` дополнительно пишется `attribution.json`
([api_cli_ru.md](api_cli_ru.md)).

**Что именно утверждает валидная карточка.** Прямо измеренное переключение
модели на целевом классе при указанной правке сигнала, прошедшее заданные
гейты. Она **не** устанавливает причинную атрибуцию, физическую
правдоподобность, глобальную минимальность или перенос на другие субъекты
([README.md](../../README.md), раздел про verified counterfactuals; 
[OVERVIEW_ru.md](OVERVIEW_ru.md)). Карточка может быть валидной на окне, где
модель ошиблась: она подтверждает чувствительность модели, а не правильность
её предсказания. Это прямо отмечено в подтверждающих отчётах, например
ElectricDevices: среди 71 ошибочно предсказанного кейса L3+ 42 (59.1%), L4+
40 (56.3%) ([confirmatory_electric_devices_test_ru.md](confirmatory_electric_devices_test_ru.md)).

**Ключевое следствие для практики:** карточка и её уровень нельзя читать как
«объяснение истинной причины» или «правило предметной области». Формулировка
должна содержать модель, окно, класс-цель `B` и уровень проверки.

## 2. Уровни L0–L5, гейты и `W`

### 2.1 Уровни проверки

Определения из [card_graded_selective_ru.md](card_graded_selective_ru.md):

| Уровень | Что пройдено | Практический смысл |
|---|---|---|
| **L0** | Отказ; карточка не выдана | Объяснение не выдумывается; фиксируется причина отказа |
| **L1** | Рабочий flip (рабочие доноры) | Только рабочая чувствительность; переносимость не проверена |
| **L2** | L1 + held-out transport | Переключение воспроизводится на независимых проверочных донорах |
| **L3** | L2 + калиброванная specificity (N=100, random flip rate ≤0.10, wrong-class clear) | «Valid portable»: transport + специфичность |
| **L4** | L3 + minimality, seam, noise | `strong_except_delay`; delay-устойчивость не входит |
| **L5** | L4 + delay unchanged | `strong_with_delay`; самая строгая карточка |

Важно: уровни кумулятивны, но **L3 не означает L4** (L3-карточка может не
пройти minimality, seam, noise или delay), а **L4 не означает L5** (L4-карточка
может иметь `delay_failed`). В коде уровням соответствуют поля
`verification_level`, `strong_except_delay` (L4+) и `strong_with_delay` (L5+);
при отказе `issued=false`, уровень L0
([card_graded_selective_ru.md](card_graded_selective_ru.md);
[confirmatory_electric_devices_test_ru.md](confirmatory_electric_devices_test_ru.md)).

### 2.2 Working confidence `W`

`W` — композит только **рабочих** гейтов, доступных до held-out проверки:

```text
W = mean([
    specificity_calibrated_ranking,
    seam_working_pass,
    minimal,
    min(noise_ranking_both_flip / 4, 1)
]) ∈ [0, 1]
```

Селекционная политика: выдавать карточку, только если `W ≥ τ`
([card_graded_selective_ru.md](card_graded_selective_ru.md)). `W` не включает
held-out transport или delay.

**Почему `W` нельзя считать калиброванной вероятностью** (см.
[selective_calibration_ru.md](selective_calibration_ru.md),
[README.md](../../README.md), [OVERVIEW_ru.md](OVERVIEW_ru.md)):

- На 15 TRAIN-блоках (900 карточек, 786 issued) у 463 карточек `W=1`; у них
  `noise_stable=1`, `minimal=1`, `spec_rank=1`, `seam_work=1` в **100%**
  случаев, `spec_final=1` в 94.2%, `seam_pass=1` в 98.9%.
- Причина цикличности: для одиночного интервала `minimal` всегда true, а
  `min(noise_ranking_both_flip/4, 1)=1` алгебраически эквивалентно
  `noise_stable=1` (≥4/5). `W` кодирует три из четырёх L4-гейтов и сильно
  коррелирует с четвёртым (specificity).
- L4+ rate у `W=1` — **70.2%**, у `W<1` — **0.9%** (общий issued L4+ rate
  41.7%). Это сильная связь с гейтами, а не независимая уверенность.
- На ElectricDevices TEST `W=1` выбрал все 69 L4+ карточек и 13 L1, поэтому
  L3+ и L4+ precision совпали (69/82), а L4+ recall = 100%; L5+ precision
  среди `W=1` — 28.0% ([confirmatory_electric_devices_test_ru.md](confirmatory_electric_devices_test_ru.md)).
- После строгого pre-transport выбора цели независимая confidence (`SC-core`)
  не достигла 80% @ 25% на слабых T=720 (ScreenType, RefrigerationDevices);
  положительный сигнал ScreenType до поправки зависел от leakage
  ([selective_calibration_ru.md](selective_calibration_ru.md)).
- В [README.md](../../README.md) `W` прямо назван рабочим композитом гейтов,
  а не независимо калиброванной оценкой риска.

**Практическое правило:** `W` можно использовать как заранее зафиксированный
рабочий сигнал для выдачи/отказа, но нельзя интерпретировать `W=1` как
«вероятность валидности 100%» и нельзя подбирать порог/политику на
сожжённом TEST.

## 3. Когда доверять карточке, а когда отказываться

### 3.1 Минимальные условия, чтобы опираться на карточку

1. **Карточка выдана, replay прошёл.** `card.json` содержит `issued=true`;
   `replay_card`/CLI `replay` возвращает `ok=true` (PASS) на тех же данных,
   split-параметрах и модели.
2. **Понят уровень и причина.** Проверены `verification_level` и
   `failure_reason`; гейты `transport_pass`, `specificity_calibrated`,
   `minimal`, `seam_pass`, `noise_stable`, `delay_pass_unchanged` читаются из
   JSON, а не пересказываются по графику.
3. **Цель использования соответствует уровню.** Если заявление про
   переносимость — нужен минимум L3+; если про «strong без delay» — L4+; если
   про устойчивость к сдвигу — L5+. Нельзя называть L1/L2 «сильной
   карточкой», а L3 — `strong_except_delay`.
4. **Донорская изоляция и выбор цели корректны.** Модель обучена только на
   `fit`, донорский банк `donor` она не видела; held-out/подтверждающие доноры
   не участвовали в выборе цели; выбор цели — `selection="working"` или
   фиксированная цель. Legacy `verified` для несмещённых оценок не подходит.
5. **Протокол и данные честные.** TEST не сожжён для повторного тюнинга;
   протокол, пороги и политика заморожены до открытия TEST; в отчёте раскрыты
   post-hoc выбор блока, ретраи, family overlap и erratum.
6. **Sample size и неопределённость учтены.** Приводятся n и Wilson 95% CI;
   point-оценка выше 80% не означает, что нижняя граница выше 80%
   (примеры: MPAG 90.5% [71.1; 97.3]; Wafer 8/10 [49.0; 94.3];
   ElectricDevices 84.1% [74.7; 90.5]; LargeKitchen 15/15 [79.6; 100.0]).
7. **`W` не подменяет уровень и CI.** Даже при `W=1` следует смотреть на
   фактический L3+/L4+/L5+ и coverage/precision политики.
8. **Формулировка ограничена моделью и окном.** Карточка — про чувствительность
   данной модели к данной правке на данном окне; не про истинную метку и не
   про причинность.

### 3.2 Когда нужно отказаться или переформулировать заявление

| Ситуация | Действие |
|---|---|
| L0 / `issued=false` / `no_working_interval` | Отказать в объяснении; сообщить причину. Не «дорисовывать» интервалы и не выдавать слабую карточку за сильную |
| L1 (только рабочий flip) | Использовать только как рабочую чувствительность; не заявлять переносимость |
| L2 (transport, нет specificity) | Не заявлять классовую специфичность; не объединять с L3+ в отчётности как «valid portable» |
| L3 (transport + specificity) | Можно называть valid portable; нельзя называть `strong_except_delay` или `strong_with_delay` |
| L4 с `delay_failed` | Только `strong_except_delay`; не заявлять устойчивость к сдвигу сигнала |
| L5 | `strong_with_delay`; всё равно model-relative, не причинность и не перенос на другие модели/субъекты |
| Донорский банк виден модели или пересекается с `fit` | Результат не считать donor-isolated доказательством; переделать split |
| Цель выбиралась по `verification_level` (legacy `verified`) | Только policy-level/историческое воспроизведение; не использовать как несмещённое подтверждение transport |
| `W=1` выдают за калиброванную вероятность или гарантию precision | Переформулировать: композит рабочих гейтов; привести coverage/precision/CI и замороженную политику |
| Нужна причинность, польза для человека, перенос на другие домены или превосходство над SOTA | Отказаться от такого заявления: доказательств нет (human eval и официальные TS-CF baselines не проводились; репликация 0/24) |

Отдельно: если модель имеет глобальные признаки, слабо чувствительные к
коротким локальным заменам, карточек может почти не быть. Например, на
ElectricDevices TEST `extra_trees_current12` при accuracy 0.550 дал L3+ 19/140
(13.6%) и L4+ 3/140 (2.1%), тогда как `mlp_flat` при accuracy 0.493 дал L3+
78/140 (55.7%) и L4+ 69/140 (49.3%)
([confirmatory_electric_devices_test_ru.md](confirmatory_electric_devices_test_ru.md)).
Это не повод «дотягивать» карточки: отсутствие рабочего интервала — честный
отказ.

## 4. Чек-лист проверок перед использованием

### 4.1 Реестр сожжённых TEST

Правило из [burned_tests.md](../../artifacts/burned_tests.md): официальные
TEST, которые уже открывались, нельзя переиспользовать для exploratory
тюнинга; для новой проверки нужен свежий TRAIN-split или новый unburned
датасет, а протокол должен быть заморожен до открытия TEST. Если открывается
новый official TEST, строка добавляется в реестр до его использования.

В card line сожжены (по состоянию на 21 декабря 2026):

- **ElectricDevices** — one-shot confirmatory TEST, 140 кейсов (20/class).
- **ProximalPhalanxOutlineAgeGroup** — frozen protocol аварийно прерван на
  стратифицированном отборе до оценки карточек (class 0 < 20 TEST-окон);
  TEST считается сожжённым, повтор с другим n запрещён.
- **Wafer** — one-shot confirmatory TEST, 40 кейсов (20/class cap).
- **LargeKitchenAppliances** — one-shot confirmatory TEST, 60 кейсов
  (20/class cap).
- **SyntheticControl** — clean leak-free one-shot TEST после исправления
  leakage, 120 кейсов (20/class).
- **MiddlePhalanxOutlineAgeGroup** — clean leak-free one-shot TEST, 60 кейсов
  (20/class); первый clean positive по обоим co-primary критериям (19 Dec).
- **DistalPhalanxOutlineAgeGroup**, **PowerCons**, **MiddlePhalanxTW** — clean
  leak-free one-shot TEST серии 22 Dec; MiddlePhalanxTW/H4 — второй clean
  positive; DPAG и PowerCons прошли criterion 1 и провалили criterion 2.
- **ProximalPhalanxTW** — TEST открыт и аварийно abort'нут (class0=2 окна
  <5, 0 карточек); сожжён.
- **FloodModeling1_disc** — clean leak-free one-shot TEST (SC6, 80 кейсов,
  40/40), **оба критерия PASS** (22 Dec); сожжён.
- **FloodModeling3_disc** — clean leak-free one-shot TEST (SC6, 80 кейсов,
  40/40, sibling-репликация), **оба критерия PASS** (22 Dec); сожжён.
- **AsphaltRegularityUni** — clean leak-free one-shot TEST (PV4, 80 кейсов,
  40/40, ragged T_cap=1500), criterion 1 PASS узко, criterion 2 FAIL; сожжён.
- **FloodModeling2_disc** — clean leak-free one-shot TEST (SC6, 55 кейсов
  40/15, public TEST 186/15), оба критерия FAIL; сожжён.
- **Computers** — clean leak-free one-shot TEST consensus k=4 vs k=2,
  60 кейсов (30/class).
- Ранее сожжены также серии `beacon_cd_2026_12_18` (ECG5000,
  SelfRegulationSCP1/2, FingerMovements) и
  `class_description_study_v3_test_2026_12_18` (Plane, LSST,
  ArticularyWordRecognition, Handwriting).

Оговорка из реестра: TEST-файлы могут лежать в кэше aeon как побочный эффект
загрузки, но не читались, кроме перечисленных случаев.

### 4.2 Донорская изоляция

- Модель обучается **только на `fit`**; донорский банк `donor` модель не
  видит. Это red-team исправление, зафиксированное в протоколах: сначала
  official TRAIN делится на `tr`/`va`, затем `tr` — на `fit`/`donor`.
- Рабочие доноры (по которым идёт поиск) и held-out/подтверждающие доноры
  должны быть разделены; для независимой проверки резервируются доноры, не
  участвующие ни в поиске, ни в выборе цели
  ([selection_leakage_correction_ru.md](selection_leakage_correction_ru.md)).
- Примеры фактических split'ов из подтверждающих протоколов:

| Протокол | TRAIN → `tr` / `va` | `tr` → `fit` / `donor` |
|---|---|---|
| ElectricDevices | 8926 → 6248 / 2678 | 4373 / 1875 |
| Wafer | 1000 → 700 / 300 | 490 / 210 |
| LargeKitchenAppliances | 375 → 262 / 113 | 183 / 79 |
| MiddlePhalanxOutlineAgeGroup | 400 → 280 / 120 | 196 / 84 |
| SyntheticControl | 300 → 210 / 90 | 147 / 63 |
| Computers | 250 → 175 / 75 | 122 / 53 |
| DistalPhalanxOutlineAgeGroup | 400 → 280 / 120 | 196 / 84 |
| PowerCons | 180 → 126 / 54 | 88 / 38 |
| ProximalPhalanxTW (aborted) | 400 → 280 / 120 | 196 / 84 |
| MiddlePhalanxTW | 399 → 279 / 120 | 195 / 84 |

Источники: [confirmatory_electric_devices_test_ru.md](confirmatory_electric_devices_test_ru.md),
[confirmatory_wafer_test_ru.md](confirmatory_wafer_test_ru.md),
[confirmatory_large_kitchen_test_ru.md](confirmatory_large_kitchen_test_ru.md),
[confirmatory_mpag_test_ru.md](confirmatory_mpag_test_ru.md),
[confirmatory_synthetic_control_test_ru.md](confirmatory_synthetic_control_test_ru.md),
[confirmatory_computers_test_ru.md](confirmatory_computers_test_ru.md),
[confirmatory_dpag_h1_test_ru.md](confirmatory_dpag_h1_test_ru.md),
[confirmatory_powercons_test_ru.md](confirmatory_powercons_test_ru.md),
[confirmatory_mtw_h4_test_ru.md](confirmatory_mtw_h4_test_ru.md),
[burned_tests.md](../../artifacts/burned_tests.md).

- CLI по умолчанию использует donor-isolated split: 70/30 official TRAIN,
  затем 70/30 `fit`/`donor`, окно берётся из validation
  ([api_cli_ru.md](api_cli_ru.md)).

### 4.3 Выбор целевого класса

- `explain_best_target` в текущем коде по умолчанию использует
  **`selection="working"`**: ранжирование только по working-признакам
  (`issued`, `working_confidence`, target probability after working splice,
  target probability before, target class). Held-out transport/seam/final
  гейты в выборе цели не участвуют. В CLI это `--target-selection working`
  (default).
- **`selection="verified"` — legacy-режим**, воспроизводящий ранжирование по
  `verification_level`, который включает held-out `transport_pass`, а также
  specificity, seam, noise и delay. Он оставлен для воспроизведения архивных
  политик и **не является leak-free**.
- **Erratum.** Замороженные протоколы ElectricDevices, Wafer и
  LargeKitchenAppliances использовали legacy `explain_best_target` с
  ранжированием по `verification_level`. Их числа остаются корректными как
  performance зарегистрированной issuance policy «как написано», но **не**
  являются несмещённой оценкой независимого held-out transport. Для чистого
  подтверждения нужен новый unburned TEST с `selection="working"` или
  фиксированной целью и отдельными confirmation-донорами
  ([selection_leakage_correction_ru.md](selection_leakage_correction_ru.md)).
- Масштаб эффекта на TRAIN (15 блоков, [selective_calibration_ru.md](selective_calibration_ru.md)):
  при строгом pre-transport выборе цели L3+ label rate падает, например,
  ElectricDevices MLP 0.767 → 0.600, ED LogReg 0.583 → 0.450, ED ET
  0.317 → 0.217, LargeKitchen LogReg 0.483 → 0.400, LargeKitchen ET adaptive
  0.567 → 0.433, ScreenType LogReg adaptive 0.483 → 0.433, Refrigeration MLP
  mixed 0.417 → 0.383; Wafer LogReg 0.583 → 0.583 (без изменения).
- Для бинарного Computers в clean TEST цель фактически фиксирована (единственный
  альтернативный класс), поэтому этот протокол не зависит от all-target
  ранжирования ([confirmatory_computers_test_ru.md](confirmatory_computers_test_ru.md)).

### 4.4 Уровень L0–L5 и гейты

- Проверяйте `verification_level`, `failure_reason` и все шесть гейтов в
  `card.json`, а также блок `specificity` (random flip rate, wrong-class) и
  `audit` (seam q99, range out, noise, delay).
- Не путайте:
  - **L3+ = valid portable** (transport + specificity);
  - **L4+ = `strong_except_delay`** (+ minimality, seam, noise);
  - **L5+ = `strong_with_delay`** (+ delay unchanged).
- Типичные причины отказа/неполного уровня: `no_working_interval`,
  `transport_failed`, `non_specific`, `seam_failed`, `noise_failed`,
  `delay_failed`. Delay — последний и часто проваливаемый гейт: например, в
  MPAG TEST `delay_failed` 5, `noise_failed` 14, `transport_failed` 12,
  `full_verified` 10 ([confirmatory_mpag_test_ru.md](confirmatory_mpag_test_ru.md));
  в Computers TEST k=4 `delay_failed` 30, `non_specific` 8,
  `transport_failed` 6 ([confirmatory_computers_test_ru.md](confirmatory_computers_test_ru.md)).

### 4.5 Оговорки по `W`

- `W` — композит audit-гейтов (среднее `specificity_calibrated_ranking`,
  `seam_working_pass`, `minimal`, `min(noise_ranking_both_flip/4,1)`), а не
  независимая вероятность; его цикличность и связь с L3/L4 описаны в §2.2.
  `selector="ranked_cal"` уже максимизирует тот же gate tuple при выборе
  кандидата/маски, а H4 использует ранг этого `W`. Поэтому criterion 2
  MiddlePhalanxTW/H4 (top-25% 32/32 L3+ и L4+) — post-verification
  gate-composite selection, частично «по построению», а не prospective
  pre-verification triage. «Clean leak-free» здесь означает отсутствие
  TEST-label leakage и подгонки под TEST (протокол/модель/фичи заморожены до
  открытия TEST), а не prospective-отбор; criterion 1 (L3+ 64.8%) этой
  цикличностью не затронут. Erratum: в замороженном протоколе MTW ошибочно
  стояли ProximalPhalanxTW TRAIN counts (16/109/58/20/17/180); фактические —
  57/84/43/30/25/160, на sampling/метрики не повлияло
  (`artifacts/confirmatory_mtw_h4_test_protocol_erratum_1_2026-12-22.md`).
- Если `W` используется как selective-политика, она должна быть **заранее
  зафиксирована** (threshold, top-up, признаки, калибровка), а отчёт — содержать
  coverage, precision, recall и Wilson CI на нетронутых данных.
- На clean TEST политики с `W=1` показали: SyntheticControl 67.4% @ 71.7%
  (criterion 2 FAIL), MPAG 88.2% @ 28.3% (secondary; primary — SC-core
  logistic+isotonic 90.5% @ 35.0%), Computers k=4 W top-25% L3+ 10/15=66.7%
  (вторично; primary SC6 top-25% 73.3%). Нельзя переносить development-оценки
  `W` на новые данные без проверки.
- Независимая confidence (`SC-core`: 12 non-gate признаков, L2 logistic,
  nested inner-LOSO C) — кандидат для будущего untouched TEST, но на weak
  T=720 после pre-transport поправки она не достигает 80% @ 25%; не
  представляйте её как подтверждённую замену `W`.

## 5. Как запустить CLI и replay

Ниже — только документированные команды из [api_cli_ru.md](api_cli_ru.md).
Скрипт `scripts/beacon_explain.py` читает **только official TRAIN split
aeon-набора или пользовательский NPZ**; официальный TEST не загружается.
Запускать из корня репозитория в настроенном Python-окружении.

### 5.1 Объяснить validation-окно и сохранить карточку

```bash
# объяснить validation-окно ElectricDevices и сохранить JSON/MD/PNG
python scripts/beacon_explain.py explain \
  --aeon-name ElectricDevices --model mlp_flat \
  --split-seed 20261219 --validation-position 0 \
  --all-target --attribution --out-dir /tmp/beacon_card
```

### 5.2 Воспроизвести и проверить карточку

```bash
# воспроизвести и проверить карточку (PASS/FAIL, exit code 1 при mismatch)
python scripts/beacon_explain.py replay \
  --card /tmp/beacon_card/card.json \
  --aeon-name ElectricDevices --model mlp_flat \
  --split-seed 20261219 --validation-position 0
```

Для replay нужно передать те же данные, split-параметры и модель, что и при
`explain`; конфиг карточки восстанавливается из JSON. При несовпадении
команда возвращает exit code 1.

### 5.3 Пользовательские массивы

```bash
# пользовательские массивы: NPZ с X/windows и y (опционально window),
# либо --window-npy с окном [T,C]
python scripts/beacon_explain.py explain \
  --train-npz my_train.npz --window-npy my_window.npy \
  --model extra_trees_current12 --out-dir /tmp/beacon_out
```

### 5.4 Что важно знать о параметрах

- По умолчанию split донорский: 70/30 official TRAIN, затем 70/30
  `fit`/`donor`, окно — validation; `--all-target` выбирает лучшую
  альтернативную цель.
- По умолчанию `--target-selection working` (working-only выбор цели);
  `--target-selection verified` — legacy-режим, включающий held-out transport;
  использовать только для воспроизведения старых политик и не для
  несмещённых оценок ([api_cli_ru.md](api_cli_ru.md),
  [selection_leakage_correction_ru.md](selection_leakage_correction_ru.md)).
- CLI поддерживает `--candidate-selection length_balanced|margin_top`
  ([diverse_audit_ru.md](diverse_audit_ru.md)); `length_balanced` — новый
  default, `margin_top` — legacy.
- `explain` сохраняет `card.json`, `card.md`, `card.png`; с `--attribution` —
  ещё `attribution.json` (интервальная Shapley-карта).

### 5.5 Python API (документированный минимум)

```python
import numpy as np
from sklearn.neural_network import MLPClassifier
from beaconxai import (
    BeaconExplainer, CardConfig, SklearnWindowAdapter,
    replay_card, plot_explanation,
)

model = SklearnWindowAdapter(
    MLPClassifier(hidden_layer_sizes=(64,), max_iter=80,
                  early_stopping=True, random_state=0),
    scale=True,
).fit(X_fit, y_fit)

explainer = BeaconExplainer(
    model, X_donor, y_donor,
    config=CardConfig(lengths=(5, 7, 9, 12, 16, 20, 24),
                      budget=25, n_random=100,
                      specificity_threshold=0.10, seed=20261219),
)

card = explainer.explain(x, target=1)               # фиксированная цель
card = explainer.explain_best_target(x)             # working-only выбор цели (default)
card = explainer.explain_best_target(x, selection="verified")  # legacy, не leak-free
attr = explainer.explain_segments(x, n_segments=12, method="shapley",
                                  budget=512)       # интервальная Shapley-карта

card.to_dict(); card.to_json(); card.to_markdown()
plot_explanation(card, x, path="card.png")
replay = replay_card(card.to_json(), model, X_donor, y_donor, x)
assert replay["ok"]
```

`BeaconExplainer` не требует, чтобы `X_train` совпадал с обучающей выборкой
модели: передавайте отдельный донорский банк, не виденный моделью.
`explain_segments(method="occlusion")` — дешёвая одиночная occlusion;
`method="shapley"` (default, budget 512) — coalition-replacement
Shapley-регрессия ([api_cli_ru.md](api_cli_ru.md)).

## 6. Практический чек-лист принятия решения

Отметьте пункты до того, как использовать карточку или число в отчёте:

- [ ] **Вопрос сформулирован точно:** нужна model-relative чувствительность
      (L1+), переносимость на held-out доноров (L2+), классовая специфичность
      (L3+), strong без delay (L4+) или устойчивость к сдвигу (L5+)?
- [ ] **TEST не сожжён** для этой задачи; проверено по
      [burned_tests.md](../../artifacts/burned_tests.md); новый TEST ещё не
      открывался или добавлен в реестр.
- [ ] **Донорская изоляция:** модель обучена на `fit`, донорский банк не виден
      модели; held-out/подтверждающие доноры отделены от рабочих.
- [ ] **Выбор цели leak-free:** `selection="working"` или фиксированная цель;
      если использован `verified` — результат помечен как историческая
      policy-level, а не независимое подтверждение.
- [ ] **Карточка выдана и воспроизводима:** `issued=true`, replay PASS,
      проверены `verification_level` и `failure_reason`.
- [ ] **Уровень соответствует заявлению:** L3+ не назван strong, L4 не назван
      delay-устойчивым; L0 — отказ без выдумывания объяснения.
- [ ] **Гейты проверены по JSON:** transport, specificity (random + wrong-class),
      minimality, seam/range, noise, delay; понятно, какой именно гейт не
      пройден.
- [ ] **`W` не используется как калиброванная вероятность;** если используется
      selective-политика, она заморожена и для неё приведены coverage,
      precision, recall и Wilson CI.
- [ ] **n и неопределённость учтены:** есть Wilson 95% CI; нижняя граница
      рассматривается отдельно от point-оценки; accuracy описана корректно
      (balanced subsample vs natural prevalence).
- [ ] **Нет post-hoc подгонки:** пороги/политика не менялись после TEST;
      раскрыты post-hoc выбор блока, ретраи, family overlap и erratum.
- [ ] **Формулировки ограничены:** model-relative, без причинности, истинной
      метки, human utility, универсальности и SOTA.
- [ ] **Если условия не выполнены:** честный отказ или статус
      exploratory/negative result, а не «подгонка» карточки.

**Итоговая развилка:**

| Что есть | Что можно сказать |
|---|---|
| L4+/L5+ на чистом протоколе с корректной изоляцией и выбором цели | Карточка прошла соответствующие гейты для этой модели/окна; указать точный уровень, n, CI и ограничения |
| L3 | Valid portable (transport + specificity), но не `strong_except_delay` / `strong_with_delay` |
| L2 | Только transport; специфичность не подтверждена |
| L1 | Только рабочий flip; не переносимость |
| L0 или провал нужного гейта | Отказ; сообщить `failure_reason` |
| Historical policy-level TEST с erratum | Только performance замороженной all-target политики; не независимое подтверждение transport |
| Нужны причинность / польза для человека / SOTA | Не утверждать; таких доказательств нет |

## 7. Чек-лист отчётности и аудита

Чтобы отчёт можно было проверить и воспроизвести, фиксируйте следующее.

**Протокол и происхождение**

- Дата/версия протокола, коммит и SHA-256 протокола/скрипта, статус TEST
  (unburned / burned) и запись в [burned_tests.md](../../artifacts/burned_tests.md).
- Датасет, число классов, длина ряда `T`, число каналов, размеры TRAIN/TEST;
  seed'ы и размеры `tr`/`va`/`fit`/`donor`; подтверждение, что модель обучалась
  только на `fit`, а донорский банк не виден модели.
- Модель и адаптер (например, `extra_trees_current12`, `logreg_flat`,
  `mlp_flat`), гиперпараметры; конфиг карточки: `lengths`, `budget`,
  `n_random`, `specificity_threshold`, `candidate_selection` (`length_balanced`
  или legacy `margin_top`), `max_intervals`, `taper`, `max_changed_fraction`,
  `noise_std_fraction`, `noise_repeats`, `delay_fraction`, per-case seed.
- Режим выбора цели (`working` / фиксированная цель / `verified` с оговоркой),
  правило сэмплирования TEST-окон, abort-правила, preflight.
- Для multi-donor: число доноров `k`, baseline, лимит бюджета, post-hoc выбор
  блока (если был) и family overlap.

**Результаты и неопределённость**

- `n` и распределение по классам; `issued`/refusal; распределение L0–L5;
  причины отказов/статусов (`failure_reason`).
- L3+, L4+, L5+ — числитель, знаменатель, процент, Wilson 95% CI; при
  необходимости exact binomial p против заранее заданного `H0` (например,
  p=0.20 или p=0.30 — указывать, какой именно).
- Accuracy с точным определением: на сбалансированной подвыборке
  (class-balanced accuracy / macro recall) или при естественной
  распространённости; не сравнивать напрямую метрики с разным балансом
  классов (пример ED: TEST 0.493 на 20/class vs val 0.678 при natural
  prevalence).
- Стоимость: средние/максимальные вызовы окон модели, секунды на карточку,
  budget skips/truncation.
- Гетерогенность по классам, если есть (пример MPAG: L4+ 7/5/3 по классам;
  ED: class4 L3+ 5/20 при общем 55.7%).

**Selective-политика**

- Точное определение политики: `W=1`, top-25% (`k=ceil(0.25*n)`), SC-core
  logistic+isotonic (порог 0.50 + top-up), порог и признаки; была ли политика
  заморожена до TEST.
- Coverage, precision, recall (абсолютные числа и CI) для основного и
  вторичных вариантов; что было co-primary, а что secondary/post-hoc.
- Не подменять проваленный primary критерий удачным secondary (пример
  SyntheticControl: top-25% 83.3% @ 25% — secondary, не заменяет проваленный
  primary W=1 67.4%).
- Для `W` явно писать, что это композит рабочих гейтов, а не калиброванная
  вероятность.

**Отрицательные результаты и раскрытия**

- Все проваленные критерии и отрицательные результаты сообщать явно
  (SyntheticControl criterion 2 FAIL; Computers k=4 criterion 2 FAIL;
  replication 0/24; adaptive ET на LargeKitchen TEST; weak T=720 selective;
  boundary refinement withdrawn и т.д.).
- Раскрывать erratum по target-selection leakage, post-hoc выбор блока
  (Computers), ретраи скрипта (MPAG), пересечение семейств (bone-age; UCR
  DEVICE для Computers), сожжённые TEST и отсутствие human eval/официальных
  TS-CF baselines.
- Для сравнений с прокси-методами указывать, что официальные Native
  Guide/DiscoX/FastPACE/CoMTE не запускались; для заявлений о ранжировании
  приводить сравнение с `random_geometry_matched` (см. §8).

**Артефакты**

- Сохраняйте `card.json`, `card.md`, `card.png`, `attribution.json` (если
  использовался), `report.json`, результат replay и ссылки на протокол/скрипт.
- Если открывается новый official TEST — добавьте строку в
  [burned_tests.md](../../artifacts/burned_tests.md) до использования.

## 8. Ограничения и отрицательные результаты

Это не приложение «для полноты», а существенная часть доказательной базы.
Ниже — конкретные факты из сохранённых отчётов.

### 8.1 Подтверждающие TEST: четыре clean positive и шесть неудачных (плюс один abort)

| TEST (clean leak-free) | n | Accuracy | L3+ | L4+ | L5+ | Selective (primary) | Итог |
|---|---:|---:|---:|---:|---:|---|---|
| MiddlePhalanxOutlineAgeGroup | 60 | 0.500 | **48.3%** (29/60) | 25.0% (15/60) | 16.7% (10/60) | SC-core logistic+isotonic: **90.5% @ 35.0%** (19/21) | **оба критерия PASS** |
| SyntheticControl | 120 | 0.892 | **50.0%** (60/120) | 47.5% (57/120) | 4.2% (5/120) | W=1: **67.4% @ 71.7%** (58/86) | criterion 1 PASS, **criterion 2 FAIL** |
| Computers (consensus k=4) | 60 | 0.4667 | **68.3%** (41/60) | 63.3% (38/60) | 13.3% (8/60) | frozen SC6 top-25%: **73.3% @ 25%** (11/15) | criterion 1 PASS, **criterion 2 FAIL** |
| DistalPhalanxOutlineAgeGroup | 55 | 0.636 | **45.5%** (25/55) | 21.8% (12/55) | 9.1% (5/55) | H1 top-25%: **78.6% @ 25.5%** (11/14) | criterion 1 PASS, **criterion 2 FAIL** |
| PowerCons | 120 | 0.983 | **56.7%** (68/120) | 52.5% (63/120) | 25.0% (30/120) | short-mask top-25%: **73.3% @ 25%** (22/30) | criterion 1 PASS, **criterion 2 FAIL** |
| MiddlePhalanxTW (H4) | 128 | 0.500 | **64.8%** (83/128) | 43.8% (56/128) | 15.6% (20/128) | H4 top-25%: **100% @ 25%** (32/32) | **оба критерия PASS** (post-verification gate-composite selection; см. §4.5) |
| FloodModeling1_disc (SC6) | 80 | 0.925 | **60.0%** (48/80) | 57.5% (46/80) | 16.3% (13/80) | SC6 top-25%: **95.0% @ 25%** (19/20) | **оба критерия PASS** (gate-conditioned SC6 caveat; см. §4.5) |
| FloodModeling3_disc (SC6) | 80 | 0.9125 | **47.5%** (38/80) | 42.5% (34/80) | 2.5% (2/80) | SC6 top-25%: **95.0% @ 25%** (19/20) | **оба критерия PASS** (sibling; gate-conditioned caveat) |
| AsphaltRegularityUni (PV4) | 80 | 0.9875 | **33.8%** (27/80) | 30.0% (24/80) | 8.8% (7/80) | PV4 top-25%: **60.0% @ 25%** (12/20) | criterion 1 PASS narrowly, **criterion 2 FAIL** |
| FloodModeling2_disc (SC6) | 55 | 0.9273 | **21.8%** (12/55) | 21.8% (12/55) | 1.8% (1/55) | SC6 top-25%: **78.6% @ 25.5%** (11/14) | **оба критерия FAIL** (public TEST 186/15; class0 0/40) |

Источники: [confirmatory_mpag_test_ru.md](confirmatory_mpag_test_ru.md),
[confirmatory_synthetic_control_test_ru.md](confirmatory_synthetic_control_test_ru.md),
[confirmatory_computers_test_ru.md](confirmatory_computers_test_ru.md),
[confirmatory_dpag_h1_test_ru.md](confirmatory_dpag_h1_test_ru.md),
[confirmatory_powercons_test_ru.md](confirmatory_powercons_test_ru.md),
[confirmatory_mtw_h4_test_ru.md](confirmatory_mtw_h4_test_ru.md),
[confirmatory_flood_sc6_test_ru.md](confirmatory_flood_sc6_test_ru.md),
[audit_benchmark_ru.md](audit_benchmark_ru.md).

**MPAG (первый clean positive; 19 Dec):**

- L3+ 29/60 = 48.3%, Wilson [36.2%; 60.7%], exact binomial p=8.15e-7 против
  p=0.20; L4+ 15/60 = 25.0%; L5+ 10/60 = 16.7%.
- Selective SC-core: 21/60 coverage 35.0%, hits 19, precision 90.5%
  (Wilson [71.1%; 97.3%]), recall 65.5%, top-up added 0.
- Оговорки: n=60; accuracy 0.500; Wilson lower 71.1% < 80%; L4+ 25.0% ниже
  неформального ориентира 30–50%; bone-age family overlap; два неудачных
  старта скрипта до финального прогона (протокол/модель/пороги не менялись);
  TEST сожжён, повторный тюнинг запрещён. Это **первый clean leak-free
  положительный результат по обоим замороженным co-primary критериям**, но не
  универсальное подтверждение метода.

**MiddlePhalanxTW / H4 (второй clean positive; 22 Dec):**

- n=128 (6 классов, cap 30/class; selected 25/30/23/11/9/30); issued
  115/128 = 89.8%; accuracy 0.500.
- Criterion 1 PASS: L3+ 83/128 = 64.8% (Wilson [56.2%; 72.6%], p=3.97e-28
  против 0.20); L4+ 56/128 = 43.8%; L5+ 20/128 = 15.6%.
- Criterion 2 PASS: H4 top-25% 32/128 = 25% coverage, L3+ 32/32 = 100%
  (Wilson [89.3%; 100%]), L4+ 32/32, L5+ 14/32; secondary W top-25% 26/32 =
  81.3%.
- Оговорки: post-hoc TRAIN выбор; bone-age family overlap; n=128 и class
  imbalance (class5 7/30 L3+); **criterion 2 — post-verification
  gate-composite selection** (см. §4.5 и erratum по TRAIN counts); TEST сожжён.

**FloodModeling1_disc / SC6 (третий clean positive; 22 Dec):**

- n=80 (40/40; public TEST 151/51), accuracy 0.925, issued 72/80; L3+
  48/80 = 60.0% (Wilson [49.0%;70.0%], p=5.83e-15 vs 0.20), L4+ 46/80 =
  57.5%, L5+ 13/80 = 16.3%.
- Критерий 2 PASS: SC6 top-25% 20/80 (coverage 25%), L3+ 19/20 = 95.0%
  (Wilson [76.4%;99.1%]), L4+ 18/20 = 90%, L5+ 3/20; per-class L3+:
  class0 14/40 (35%), class1 34/40 (85%); top-25% на 18/20 из класса 1.
- Оговорки: post-hoc TRAIN выбор; SC6 использует post-edit/gate-conditioned
  признаки (`p_target_after`, `margin_top1_top2_after`, `interval_len_frac`,
  selected-mask geometry) и `ranked_cal` максимизирует gate tuple, поэтому
  criterion 2 — gate-conditioned composite selection частично «по
  построению»; «leak-free» = нет утечки TEST-меток; erratum W 24/45 (L3+
  27/45) и review PASS; TEST сожжён.

**FloodModeling3_disc / SC6 (четвёртый clean positive; 22 Dec):**

- n=80 (40/40; public 126/58), accuracy 0.9125, issued 72/80; L3+ 38/80 =
  47.5% (Wilson [36.9;58.3], p=3.10e-8 vs 0.20), L4+ 34/80 = 42.5%, L5+
  2/80 = 2.5%; SC6 top-25% 20/80, L3+ 19/20 = 95.0% (Wilson [76.4;99.1]),
  L4+ 16/20; top-25% 20/20 class 1 (class0 L3+ 8/40 vs class1 30/40).
- Оговорки: sibling FloodModeling1_disc, exploratory balanced-dev deviation,
  post-hoc TRAIN, gate-conditioned SC6; review PASS, erratum; TEST сожжён.

**AsphaltRegularityUni / PV4 (criterion 2 FAIL; 22 Dec):**

- n=80 (40/40; public 370/381), accuracy 0.9875, issued 74/80; L3+ 27/80 =
  33.75% (Wilson [24.3;44.6], p=0.00276) — criterion 1 PASS узко; L4+ 24/80
  = 30.0%, L5+ 7/80 = 8.75%; PV4 top-25% 20/80, L3+ 12/20 = 60.0% (Wilson
  [38.7;78.1]), L4+ 9/20 — criterion 2 FAIL; dev PV4 88.9% LOSO/84.4% WG не
  перенёсся; ragged T_cap=1500; PV4 pre-verification без W/post-edit, но
  residual target-selection conditioning; TEST сожжён.

**FloodModeling2_disc / SC6 (оба FAIL; 23 Dec):**

- n=55 (40/15; public TEST 186/15), accuracy 0.9273; L3+ 12/55 = 21.8%
  (class0 0/40 vs class1 12/15), L4+ 12/55, L5+ 1/55; SC6 top-25% 11/14 =
  78.6%; dev 93.3% → TEST 78.6%; sibling family, exploratory deviation,
  gate-conditioned SC6; TEST сожжён.

**SyntheticControl (criterion 2 FAIL):**

- L3+ 60/120 = 50.0%, Wilson [41.2%; 58.8%], p=2.26e-13 против 0.20;
  L4+ 47.5%, L5+ 4.2%.
- Замороженная selective-политика W=1 дала 58/86 = 67.4% (Wilson [57.0%;
  76.4%]) при coverage 71.7% — ниже 80%. Это провал criterion 2; оба
  co-primary критерия не выполнены → подтверждающего положительного результата
  нет. Development-оценка W=1 была 84.8% @ 76.7% на 60 парах: оптимизм
  development не перенёсся на 120 TEST-кейсов.
- Secondary top-25% 25/30 = 83.3% @ 25% не заменяет проваленный primary и не
  является основанием для post-hoc смены политики; TEST сожжён.

**Computers (k=4; criterion 2 FAIL):**

- Primary k=4: issued 55/60; L3+ 41/60 = 68.3%, Wilson [55.8%; 78.7%],
  p=1.05e-9 против 0.30; L4+ 38/60 = 63.3%; L5+ 8/60 = 13.3%; transport среди
  issued 49/55 = 89.1%, Wilson [78.2%; 94.9%] → criterion 1 PASS.
- Frozen `SC6_rankavg` top-25% L3+ 11/15 = 73.3% (Wilson [48.0%; 89.1%]) —
  ниже 80% → criterion 1 PASS, criterion 2 FAIL; подтверждающего
  положительного результата нет.
- Baseline k=2 на тех же TEST-кейсах: L3+ 40/60 = 66.7%, L4+ 35/60 = 58.3%,
  **L5+ 18/60 = 30.0%**, SC6 top-25% **13/15 = 86.7%** (выше k=4).
- k=4 не дал значимого прироста L3+ (40→41, McNemar p=1.0) или L4+ (35→38,
  p=.607); L5+ хуже (18→8, p=.021), delay-unchanged среди both-issued хуже
  (27→11, p=.000145), transport среди both-issued 45→49 (p=.344),
  specificity 49→46 (p=.453); calls +27.6% (17731 vs 13901), budget skips
  18 vs 0. **k=4 не внедрять**: default остаётся k=2; в код пакета k=4 не
  интегрирован.
- Оговорки: n=60; один замороженный split/seed; accuracy 0.4667; post-hoc
  выбор блока Computers/logreg/mixed из 5 combos раскрыт; family overlap UCR
  DEVICE; TEST сожжён. В `report.json` есть техническая оговорка к именам
  вложенных secondary-полей top-25 `L3_hits`/`L4_hits`; корректные значения —
  в `primary_criteria.criterion2_selective_SC6.top25` (L3_hits=11, L4_hits=9,
  L4_precision=0.60), выводы не затронуты.

**DPAG и PowerCons (criterion 2 FAIL; 22 Dec):**

- DPAG (n=55): L3+ 25/55 = 45.5% (p=1.78e-5), L4+ 12/55 = 21.8%; H1 top-25%
  11/14 = 78.6% (coverage 25.5%) — не хватило одного хита до 80%.
- PowerCons (n=120): L3+ 68/120 = 56.7% (p=1.11e-18), L4+ 63/120 = 52.5%,
  L5+ 30/120 = 25.0%; short-mask top-25% 22/30 = 73.3%.
- ProximalPhalanxTW TEST открыт и аварийно abort'нут по pre-registered
  правилу (class0=2 окна <5), 0 карточек, метрик нет; TEST сожжён.

### 8.2 Внешняя репликация MPAG-рецепта: 0/24

- Проверяли тот же замороженный рецепт: `selection="working"`,
  `candidate_selection="length_balanced"`, donor-isolated splits, 12
  working-only SC-core признаков → median/z-score → L2
  `LogisticRegression(C=0.03)` → isotonic → threshold 0.50 + top-up до
  `ceil(0.25*n)`, без подбора C/признаков/порогов.
- 4 unburned кандидата (ProximalPhalanxTW, Computers,
  DistalPhalanxOutlineAgeGroup, SemgHandSubjectCh2) × 3 модели × 2 config =
  24 блока; TRAIN-only, TEST не открывался.
- **0/24 блоков прошли полный gate** (L3+ ≥30% и selective precision ≥80% @
  coverage ≥25% одновременно в LOSO и window-grouped CV). В window-grouped
  CV ни один не достиг 80%; максимум 78.1% (25/32) у
  DistalPhalanxOutlineAgeGroup/ET/short7 (при L4+ всего 5.0%).
- Near-miss Computers/logreg/mixed: L3+ 53.3%, L4+ 51.7%, но selective
  66.7% (порог 80%). Вывод: репликация именно MPAG-рецепта дала 0/24;
  MPAG остаётся первым clean положительным кейсом (второй — MiddlePhalanxTW/H4,
  22 Dec); универсальный надёжный selective-механизм не подтверждён; в рамках
  этой репликации новые TEST не открывались
  ([replication_negative_ru.md](replication_negative_ru.md),
  [audit_benchmark_ru.md](audit_benchmark_ru.md)).

### 8.3 Три исторических TEST: policy-level с erratum

- ElectricDevices (`mlp_flat`, n=140): accuracy 0.493, L3+ 55.7% (78/140),
  L4+ 49.3% (69/140), L5+ 16.4% (23/140), W=1 84.1% @ 58.6% (69/82,
  Wilson [74.7%; 90.5%]).
- Wafer (`logreg_flat`, n=40): accuracy 0.775, L3+ 57.5% (23/40), L4+ 57.5%
  (23/40), L5+ 30.0% (12/40), top-25% k=10 80.0% @ 25% (8/10, Wilson [49.0%;
  94.3%]); W=1 74.2% @ 77.5%.
- LargeKitchenAppliances (`logreg_flat`, n=60): accuracy 0.533, L3+ 43.3%
  (26/60), L4+ 36.7% (22/60), L5+ 8.3% (5/60), top-25% k=15 100.0% @ 25%
  (15/15, Wilson [79.6%; 100.0%]); W=1 95.7% @ 38.3%.
- Все три формально прошли замороженные co-primary критерии по point-оценкам,
  но использовали legacy `explain_best_target` с ранжированием по
  `verification_level`, включающему held-out transport. Поэтому это
  **performance замороженной issuance policy**, а не несмещённая оценка
  независимого held-out transport
  ([selection_leakage_correction_ru.md](selection_leakage_correction_ru.md),
  [confirmatory_electric_devices_test_ru.md](confirmatory_electric_devices_test_ru.md),
  [confirmatory_wafer_test_ru.md](confirmatory_wafer_test_ru.md),
  [confirmatory_large_kitchen_test_ru.md](confirmatory_large_kitchen_test_ru.md)).
- Дополнительно: adaptive lengths `extra_trees_adaptive` на LargeKitchen TEST
  провалился — L3+ 15/60 (25.0%), L4+ 10/60 (16.7%) против development
  34/60 и 21/60; PPAG TEST сожжён аварийно прерванным протоколом (0 карточек
  оценено).

### 8.4 Accuracy ≠ counterfactual validity

На 42 clean development-блоках (clean TEST-строки добавлены отдельно)
([audit_benchmark_ru.md](audit_benchmark_ru.md)):

| Связь | n | Spearman ρ | p | Pearson r | p |
|---|---:|---:|---:|---:|---:|
| accuracy vs L3+ | 42 | −0.039 | 0.805 | −0.180 | 0.255 |
| accuracy vs L4+ | 42 | −0.270 | 0.084 | **−0.573** | **7.4e-5** |
| accuracy vs L4+ (+ 10 primary clean TEST) | 52 | −0.085 | 0.549 | −0.185 | 0.188 |
| accuracy vs L3+ (+ clean TEST) | 57 | −0.103 | 0.446 | −0.230 | 0.085 |
| accuracy vs L4+ (+ clean TEST) | 57 | −0.137 | 0.309 | −0.226 | 0.091 |

n=57 включает повторные clean-TEST строки (15 строк из 10 протоколов на одних
и тех же окнах), поэтому p-значения без кластерной поправки описательные;
для десяти primary clean-TEST строк n=52: Spearman p≈.549, Pearson p≈.188. Положительной
связи нет; линейная корреляция accuracy с L4+ отрицательная
(в основном за счёт глобальных 12 признаков, дающих высокую accuracy, но
низкую локальную контрфактическую валидность). Spearman слабее; универсальный
«закон» заявлять нельзя, но тезис «высокая accuracy не является положительным
предиктором объяснимости и не гарантирует её» подтверждается. Средние по семействам (14 clean dev блоков на
модель): `extra_trees_current12` accuracy 0.777, L3+ 0.317, L4+ 0.164,
L5+ 0.049; `logreg_flat` 0.729 / 0.345 / 0.189 / 0.087; `mlp_flat`
0.690 / 0.269 / 0.155 / 0.063. Контрасты: Wafer TEST ET accuracy 0.975 при
L4+ 12.5% vs LogReg accuracy 0.775 при L4+ 57.5%; ED TEST ET accuracy 0.550
при L4+ 2.1% vs MLP accuracy 0.493 при L4+ 49.3%.

### 8.5 Ранжирование, прокси-базлайны и официальные baseline

- В TRAIN-сравнении при одинаковом лимите 5000 окон на кейс (180 пар; это
  не равные фактические calls: средние BEACON 2654 против 497–915 у прокси)
  прокси-методы дают высокий raw flip (NG 180/180, SHAP 176/180, LIME
  148/180), но verified L4+ лишь 16/180 (8.9%), 18/180 (10.0%), 1/180
  (0.6%) против 63/180 (35.0%) у legacy BEACON (`beacon_fixed`/margin).
  Это подтверждает ценность verification gates, но не превосходство
  над официальными TS-CF baseline и не является равным реальным бюджетом.
- **Negative result:** `random_geometry_matched` (случайные 25 кандидатов
  вместо top-25 по margin) дал 82/180 L3+ и 65/180 L4+ против 74/180 и
  63/180 у margin. Старое margin-ранжирование не лучше случайного отбора;
  вклад идёт от gate/audit pipeline и selective-политики.
- Исправление `length_balanced` (round-robin по длинам, лучший margin внутри
  длины) дало 90/180 L3+, 76/180 L4+, 15/180 L5+ (0 регрессий против margin,
  лучше random); внедрён default, но это exploratory (seed 20261219
  подсмотрен, Amendment A1), TEST не проводился.
- Официальные Native Guide / DiscoX / FastPACE / CoMTE с подсчётом вызовов
  модели не запускались; SOTA-заявления против них не делаются. SHA-256
  протоколов и точные конфиги — в исходных отчётах и
  [audit_benchmark_ru.md](audit_benchmark_ru.md).

### 8.6 `W`, weak T=720 и прочие отрицательные результаты

- `W` цикличен и не является калиброванной вероятностью; независимая
  confidence не достигла 80% @ 25% на weak T=720 после pre-transport поправки.
  ScreenType LogReg до поправки давал SC-core 0.867 @ 25% L3+ и SC-full 0.933
  L4+, но после строгого pre-transport выбора цели всё падает ≤0.733;
  Refrigeration — W 0.533 (и ниже у независимых вариантов); положительный
  ScreenType-сигнал зависел от leakage
  ([selective_calibration_ru.md](selective_calibration_ru.md)).
- Weak T=720 (RefrigerationDevices, ScreenType): adaptive/mixed длины подняли
  validity до 40–47% L3+/L4+, но selective <80% (W=1 L4+ 0.60/0.72; top25
  0.53/0.73); TEST этих наборов не открывались.
- Boundary refinement не подтверждён: при 30 random-контролях суммарно
  4→3 из 180 пар, число strong-кандидатов упало 78→4.
- v1 occlusion хуже KernelSHAP/LIME по deletion AUC и stability; интерпретируемые
  модели BEACON-C/R/CD и описания классов не превзошли сильные baseline;
  prototype-donor/LogisticRegression на current12 и др. дали 0–2 strong
  ([OVERVIEW_ru.md](OVERVIEW_ru.md), [audit_benchmark_ru.md](audit_benchmark_ru.md)).
- В сводном benchmark 82 строки: 42 clean development-блока, 15 clean TEST-строк
  (MPAG ×2, SyntheticControl ×4, Computers k=4/k=2, DPAG, PowerCons,
  MiddlePhalanxTW, FloodModeling1/2/3_disc, AsphaltRegularityUni), 10 historical
  policy-level TEST-строк и 15 historical all-target development-строк
  ([audit_benchmark_ru.md](audit_benchmark_ru.md)).
- **Чего нет:** человеческой оценки полезности карточек; официальных TS-CF
  baseline на равном бюджете; универсального selective-механизма;
  подтверждённой внешней репликации MPAG; причинной/физической интерпретации;
  гарантий переноса на другие модели, субъекты или домены. Для более сильного
  method-claim нужна новая идея и новые независимые данные, а не тюнинг
  текущих порогов на сожжённых TEST
  ([audit_benchmark_ru.md](audit_benchmark_ru.md),
  [replication_negative_ru.md](replication_negative_ru.md)).

### 8.7 Как позиционировать работу

Наиболее честный вклад по сохранённым документам:

1. **Протокол верификации и selective issuance** для контрфактических
   интервальных объяснений временных рядов: donor-isolation, held-out
   transport, калиброванная specificity, seam/noise/delay, L0–L5, отказ,
   replay, API/CLI.
2. **Risk–coverage / selective-политика:** без калибровки выдача объяснений
   нестабильна; selective policy нужно калибровать и проверять на свежих
   данных.
3. **Эмпирический тезис accuracy ≠ counterfactual validity** с
   количественными данными по трём семействам моделей и нескольким датасетам.
4. **Честный negative-results/benchmark пакет:** burned TEST registry, erratum
   по утечке, прокси-конкуренты, слабые места.

Это **не** статья «новый SOTA-метод объяснений»: универсальный метод не
подтверждён (два clean positive из шести clean TEST-протоколов — MPAG и
MiddlePhalanxTW/H4, оба на bone-age family с post-hoc TRAIN выбором;
репликация MPAG-рецепта 0/24). Для более сильного заявления нужны новые независимые данные, формальная
калибровка selective risk, локально-чувствительные модели, официальные
TS-CF baseline и human evaluation ([audit_benchmark_ru.md](audit_benchmark_ru.md)).

## 9. Как формулировать утверждения: примеры

| Нельзя писать/говорить | Корректная формулировка |
|---|---|
| «BEACON объясняет причину решения модели» | «Карточка показывает локальную чувствительность данной модели к замене указанных интервалов донорскими фрагментами класса B на данном окне; она не устанавливает причинность или истинную метку» |
| «BEACON превосходит SHAP/LIME/SOTA» | «В TRAIN-сравнении при одинаковом лимите 5000 окон на кейс (но не равных фактических calls) verified L4+ у legacy BEACON был выше прокси-базлайнов; официальные TS-CF baselines не запускались, SOTA-вывод не делается» |
| «MPAG доказал универсальность метода» | «MPAG (n=60; L3+ 48.3%; selective 90.5% @ 35.0%) и MiddlePhalanxTW/H4 (n=128; L3+ 64.8%; top-25% 32/32) — два clean leak-free TEST, прошедшие оба замороженных co-primary критерия, оба на bone-age family с post-hoc TRAIN выбором; criterion 2 MTW — post-verification gate-composite selection; репликация MPAG-рецепта 0/24, поэтому универсальный метод не подтверждён» |
| «Три TEST подтвердили независимую transport-переносимость» | «Три исторических TEST (ED/Wafer/LargeKitchen) — policy-level результаты с erratum по target-selection leakage; как несмещённое подтверждение transport они не используются» |
| «`W=1` — уверенность 100% / гарантия precision» | «`W` — композит рабочих гейтов; `W=1` не калиброванная вероятность. Для selective-заявлений нужна замороженная политика и coverage/precision/CI на нетронутых данных» |
| «SyntheticControl/Computers подтвердили selective-политику» | «SyntheticControl и Computers k=4 прошли criterion 1, но провалили selective criterion 2 (67.4% и 73.3% < 80%); подтверждающего положительного результата нет» |
| «k=4 лучше k=2» | «На clean Computers TEST k=4 не превзошёл k=2 (L5+ 8/60 vs 18/60; delay-unchanged 11 vs 27; calls +27.6%); k=4 не внедрён, default — k=2» |
| «Карточки полезны людям / применимы в клинике» | «Человеческая оценка полезности не проводилась; карточка валидна относительно модели и данного окна» |
| «Метод не зависит от модели» | «Модель-агностичность проверена на адаптерах ExtraTrees current12, LogReg flat, MLP flat; на глобальных признаках, слабо чувствительных к локальным заменам, карточек может не быть» |
| «MPAG-рецепт воспроизводится» | «Внешняя репликация MPAG-рецепта дала 0/24 блоков; MPAG и MiddlePhalanxTW/H4 остаются единичными clean positive на bone-age family» |

## 10. Источники

Основные документы, на которых построено руководство:

- [README.md](../../README.md) — статус, сводные таблицы, ограничения.
- [OVERVIEW_ru.md](OVERVIEW_ru.md) — обзор состояния, что пробовали, что не
  так.
- [audit_benchmark_ru.md](audit_benchmark_ru.md) — сводный audit benchmark.
- [confirmatory_mpag_test_ru.md](confirmatory_mpag_test_ru.md) — clean TEST
  MPAG.
- [confirmatory_synthetic_control_test_ru.md](confirmatory_synthetic_control_test_ru.md)
  — clean TEST SyntheticControl.
- [confirmatory_computers_test_ru.md](confirmatory_computers_test_ru.md) —
  clean TEST Computers (k=4 vs k=2).
- [confirmatory_dpag_h1_test_ru.md](confirmatory_dpag_h1_test_ru.md) — clean
  TEST DPAG (H1 selective, criterion 2 FAIL).
- [confirmatory_powercons_test_ru.md](confirmatory_powercons_test_ru.md) —
  clean TEST PowerCons (short-mask selective, criterion 2 FAIL).
- [confirmatory_mtw_h4_test_ru.md](confirmatory_mtw_h4_test_ru.md) — clean
  TEST MiddlePhalanxTW (H4 selective, оба критерия PASS).
- [confirmatory_flood_sc6_test_ru.md](confirmatory_flood_sc6_test_ru.md) —
  clean TEST FloodModeling1_disc (SC6 selective, оба критерия PASS;
  gate-conditioned caveat).
- [confirmatory_flood3_sc6_test_ru.md](confirmatory_flood3_sc6_test_ru.md) —
  clean TEST FloodModeling3_disc (SC6, sibling replication, оба критерия PASS).
- [confirmatory_asphalt_pv4_test_ru.md](confirmatory_asphalt_pv4_test_ru.md)
  — clean TEST AsphaltRegularityUni (PV4, criterion 1 PASS narrowly,
  criterion 2 FAIL).
- [confirmatory_flood2_sc6_test_ru.md](confirmatory_flood2_sc6_test_ru.md) —
  clean TEST FloodModeling2_disc (SC6, оба критерия FAIL).
- [review_flood_positive_2026_12_22.md](../../artifacts/review_flood_positive_2026_12_22.md)
  — независимый review Flood positive (PASS).
- [test_usage_audit_2026_12_22.md](../../artifacts/test_usage_audit_2026_12_22.md)
  — аудит старых открытий official TEST.
- [confirmatory_electric_devices_test_ru.md](confirmatory_electric_devices_test_ru.md)
  — исторический policy-level TEST с erratum.
- [confirmatory_wafer_test_ru.md](confirmatory_wafer_test_ru.md) —
  исторический policy-level TEST с erratum.
- [confirmatory_large_kitchen_test_ru.md](confirmatory_large_kitchen_test_ru.md)
  — исторический policy-level TEST с erratum.
- [selection_leakage_correction_ru.md](selection_leakage_correction_ru.md) —
  erratum по target-selection leakage.
- [selective_calibration_ru.md](selective_calibration_ru.md) — критика `W` и
  независимая selective-калибровка.
- [api_cli_ru.md](api_cli_ru.md) — Python API, CLI, replay, визуализация.
- [card_graded_selective_ru.md](card_graded_selective_ru.md) — определения
  L0–L5 и `W`.
- [practical_results_ru.md](practical_results_ru.md) — что содержит карточка.
- [replication_negative_ru.md](replication_negative_ru.md) — внешняя
  репликация 0/24.
- [diverse_audit_ru.md](diverse_audit_ru.md) — `length_balanced` и
  `candidate_selection`.
- [burned_tests.md](../../artifacts/burned_tests.md) — реестр сожжённых TEST.
- [audit benchmark report.json](../../artifacts/audit_benchmark_2026_12_19/report.json)
  и [report.md](../../artifacts/audit_benchmark_2026_12_19/report.md).
- [selective calibration report.json](../../artifacts/selective_calibration_2026_12_19/report.json).

Отчёты подтверждающих запусков: `artifacts/confirmatory_*_2026_12_*/report.json`
(точные пути — в соответствующих документах и в
[burned_tests.md](../../artifacts/burned_tests.md)).

---

## Обновление 2026-12-28: внешние one-shot тесты gate v2 и практический вердикт

После серии v1 добавлены три замороженных внешних TEST под pooled gate v2 (m=8/k=4), все сожжены:

| TEST | L3+^pool (критерий 1) | Selective policy (критерий 2) | Статус |
|---|---:|---:|---|
| PTB-XL fold 10 (ECG) | 105/200 = 52.5% (p=2.29e-24) | 3/50 = 6.0% (scoring flaw) | PARTIAL |
| CinC 2017 (ECG) | 103/200 = 51.5% (p=4.35e-23) | 33/50 = 66.0% | PARTIAL |
| Sleep-EDF Expanded (sleep EEG, arch4 working-panel voting) | 120/200 = 60.0% (p=4.63e-35) | 24/50 = 48.0% | PARTIAL |

Sleep-EDF: 6 субъектов, balanced accuracy 0.720, issued 174/200, transport 130/174=74.7%, specificity 162/174=93.1%; fixed margin policy 48.0% оказалась ниже random all-case (60.0%) и issued-only (68.9%). Arch4 улучшил 13-датасетный TRAIN/val dev bench (L3+^pool 43.0% vs 27.4%), но selective issuance не спас. **Практический вывод:** карточки BEACON можно использовать как **audit-only** инструмент с явным отказом и проверкой переноса; автоматическая selective issuance, deployment, причинные/клинические заявления не обоснованы. Подробности: `docs/beacon_2026/paper_q1_v2_en.md` (Table 2, §5.9), `artifacts/external_sleepedf_2026_12_27/test_report.json`, `.research/APPLIED_DOMAIN_ANALYSIS.md`.

### Пакетный audit-режим CLI (2026-12-28)

```bash
python scripts/beacon_explain.py audit   --train-npz <train_val_pool.npz> --model extra_trees_current12   --limit 30 --out-dir beacon_audit --save-cards
```

Пишет `audit_report.json`/`audit_report.md`, `review_form_template.csv` (строки card/refusal под ревьюера) и (опционально, `--save-cards`/`--save-plots`) `cards/card_<id>.{json,md,png}`: issued/refused, L0–L5, failure reasons, gate counts, calls/window, время, SHA-256 входного NPZ. Это **audit-only** отчёт для baseline BeaconExplainer v1 (2 рабочих донора, 2/2); пороги selective issuance не заявляются. Демонстрация пилотного бандла (8 окон, 30 Dec): `artifacts/practical_pilot_template_demo_2026_12_30/`. Демонстрация на 12 окнах Sleep-EDF fit (не TEST): `artifacts/practical_audit_demo_2026_12_28/` — issued 3/12, 9 отказов `no_working_interval`; окно-уровневый split, не subject-disjoint, только демонстрация инструмента.

### Пилот audit-only: протокол и форма (2026-12-29)

Черновик протокола пилота, форма и памятка ревьюера: `docs/beacon_2026/pilot_protocol_ru.md`, `docs/beacon_2026/pilot_review_form_ru.md`, `docs/beacon_2026/pilot_reviewer_brief_ru.md`. Пилот требует названного домена/модели/ревьюера Sponsor и работает только на TRAIN/validation (новый TEST не открывается). Масштабирующее демо batch-audit на 40 окнах Sleep-EDF fit (не TEST): `artifacts/practical_audit_demo40_2026_12_29/` — issued 9/40=0.225, 31 отказ `no_working_interval`, 0.42 с/окно; это демонстрация инструмента, не подтверждающая оценка.

- Сравнение моделей на 20 окнах (демо, не подтверждение): `artifacts/practical_audit_model_compare_2026_12_29/` — `logreg_flat` issued 13/20 (0.65), `mlp_flat` 8/20, `extra_trees_current12` 6/20; issued rate зависит от модели, поэтому в пилоте модель фиксируется заранее, а больше выданных карточек не означает лучшее качество.

## English abstract and checklist

**Abstract.** BEACON-XAI is a model-relative counterfactual auditor for
time-series classifiers: a card reports whether replacing specified intervals
with real TRAIN donor fragments of class B flips a given model on a given
window, and records verification gates (held-out transport, calibrated
specificity, minimality, seam, noise, delay; levels L0–L5). Evidence is
limited: four clean leak-free confirmatory TESTs passed both frozen
co-primary criteria with post-hoc TRAIN selection: MiddlePhalanxOutlineAgeGroup
(n=60; L3+ 48.3%; selective 90.5% @ 35.0%, Wilson lower 71.1% < 80%),
MiddlePhalanxTW/H4 (n=128; L3+ 64.8%; top-25% 32/32 = 100% at 25% coverage;
criterion 2 is post-verification gate-composite selection because W and
ranked_cal use audit gates; criterion 1 unaffected), FloodModeling1_disc/SC6
(n=80; L3+ 60.0%; top-25% 19/20 = 95.0% at 25% coverage, Wilson lower 76.4%;
criterion 2 is gate-conditioned composite selection; top-25% 18/20 class 1;
criterion 1 unaffected) and FloodModeling3_disc/SC6 (n=80; L3+ 47.5%;
top-25% 19/20 = 95.0%; sibling replication; top-25% 20/20 class 1).
AsphaltRegularityUni/PV4 passed criterion 1 narrowly (33.75%) but failed
criterion 2 (12/20 = 60.0%; dev 88.9%/84.4%). SyntheticControl, Computers (k=4), DPAG and PowerCons
passed criterion 1 but failed selective criterion 2; ProximalPhalanxTW TEST
was aborted and burned. External replication of the MPAG recipe was 0/24;
k=4 did not beat k=2 and is not integrated. The earlier ElectricDevices, Wafer and
LargeKitchenAppliances TESTs are policy-level results under a target-selection
leakage erratum, not unbiased independent transport confirmation. `W` is a
composite of working gates, not a calibrated probability. There is no human
evaluation, no official TS-CF baseline comparison at equal budget, and no
universal selective mechanism. Cards do not establish causality, ground
truth, physical plausibility, or cross-subject transport.

**Checklist.**

- [ ] Define the claim: model-relative sensitivity (L1+), transport (L2+),
      specificity (L3+), strong except delay (L4+), or delay-robust (L5+).
- [ ] Check the burned-TEST registry; do not reuse burned official TEST splits
      for tuning; freeze the protocol before opening a new TEST.
- [ ] Verify donor isolation: the model saw only `fit`; the donor bank is
      unseen; confirmation donors are separate from working donors.
- [ ] Verify leak-free target selection: `selection="working"` or fixed target;
      legacy `verified` is for historical policy reproduction only.
- [ ] Inspect `card.json`: `issued`, level, `failure_reason`, all six gates,
      specificity details, and replay PASS on identical data/split/model.
- [ ] Do not treat `W` as calibrated probability; report frozen selective
      policy coverage/precision/recall with Wilson CIs.
- [ ] Report n, class counts, L0–L5 distribution, L3+/L4+/L5+ with CIs,
      accuracy definition, cost, and all failed criteria/negative results.
- [ ] Limit wording to model-relative findings; no causal, ground-truth, human
      utility, universal-method, or SOTA claims.
