# BEACON-XAI: обзор состояния, что пробовали и что пока не так (19 Dec 2026)

Сводка по всей работе в репозитории. Подробности и протоколы — в
[реестре](README.md), [статье](article_ru.md) и
[практической записке](practical_results_ru.md).

## 1. Что такое BEACON по сути

Исходный BEACON — это **аудитор обученной модели**, а не новый
классификатор:

- для предсказания `A` и альтернативы `B` ищется маска временных интервалов,
  замена которых реальными фрагментами TRAIN-доноров класса `B` меняет ответ
  модели на `B`;
- два донора рабочие (по ним идёт поиск), ещё два — независимая проверка
  переноса;
- считаются охват `C`, переносимость `J`, условная переносимость `R`, стоимость
  в запросах и отказы;
- контроли: согласованные размеры масок, геометрия, фиксированная панель из
  восьми масок, отказ при отсутствии подтверждения.

Позже добавлялись: явные правила/описания классов (native-режим),
исполняемые карточки, сравнения с признаковыми baseline и попытки построить
интерпретируемую модель, не уступающую чёрному ящику по качеству.

## 2. Где остановились сейчас

- Текущая ветка: `experiment/counterfactual-card-prototype`; изменения
  запушены в `origin`; последний коммит — см. `git log`; тесты **642 passed** (последний прогон см. git log).
- Официальные TEST-разбиения просмотренных серий считаются израсходованными;
  exploratory-проверки (v4/v5, карточки, аудит карточек, donor-isolated)
  читали только официальный TRAIN. Исключение — три замороженных
  подтверждающих one-shot запуска (ElectricDevices TEST, Wafer TEST и
  LargeKitchenAppliances TEST) и аварийно прерванный протокол PPAG TEST;
  все помечены в [burned_tests.md](../../artifacts/burned_tests.md).
- Основной практический результат сейчас — **verified executable
  counterfactual cards** с тремя подтверждающими TEST (ElectricDevices:
  L3+ 55.7%, L4+ 49.3%, selective 84.1% @ 58.6%; Wafer: L3+ 57.5%, L4+
  57.5%, L5+ 30.0%, top25 80.0%; LargeKitchen: L3+ 43.3%, L4+ 36.7%,
  top25 100.0%), API/CLI/replay и selective risk/coverage, а не
  превосходство интерпретируемой модели по accuracy.

## 3. Что пробовали и какие результаты

### 3.1. Исходный BEACON и Task 1–5

- Согласование размеров масок: на FreezerRegularTrain ET обучаемый порядок дал
  169 переносов против 109 у контроля размера; геометрия — 170. На FordA ET —
  27 против 40 (отрицательно); Wafer 58 против 51; Strawberry 92 против 85.
- Feature selection audit: jackknife-устойчивость и вложенный sparse-group
  lasso не дали оснований менять конфигурацию 0/8/13/21; TEST не читался.
- Transition cards UCI HAR: диагностические карточки перехода; предсказания
  не меняются.
- Directional rules на новой выборке FordB: `pair − base = 0,0` п.п.
  (`p = 1,00`), коррекция предсказаний по правилам ухудшила точность на
  **−4,34 п.п.** (`p = 0,000134`). Основная проверка отрицательная.
- Event binding: перенос маски с донором не улучшил безусловную долю
  успехов; рост условной доли при сдвиге достигался ценой отказов из-за края.

### 3.2. Явные интерпретируемые архитектуры

- **BEACON-C** (концепты/прототипы): все нативные проверки объяснений
  пройдены, но макро-точность 95,55% против 95,99% у ExtraTrees; это не
  превосходство.
- **BEACON-R** (явные пороговые правила): проверки объяснений пройдены,
  макро-AUROC сдвига 0,777; но макро-сбалансированная точность 42,4% против
  54,0% у ExtraTrees, покрытие правилами на `ethanol_concentration` 33,1%;
  качество слабое.
- **BEACON-CD** (описания классов как аудитор ошибок): Confidence лучше
  (AUPRC 0,491 против 0,429 и 0,387; AURC 0,259 против 0,306 и 0,333);
  гипотеза отрицательная.
- **Class descriptions v1–v4**: v3 на TEST дал 0,663 против 0,647
  (+1,66 п.п., CI [−0,16; +3,59], p=0,085; 3/4 набора), устойчивость 0,571
  против 0,878; v4 не дал превышения по чистому качеству, но инвариантное
  обучение подняло retention до 0,952; критерии Task 5 не выполнены,
  адаптация не строилась, TEST v3 израсходован.
- **BEACON-R v2–v5** (только внутренняя validation):
  - v2: `catch24` улучшил LR (0,549 против 0,478), банк правил улучшил
    macro BA (0,483 против 0,412), но уступил baseline и потерял покрытие;
  - v3: гибрид на одном split дал 0,595, но на 5 split'ах 0,545 против
    0,546 у matched LR; локальные признаки помогли ET (0,568 против 0,537);
  - v4: `local_shapelet:ET` 0,598 ± 0,022 против MiniRocket 0,622;
    shapelets дали прорыв на Ethanol (0,543 против 0,392); компактный гибрид
    0,569, но не превзошёл baseline на +2 п.п.;
  - v5: Cricket и JapaneseVowels_eq оказались насыщенными (~0,98), компактный
    гибрид уступил 3–4 п.п.; внешнего подтверждения нет.
  - вывод: **подтверждённого превосходства интерпретируемой модели нет**.

### 3.3. Практические карточки и трудный ElectricDevices

- **Epilepsy**: демо-карточка `epilepsy→sawing`; рабочие доноры flip,
  held-out fail, шум/задержка fail.
- **Cricket** (108 TRAIN, 6 каналов, 12 классов; validation accuracy 1,000):
  пакет из трёх карточек — full transport PASS (`3.0→7.0`, но delay и seam
  fail), transport FAIL (`1.0→9.0`), честный refusal (`1.0→12.0`, 0/175).
- **ElectricDevices** (8926 TRAIN, 1 канал, 7 классов; accuracy 0,840,
  balanced accuracy 0,785):
  - `catch24:ExtraTrees` улучшил balanced accuracy с 0,768 до **0,851**
    (+8,32 п.п., 5/5 split'ов); `catch24:LR` — с 0,602 до **0,738**
    (+13,56 п.п., 5/5); `local_multiscale` прироста не дал;
  - это улучшение **не перенеслось** на строгие карточки: в парном аудите тех
    же 60 пар `catch24` дал `first_fit` 2/60 (другие пары), `ranked` 0/60 и
    oracle 2/60 против 4/60 у `current12`; MiniRocket при 30 issued дал 0/60;
  - карточки: `1→5` transport PASS 4/4, но wrong-class donor тоже
    переключает (specificity FAIL); `1→4` transport FAIL и 7/9 случайных
    масок переключают; `1→6` refusal 0/175;
- **JapaneseVowels_eq** (270 TRAIN, 12 LPC-каналов, длина 25, 9 классов;
  validation accuracy 0,975): `8→1` transport PASS 4/4, но specificity и
  seam q99 FAIL; `8→4` transport FAIL; `1→6` refusal 0/175.
- Все карточки проходят replay `PASS`; официальный TEST не читался.

### 3.4. Распределённый аудит карточек (180 пар)

3 набора × 5 split'ов TRAIN × 12 validation-объектов = 180 пар `A→B`
(`B` — вторая по вероятности альтернатива), модель `current12:ExtraTrees`,
поиск первой по размеру успешной маски:

| Показатель | Значение |
|---|---:|
| Покрытие (issued) | 0,489 (88/180) |
| Refusal | 92/180 = 51,1% |
| Transport failed | 42/180 = 23,3% |
| Non-specific | 25/180 = 13,9% |
| Seam inadmissible | 16/180 = 8,9% |
| Noise unstable | 3/180 = 1,7% |
| **Strong verified** | **2/180 = 1,1%** |
| Среди выданных: transport PASS | 52,3% |
| specificity PASS | 48,9% |
| seam/range PASS | 26,1% |
| noise stable | 30,7% |
| delay PASS | 5,7% |
| wrong-class flip | 42,0% |
| random mask flip | 22,7% |
| среднее число оценок модели на пару | 226,5 |

Обе strong-карточки — на ElectricDevices; delay FAIL у обеих.

## 4. Что сейчас «не норм»

1. **Нет подтверждённого преимущества по качеству.** Ни BEACON-R, ни
   описания классов, ни гибриды не превзошли сильные baseline; на трудных
   данных интерпретируемая модель проигрывает. Это нужно принять как
   результат, а не маскировать.
2. **Карточки пока в основном не проходят строгие проверки.** Только 2/180
   `strong_except_delay` и 0/180 `strong_with_delay`; 92/180 отказов.
   Воронка: transport 46/88 -> specificity 21/46 -> seam 5/21 -> noise 2/5.
   Главная причина — выбор первой успешной маски по размеру, а не лучшей по
   specificity/seam/noise, плюс ограниченность пространства масок и модели.
   На ElectricDevices абляция: `first_fit` 2/60, `ranked` 3/60, oracle 4/60
   `strong_except_delay`; `strong_with_delay` 0/60 у селекторов, 1/60 у
   oracle. Delay в score не поможет: oracle_with_delay = 1/60. Delay:
   неподвижная маска 4–11% выданных, маска+сигнал сдвинуты вместе 50–57%,
   пересчёт 32%; задержка — в основном разъезд маски и события, остаток —
   чувствительность к абсолютной фазе/краю. Парная проверка моделей на тех
   же 60 парах: `catch24:ExtraTrees` (balanced) дал `first_fit` 2/60 (другие
   пары), `ranked` 0/60, oracle 2/60; unweighted 1/60, MiniRocket 0/60 при
   30 issued. Рост balanced accuracy не улучшил выход строгих карточек.
   Дальнейшие проверки пространства масок и селектора тоже отрицательные:
   12 бинов и taper 4/6 дают 0 strong (oracle 0–1/60); coalescing поднимает
   issued 28→40, но strong остаётся 2/3 при oracle 3/60; transport-proxy по
   5–6-му донору предсказывает held-out transport (68,8–76,5% против
   52,0–56,7%), но все proxy-ранжирования дают те же 3/60 strong, а
   proxy1-фильтр — 3/20 при потере 8 пар. Baseline остаётся лучшим
   (`first_fit` 2/60, `ranked` 3/60, oracle 4/60) среди этих вариантов.
   Первый exploratory положительный сигнал дало выравнивание границ
   выбранных масок на уровне отсчётов: `refined_ranked` дал 4/60 strong
   против 3/60 у `original_ranked` (0 потерь) на основных split'ах и 3/60
   против 1/60 (+2, 0 потерь) на новых внутренних split'ах
   (`seeds=20261224…20261228`); суммарно 7/120 против 4/120, локальный oracle
   9/120. `refined_first_fit` хуже (1/60 и 0/60); эффект мал, CI касаются
   нуля, чувствителен к random-контролю и требует внешней проверки.
   Последующая проверка: при dual-control на ElectricDevices прирост исчезает
   (2 vs 2); OSULeaf и PPAG дали oracle 0/60 (нет headroom); на Phalanges
   primary robust-endpoint 2 vs 2 (не подтверждено), secondary bin-селектор
   2→3. Наконец, при стабилизированном контроле (30 random-масок вместо 10)
   primary endpoint `refined_ranked_interval30` vs `original_ranked` дал
   ElectricDevices main 2→1, replication 1→0, Phalanges 1→2 — суммарно
   **4→3 из 180 пар**; число strong-кандидатов в main упало 78→4
   (bin10→bin30). Итог: boundary refinement **не подтверждён**;
   `strong_with_delay` остаётся 0/60.
   Поиск новых методов: prototype-donor (mean 10) поднял transport 566→917,
   но обвалил specificity 21→3 и дал 0 strong; LogisticRegression
   current12/catch24 дали 0 strong. Частично положительный результат —
   калиброванная specificity (N=100, random flip rate ≤0.10): `ranked_cal`
   даёт 2/60 main, 1/60 replication, 2/60 Phalanges, 0/60 PPOC, 1/60
   RefrigerationDevices — всего **6/300** против 5/300 у `first_fit`, oracle
   8/300, zero-tolerance 0/300; порог 0.10 даёт 6/300, 0.15 — 9/300.
   `strong_with_delay` =0/300. Эффект мал, критерий чувствителен к порогу,
   нужна независимая проверка. Local-multiscale ExtraTrees дал 2/180
   strong_ex и 1/180 strong_with_delay (не реплицировался); raw-timepoint ET
   дал 2/60 main и delay 0 — слабые/нейтральные результаты.
   **Новый положительный сдвиг:** motif-interval карточки (одиночные
   интервалы на уровне отсчётов длины 5–24, top-25 по рабочему margin,
   калиброванная specificity) дали **40/660 strong_ex** (6.1%), **17/660**
   у `first_fit` и **52/660** oracle на **11 TRAIN-наборах**; на 5 общих
   наборах 17/300 против 6/300 у прежнего bin-метода (oracle 22/300 против
   8/300). На 4 новых наборах 22/240 strong против 11/240 у `first_fit`
   (LargeKitchenAppliances 17/60); `strong_with_delay` = **6/660**
   (впервые ненулевой, у прежних методов 0/300). Порог 0.05–0.20 даёт
   32–43 strong из 660. OSULeaf и SemgHandMovementCh2 остаются 0 у
   селекторов; `first_fit` на Phalanges лучше `ranked_cal` (4 vs 3).
   Это exploratory, официальный TEST не читался, но впервые есть кратный
   рост и delay-устойчивые карточки.
   **BEACON v1 API:** добавлен `BeaconExplainer` (`explain`,
   `explain_best_target`, `explain_batch`, JSON/Markdown-карточки). На
   ElectricDevices all-target поднял issued 35→50 и strong 8→13, mean level
   1,30→2,02, W=1 precision 81,3% при coverage 26,7%; extended lengths дают
   15/60 strong (25%) и 19/60 L3+ (31,7%). На LargeKitchen extended —
   22/60 strong (36,7%), L3+ 46,7%; на Refrigeration/ScreenType пока 3/60 и
   2/60. Faithfulness vs SHAP/LIME, donor unseen by model, cluster-level
   inference и официальный TEST ещё не сделаны.
   **Donor-isolated + model-agnostic (TRAIN-only, exploratory):** донорский банк
   отделён от обучения модели (red-team fix). ED ET current12: L3+ 19/60
   (31.7%), L4+ strong 9/60 (15%), L5+ 1/60; selective L3+ 80% @ top-25%
   coverage (12/19 recall). LargeKitchen: L4+ 19/60 (31.7%), L3+ 34/60
   (56.7%); Refrigeration/ScreenType — провал (2/60 и 5/60 strong,
   `no_working_interval` 40/60 и 32/60). Model-agnostic ED (60 пар/модель):
   LogReg flat L3+ 35/60, strong 30/60 (50%), W=1 L4+ 85.7% @ coverage 58.3%;
   MLP flat L3+ 46/60 (76.7%), strong 42/60 (70%), L5+ 14/60 (23.3%), W=1
   L4+ 95.5% @ 73.3%; ET точнее (0.82), но strong только 15% — глобальные
   12 признаков слабо реагируют на короткие интервалы. Selective W частично
   коррелирует с гейтами; официальный TEST не читался.
   **Faithfulness (TRAIN-only, exploratory):** v1 одиночная occlusion оказалась
   хуже KernelSHAP/LIME по deletion AUC и stability (negative result).
   В v2 добавлена coalition-replacement Shapley-карта
   (`beaconxai/attribution.py`, `BeaconExplainer.explain_segments(method="shapley")`,
   512 окон): паритет с KernelSHAP 512 (deletion diff −0.001 CI [−0.005,+0.002],
   insertion −0.002 CI [−0.009,+0.006], stability +0.019 CI [−0.105,+0.134]),
   лучше LIME 512 по insertion (+0.036 CI [+0.012,+0.063]), хуже LIME по
   stability; против KernelSHAP 4096 — паритет по deletion при 8× меньшем
   бюджете. 12 кейсов, Shapley-карта не новая (та же цель, что SHAP).
   **ERATUM (19 Dec 2026, target-selection leakage):** все три
   подтверждающих протокола использовали legacy `explain_best_target`,
   ранжирующий цели по `verification_level` (включает held-out transport).
   Поэтому их числа — performance pre-registered issuance policy, а не
   несмещённая оценка независимого held-out transport; для чистого
   подтверждения нужен новый unburned TEST с `selection="working"`
   (рабочий выбор цели). См.
   [selection_leakage_correction_ru.md](selection_leakage_correction_ru.md).
   **Независимая selective-калибровка (TRAIN-only, 15 блоков/900 карточек):**
   W цикличен (`W=1`: 100% noise/minimal/spec_rank/seam_work, L4+ 70.2% vs
   0.9% у W<1). До поправки SC-core давал 0.867@25% на ScreenType LogReg и
   SC-full 0.933 L4+, но после строгого pre-transport выбора цели всё
   падает ≤0.733; Refrigeration — <0.54. **Negative result:** независимая
   confidence не достигает 80%@25% на weak T=720; ScreenType-сигнал зависел
   от leakage выбора цели. См.
   [selective_calibration_ru.md](selective_calibration_ru.md).
   **Подтверждающий one-shot TEST (19 Dec, ElectricDevices):** протокол
   заморожен до открытия, TEST открыт один раз и сожжён. Primary `mlp_flat`
   на 140 стратифицированных TEST-окнах (20/class): issued 134, L3+ **78/140
   = 55.7%** (Wilson [47.4;63.7], binomial p=1.4e-20 vs 0.20), L4+ strong
   69/140 = 49.3%, L5+ delay 23/140 = 16.4%; selective W=1 L3+ precision
   **84.1%** (69/82, Wilson [74.7;90.5]) при coverage **58.6%** — оба
   co-primary критерия PASS по point-правилам. Оговорки: Wilson lower 74.7%
   <80%; W=1 выбрал все 69 L4+ и 13 L1, т.е. W — композит рабочих гейтов,
   не независимая уверенность. TEST accuracy 0.493 — на сбалансированной
   20/class подвыборке (macro recall); val 0.678 — natural-prevalence
   accuracy, метрики не полностью сопоставимы. Secondary: LogReg L3+
   70/140, W=1 78.6% @ 60%; ET TEST accuracy 0.550 выше, но L3+ 19/140,
   L4+ 3/140 — accuracy не определяет качество карточек.
   **Diversity-aware аудит (TRAIN-only):** после negative result
   `random_geometry_matched` внедрён `length_balanced` (round-robin по длинам,
   лучший рабочий margin): pooled L3+ 74→90/180 (0 регрессов), L4+ 63→76,
   L5+ 10→15; лучше random (82→90 L3+, 65→76 L4+). Причина — меньше
   концентрации на длинных интервалах с худшей specificity. Новый default
   `candidate_selection="length_balanced"`, legacy `margin_top`; seed
   20261219 подсмотрен (Amendment A1), нужен новый TEST.
   **Clean leak-free TEST (SyntheticControl, 19 Dec):** после исправления
   target-selection leakage проведён свежий unburned TEST (120 окон,
   20/class, `selection="working"`, margin_top pinned). Primary
   `logreg_flat/mixed_b25`: accuracy 0.892, issued 104, **L3+ 60/120 =
   50.0%** (Wilson [41.2;58.8], p=2.3e-13 vs 0.20) — criterion 1 PASS;
   **W=1 selective precision 58/86 = 67.4%** @ coverage 71.7% — **criterion
   2 FAIL** (<80%). L4+ 57/120=47.5%, L5+ 5/120=4.2%; secondary top-25%
   25/30=83.3% @25% (не заменяет primary). Чистого положительного
   подтверждения по замороженным co-primary критериям пока нет; TEST сожжён.
   **Clean leak-free TEST №2 (MiddlePhalanxOutlineAgeGroup, 19 Dec):** после
   провала SyntheticControl по selective-критерию заморожен новый протокол
   (коммит `3d4ccb7`; leak-free `selection="working"`, `length_balanced`,
   primary `extra_trees_current12`/`short7_b25`, замороженная SC-core
   logistic+isotonic политика, 60 TEST-окон 20/class). Результат: accuracy
   0.500, issued 44/60, **L3+ 29/60 = 48.3%** (Wilson [36.2;60.7], p=8.15e-7
   vs 0.20) — criterion 1 PASS; selective policy выбрала **21/60 (coverage
   35.0%)**, hits 19, **precision 90.5%** (Wilson [71.1;97.3]) — criterion
   2 PASS. L4+ 15/60=25.0%, L5+ 10/60=16.7%; W=1 15/17=88.2%@28.3%; raw SC
   top-25% 14/15=93.3%. Это **первый clean leak-free положительный
   подтверждающий результат** по обоим frozen co-primary критериям; caveats:
   n=60, Wilson lower 71.1%<80%, accuracy 0.5, bone-age family overlap,
   script-bug retries disclosed, TEST сожжён.
   **Внешняя репликация MPAG-рецепта (TRAIN-only):** 4 unburned
   кандидата (ProximalPhalanxTW, Computers, DistalPhalanxOutlineAgeGroup,
   SemgHandSubjectCh2) × 3 модели × 2 config = 24 блока × 60 карточек:
   **0/24 прошли gate** (L3+≥30% и selective≥80%@25% в LOSO и
   window-grouped CV); в WG ни один не достиг 80% (max 78.1%). Near-miss
   DistalPhalanxOutlineAgeGroup/ET/short7: L3+ 41.7%, L4+ 5.0%, LOSO
   80.6% @ 51.7%, WG 78.1% @ 53.3%, сиды 12/12 и 0/12. Computers/logreg
   mixed: L3+ 53.3%, L4+ 51.7%, но selective 66.7% (порог 80%). Вывод:
   MPAG остаётся первым clean положительным кейсом; универсальный
   selective-механизм не подтверждён, новые TEST не открывались.
   **Clean leak-free TEST серии 22 Dec (DPAG, PowerCons, ProximalPhalanxTW,
   MiddlePhalanxTW):** DPAG (H1 top-25, n=55, protocol `cf01aa2`) — criterion 1
   PASS (L3+ 25/55 = 45.5%, p=1.78e-5 vs .20), criterion 2 FAIL (11/14 =
   78.6% <80%, coverage 25.5%); PowerCons (short-mask top-25, n=120, protocol
   `ac00d7f`) — criterion 1 PASS (L3+ 68/120 = 56.7%, p=1.11e-18), criterion 2
   FAIL (22/30 = 73.3%); ProximalPhalanxTW (H4 top-25, protocol `e8fea92`) —
   TEST открыт и аварийно abort'нут по pre-registered правилу (class0=2 окна
   <5), 0 карточек, без метрик; **MiddlePhalanxTW** (H4 top-25 на
   `extra_trees_current12`/`mixed_b25`, protocol `3f53037`, n=128, 6 классов
   cap 30/class, preflight 24/0) — **оба критерия PASS**: criterion 1 L3+
   83/128 = 64.8% (Wilson [56.2;72.6], p=3.97e-28 vs .20); criterion 2 H4
   top-25% 32/128 (25% coverage), L3+ **32/32 = 100%** (Wilson [89.3;100]),
   L4+ 32/32, L5+ 14/32; overall L4+ 56/128 = 43.8%, L5+ 20/128 = 15.6%,
   accuracy 0.500. Это второй clean положительный TEST (после MPAG) и первое
   подтверждение H4 `decomp_T_W`; caveats: post-hoc TRAIN выбор, bone-age
   family overlap, n=128, class imbalance. **Важно:** «clean leak-free» здесь
   = нет утечки held-out TEST-меток и подгонки под TEST; `W` — пост-
   верификационный композит четырёх audit-гейтов (`specificity_calibrated_ranking`,
   `seam_working_pass`, `minimal`, `min(noise_ranking_both_flip/4, 1)`), а
   `selector="ranked_cal"` уже максимизирует тот же gate tuple; поэтому
   criterion 2 (top-25% L3+ 32/32, L4+ 32/32) — post-verification
   gate-composite selection, частично «по построению», не prospective triage.
   Criterion 1 (L3+ 64.8%) не затронут. Erratum: в замороженном протоколе
   ошибочно стояли ProximalPhalanxTW TRAIN counts; фактические MiddlePhalanxTW
   counts 57/84/43/30/25/160, на sampling/метрики не повлияло (см.
   `artifacts/confirmatory_mtw_h4_test_protocol_erratum_1_2026-12-22.md`).
   **Clean leak-free TEST №3 (FloodModeling1_disc, 22 Dec, SC6):** найден
   через screen 108 «неучтённых» ключей `tsc_zenodo` (ранее не использован,
   discretized-вариант FloodModeling1, overlap раскрыт); протокол заморожен
   `c2615a1`, preflight 12/0; n=80 (40/40; public TEST 151/51), accuracy
   0.925; **оба критерия PASS**: criterion 1 L3+ 48/80 = 60.0% (Wilson
   [49.0;70.0], p=5.83e-15 vs .20), L4+ 46/80 = 57.5%, L5+ 13/80 = 16.3%;
   criterion 2 SC6 top-25% 20/80 (coverage 25%), L3+ 19/20 = 95.0% (Wilson
   [76.4;99.1]), L4+ 18/20, L5+ 3/20. Caveats: post-hoc TRAIN выбор; SC6
   использует post-edit/gate-conditioned признаки (`p_target_after`,
   `margin_top1_top2_after`, `interval_len_frac`, selected-mask geometry), а
   `ranked_cal` максимизирует gate tuple → criterion 2 = gate-conditioned
   composite selection частично «по построению»; «leak-free» = нет утечки
   TEST-меток; criterion 1 не затронут; top-25% на 18/20 состоит из класса 1
   (class1 L3+ 34/40 vs class0 14/40); n=80; erratum по W 24/45 (L3+ W
   27/45) и review PASS в `artifacts/confirmatory_flood_sc6_test_protocol_erratum_1_2026-12-22.md`,
   `artifacts/review_flood_positive_2026_12_22.md`.
   **Clean leak-free TEST №4 (FloodModeling3_disc, 22 Dec, SC6):** sibling
   FloodModeling1_disc (family overlap и exploratory balanced-dev deviation
   раскрыты; screen не прошёл strong-rule); protocol commit `4314c70`, n=80
   (40/40; public TEST 126/58), accuracy 0.9125, preflight 12/0; **оба
   критерия PASS**: criterion 1 L3+ 38/80 = 47.5% (Wilson [36.9;58.3],
   p=3.10e-8 vs .20), L4+ 34/80 = 42.5%, L5+ 2/80 = 2.5%; criterion 2 SC6
   top-25% 20/80, L3+ 19/20 = 95.0% (Wilson [76.4;99.1]), L4+ 16/20, L5+
   1/20; per-class L3 class0 8/40 vs class1 30/40, SC6 top-25% 20/20 class 1
   (class-enrichment caveat); review PASS (`artifacts/review_flood3_positive_2026_12_22.md`),
   erratum (`artifacts/confirmatory_flood3_sc6_test_protocol_erratum_1_2026-12-23.md`).
   **Clean leak-free TEST negative (AsphaltRegularityUni, 22 Dec, PV4):**
   protocol commit `5d2f3f2` (frozen ragged rectifier T_cap=1500), n=80
   (40/40; public 370/381), accuracy 0.9875, preflight 12/0; criterion 1
   PASS narrowly (L3+ 27/80 = 33.75%, Wilson [24.3;44.6], p=0.00276 vs .20),
   L4+ 24/80 = 30.0%, L5+ 7/80 = 8.75%; criterion 2 **FAIL** — PV4 top-25%
   20/80, L3+ 12/20 = 60.0% (Wilson [38.7;78.1]), L4+ 9/20; dev PV4 88.9%
   LOSO/84.4% WG не перенёсся; PV4 — pre-verification признаки без W/post-edit,
   но остаётся residual target-selection conditioning; TEST сожжён.
   **Clean TEST negative (FloodModeling2_disc, 23 Dec, SC6):** n=55 (40/15;
   public TEST class counts 186/15), protocol `4b473ba`, preflight 12/0,
   accuracy 0.9273; **оба критерия FAIL**: criterion 1 L3+ 12/55 = 21.8%
   (class0 0/40, class1 12/15; Wilson [12.9;34.4], p=.420), L4+ 21.8%,
   L5+ 1.8%; criterion 2 SC6 top-25% 11/14 = 78.6% (Wilson [52.4;92.4]);
   dev 93.3% → TEST 78.6%, class-1 сигнал не спас absolute validity из-за
   малого TEST minority 15; TEST сожжён.
   **Аудит старых TEST (`artifacts/test_usage_audit_2026_12_22.md`):**
   обнаружено, что старые не-BEACON исследования открывали official TEST
   ещё 36 датасетов (включая FreezerRegularTrain, FordA, FordB, Strawberry,
   TwoPatterns, 8 UEA-наборов и др.); Freezer/Strawberry dev не использованы
   в confirmatory, TEST-реестр и docs обновлены.
   **Исчерпание свежих кандидатов (22 Dec):** после positive MTW свежий
   TRAIN-only поиск по оставшимся zero-mention/confirmed-TRAIN-only датасетам
   (fresh search 4–6) не нашёл нового сильного кандидата: ECG200 borderline
   (logreg L3+ 28.3%, selective max 12/15 = 80%; mlp L3+ 33.3%, H4 11–12/15),
   ACSF1/Worms/Colposcopy/GunPoint-варианты/OSULeaf/Phalanges/SemgHandMovement/
   SmallKitchen/PPOC слабые; часть крупных/остальных наборов недоступна через
   aeon 1.5 (нет download keys) или падала по таймаутам Zenodo (детали в
   `artifacts/expanded_fresh_search{4,5,6}_2026_12_22/summary.md`).
   **Fresh search 7–8 (22 Dec):** ретраи и последние доступные unburned
   наборы (GunPointOldVsYoung, PhalangesOutlinesCorrect, SemgHandMovementCh2,
   CricketX/Y/Z, Ham, UWaveGestureLibraryAll, EOGHorizontal/Vertical,
   Colposcopy) — сильных кандидатов нет: CricketX screen дал 5/12 L3/5/12 L4,
   но 5-seed dev — только L3+ 14/60 = 23.3%, лучшая selective-политика H4
   8/15 = 53.3%; у остальных L3+/L4+ ещё ниже. Sleep оказался tractable
   (метаданные 478k, фактически 2,394 TRAIN): ET dev L3+ 12/60 = 20%,
   selective max 4/15 = 26.7% — слабый. Screen 108 «неучтённых» ключей
   `tsc_zenodo` (22 Dec) дал единственного сильного кандидата
   FloodModeling1_disc → положительный TEST выше.
   **Pre-verification selective (exploratory, 22 Dec):** строгая
   классификация фич (36 pre-verification / 20 gate-conditioned; `W` и
   `interval_len_frac` исключены) дала PV4 =
   `rankavg(dist_work_ratio_target_pool, cand_margin_std,
   donor_p_target_work_mean)`: 12/42 блоков (12/21 eligible = 57.1% в обоих
   режимах) и MTW dev 84/90 = 93.3% (3/3 набора), но L4+ precision слабее
   (63/90 против 89/90 у H4) и остаётся residual target-selection
   цикличность (`explain_best_target` ранжирует цели по W). Это exploratory,
   не confirmatory.
   **Сводный audit benchmark (обновлён 23 Dec):** read-only консолидация
   82 строк из сохранённых отчётов: 42 clean dev-блока, 15 clean TEST строк
   (MPAG×2, SyntheticControl×4, Computers k=4/k=2, DPAG, PowerCons,
   MiddlePhalanxTW, FloodModeling1_disc, FloodModeling3_disc,
   AsphaltRegularityUni, FloodModeling2_disc), 10 policy-level TEST,
   15 historical all-target. Accuracy≠validity: на 42 clean dev блоках
   accuracy vs L4+ Pearson −0.57 (p=7e-5), Spearman −0.27 (p=.084); с clean
   TEST (n=57) Spearman −0.137 (p=.309), Pearson −0.226 (p=.091) (n=57
   включает повторные строки; primary-only n=52: Spearman −0.085, p≈.549,
   Pearson −0.185, p≈.188; p-значения без кластерной поправки описательные);
   ET accuracy .777/L4+ .164, LogReg .729/.189 (max L4+ .517). Clean TEST:
   MPAG, MiddlePhalanxTW, FloodModeling1_disc и FloodModeling3_disc — оба
   PASS; SyntheticControl, Computers k=4, DPAG, PowerCons,
   AsphaltRegularityUni/PV4 — criterion 1 PASS / criterion 2 FAIL;
   FloodModeling2_disc — оба FAIL; ProximalPhalanxTW aborted. См.
   [audit_benchmark_ru.md](audit_benchmark_ru.md).
   **Clean leak-free one-shot TEST на Computers (21 Dec, consensus k=4 vs
   k=2):** протокол заморожен `a875473` до открытия TEST; preflight 24
   TRAIN-строки/0 mismatches; post-hoc выбранный Computers logreg/mixed блок
   раскрыт. Primary k=4: issued 55/60, L3+ **41/60 = 68.3%** (Wilson
   [55.8;78.7], p=1.05e-9 vs .30), L4+ 38/60, L5+ 8/60; transport среди
   issued 49/55 = 89.1% → **criterion 1 PASS**; frozen SC6 top-25% L3+
   **11/15 = 73.3%** → **criterion 2 FAIL**. Baseline k=2: L3+ 40/60, SC6
   top-25% 13/15 = 86.7%, L5+ 18/60; k=4 хуже delay-unchanged (11 vs 27
   among both-issued, p=.00015), +27.6% calls (17731 vs 13901), 18 budget
   skips. Подтверждающего положительного результата нет; k=4 adoption-
   гипотеза не подтверждена, в пакет не интегрирован, TEST сожжён. См.
   [confirmatory_computers_test_ru.md](confirmatory_computers_test_ru.md).
   **Multi-donor consensus TRAIN-only (21 Dec):** 5 combos × 5 seeds × 12
   cases = 300 парных кейсов на k: k=3 отрицателен; k=4 дал условный
   прирост transport/issued 63.5→84.6% и L3+ 99→111, L4+ 67→73, но −16.7%
   issued, 57 donor-insufficient vs 8, +21.6% calls, L5+ 23 vs 28 и L4+
   selective не решён; clean Computers TEST его не подтвердил. См.
   [multidonor_consensus_ru.md](multidonor_consensus_ru.md).
   **Локально-чувствительный субстрат (TRAIN-only, отрицательный):**
   bin/FFT-локальные признаки, смесь с current12 и MiniRocket/MultiRocket
   не улучшили одновременно accuracy и verified validity/selectivity против
   обоих baseline-семейств; TEST не открывался. См.
   [local_substrate_negative_ru.md](local_substrate_negative_ru.md).
   **Weak T=720 exploration (TRAIN-only):** adaptive/mixed длины + flat-модели
   подняли validity: Refrigeration MLP mixed_b50 — L3+ 25/60 (41.7%), L4+
   24/60 (40.0%), L5+ 7/60; ScreenType LogReg adaptive6 — L3+ 29/60 (48.3%),
   L4+ 28/60 (46.7%), L5+ 11/60 (18.3%). Но selective ≥80% на обоих не
   достигнут (W=1 L4+ 0.600@0.667 и 0.718@0.650; top25 0.533/0.733), ET на
   них по-прежнему слаб (2/60 и 4/60 L4+), multi-interval не улучшил, а
   adaptive ET LargeKitchen development провалился на confirmatory TEST
   (L3+ 15/60, L4+ 10/60). TEST Refrigeration/ScreenType не открывались.
   **Конкуренты (TRAIN-only, 180 пар, cap 5000 окон, общие гейты):** прокси
   NG-occlusion/SHAP-интервалы/LIME-интервалы часто дают raw flip
   (180/180, 176/180, 148/180), но verified L4+ лишь 16/180 (8.9%), 18/180
   (10.0%), 1/180 (0.6%) против 63/180 (35.0%) у BEACON — прокси часто
   проваливают transport и noise. При этом **negative result**:
   `random_geometry_matched` (случайные 25 кандидатов вместо top-25 по
   margin) даёт 82/180 L3+ и 65/180 L4+ против 74/180 и 63/180 у BEACON —
   margin-ранжирование не превзошло случайный отбор; вклад идёт от
   gate/audit pipeline и selective-политики. Официальные Native Guide/
   DiscoX/FastPACE/CoMTE с метерингом model calls не запускались.
   **Подтверждающий one-shot TEST (19 Dec, Wafer):** протокол закоммичен
   `5563af9` до открытия TEST; TEST Wafer открыт один раз и сожжён. Primary
   `logreg_flat` на 40 окнах (20/class cap): TEST acc 0.775, issued 37/40,
   L3+ **23/40 = 57.5%** (Wilson [42.2;71.5], binomial p=2.0e-7 vs 0.20),
   L4+ 23/40 = 57.5%, L5+ **12/40 = 30.0%**; selective top-25% (k=10)
   L3+ precision **80.0%** (8/10, Wilson [49.0;94.3]) — оба критерия PASS
   по point-правилам; W=1 precision 74.2% @ coverage 77.5% (ниже 80%).
   Secondary ET accuracy 0.975, но L3+ 9/40; MLP accuracy 1.000, L3+ 13/40,
   top-25% 80%. n=40, широкие CI.
   **Подтверждающий one-shot TEST (19 Dec, LargeKitchenAppliances):** протокол
   закоммичен `dec25c5` до открытия TEST; TEST сожжён. Primary `logreg_flat`
   на 60 окнах (20/class cap, 3 класса, T=720): TEST acc 0.533, issued 44/60,
   L3+ **26/60 = 43.3%** (Wilson [31.6;55.9], binomial p=3.4e-5 vs 0.20),
   L4+ 22/60 = 36.7%, L5+ 5/60 = 8.3%; selective top-25% (k=15) L3+
   precision **100.0%** (15/15, Wilson [79.6;100]) — оба критерия PASS;
   W=1 precision 95.7% @ coverage 38.3%. Secondary ET adaptive lengths
   development был силён (L4+ 21/60, W=1 87% @ 38%), но TEST провалил
   (L3+ 15/60, L4+ 10/60) — negative result сохранён; ET primary lengths
   L3+ 32/60, L4+ 13/60; MLP L3+ 14/60.
   PPAG TRAIN дал сильный development
   (ET L3+ 37/60, L4+ 35/60, L5+ 11/60, W=1 97.2% @ 60%), но его TEST
   сожжён аварийно прерванным протоколом (class0 <20 TEST-окон, карточки
   не считались: `artifacts/burned_tests.md`).
   **Graded/selective аудит (660 пар, pair-matched):** motif `ranked_cal`
   против calibrated bin-baseline: `strong_except_delay` **40 vs 22**
   (+2,73 п.п., bootstrap CI [0,91; 4,55], McNemar p=0,0051),
   `strong_with_delay` 6 vs 1, средний уровень 0,858 vs 0,839. Selective
   policy по рабочему `W`: при W=1 precision L4+ **47,6%** при coverage
   12,7% против 38,6% при 6,7% у baseline; average precision 0,476 vs
   0,321. У `first_fit` motif хуже baseline (17 vs 21) — критичен выбор
   селектора. Это тот же exploratory TRAIN-пул, но с парным статтестом и
   risk-coverage; TEST не читался.
   ElectricDevices — основной бенчмарк; Cricket и JapaneseVowels_eq —
   negative controls (насыщен и отказы).
3. **Нет сравнения с LIME/SHAP/контрфактическими baseline** на равном
   бюджете и нет оценки полезности реальным экспертом.
4. **Нет адаптации под сдвиг**: критерий не выполнен, механизм не строился.
5. **Малые/трудные данные**: Cricket validation accuracy 1,0 (насыщен),
   JapaneseVowels_eq 0,975, ElectricDevices 0,84; внутренние split'ы малы,
   часть результатов post-hoc exploratory.
6. **Инженерное состояние**: много локальных веток без merge/push; временный
   кэш `/tmp/opencode/aeon_cache`; нет единого CLI/UI и CI-интеграции;
   авторы/финансирование в статье не подтверждены.

## 5. Куда улучшать дальше

1. **Селектор и пространство масок в текущем виде исчерпаны.** Baseline
   `current12` остаётся лучшим: `first_fit` 2/60, `ranked` 3/60, oracle
   4/60. Смена модели (`catch24`, MiniRocket), дробление сетки, taper 4/6,
   coalescing и transport-proxy не увеличили число strong-карточек.
   Coalescing `t2` полезен только для покрытия (issued 28→40), proxy1 — для
   precision (3/20 против 3/28) при потере 8 пар.
2. **Boundary refinement не подтверждён; нестабильность 10-draw контроля
   раскрыта.** Прежний сигнал `refined_ranked_bin` (4/60 vs 3/60 и 3/60 vs
   1/60, 2→3 на Phalanges) исчезает при стабилизированном контроле (30
   random-масок): primary endpoint `refined_ranked_interval30` даёт main 2→1,
   replication 1→0, Phalanges 1→2, суммарно **4→3 из 180**; сильных
   кандидатов в main становится 4 вместо 78. Это показывает, что малый пул
   random-контролей создавал ложные «strong» карточки. Не заявлять
   подтверждённое улучшение; для любых будущих сравнений фиксировать
   больший контрольный пул заранее.
3. **Калиброванная specificity — частично положительный путь.** Замена
   zero-tolerance на random flip rate ≤0.10 (N=100) даёт 6/300 strong у
   `ranked_cal` (5/300 у `first_fit`) и 8/300 oracle против 0/300 у
   zero-tolerance; на двух свежих наборах 1/120 strong. Эффект селектора мал
   и зависит от порога (0.05→0.30: 4→11 из 300 у `ranked_cal`), но критерий
   статистически адекватнее. Prototype-donor и линейные модели отрицательны.
   `strong_with_delay` =0/300; нужна независимая проверка порога/CI на новых
   данных.
4. **Motif-interval карточки — первый сильный положительный метод.**
   Одиночные интервалы на уровне отсчётов (длины 5–24, top-25 по margin,
   калиброванная specificity) дали 18/420 strong_ex и 4/420
   strong_with_delay на 7 TRAIN-наборах; на 5 общих наборах 17/300 против
   6/300 у калиброванного bin-метода, oracle 23/420. Нужна независимая
   проверка на новых данных, чувствительности к бюджету/длинам и экспертная
   оценка; официального TEST по-прежнему нет.
5. **Graded verification и selective audit — новая постановка.** Вместо
   редкого бинарного strong введены уровни L0–L5 и selective-политика по
   рабочему confidence. На 660 парах motif `ranked_cal` статистически
   значимо лучше calibrated bin-baseline по strong (40 vs 22, McNemar
   p=0,0051) и даёт selective precision 47,6% при coverage 12,7% против
   38,6% при 6,7%. Это exploratory TRAIN-результат; нужна независимая
   проверка наTEST/свежих данных и экспертная оценка.
6. **Внешняя проверка и экспертная оценка**: сравнение с SHAP/LIME/другими
   контрфактическими методами на равном бюджете, оценка полезности карточек
   человеком, новые свежие наборы и подтверждающий протокол. Не возвращаться
   к уже просмотренным TEST и не строить адаптацию без подтверждённого
   качества.
4. **Выровненный delay-контроль** (неизменная маска vs сдвиг вместе с
   сигналом/по задержке), а не только FAIL.
5. **Больше повторений**: 5 split'ов уже есть для аудита; расширить на
   классы/доноров и отчитываться распределением статусов, а не 3 примерами.
6. **Прямое сравнение с SHAP/LIME/контрфактическими методами** и экспертная
   оценка карточек.
7. Только после этого — новые данные и подтверждающий протокол; не
   возвращаться к уже просмотренным TEST и не строить адаптацию без
   подтверждённого качества.
