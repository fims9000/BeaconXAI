# Подтверждающий one-shot запуск на ElectricDevices official TEST (19 Dec 2026)

Статус: **протокол заморожен до открытия TEST; TEST открыт один раз и
считается сожжённым** для exploratory-настройки. Официальные TEST-массивы
ElectricDevices ранее не загружались ни в одном отчёте репозитория.
См. [burned_tests.md](../../artifacts/burned_tests.md).

> **Erratum (19 Dec 2026):** протокол использовал legacy-режим
> `explain_best_target` (ранжирование по `verification_level`, включающему
> held-out `transport_pass`). Поэтому числа ниже — performance
> pre-registered issuance policy, выбирающей цель с использованием
> verification-гейтов, а не несмещённая оценка независимого held-out
> transport. Чистое подтверждение требует нового unburned TEST с
> `selection="working"`; см.
> [selection_leakage_correction_ru.md](selection_leakage_correction_ru.md).

- Протокол: [confirmatory_electric_devices_test_protocol_2026-12-19.md](../../artifacts/confirmatory_electric_devices_test_protocol_2026-12-19.md),
  SHA-256 `706d12707997db8f0675dedac96648146e8e54c15f4c1f11a5aad360a48ec112`.
- Скрипт: [run_confirmatory_test.py](../../scripts/run_confirmatory_test.py).
- Отчёт: `artifacts/confirmatory_electric_devices_test_2026_12_19/report.json`.

## Замороженная постановка

- Official TRAIN 8926 → `tr` 6248 / `va` 2678 (seed 20261219); `tr` →
  `fit` 4373 / `donor` 1875 (seed 20261220). Модель обучается только на
  `fit`, донорский банк `donor` модель не видела.
- Official TEST 7711 открыт один раз; замороженная стратифицированная
  выборка: по 20 окон каждого из 7 классов, RNG `default_rng(20261219+c)`,
  всего **140 кейсов** (case_index 0..139). Истинные метки использовались
  только для стратификации/диагностики точности, не для карточки.
- Primary model: `mlp_flat` — `SklearnWindowAdapter(MLPClassifier(
  hidden_layer_sizes=(64,), max_iter=80, early_stopping=True,
  random_state=0), scale=True)` на flatten `[96]`.
- Secondary: `logreg_flat` и `extra_trees_current12` — тот же split,
  донорский банк и конфиг.
- `BeaconExplainer`: lengths `(5,7,9,12,16,20,24)`, budget 25, n_random 100,
  specificity threshold 0.10, ranked_cal, max_intervals 1, per-case seed
  `20261219+case_index`, `explain_best_target`.

## Primary endpoints (оба заморожены до TEST)

1. **L3+ valid portable card rate ≥ 30%** и односторонний точный binomial
   тест против H0 p=0.20 (p<0.05).
2. **Selective precision L3+ ≥ 80% при coverage ≥ 25%** для политики W=1
   (`issued` и `working_confidence >= 1.0`), coverage = selected / 140.

## Результаты primary model `mlp_flat`

- **TEST accuracy на 140 кейсах: 0.493** — это accuracy на сбалансированной
  по классам подвыборке (ровно 20 окон на класс), т.е. одновременно
  class-balanced accuracy / macro recall; на TRAIN `val` (0.678) и `donor`
  (0.670) accuracy посчитана при естественной несбалансированной
  распространённости классов, поэтому прямое сравнение 0.493 vs 0.678
  смешивает и сложность TEST, и разницу в балансе классов. Карточки
  объясняют предсказание модели, а не истинную метку.
- Issued: **134/140 (95.7%)**; уровни L0–L5:
  `{0:6, 1:15, 2:41, 3:9, 4:46, 5:23}`, mean level 3.02.
- **L3+ (valid portable): 78/140 = 55.7%**, Wilson 95% CI [47.4%, 63.7%],
  точный binomial p против p=0.20 = 1.39e-20 → **criterion 1 PASS**
  (замороженный порог — point estimate ≥30% и p<0.05; 55.7% превышает и
  неформальный development-ориентир 30–50%, но это не отдельный критерий).
- **L4+ strong_except_delay: 69/140 = 49.3%** (Wilson [41.0%, 57.6%],
  binomial p=9.60e-15); **L5+ strong_with_delay: 23/140 = 16.4%**
  (Wilson [11.2%, 23.4%]).
- Selective W=1:
  - selected 82/140, **coverage 58.6%**;
  - L3+ hits 69 → **precision 84.1%** (Wilson [74.7%, 90.5%]),
    recall 88.5%;
  - L4+ hits 69 → **precision 84.1%**, recall 100%;
  - L5+ hits 23 → precision 28.0%;
  - **criterion 2 PASS по замороженному point-критерию**; нижняя граница
    Wilson 74.7% ниже 80%, т.е. неопределённость велика. Структурно W=1
    выбрал все 69 L4+ карточек и 13 L1 (transport failed), поэтому
    L3+/L4+ precision совпадают (69/82), а L4+ recall = 100%; W — композит
    рабочих гейтов, не независимая калиброванная вероятность.
- Top-25% coverage (k=35 по W): L3+ precision 80.0% (28/35),
  recall 35.9%, Wilson [64.1%, 90.0%].
- Per-class L3+ (из 20): class0=10, c1=10, c2=10, c3=12, c4=5, c5=15, c6=16;
  есть заметная гетерогенность (класс 4 слабый).
- Post-hoc (не endpoint): среди правильно предсказанных 69 кейсов L3+ 36
  (52.2%), L4+ 29 (42.0%); среди ошибочно предсказанных 71 кейса L3+ 42
  (59.1%), L4+ 40 (56.3%), W=1 precision 88.9%. Высокая валидность карточек
  на ошибочных предсказаниях подчёркивает: это проверка чувствительности
  модели, а не правильности её ответа.
- Средняя стоимость: 8777 вызовов-окон модели и 0.280 с на карточку.

## Secondary модели (exploratory, без права менять primary вывод)

| Модель | TEST acc | Issued | L3+ | L4+ | L5+ | W=1 L3+ | W=1 L4+ |
|---|---:|---:|---:|---:|---:|---|---|
| **mlp_flat (primary)** | 0.493 | 134/140 | **78 (55.7%)** | **69 (49.3%)** | 23 (16.4%) | 84.1% @ 58.6% | 84.1% @ 58.6% |
| logreg_flat | 0.364 | 132/140 | 70 (50.0%) | 66 (47.1%) | 14 (10.0%) | 78.6% @ 60.0% | 78.6% @ 60.0% |
| extra_trees_current12 | 0.550 | 118/140 | 19 (13.6%) | 3 (2.1%) | 2 (1.4%) | 16.7% @ 12.9% | 16.7% @ 12.9% |

- LogReg подтверждает высокую долю L3+/L4+ (50.0%/47.1%) и selective
  precision 78.6% при coverage 60% (чуть ниже 80% point-порога).
- ExtraTrees current12 имеет **более высокую TEST accuracy (0.550)**, чем
  MLP (0.493) и LogReg (0.364), но почти не даёт verified-карточек
  (L3+ 13.6%, L4+ 2.1%): глобальные 12 признаков слабо чувствительны к
  коротким локальным заменам. Это воспроизводит development-вывод:
  accuracy модели не определяет качество контрфактических карточек.

## Честные ограничения

- Подтверждён только один набор (ElectricDevices), одна замороженная
  разбивка TRAIN/доноров и одна primary-модель; официальный TEST этого
  набора теперь сожжён. Нельзя заявлять универсальность по датасетам:
  RefrigerationDevices и ScreenType на TRAIN дали лишь 2–5 strong из 60,
  LargeKitchen — 19/60 strong у ET, LogReg/MLP на T=720 изучены только
  точечно.
- TEST accuracy primary модели 0.493: карточки валидны относительно модели,
  но модель часто ошибается; полезность для человека и влияние на доверие
  не измерялись.
- W — композит рабочих гейтов, не независимая калиброванная вероятность;
  нижняя граница Wilson для selective precision 74.7%, критерий 2 выполнен
  по заранее замороженному point-правилу, но не по консервативной нижней
  границе.
- `strong_with_delay` 16.4% у MLP, 10.0% у LogReg, 1.4% у ET; delay-устойчивость
  заметно ниже, чем L4+.
- Primary критерий 1 заморожен как ≥30% (фактически 55.7%); ориентир 30–50%
  из обсуждения не входил в замороженный протокол как отдельный порог.

## Итог

В замороженном one-shot протоколе на ElectricDevices official TEST primary
модель `mlp_flat` прошла оба co-primary критерия: **L3+ = 55.7%** и
**selective precision W=1 = 84.1% при coverage 58.6%**. Это первый
подтверждающий (не exploratory) результат для donor-isolated проверяемых
карточек BEACON на ElectricDevices TEST; он не отменяет отрицательных
результатов на слабых multiclass-наборах, ограничений accuracy и
необходимости внешней/человеческой оценки.
