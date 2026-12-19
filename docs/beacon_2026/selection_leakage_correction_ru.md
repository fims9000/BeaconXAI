# Erratum: target-selection leakage in all-target confirmatory protocols (19 Dec 2026)

## Что найденo

Помощник по независимой selective-калибровке нашёл критическую проблему в
`BeaconExplainer.explain_best_target`: при выборе лучшей альтернативной цели
он ранжировал карточки по `verification_level`, а `verification_level`
включает **held-out `transport_pass`**, specificity, seam, noise и delay.
Таким образом, в режиме all-target (`explain_best_target`) проверочные
доноры, которые должны были быть независимой проверкой переноса,
использовались ещё и для выбора целевого класса. Это selection bias: доля
L3+/L4+ среди выбранных карточек становится оптимистичной оценкой
переносимости, а не независимым подтверждением held-out transport.

## Какие результаты затронуты

Замороженные one-shot протоколы **ElectricDevices**, **Wafer** и
**LargeKitchenAppliances** явно фиксировали метод `explain_best_target` с
ранжированием по L0–L5 `verification_level`. Поэтому их числа остаются
корректными как **performance of the pre-registered issuance policy as
written** (политика, которая перебирает цели и выдаёт карточку только после
прохождения гейтов), но **не являются несмещённой оценкой независимой
held-out transport-верификации**. Их нельзя использовать как чистое
подтверждение обобщаемости transport; для этого нужен новый протокол с
выбором цели только по working-признакам (или фиксированной целью) и
отдельным подтверждающим набором доноров/свежим TEST.

**Что остаётся валидным:**
- сами карточки и их replay/JSON-артефакты;
- вывод «accuracy ≠ counterfactual validity» (он не опирается на выбор цели
  через transport и воспроизводится на вторичных моделях/фиксированных
  сравнениях);
- API/CLI/инфраструктура;
- exploratory negative results (adaptive ET, weak T=720 selective, v1
  occlusion, boundary refinement и т.д.);
- frozen-протоколы как исторический факт с явной оговоркой о selection
  policy.

**Что требует пересмотра/нового эксперимента:**
- заявления «L3+/L4+ подтверждены на трёх TEST» как доказательство
  независимой переносимости transport — их надо переклассифицировать в
  «pre-registered all-target issuance policy with selection on verification
  level»;
- любые будущие заявления selective precision/coverage на TEST должны
  использовать leak-free target selection и/или независимые confirmation
  доноры, не участвующие в выборе цели.

## Масштаб эффекта на TRAIN (из `artifacts/selective_calibration_2026_12_19`)

При строгом выборе цели только по working-признакам (`issued`, W,
`target_probability_after/before`, класс) на тех же 15 TRAIN-блоках:

- ElectricDevices MLP: L3+ label rate падает 0.767 → **0.600**; ED LogReg
  0.583 → **0.450**; ED ET 0.317 → **0.217**;
- LargeKitchen LogReg: 0.483 → **0.400**; LK ET adaptive: 0.567 → **0.433**;
- Wafer LogReg: 0.583 → **0.583** (без изменения на этом блоке);
- ScreenType LogReg adaptive: 0.483 → **0.433**;
- Refrigeration MLP mixed: 0.417 → **0.383**;
- top-25% selective precision при pre-transport выборе на weak T=720
  падает до ≤0.733 (ScreenType LogReg W+SC-core 0.733 L3, W 0.600;
  Refrigeration MLP mixed W 0.533 L3/L4) — ни одна модель не достигает
  80% @ 25% в строгом pre-transport режиме на этих блоках.

Полные таблицы: `artifacts/selective_calibration_2026_12_19/report.json`
(`pretransport_loso`) и `artifacts/selective_calibration_2026_12_19/posthoc_pretransport.json`.

## Исправление в коде

В `beaconxai/explainer.py` добавлен параметр
`explain_best_target(..., selection=...)`:

- `selection="working"` — **новый default**: ранжирование только по
  working-only признакам (`issued`, `working_confidence`, target probability
  after working splice, target probability before, target class); held-out
  transport/seam/final гейты в выборе цели не участвуют;
- `selection="verified"` — legacy-режим, воспроизводящий историческое
  ранжирование по `verification_level` (включая held-out transport); оставлен
  только для воспроизведения архивных политик/экспериментов и явно помечен
  как не leak-free.

CLI `scripts/beacon_explain.py` получил `--target-selection {working,verified}`
со значением по умолчанию `working`.

## Что делать дальше

1. Для будущего подтверждающего TEST заморозить протокол с
   `selection="working"` (или фиксированной целью) **до** открытия TEST.
2. Отдельно резервировать confirmation-доноров, не участвующих ни в поиске,
   ни в выборе цели; оценивать на них независимую проверяемость.
3. Не открывать повторно сожжённые ElectricDevices / Wafer /
   LargeKitchenAppliances TEST; для нового подтверждения использовать
   unburned набор с достаточным n и заранее рассчитанным Wilson lower bound.
4. Переклассифицировать старые TEST-числа в статьях/README как
   exploratory/policy-level с этой оговоркой или явно сообщить erratum.

## Связанные документы

- [selective_calibration_ru.md](selective_calibration_ru.md) — результаты
  независимой confidence-калибровки и детали leakage.
- [confirmatory_electric_devices_test_ru.md](confirmatory_electric_devices_test_ru.md),
  [confirmatory_wafer_test_ru.md](confirmatory_wafer_test_ru.md),
  [confirmatory_large_kitchen_test_ru.md](confirmatory_large_kitchen_test_ru.md)
  — исходные отчёты с добавленной erratum-оговоркой.
- [burned_tests.md](../../artifacts/burned_tests.md) — реестр сожжённых TEST.
