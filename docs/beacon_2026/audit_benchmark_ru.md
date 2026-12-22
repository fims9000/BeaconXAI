# Сводный audit benchmark BEACON: что реально доказано (обновлено 21 Dec 2026)

Read-only консолидация сохранённых артефактов; новые данные/TEST не
загружались (уже сохранённые отчёты, включая clean TEST Computers от
21 Dec, читаются только как JSON). Скрипт: [build_audit_benchmark_report.py](../../scripts/build_audit_benchmark_report.py).
Отчёт: `artifacts/audit_benchmark_2026_12_19/report.json` и
[report.md](../../artifacts/audit_benchmark_2026_12_19/report.md).
Всего 75 строк: 42 clean development-блока (next_clean_candidate +
replication_candidate, дедуплицировано), 8 clean TEST-строк (MPAG ×2,
SyntheticControl ×4, Computers consensus k=4 + k=2 baseline ×2), 10
historical policy-level TEST-строк, 15 historical all-target development-строк.

## 1. Иерархия доказательств

### Clean leak-free one-shot TEST (selection="working")

| Набор | Config | n | Accuracy | L3+ | L4+ | L5+ | Selective | Итог |
|---|---|---:|---:|---:|---:|---:|---|---|
| MiddlePhalanxOutlineAgeGroup | ET current12 / short7_b25 / length_balanced | 60 | 0.500 | **48.3%** | 25.0% | 16.7% | SC-core iso: **90.5% @ 35.0%** | **оба критерия PASS** |
| MPAG secondary | ET current12 / mixed_b25 | 60 | 0.500 | 50.0% | 25.0% | 16.7% | descriptive | secondary |
| SyntheticControl | logreg_flat / mixed_b25 / margin_top | 120 | 0.892 | 50.0% | 47.5% | 4.2% | W=1: 67.4% @ 71.7% | criterion 1 PASS, **criterion 2 FAIL** |
| SyntheticControl secondary | logreg short7 / MLP / ET | 120 | 0.583–0.892 | 22.5–49.2% | 16.7–46.7% | 4.2–8.3% | descriptive | secondary |
| Computers primary | logreg_flat / mixed_b25 / consensus **k=4** | 60 | 0.467 | **68.3%** | 63.3% | 13.3% | frozen SC6 top-25%: **73.3% @ 25%** | criterion 1 PASS, **criterion 2 FAIL** |
| Computers baseline | logreg_flat / mixed_b25 / consensus k=2 | 60 | 0.467 | 66.7% | 58.3% | 30.0% | frozen SC6 top-25%: **86.7% @ 25%** | baseline mechanism (descriptive); SC6 > k=4 |

MPAG — единственный clean leak-free положительный TEST-протокол (n=60,
bone-age family overlap, accuracy 0.5, Wilson lower selective precision
71.1% <80%, два технических script-ретрая до финального прогона; TEST
сожжён). SyntheticControl подтвердил validity (L3+ 50%, L4+ 47.5%) и
accuracy 0.892, но замороженная selective-политика провалилась (67.4%).
Computers (post-hoc выбранный из exploratory TRAIN блок, раскрыто; n=60,
accuracy 0.467, protocol commit `a875473`) дал criterion 1 PASS (L3+ 68.3%,
transport среди issued 89.1%) и criterion 2 FAIL (73.3% <80%); baseline k=2
на тех же TEST-кейсах имел близкий L3+ 66.7%, но лучше frozen SC6 top-25%
(86.7%), больше L5+ (30.0% vs 13.3%) и меньше calls (13901 vs 17731).
Таким образом, ни один из двух протоколов, проверявших selective-политику
после MPAG, её не подтвердил; k=4 не превзошёл k=2.

### Historical policy-level TEST (с erratum по target-selection leakage)

ED/Wafer/LargeKitchen (10 policy-level строк моделей в консолидированном
отчёте: ED 3, Wafer 3, LargeKitchen 4) использовали legacy
`explain_best_target`, ранжировавший цели по `verification_level` (включает
held-out transport). Их числа — performance замороженной issuance policy, не
несмещённое подтверждение transport; см.
[selection_leakage_correction_ru.md](selection_leakage_correction_ru.md).
Например ED (`mlp_flat`): accuracy 0.493, L3+ 55.7%, L4+ 49.3%, selective
W=1 84.1% @ 58.6%; Wafer (`logreg_flat`): accuracy 0.775, L3+ 57.5%, L4+
57.5%, L5+ 30.0%; LargeKitchen (`logreg_flat`): accuracy 0.533, L3+ 43.3%,
L4+ 36.7%, top25 100%.

### Clean development и внешняя репликация

- **next_clean_candidate**: 30 блоков (5 датасетов × 3 модели × 2 config) с
  `selection="working"`, `length_balanced`; любой sub-policy gate прошёл в
  7 блоках, но замороженный fixed SC-core recipe прошёл только на MPAG
  extra_trees short7/mixed (MPAG short7 затем подтверждён на TEST).
- **replication_candidate**: 24 блока (4 unburned датасета × 3 модели × 2
  config) с тем же замороженным SC-core recipe (C=0.03, isotonic,
  threshold0.50+topup). **0/24 прошли gate**; в window-grouped CV ни один не
  достиг 80% (max **78.1%**, DistalPhalanxOutlineAgeGroup/ET/short7, не
  хватило 1 hit; L4+ при этом всего 5%; LOSO 80.6%); ProximalPhalanxTW/ET/mixed
  LOSO 81.0%, WG 67.9%; Computers/logreg имеет L3+ 53.3%, L4+ 51.7%, но
  selective 66.7% (порог 80%). В рамках этой репликации новые TEST не
  открывались.

## 2. Accuracy ≠ counterfactual validity (объективно)

На 42 clean development-блоках (одни и те же модели/донoры/гейты,
`selection="working"`):

| Связь | n | Spearman ρ | p | Pearson r | p |
|---|---:|---:|---:|---:|---:|
| accuracy vs L3+ | 42 | −0.039 | 0.805 | −0.180 | 0.255 |
| accuracy vs L4+ | 42 | −0.270 | 0.084 | **−0.573** | **7.4e-5** |
| accuracy vs L4+ (+ 3 primary clean TEST) | 45 | −0.276 | 0.066 | **−0.522** | **2.4e-4** |
| accuracy vs L3+ (+ clean TESTs) | 50 | −0.154 | 0.286 | −0.337 | 0.0168 |
| accuracy vs L4+ (+ clean TESTs) | 50 | **−0.311** | **0.0277** | **−0.495** | **2.5e-4** |

Оговорка о зависимости строк: в n=50 входят 42 dev-блока (7 уникальных
датасетов, строки которых делят окна/модели) и 8 clean-TEST строк из трёх
протоколов (SyntheticControl ×4, MPAG ×2, Computers k4/k2 ×2 на одних и
тех же TEST-окнах). Для трёх primary clean-TEST строк (n=45): Spearman
ρ = −0.276 (p≈.066), Pearson r = −0.522 (p≈2.4e-4). p-значения без
кластерной поправки описательные; вывод — «положительной связи нет;
accuracy не является положительным прокси валидности», а не «закон».
Spearman слабее — нельзя заявлять универсальный «закон», но тезис «высокая
accuracy не гарантирует объяснимость» подтверждается.

Средние по семействам моделей (14 clean dev блоков на модель):

| Модель | Accuracy | L3+ | L4+ | L5+ | max L4+ |
|---|---:|---:|---:|---:|---:|
| extra_trees_current12 | **0.777** | 0.317 | 0.164 | 0.049 | 0.333 |
| logreg_flat | 0.729 | **0.345** | **0.189** | **0.087** | **0.517** |
| mlp_flat | 0.690 | 0.269 | 0.155 | 0.063 | 0.450 |

Показательные контрасты: Computers TRAIN logreg (acc 0.461) L4+ 51.7% vs
ET (acc 0.771) L4+ 21.7%; Wafer TEST ET acc 0.975 L4+ 12.5% vs logreg acc
0.775 L4+ 57.5%; ED TEST ET acc 0.550 L4+ 2.1% vs MLP acc 0.493 L4+ 49.3%.
Карточка валидна относительно модели; на неё влияет локальная
чувствительность модели/представления, а не только качество классификатора.

## 3. Конкуренты и аудит кандидатов

- Сравнение с прокси при одинаковом лимите 5000 окон модели на кейс (не
  равных фактических вызовах: средние calls BEACON 2654, NG 497, SHAP 915,
  LIME 599; 180 пар): прокси NG/SHAP/LIME дают высокий raw flip
  (180/176/148 из 180), но verified L4+ лишь 16/180 (8.9%), 18/180 (10.0%),
  1/180 (0.6%) против 63/180 (35.0%) у legacy `beacon_fixed` (`margin_top`).
  Это подтверждает ценность verification gates, но не является равным
  реальным бюджетом; default `length_balanced` даёт 76/180 L4+ отдельно.
- **Negative result:** `random_geometry_matched` (случайные 25 кандидатов
  вместо top-25 по margin) дал 82/180 L3+ и 65/180 L4+ против 74/180 и
  63/180 у margin — старый margin-ранжировщик не лучше random.
- **Исправление:** `length_balanced` (round-robin по длинам, лучший margin
  внутри длины) дал 90/180 L3+, 76/180 L4+, 15/180 L5+ (0 регрессов против
  margin, лучше random); внедрён default. Причина: margin_top25 залипал на
  длинных интервалах с худшей specificity 65.3% против 80.0%. Это
  exploratory (seed 20261219 подсмотрен), TEST не проводился.
- Официальные Native Guide/DiscoX/FastPACE/CoMTE с метерингом model calls не
  запускались; SOTA-заявления против них не делаются.

## 4. Отрицательные результаты (сохранены)

- SyntheticControl TEST: criterion 2 FAIL (W=1 67.4% @ 71.7%).
- Computers TEST (consensus k=4): criterion 1 PASS (L3+ 68.3%), criterion 2
  FAIL (SC6 top-25% 73.3% <80%); k=4 не превзошёл k=2 (L3+ 40→41, L5+ 18→8,
  delay-unchanged 27→11 among both-issued, +27.6% calls), baseline k=2 дал
  SC6 top-25% 86.7%.
- Multi-donor consensus TRAIN: k=3 отрицателен; k=4 условный прирост
  transport/selective ценой coverage/calls, не подтверждён на clean TEST.
- Локально-чувствительный субстрат (bin/FFT/Local + MiniRocket) не улучшил
  одновременно accuracy и verified validity/selectivity.
- Внешняя репликация MPAG-рецепта: 0/24 TRAIN-блоков; WG max 78.1%.
- Weak T=720 (Refrigeration/ScreenType): L3+/L4+ подняты adaptive/mixed до
  40–47%, но selective <80% (W=1 L4+ 0.60/0.72; top25 0.53/0.73).
- Adaptive lengths ET на LargeKitchen TEST: L3+ 15/60, L4+ 10/60 (development
  был 34/60, 21/60).
- Boundary refinement отозван после 30-контрольного теста (4→3/180).
- Prototype-donor / LogisticRegression на current12 / local-multiscale / raw
  ET: 0–2 strong; v1 occlusion хуже SHAP/LIME; интерпретируемые модели
  BEACON-C/R/CD и class descriptions не превзошли baseline.
- PPAG TEST сожжён аварийным abort протоколом (class0 <20, 0 карточек
  оценено).

## 5. Что это означает для позиционирования

Наиболее честный и вероятный вклад:

1. **Надёжный протокол верификации и selective issuance** для контрфактических
   интервальных объяснений временных рядов: donor-isolation, held-out
   transport, калиброванная specificity, seam/noise/delay, L0–L5, отказ,
   replay, API/CLI.
2. **Risk–coverage / selective-политика**: показать, что без калибровки
   выдача объяснений нестабильна (MPAG success vs SyntheticControl/0-24
   replication failures), и что selective policy нужно калибровать и
   проверять на свежих данных.
3. **Эмпирический тезис accuracy ≠ counterfactual validity** с
   количественными данными по 3 модельным семействам и нескольким датасетам.
4. **Честный negative-results/benchmark пакет**: burned TEST registry,
   erratum по утечке, конкуренты-прокси, слабые места.

Это не статья «новый SOTA-метод объяснений»: универсальный метод не
подтверждён (один clean positive из трёх clean TEST-протоколов; репликация
0/24). Это добротный benchmark/audit/reliability вклад или
applied-инструмент; для более сильного method-claim нужна новая идея
(формальная калибровка selective risk, локально-чувствительные модели,
официальные TS-CF baseline, human eval) и новые независимые данные.
