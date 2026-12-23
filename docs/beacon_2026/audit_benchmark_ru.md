# Сводный audit benchmark BEACON: что реально доказано (обновлено 22 Dec 2026)

Read-only консолидация сохранённых артефактов; новые данные/TEST не
загружались (уже сохранённые отчёты, включая clean TEST от 19–22 Dec,
читаются только как JSON). Скрипт: [build_audit_benchmark_report.py](../../scripts/build_audit_benchmark_report.py).
Отчёт: `artifacts/audit_benchmark_2026_12_19/report.json` и
[report.md](../../artifacts/audit_benchmark_2026_12_19/report.md).
Всего 82 строки: 42 clean development-блока (next_clean_candidate +
replication_candidate, дедуплицировано), 15 clean TEST-строк (MPAG ×2,
SyntheticControl ×4, Computers consensus k=4 + k=2 baseline ×2, DPAG ×1,
PowerCons ×1, MiddlePhalanxTW ×1, FloodModeling1_disc ×1,
FloodModeling3_disc ×1, AsphaltRegularityUni ×1, FloodModeling2_disc ×1), 10 historical
policy-level TEST-строк, 15 historical all-target development-строк.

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
| DistalPhalanxOutlineAgeGroup | logreg_flat / mixed_b25 / H1 top-25 | 55 | 0.636 | 45.5% | 21.8% | 9.1% | H1 top-25%: 78.6% @ 25.5% (11/14) | criterion 1 PASS, **criterion 2 FAIL** |
| PowerCons | logreg_flat / mixed_b25 / short-mask top-25 | 120 | 0.983 | 56.7% | 52.5% | 25.0% | short-mask top-25%: 73.3% @ 25% (22/30) | criterion 1 PASS, **criterion 2 FAIL** |
| MiddlePhalanxTW | ET current12 / mixed_b25 / H4 top-25 | 128 | 0.500 | **64.8%** | 43.8% | 15.6% | H4 top-25%: **100% @ 25%** (32/32) | **оба критерия PASS** |
| FloodModeling1_disc | ET current12 / mixed_b25 / SC6 top-25 | 80 | 0.925 | **60.0%** | 57.5% | 16.3% | SC6 top-25%: **95.0% @ 25%** (19/20) | **оба критерия PASS** (gate-conditioned SC6 caveat) |
| FloodModeling3_disc | ET current12 / mixed_b25 / SC6 top-25 | 80 | 0.9125 | **47.5%** | 42.5% | 2.5% | SC6 top-25%: **95.0% @ 25%** (19/20) | **оба критерия PASS** (sibling-family replication; gate-conditioned caveat) |
| AsphaltRegularityUni | ET current12 / mixed_b25 / PV4 top-25 | 80 | 0.9875 | **33.8%** | 30.0% | 8.8% | PV4 top-25%: 60.0% @ 25% (12/20) | criterion 1 PASS narrowly, **criterion 2 FAIL** (dev 88.9%/84.4% → 60%) |
| FloodModeling2_disc | ET current12 / mixed_b25 / SC6 top-25 | 55 | 0.9273 | **21.8%** | 21.8% | 1.8% | SC6 top-25%: 78.6% @ 25.5% (11/14) | **оба критерия FAIL** (public TEST minority 15; class0 0/40) |

Clean leak-free положительных TEST-протоколов теперь **четыре**. MPAG (n=60,
bone-age family overlap, accuracy 0.5, Wilson lower selective precision
71.1% <80%, два технических script-ретрая до финального прогона; TEST
сожжён) подтвердил calibrated SC-core isotonic политику. **MiddlePhalanxTW**
(post-hoc выбранный TRAIN кандидат, protocol commit `3f53037`, n=128,
accuracy 0.500, preflight 24/0) дал **оба критерия PASS**: L3+ 83/128 =
64.8% (Wilson [56.2;72.6], p=3.97e-28 vs 0.20) и H4 top-25% L3+
**32/32 = 100%** (Wilson [89.3;100], L4+ 32/32); W top-25% 26/32 = 81.3%.
**FloodModeling1_disc** (найден через screen 108 «неучтённых» ключей
`tsc_zenodo`; protocol commit `c2615a1`, n=80, accuracy 0.925, preflight
12/0) также дал **оба критерия PASS**: L3+ 48/80 = 60.0% (Wilson [49.0;70.0],
p=5.83e-15 vs 0.20), L4+ 46/80 = 57.5%, L5+ 13/80 = 16.3%; SC6 top-25% 20/80
(25% coverage), L3+ **19/20 = 95.0%** (Wilson [76.4;99.1]), L4+ 18/20,
L5+ 3/20. Caveats: post-hoc TRAIN выбор; SC6 использует post-edit/
gate-conditioned признаки (`p_target_after`, `margin_top1_top2_after`,
`interval_len_frac`, selected-mask geometry), а `ranked_cal` максимизирует
gate tuple → criterion 2 = gate-conditioned composite selection частично «по
построению»; top-25% на 18/20 из класса 1 (class1 L3+ 34/40 vs class0
14/40); «leak-free» = нет утечки TEST-меток; criterion 1 не затронут;
erratum по W (24/45 — L4+, L3+ 27/45) и review PASS в
`artifacts/confirmatory_flood_sc6_test_protocol_erratum_1_2026-12-22.md`,
`artifacts/review_flood_positive_2026_12_22.md`. **FloodModeling3_disc**
(sibling-репликация FloodModeling1_disc, protocol commit `4314c70`, n=80,
accuracy 0.9125) также дал **оба критерия PASS**: L3+ 38/80 = 47.5% (Wilson
[36.9;58.3], p=3.10e-8 vs 0.20), L4+ 34/80 = 42.5%, L5+ 2/80 = 2.5%; SC6
top-25% 20/80, L3+ **19/20 = 95.0%** (Wilson [76.4;99.1]), L4+ 16/20; SC6
top-25% 20/20 class 1 (class-enrichment caveat); review PASS и erratum
`artifacts/review_flood3_positive_2026_12_22.md`,
`artifacts/confirmatory_flood3_sc6_test_protocol_erratum_1_2026-12-23.md`.
**AsphaltRegularityUni/PV4** (protocol `5d2f3f2`, ragged rectifier T_cap=1500,
n=80, accuracy 0.9875) дал criterion 1 PASS narrowly (L3+ 27/80 = 33.75%,
p=0.00276) и **criterion 2 FAIL**: PV4 top-25% 12/20 = 60.0% (dev 88.9%
LOSO / 84.4% WG); PV4 — feature-level pre-verification без W/post-edit, но с
residual target-selection conditioning; сильный optimistic-dev провал.
**FloodModeling2_disc/SC6** (protocol `4b473ba`, n=55 из-за public TEST
class counts 186/15 — minority 15, accuracy 0.9273) **провалил оба
критерия**: L3+ 12/55 = 21.8% (class0 0/40, class1 12/15; p=0.420), L4+
21.8%, L5+ 1.8%; SC6 top-25% 11/14 = 78.6% (dev 93.3% → TEST 78.6%);
cap-стратификация при дисбалансе TEST не спасла.
Четыре route к selective-подтверждению (SC-core iso на MPAG; H4 на
MiddlePhalanxTW; SC6 на FloodModeling1/3_disc), но MPAG/MTW — bone-age
family, Flood3 — sibling, все — с post-hoc выбранными TRAIN кандидатами. **Важно про цикличность:** W — это
среднее четырёх audit-компонентов (`specificity_calibrated_ranking`,
`seam_working_pass`, `minimal`, `min(noise_ranking_both_flip/4,1)`), а
кандидатный отбор `ranked_cal` максимизирует тот же gate tuple; H4
использует ранг этого W, поэтому criterion 2 MTW (32/32 L3+ и L4+) —
post-verification gate-composite selection, частично «по построению», а не
независимый prospective triage. «Leak-free» здесь = нет утечки TEST-меток и
подгонки под TEST; criterion 1 (L3+ 64.8%) цикличностью не затронут.
Erratum: в замороженном протоколе MTW были ошибочные TRAIN counts
(16/109/58/20/17/180 из ProximalPhalanxTW); фактические — 57/84/43/30/25/160
(399), на sampling/метрики не повлияло; см.
`artifacts/confirmatory_mtw_h4_test_protocol_erratum_1_2026-12-22.md`. SyntheticControl подтвердил validity (L3+ 50%, L4+ 47.5%) и
accuracy 0.892, но замороженная selective-политика провалилась (67.4%).
Computers (n=60, accuracy 0.467, protocol commit `a875473`) дал criterion 1
PASS (L3+ 68.3%, transport среди issued 89.1%) и criterion 2 FAIL (73.3%
<80%); baseline k=2 на тех же TEST-кейсах имел близкий L3+ 66.7%, но лучше
frozen SC6 top-25% (86.7%), больше L5+ (30.0% vs 13.3%) и меньше calls
(13901 vs 17731). DPAG (H1 top-25 11/14 = 78.6%), PowerCons (short-mask
22/30 = 73.3%) и AsphaltRegularityUni (PV4 top-25 12/20 = 60.0%) прошли
criterion 1 (45.5%, 56.7%, 33.75%), но не прошли criterion 2;
FloodModeling2_disc провалил оба (21.8% / 78.6%); ProximalPhalanxTW TEST
был аварийно abort'нут после открытия (class0=2 окна <5), без метрик. Итого
selective-политика подтверждена на 4 из 10 завершённых clean TEST-протоколов
(+1 aborted; MPAG, MiddlePhalanxTW, FloodModeling1_disc, FloodModeling3_disc;
все — post-hoc TRAIN выбор, у MTW/Flood criterion 2 gate-conditioned
composite, Flood3 — sibling-репликация) и не переносится автоматически между
датасетами/политиками; PV4 без W/гейтов дал 60% на свежем TEST.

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
| accuracy vs L4+ (+ 10 primary clean TEST) | 52 | −0.085 | 0.549 | −0.185 | 0.188 |
| accuracy vs L3+ (+ clean TESTs) | 57 | −0.103 | 0.446 | −0.230 | 0.085 |
| accuracy vs L4+ (+ clean TESTs) | 57 | −0.137 | 0.309 | −0.226 | 0.091 |

Оговорка о зависимости строк: в n=57 входят 42 dev-блока (7 уникальных
датасетов, строки которых делят окна/модели) и 15 clean-TEST строк из десяти
протоколов (SyntheticControl ×4, MPAG ×2, Computers k4/k2 ×2, DPAG ×1,
PowerCons ×1, MiddlePhalanxTW ×1, FloodModeling1_disc ×1,
FloodModeling3_disc ×1, AsphaltRegularityUni ×1, FloodModeling2_disc ×1;
часть протоколов делит TEST-окна между arms/configs). Для десяти primary
clean-TEST строк (n=52): Spearman ρ = −0.085 (p≈.549), Pearson r = −0.185
(p≈.188). p-значения без кластерной поправки описательные; вывод —
«положительной связи нет; accuracy не является положительным прокси
валидности», а не «закон». После добавления новых TEST связь ослабла и
статистически неотличима от нуля; точечная оценка остаётся отрицательной, и
тезис «высокая accuracy не гарантирует объяснимость» подтверждается (нет
положительной связи).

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
- DPAG TEST (H1): criterion 1 PASS (L3+ 45.5%), criterion 2 FAIL (11/14 =
  78.6% <80% by 1 hit).
- PowerCons TEST (short-mask): criterion 1 PASS (L3+ 56.7%), criterion 2
  FAIL (22/30 = 73.3%); S1 не перенеслась с dev 86.7% на TEST.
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
  оценено); ProximalPhalanxTW TEST также сожжён abort'ом (class0=2 окна <5,
  0 карточек оценено).
- Аудит (`artifacts/test_usage_audit_2026_12_22.md`) показал, что старые
  не-BEACON работы открывали официальные TEST ещё 36 датасетов, включая
  FreezerRegularTrain/FordA/FordB/Strawberry/TwoPatterns и 8 UEA-наборов;
  эти TEST исключены из чистых кандидатов (Freezer/Strawberry dev не
  использовались в confirmatory из-за этого).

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
подтверждён (четыре clean positive из десяти завершённых clean TEST-протоколов
+ один aborted, все с post-hoc TRAIN выбором, MPAG/MTW — bone-age family,
Flood1/3/2 — sibling; репликация MPAG-рецепта 0/24; остальные clean TEST
selective-политику не подтвердили, включая PV4 pre-verification 60% и
Flood2 78.6%/21.8%). Это добротный benchmark/audit/reliability вклад или
applied-инструмент; для более сильного method-claim нужна новая идея
(формальная калибровка selective risk, локально-чувствительные модели,
официальные TS-CF baseline, human eval) и новые независимые данные.
