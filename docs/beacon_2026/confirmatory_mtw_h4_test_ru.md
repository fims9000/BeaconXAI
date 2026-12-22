# Clean leak-free one-shot TEST на MiddlePhalanxTW с H4 selective-политикой (22 Dec 2026): оба критерия PASS

Статус: **протокол заморожен и закоммичен до открытия TEST** (коммит
`3f53037`); official MiddlePhalanxTW TEST открыт один раз (`2026-12-22`) и
считается сожжённым. Протокол:
[confirmatory_mtw_h4_test_protocol_2026-12-22.md](../../artifacts/confirmatory_mtw_h4_test_protocol_2026-12-22.md),
SHA-256 `d3244ce79ba5ef56096fc1918b7a3cf1358fa5e9f2071b8ea56ccf80f339e213`.
Скрипт: [run_confirmatory_mtw_h4_test.py](../../scripts/run_confirmatory_mtw_h4_test.py)
(SHA-256 `90c98002e4b3c990cdc2c588c171e4d0867b4c462b83328647de560cd61a1af8`).
Отчёт: `artifacts/confirmatory_mtw_h4_test_2026_12_22/report.json`
(SHA-256 `c4c099a101c836d1540ace1fe2192600530814633ab13b1054aebeb062a0b48d`).

## Выбор и раскрытие

- Dataset MiddlePhalanxTW (UCR/UEA, TrainSize=399, TestSize=154, T=80, C=1,
  K=6; фактические TRAIN class counts в порядке классов 3..8: 57/84/43/30/25/160, сумма 399) не
  упоминался в прежних артефактах и не входил в `burned_tests.md`.
  Bone-age family overlap с сожжёнными/использованными задачами (MPAG
  positive, PPAG aborted, DPAG negative, ProximalPhalanxTW aborted) раскрыт.
  **Erratum (22 Dec, после TEST):** в замороженном протоколе и первой
  версии этого документа ошибочно стояли counts `16/109/58/20/17/180`
  (скопированы из ProximalPhalanxTW, сумма 400); фактические counts —
  `57/84/43/30/25/160` (399). Скрипт использовал реальные метки TRAIN/TEST,
  проверял n=399/6 классов и сэмплировал TEST по фактическим TEST counts;
  на sampling, модель и метрики опечатка не повлияла. Frozen-протокол не
  изменялся для сохранения SHA; см.
  `artifacts/confirmatory_mtw_h4_test_protocol_erratum_1_2026-12-22.md`.
- Dataset найден TRAIN-only fresh search (`expanded_fresh_search_2026_12_22`);
  model/config (`extra_trees_current12`/`mixed_b25`) и selective-политика
  выбраны post-hoc только по official TRAIN. FreezerRegularTrain/Strawberry/
  FordA не использовались: аудит (`artifacts/test_usage_audit_2026_12_22.md`)
  показал, что их official TEST уже открывался старым `size_control_2026_12_17`.
- H4 (`H4_decomp_T_W`) — одна из пяти заранее объявленных гипотез в
  `artifacts/selective_v3_2026_12_22/`. На 360-карточном TRAIN development
  (три независимых 5-seed набора, 4 карты/класс/seed): issued 318/360;
  L3+ 231/360 = 64.2%; L4+ 178/360 = 49.4%; L5+ 59/360 = 16.4%.
  Честный cross-fit top-25% (k=30 на 120-карточный набор) L3+ precision:
  30/30, 29/30, 30/30 одновременно в LOSO (группировка по seed) и WG
  (группировка по исходному TRAIN-окну) = 89/90 = 98.9%. Дополнительная
  проверка кросс-переноса (`artifacts/mtw_h4_cross_seed_transfer_2026_12_22.json`):
  logistic-модель, обученная на issued-строках одного 5-seed набора и
  применённая без переобучения к двум другим, даёт 29–30/30 L3+ и L4+ в
  каждом из 6 направлений (frozen-модель на трёх наборах: 30/30, 29/30, 30/30).

## Что было заморожено

- Primary: `extra_trees_current12` / `mixed_b25`, lengths
  `(4,5,6,7,9,12,13,16,18,20,24)`, budget 25, `length_balanced`,
  `selection="working"`; split seed 20262101 (279 train / 120 val), donor
  seed 20262102 (fit 195 / donor 84), per-case seed `20262101 + case_index`.
- H4 model: `artifacts/confirmatory_mtw_h4_model_2026-12-22.json`
  (SHA-256 `cc37a7d0b77b904f19e77e7ba822dbf831168183e055114adb34a27dec288a7c`),
  L2 logistic (`C=0.1`) на 318 issued TRAIN-строках, target = training-fold
  `transport_pass`; 5 признаков: `selected_min_target_margin_working`,
  `margin_top1_top2_after`, `p_target_after`, `cand_margin_std`,
  `dist_work_ratio_target_pool`; median imputation + z-score.
- Score: `average_rank01(P(transport_pass)) + average_rank01(W)`; топ-25%
  issued TEST-карт (32 из 128), ties by case index; unissued исключены.
- TEST sampling: cap 30/class, RNG `20261222 + c`, empty classes пропускаются
  (TRAIN сильно несбалансирован), abort если классов <4 или total <40;
  никакого подгоночного минимума на класс.
- TRAIN preflight: 24 строки seed 20262101, **0 mismatches**, val 0.5917,
  donor 0.6310.

## Результат

Official TEST Class counts: 25/44/23/11/9/42; selected n=128
(25/30/23/11/9/30). Issued 115/128 = 89.8%. Accuracy на выбранных окнах
0.500 (val 0.592, donor 0.631).

- **Criterion 1 PASS:** L3+ **83/128 = 64.8%** (Wilson [56.2%; 72.6%],
  exact binomial p=3.97e-28 против 0.20).
- **Criterion 2 PASS:** H4 top-25% выбрал **32/128 = 25.0%** (coverage
  25%), L3+ **32/32 = 100%** (Wilson [89.3%; 100%]); L4+ 32/32 = 100%;
  L5+ 14/32 = 43.8%.
- Overall L4+ 56/128 = 43.8%, L5+ 20/128 = 15.6%; уровни
  `{0:13,1:27,2:5,3:27,4:36,5:20}`.
- Secondary W top-25% дал 26/32 = 81.3% (L4+ 26/32).
- Per true class L3+: class0 22/25, class1 22/30, class2 19/23, class3 8/11,
  class4 5/9, class5 7/30 (у class5 только 17/30 issued).
- Failure reasons: `delay_failed` 36, `transport_failed` 27, `noise_failed`
  26, `full_verified` 20, `no_working_interval` 13, `non_specific` 5,
  `seam_failed` 1.

## Вывод и ограничения

Clean leak-free one-shot TEST подтвердил **оба** замороженных co-primary
критерия: абсолютную validity (L3+ 64.8%) и selective-политику H4
(32/32 = 100% L3+ при 25% coverage). Это **второй** положительный clean TEST
после MPAG (19 Dec) и первый, подтверждающий именно H4-политику
`decomp_T_W`; policy H1 на DPAG (78.6%) и short-mask на PowerCons (73.3%)
ранее не прошли criterion 2. TEST сожжён, post-TEST подгонки не было.

Ограничения: n=128; сильный class imbalance (один класс дал 7/30 L3+);
test accuracy модели всего 0.50 (validity карточек ≠ accuracy
классификатора); bone-age family overlap; политика, модель и датасет
выбраны post-hoc по TRAIN; dev сильно оптимистичен (98.9% → 100% на TEST
не гарантирует переноса на другие данные); Wilson lower 89.3% для 32/32.

**Важно про «leak-free» и цикличность (review 22 Dec):** здесь «leak-free»
означает отсутствие утечки held-out TEST-меток и отсутствие подгонки под
TEST (протокол/модель/фичи/правило сэмплирования заморожены до открытия
TEST; коэффициенты H4 обучены только на issued TRAIN-dev строках). Это
**не** означает prospective pre-verification отбор. `W` в текущем
`BeaconExplainer` — среднее четырёх audit-компонентов
(`specificity_calibrated_ranking`, `seam_working_pass`, `minimal`,
`min(noise_ranking_both_flip/4, 1)`), то есть кодирует ranking-версию
L3-specificity и 3 из 4 L4-гейтов; `selector="ranked_cal"` уже максимизирует
тот же gate tuple при выборе кандидата/маски. H4 добавляет к
`P(transport_pass)` ранг этого `W`, поэтому criterion 2 (top-25% L3+
32/32 и L4+ 32/32) — это **post-verification gate-composite selection**,
частично «по построению», а не независимый prospective triage. Criterion 1
(абсолютная L3+ 64.8%) этой цикличностью не затрагивается. См. erratum
`artifacts/confirmatory_mtw_h4_test_protocol_erratum_1_2026-12-22.md` и
независимый review `artifacts/review_mtw_positive_2026_12_22.md`
(CONDITIONAL PASS; исправления внесены в документацию).
См. [burned_tests.md](../../artifacts/burned_tests.md)
и [audit_benchmark_ru.md](audit_benchmark_ru.md).
