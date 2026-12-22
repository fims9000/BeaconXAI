# Clean one-shot TEST на FloodModeling3_disc (22 Dec 2026): оба критерия PASS для замороженной SC6-политики

Статус: **протокол заморожен и закоммичен до открытия official TEST**
(коммит `4314c70`), TEST открыт один раз и считается сожжённым. Протокол:
[confirmatory_flood3_sc6_test_protocol_2026-12-22.md](../../artifacts/confirmatory_flood3_sc6_test_protocol_2026-12-22.md),
SHA-256 `f142d04bfc356aee894842447a8b268f46a7897f9c11e71715653b590887b4f0`.
Скрипт: [run_confirmatory_flood3_sc6_test.py](../../scripts/run_confirmatory_flood3_sc6_test.py)
(SHA-256 `b6d8a4fcefa40d34d29b4327d7ca9bf718d1d41cb97f2867a1adae9096b8db8b`).
Замороженный SC6 reference:
[confirmatory_flood3_sc6_reference_2026-12-22.json](../../artifacts/confirmatory_flood3_sc6_reference_2026-12-22.json)
(SHA-256 `b96f2253402a326cc80e6b4140a3fa0ee3b8dc3e7d31487a42d5e9dd683913ca`).
Отчёт:
[report.json](../../artifacts/confirmatory_flood3_sc6_test_2026_12_22/report.json)
(SHA-256 `d42e9c49524ed8f76c576f52cdcddf37d0bbcd8e06b01a3ccde80cf50a05f3b5`).

## Данные, provenance и раскрытие семейства

`FloodModeling3_disc` (aeon `tsc_zenodo`, record **11218013**;
`TrainSize=429`, `T=266`, `C=1`, `K=2`; TRAIN class counts **329/100**) —
дискретизированный вариант семейства FloodModeling. До этого TEST
`FloodModeling3_disc` в репозитории не использовался: датасет отсутствовал
в [burned_tests.md](../../artifacts/burned_tests.md) и
[test_usage_audit_2026_12_22.md](../../artifacts/test_usage_audit_2026_12_22.md);
после открытия TEST его строка добавлена в `burned_tests.md` со статусом
**BURNED** (см. [audit_benchmark_ru.md](audit_benchmark_ru.md)).

**Явное раскрытие sibling-семейства:** это не независимое семейство.
`FloodModeling1_disc` — уже сожжённый positive TEST того же ряда, а
`FloodModeling2_disc` использовался как TRAIN-only dev. Результат ниже —
within-family репликация, а не независимое подтверждение на новом семействе.

**Раскрытие отклонения от screen-правила:** 1-seed несбалансированный
screen (12 кейсов) не прошёл заранее заданное strong-правило: у
`extra_trees_current12` FM3 было 2/12 L3 и 2/12 L4, у `logreg_flat` — 3/12
L3; причина в наследованной несбалансированной выборке (9 class-0 против
3 class-1). Поэтому как exploratory sensitivity check был запущен
сбалансированный 3-наборный dev (`extra_trees_current12`); это отклонение
от правила раскрыто. Вся разработка велась post-hoc только на official
TRAIN; TEST-данные выбор не определяли.

## Замороженный pipeline и sampling

Модель `extra_trees_current12`, конфиг `mixed_b25`, длины
`(5,7,9,12,13,16,20,21,24,29,43,59,80)`, budget 25, `n_random` 100,
specificity 0.10, selector `ranked_cal`, `max_intervals=1`, `beam_width=15`,
`max_changed_fraction=0.35`, taper 2, noise `0.10×5`, delay 0.10,
`candidate_selection="length_balanced"`, `selection="working"`. TRAIN split:
seed `20262101` (70/30 stratified) → **300 train / 129 val**; donor split
`20262102` на 300 → **fit 210 / donor 90**. Per-case seed
`20262101 + case_index`. TRAIN-only preflight: **12 проверенных строк,
0 mismatches**, val accuracy **0.8992**, donor accuracy **0.9444**.

Official TEST: публичные counts **126/58**; отбор `min(40, count_c)` на класс
через `numpy.random.default_rng(20261222 + c)` без replacement, итого
**40/40, n=80**. Abort-правила: меньше 2 классов или меньше 40 кейсов; без
минимума на класс, без retry и без подстройки порогов. L3+ = issued и
`transport_pass` и `specificity_calibrated`; L4+ = `strong_except_delay`;
L5+ = `strong_with_delay`.

## Замороженная SC6-политика

Шесть признаков со знаками: `p_target_after` (+),
`margin_top1_top2_after` (+), `interval_len_frac` (−),
`dist_work_ratio_bank` (+), `donor_p_target_work_mean` (+),
`target_pool_frac_correct` (+). Reference построен по **168 issued TRAIN dev
rows** из трёх 5-seed наборов. Score issued-карточки — среднее
`searchsorted(ref, value, side="right")/len(ref)` (для минуса `1−p`);
неissued получают `−1`. Отбираются `ceil(0.25·n)` issued-карточек, т.е.
фиксированное покрытие 25%; ties по case index.

## TRAIN-only dev evidence

Три независимых 5-seed набора: **180 cards**, issued **168/180 = 93.3%**;
L3+ **88/180 = 48.9%**, L4+ **85/180 = 47.2%**, L5+ **9/180 = 5.0%**.
SC6 top-25%: **42/45 = 93.3%** L3+ в LOSO и **41/45 = 91.1%** в WG; L4+
**42/45** и **41/45** соответственно. Компараторы (L3+ top-25%): H4
**39/45**, PV4 **34/45 LOSO / 31/45 WG**, W **21/45**, shortest interval
**39/45**. Class-conditional dev L3+: class 1 — **71/90** (78.9%),
class 0 — **17/90** (18.9%). Оценка dev оптимистична и post-hoc.

## Результат official TEST

**n=80**, accuracy **0.9125**, issued **72/80** (90.0%). L3+ **38/80 =
47.5%**, Wilson 95% **[36.9; 58.3]**, one-sided exact binomial **p=3.10e-8**
против 0.20. L4+ **34/80 = 42.5%**, L5+ **2/80 = 2.5%**.

- **Критерий 1 (absolute validity): PASS** — L3+ ≥30% и p<0.05.
- **Критерий 2 (selective validity): PASS** — SC6 top-25% выбрано **20/80**
  (coverage **25%**), L3+ **19/20 = 95.0%**, Wilson **[76.4; 99.1]**;
  L4+ **16/20 = 80%**, L5+ **1/20 = 5.0%**. W-baseline top-25%: 7/20 L3+
  (35.0%).
- Per-class L3+: class 0 — **8/40** (20.0%), class 1 — **30/40** (75.0%).
  SC6 top-25% состоит из **20/20 карт класса 1** (0/40 класса 0), поэтому
  precision 19/20 частично отражает class-1 enrichment (75% L3+ в классе 1)
  в дополнение к gate-conditioned отбору.
- Причины (сумма 80): `delay_failed` 32, `transport_failed` 31,
  `no_working_interval` 8, `seam_failed` 4, `non_specific` 3,
  `full_verified` 2.

## Честные ограничения

SC6 top-25% полностью состоит из класса 1 (20/20; class0 0/40), что
дополнительно завышает precision относительно class-balanced картины.
Выбор датасета, модели и SC6 был **post-hoc/exploratory на TRAIN**, а
TRAIN-only screen не проходил заранее заданное strong-правило; сбалансированный
dev — раскрытое отклонение. Датасет — **sibling того же семейства**
(`FloodModeling1_disc` уже сожжён как positive TEST, `FloodModeling2_disc` —
dev), поэтому это репликация, а не независимое семейство. **SC6
gate-conditioned:** он использует post-edit/gate-conditioned признаки
(`p_target_after`, `margin_top1_top2_after`, `interval_len_frac` и геометрию
selected mask), а `ranked_cal` уже максимизирует рабочий audit-gate при
отборе кандидатов; критерий 2 частично выполнен «by construction».
«Leak-free» здесь означает отсутствие утечки TEST-меток и настройки на TEST,
но не проспективный отбор до верификации; критерий 1 (абсолютная L3+-доля)
этим не затронут. Дополнительно: малый **n=80**, нижняя граница Wilson
**76.4% < 80%**, сильный дисбаланс TEST (126/58 → сэмплирование 40/40) и
**TEST сожжён**. См. также [burned_tests.md](../../artifacts/burned_tests.md),
[test_usage_audit_2026_12_22.md](../../artifacts/test_usage_audit_2026_12_22.md)
и [audit_benchmark_ru.md](audit_benchmark_ru.md).
