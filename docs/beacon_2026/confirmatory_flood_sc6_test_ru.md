# Clean one-shot TEST на FloodModeling1_disc (22 Dec 2026): оба критерия PASS для замороженной SC6-политики

Статус: **протокол заморожен и закоммичен до открытия official TEST**
(коммит `c2615a1`), TEST открыт один раз (`2026-12-22T17:23:30Z`) и
считается сожжённым. Протокол:
[confirmatory_flood_sc6_test_protocol_2026-12-22.md](../../artifacts/confirmatory_flood_sc6_test_protocol_2026-12-22.md),
SHA-256 `930ad4abe5cd0320d416b4039183f4040c512e1587d0f889518d7d688c538b80`.
Скрипт: [run_confirmatory_flood_sc6_test.py](../../scripts/run_confirmatory_flood_sc6_test.py)
(SHA-256 `e78aaf4fc54dabcb2aa05e58894b9717de4cf91fb03f664ab13e8f68e85b781a`).
Замороженный SC6 reference:
[confirmatory_flood_sc6_reference_2026-12-22.json](../../artifacts/confirmatory_flood_sc6_reference_2026-12-22.json)
(SHA-256 `c85eb73c005bc85a1e637fc70a18c21983f100203facc4ecd6f44255f6a948e0`).
Отчёт:
[report.json](../../artifacts/confirmatory_flood_sc6_test_2026_12_22/report.json)
(SHA-256 `6e3ec642fa75f8a3f944fd83cd1a68614428ac68056540467baf2c7cd7f45656`).

## Данные и provenance

`FloodModeling1_disc` (aeon `tsc_zenodo`, record 11218009; `TrainSize=471`,
`T=266`, `C=1`, `K=2`; TRAIN class counts 344/127) — **дискретизированный
вариант семейства FloodModeling**. До этого TEST ни один FloodModeling в
репозитории не использовался и не сжигался; датасет отсутствовал в
[burned_tests.md](../../artifacts/burned_tests.md) и
[test_usage_audit_2026_12_22.md](../../artifacts/test_usage_audit_2026_12_22.md),
а также в `audit_108.json`/`remaining_unburned.json` (см.
[audit_benchmark_ru.md](audit_benchmark_ru.md)). После открытия TEST строка
`FloodModeling1_disc` добавлена в `burned_tests.md` со статусом **BURNED**.
Это family variant, а не совершенно новое семейство. Дополнительные два
5-seed набора (seeds 20262106-10 и 20262111-15) сгенерированы тем же
`artifacts/expanded_fresh_search3_2026_12_22/run_dev_120.py`
(`--cases-per-class 6`, `--model extra_trees_current12`, `--config mixed_b25`);
конфиг зафиксирован в каждом feature JSON.

## Замороженный pipeline и sampling

Модель `extra_trees_current12`, конфиг `mixed_b25`, длины
`(5,7,9,12,13,16,20,21,24,29,43,59,80)`, budget 25, `n_random` 100,
specificity 0.10, selector `ranked_cal`, `max_intervals=1`, `beam_width=15`,
`max_changed_fraction=0.35`, taper 2, noise `0.10×5`, delay 0.10,
`candidate_selection="length_balanced"`, `selection="working"`. TRAIN split:
seed `20262101` (70/30 stratified) → **329 train / 142 val**; donor split
`20262102` на 329 → **fit 230 / donor 99**. Per-case seed
`20262101 + case_index`.

Official TEST: публичные counts **151/51**; отбор `min(40, count_c)` на класс
через `numpy.random.default_rng(20261222 + c)` без replacement, итого
**40/40, n=80**. Abort-правила: менее 2 классов или менее 40 кейсов; без
минимума на класс, без retry и без подстройки порогов. L3+ = issued и
`transport_pass` и `specificity_calibrated`; L4+ = `strong_except_delay`;
L5+ = `strong_with_delay`.

## Замороженная SC6-политика

Шесть признаков со знаками: `p_target_after` (+),
`margin_top1_top2_after` (+), `interval_len_frac` (−),
`dist_work_ratio_bank` (+), `donor_p_target_work_mean` (+),
`target_pool_frac_correct` (+). Reference построен по **162 issued TRAIN dev
rows** из трёх 5-seed наборов. Score issued-карточки — среднее
`searchsorted(ref, value, side="right")/len(ref)` (для минуса `1−p`);
неissued получают `−1`. Отбираются `ceil(0.25·n)` issued-карточек, т.е.
фиксированное покрытие 25%; ties по case index.

## TRAIN-only dev evidence

Три независимых 5-seed набора: **180 cards**, issued **162** (90.0%); L3+
**82/180 = 45.6%**, L4+ **76/180 = 42.2%**, L5+ **12/180 = 6.7%**. SC6
top-25%: **42/45 = 93.3%** L3+ в LOSO и **43/45 = 95.6%** в WG; L4+
37/45 = 82.2% / 38/45 = 84.4%. Компараторы (L3+ top-25%): H4 **40/45**,
PV4 **33/45 LOSO / 31/45 WG**, W **27/45** (в тексте протокола
напечатано 24/45, но сумма по сохранённому `flood_dev_policy_extra.json` —
27/45 = 60.0%; L4+ 24/45), shortest interval 34/45. Оценка оптимистична и post-hoc.

## Результат official TEST

**n=80**, accuracy **0.925**, issued **72/80** (90.0%). L3+ **48/80 =
60.0%**, Wilson 95% **[49.0; 70.0]**, one-sided exact binomial **p=5.83e-15**
против 0.20. L4+ **46/80 = 57.5%**, L5+ **13/80 = 16.3%**.

- **Критерий 1 (absolute validity): PASS** — L3+ ≥30% и p<0.05.
- **Критерий 2 (selective validity): PASS** — SC6 top-25% выбрано **20/80**
  (coverage **25%**), L3+ **19/20 = 95.0%**, Wilson **[76.4; 99.1]**;
  L4+ **18/20 = 90%**, L5+ **3/20 = 15%**. W-baseline top-25%: 8/20 = 40%.
- Per-class L3+: class 0 — **14/40** (35.0%), class 1 — **34/40** (85.0%).
  SC6 top-25% состоит из **18/20 карт класса 1** и 2/20 класса 0 (19/20
  L3+), то есть его precision частично отражает class-1 enrichment
  (85% L3+ в классе 1) в дополнение к gate-conditioned отбору.
- Причины (сумма 80): `delay_failed` 33, `transport_failed` 22,
  `no_working_interval` 8, `non_specific` 2, `seam_failed` 1,
  `noise_failed` 1, `full_verified` 13.

## Честные ограничения

Выбор датасета, модели и SC6 был **post-hoc на TRAIN**. Важнее: **SC6
использует post-edit/gate-conditioned признаки** — `p_target_after`,
`margin_top1_top2_after`, `interval_len_frac` и геометрию selected mask;
`ranked_cal` уже максимизирует рабочий audit-gate при отборе кандидатов.
Поэтому критерий 2 — gate-conditioned композитный отбор, частично
«by construction»; «leak-free» здесь означает лишь отсутствие утечки
TEST-меток и настройки на TEST, но не проспективный отбор до верификации.
Критерий 1 (абсолютная L3+-доля) этим не затронут. Дополнительно: family
variant, сильный дисбаланс TEST (151/51 → сэмплирование 40/40),
малый n=80 и нижняя граница Wilson **76.4% < 80%**; TEST сожжён.
См. также [burned_tests.md](../../artifacts/burned_tests.md),
[test_usage_audit_2026_12_22.md](../../artifacts/test_usage_audit_2026_12_22.md)
и [audit_benchmark_ru.md](audit_benchmark_ru.md).
