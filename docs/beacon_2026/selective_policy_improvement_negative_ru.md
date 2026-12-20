# Улучшение универсальной selective-политики: отрицательный результат (20 Dec 2026, TRAIN-only)

Exploratory, только official TRAIN (сохранённые feature JSON); official TEST
не загружался. Артефакты: `artifacts/selective_policy_improvement_2026_12_20/`
([protocol.md](../../artifacts/selective_policy_improvement_2026_12_20/protocol.md),
[summary.md](../../artifacts/selective_policy_improvement_2026_12_20/summary.md),
[report.json](../../artifacts/selective_policy_improvement_2026_12_20/report.json)).

## Данные

42 уникальных clean working-only блока (30 next-clean + 12 свежих replication
блоков после удаления 12 идентичных дублей): 7 датасетов × 3 модели × 2
конфига, 60 карточек/блок = 2520 карточек (1765 issued, 782 L3+, 427 L4+,
167 L5+). Только 21/42 блока имеют L3+ ≥30%, 31/42 имеют достаточно L3+
карточек, чтобы вообще достичь 12/15 при 25% coverage. Transport pass среди
issued — median **56.8%** (range 24.0–87.5%). 15 старых blocks с
target-selection leakage исключены из primary.

## Результат

- Существующий SC12 logistic+isotonic проходит оба CV-режима (LOSO и
  window-grouped) только на **1/42** clean блоках (**0/24** replication).
- Ни одна простая заранее заданная политика не проходит pre-specified бар
  (≥50% из 21 eligible блоков, ≥2 датасетов/моделей):
  * лучший простой score **SC6_rankavg** (6 признаков: p_target_after,
    margin_top1_top2_after, interval_len_frac, dist_work_ratio_bank,
    donor_p_target_work_mean, target_pool_frac_correct; ECDF rank-average):
    **8/42** блоков (8/21 eligible = 38.1%), 3 датасета/модели; проходит все
    6/6 MPAG, Computers/logreg/mixed (12/15=80.0% @25%, L4+ 11/15=73.3%),
    ProximalPhalanxTW/ET/mixed (13–14/15); проваливает Semg, DPAG, DPOC,
    MPOC, Computers MLP, Proximal short7 и др.
  * SC4_C0.03 + empq25_topup: **9/42** (7/21 eligible; 4/12 fresh): проходит
    все 4 DistalPhalanxOutlineAgeGroup + 5/6 MPAG; проваливает Computers,
    Proximal, Semg, DPOC, MPOC; L4+ precision у DPAG всего 10–14%.
  * циклический W top25_pooled: 9/42, но только 6/21 eligible; W≥1 — 2/42.
  * post-hoc all-56 scans/adaptive: максимум 12/42 (10/21 = 47.6%), всё ещё
    ниже 50% и концентрируется в MPAG/DPAG.
- **L4+ selectivity не решён**: ни одна gate-free политика не проходит
  L4+ ≥80% @≥25% более чем на 1 блоке в обоих CV (циклический W — 3).
- LODO best 9/42; старые leakage-блоки подтверждают наличие leakage
  (leaky до 6/15 vs ≤3/15 у pretransport).

## Вывод

Универсальной простой selective-политики нет; лучший `SC6_rankavg` и
`SC4_C0.03+empq25` датасет-специфичны и не решают L4+. Новый TEST не
открывался, рецепт не замораживался. Это отрицательный результат для
попытки «докрутить selective-политику» без нового механизма.
