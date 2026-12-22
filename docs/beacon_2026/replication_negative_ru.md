# Внешняя репликация MPAG-рецепта: отрицательный результат (19 Dec 2026, TRAIN-only)

Exploratory, только official TRAIN; `official_test_arrays_read: false`;
strict loader отклонял любой не-`train` split. Все файлы:
`artifacts/replication_candidate_2026_12_19/` (protocol.md, summary.md,
report.json, 24 блока feature-файлов; TEST не открывался).

## Что проверяли

Тот же замороженный рецепт, что дал первый clean leak-free положительный
результат на MPAG:
- `BeaconExplainer.explain_best_target(..., selection="working")`,
  `candidate_selection="length_balanced"`, donor-isolated splits;
- 12 working-only SC-core features → median/z-score → L2
  `LogisticRegression(C=0.03)` → isotonic calibration → threshold 0.50 +
  top-up до `ceil(0.25*n)`;
- без подбора C/признаков/порогов.
Кандидаты (все unburned по metadata/репозиторию): **ProximalPhalanxTW**
(6 классов, T=80, 400 TRAIN), **Computers** (binary, T=720, 250 TRAIN),
**DistalPhalanxOutlineAgeGroup** (3 класса, T=80, 400 TRAIN, свежий),
**SemgHandSubjectCh2** (5 классов, T=1500, 450 TRAIN, свежий). 4 датасета ×
3 модели × 2 config = 24 блока, 5 seeds × 12 cases = 60 карточек/блок;
5 seeds `20262101..05`.

## Результат

**0 из 24 блоков прошли полный gate** (L3+ ≥30% и selective precision ≥80%
@ coverage ≥25% одновременно в LOSO и window-grouped cross-fit). В
window-grouped CV **ни один блок не достиг 80%** precision; максимум — 78.1%
(25/32).

Лучшие near-miss:

- **DistalPhalanxOutlineAgeGroup / ET current12 / short7_b25**:
  L3+ 25/60 = **41.7%** (Wilson [30.1;54.3]), но L4+ всего **3/60 = 5.0%**,
  L5+ 2/60; LOSO fixed recipe 25/31 = 80.6% @ 51.7%, WG 25/32 = **78.1%**
  @ 53.3% (не хватило 1 hit до 80%); пер-сид L3+ крайне нестабилен
  (12/12, 0/12, 8/12, 4/12, 1/12), class0 всего 5 карточек; bone-age
  family overlap.
- **ProximalPhalanxTW / ET current12 / mixed_b25**: L3+ 25/60 = 41.7%,
  L4+ 13/60 = 21.7%; LOSO 17/21 = 81.0% @ 35.0%, WG 19/28 = **67.9%**
  @ 46.7%; W=1 72.2% @ 30%; классы 4–5 без hits.
- **Computers / logreg_flat / mixed_b25**: сильная validity — L3+ 32/60 =
  53.3%, L4+ 31/60 = 51.7%, L5+ 11/60 = 18.3%, — но selective провален:
  LOSO 32/48 = 66.7% @ 80.0%, WG 32/49 = 65.3% @ 81.7%, W=1 66.7% @ 80.0%.
- **SemgHandSubjectCh2 / mlp_flat / mixed_b25**: L3+ 28/60 = 46.7%,
  L4+ 23/60 = 38.3%, но selective LOSO 50.0% @ 30.0%, WG 33.3% @ 25.0%.

## Вывод

**Внешняя репликация MPAG-рецепта не удалась.** Это означает:
- MPAG остаётся **первым clean leak-free положительным TEST** (n=60,
  bone-age family, selective 90.5% @ 35%, L3+ 48.3%); позднее (22 Dec)
  добавлен второй clean positive — MiddlePhalanxTW/H4 (n=128), также на
  bone-age family с post-hoc TRAIN выбором; репликация именно MPAG-рецепта
  дала 0/24, и его нельзя представлять как универсальный воспроизводимый
  метод;
- SyntheticControl clean TEST — отрицательный по selective (67.4%);
- 4 новых/неиспользованных кандидата × 6 конфигураций/models — 0/24 прошли
  полный gate; на Computers сильная validity сочетается с провалом
  selectivity;
- следовательно, **универсальный надёжный selective-механизм для
  контрфактических карточек временных рядов не подтверждён**. Продолжать
  перебор порогов/фич на TRAIN или жечь новые TEST не нужно.

## Куда двигаться вероятнее

1. **Позиционировать работу как reliability/audit benchmark и negative
   evidence**, а не как SOTA-метод: главный тезис — accuracy ≠ counterfactual
   validity; verification gates и selective risk/coverage; MPAG как
   proof-of-concept с явными ограничениями; 0/24 replication и SyntheticControl
   failure как честные результаты; saved API/CLI/replay.
2. **Если нужен именно метод** — требуется новая идея, а не тюнинг текущей:
   например, отдельный calibration-протокол с формальной selective-гарантией
   (conformal/risk control), более сильные локально-чувствительные модели
   (CNN/Transformer/MiniRocket), многоканальные/многомерные данные и
   сравнение с настоящими TS-CF baseline. Но вероятность быстрого успеха
   ниже, чем у варианта 1.
3. **Продуктовый вариант:** оставить `BeaconExplainer` как аудиторский
   инструмент с честным отказом и отчётом, без заявлений о превосходстве.
