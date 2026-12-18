# BEACON-R v2: exploratory проверка Catch22 и ансамблевого банка правил

Ветка: `experiment/beacon-r-v2`. Это **exploratory development на внутренней
validation**: загружались только официальные TRAIN-массивы четырёх наборов
BEACON-R (`Libras`, `HandMovementDirection`, `Heartbeat`,
`EthanolConcentration`), разбиение 70/30 (`seed=20261219`). **Официальный TEST
не читался**; замороженный результат BEACON-R и его израсходованный TEST
сохранены без изменений. Внутренняя validation уже использовалась для
диагностики, поэтому результаты не являются подтверждающими.

- Протокол до запуска: [rule_evidence_v2_exploratory_protocol_2026-12-18.md](../../artifacts/rule_evidence_v2_exploratory_protocol_2026-12-18.md)
  (sha256 `fb50cd65e772cfe97bbf049211793530ef0d0ed0bf26f2dab92c8accada96350`).
- Результаты: [report.json](../../artifacts/rule_evidence_v2_exploratory_2026_12_18/report.json),
  [summary.csv](../../artifacts/rule_evidence_v2_exploratory_2026_12_18/summary.csv),
  [frozen_splits.json](../../artifacts/rule_evidence_v2_exploratory_2026_12_18/frozen_splits.json).
- Код: [rule_evidence_v2.py](../../beaconxai/rule_evidence_v2.py),
  [run_rule_evidence_v2_exploratory.py](../../scripts/run_rule_evidence_v2_exploratory.py).
- Тесты: [test_rule_evidence_v2.py](../../tests/test_rule_evidence_v2.py),
  [test_rule_evidence_v2_runner.py](../../tests/test_rule_evidence_v2_runner.py).
- Один прогон занимает около 15 секунд; все проверки точного разложения
  `g_c(x) = b_c + Σ w_rc I_r(x)` пройдены (`max_abs_error = 0`).

## Что сравнивалось

1. **Признаки:** `current12` (12 исходных статистик на канал), `catch22`
   (22 Catch22-признака на канал, `aeon` 1.5.0) и `catch24` (22 признака +
   среднее и стандартное отклонение на канал).
2. **Фиксированные baseline без подбора по validation:** ExtraTrees
   (`n_estimators=300`, `max_features="sqrt"`, `min_samples_leaf=1`,
   `class_weight="balanced"`) и логистическая регрессия на
   стандартизованных признаках (`C=1.0`, `class_weight="balanced"`).
3. **Правила:** исходная `RuleEvidenceArchitecture` с фиксированной
   конфигурацией (`v1_single_tree`) против ансамблевого банка
   `EnsembleRuleArchitecture` из 30 деревьев на класс с Wilson-нижней
   границей точности (`z=1.96`, порог 0.5), поддержкой ≥3 и опциональной
   quality-stability фильтрацией по 5 подвыборкам (порог 0.6). Варианты
   `v2_bank` (без stability-фильтра) и `v2_bank_stable` (со stability).
4. **Явный отказ:** объект принимается, только если сработало хотя бы одно
   правило его предсказанного класса; отдельно считалось покрытие,
   точность на принятых, точность confidence-отбора той же модели при
   совпадающем покрытии и худшее покрытие истинных классов.

## Результаты: признаки

Макро-balanced accuracy и разбивка по наборам (balanced accuracy):

| Признаки: модель | Macро BA | Libras | HandMovement | Heartbeat | Ethanol |
|---|---:|---:|---:|---:|---:|
| `current12:extra_trees` | 0.518 | 0.800 | 0.187 | 0.680 | 0.406 |
| `current12:logistic_regression` | 0.478 | 0.750 | 0.292 | 0.606 | 0.264 |
| `catch22:extra_trees` | 0.513 | 0.894 | 0.271 | 0.573 | 0.315 |
| `catch22:logistic_regression` | 0.532 | 0.878 | 0.312 | 0.610 | 0.329 |
| `catch24:extra_trees` | 0.528 | 0.889 | 0.292 | 0.603 | 0.327 |
| `catch24:logistic_regression` | **0.549** | 0.894 | 0.375 | 0.610 | 0.316 |

- `catch24` с логистической регрессией — лучший baseline: **0.549** против
  **0.478** у `current12` (+7.1 п.п.); выигрыш на всех 4 наборах, причём на
  трёх (Libras +14.4, HandMovement +8.3, Ethanol +5.2 п.п.) он ≥ +2 п.п.
- Для ExtraTrees преимущество Catch22/Catch24 неустойчиво: на Libras и
  HandMovement лучше, на Heartbeat и Ethanol хуже; макро-разность всего
  +0.9 п.п. у `catch24` и −0.5 п.п. у `catch22`.
- Условие (a) протокола для представлений выполнено только частично: для
  логистической регрессии сигнал есть, для ExtraTrees — нет.

## Результаты: банк правил и явный отказ

Макро-показатели по четырём наборам:

| Признаки: вариант правил | BA | Coverage | Acc on accepted | Worst true-class coverage | Правил (сред.) |
|---|---:|---:|---:|---:|---:|
| `current12:v1_single_tree` | 0.431 | 0.626 | 0.560 | 0.125 | 9.5 |
| `current12:v2_bank` | 0.425 | 0.704 | 0.506 | 0.275 | 34.8 |
| `current12:v2_bank_stable` | 0.463 | 0.605 | 0.586 | 0.218 | 26.5 |
| `catch22:v1_single_tree` | 0.428 | 0.722 | 0.507 | 0.124 | 11.8 |
| `catch22:v2_bank` | 0.461 | 0.652 | 0.518 | 0.287 | 33.0 |
| `catch22:v2_bank_stable` | 0.465 | 0.596 | 0.564 | 0.191 | 24.5 |
| `catch24:v1_single_tree` | 0.412 | 0.747 | 0.477 | 0.124 | 11.0 |
| `catch24:v2_bank` | **0.483** | 0.721 | **0.566** | **0.287** | 32.2 |
| `catch24:v2_bank_stable` | 0.472 | 0.610 | 0.557 | 0.233 | 24.2 |

Условие (b) протокола **не выполнено**: ни один вариант v2 не улучшил
одновременно macro BA и покрытие над v1 на ≥3 из 4 наборов. Покрытие v2
немного ниже (`v2_bank` 0.721 против 0.747 на catch24), а stability-фильтр
снижает его ещё сильнее (0.610). Число правил выросло с 11 до 24–32.

Что при этом улучшилось содержательно:

- `catch24:v2_bank` дал **+7.05 п.п.** macro BA над `catch24:v1` (выигрыш на
  4/4 наборах), **+5.2 п.п.** над `current12:v1`, а также рост точности на
  принятых (0.566 против 0.477) и худшего покрытия истинных классов
  (0.287 против 0.124). Точное аддитивное разложение сохраняется.
- Доля правил с support <0.05 в v2 равна нулю на всех наборах (в
  `current12:v1` на Heartbeat было 0.43); Wilson-фильтр отсекает правила с
  крошечной поддержкой, иногда оставляя класс без прошедших правил
  (fallback зафиксирован: 2 класса на Libras, 1 на HandMovement, 1 на
  Ethanol для catch24).
- Однако модели правил всё ещё заметно уступают baseline: лучший
  `catch24:v2_bank` 0.483 против 0.549 у `catch24:LR` и 0.528 у
  `catch24:ET`. На Ethanol все варианты правил слабые (0.24–0.36).
- Confidence-отбор той же модели при совпадающем покрытии даёт практически
  ту же точность на принятых (отличия в пределах нескольких объектов), то
  есть явный отказ по сработавшему правилу не превосходит confidence как
  критерий ошибки; его преимущество — прозрачная причина отказа и рост
  худшего покрытия классов, а не качество ранжирования ошибок.

## Вывод

Полного прохождения exploratory-критерия нет: представление `catch24`
даёт частичный положительный сигнал для логистического baseline, а
ансамблевый банк правил улучшает macro BA и статистическую честность
правил, но не покрытие и не общее качество классификации. Официальный TEST
этих наборов не читался и остаётся израсходованным после замороженного
BEACON-R; адаптация не разрабатывалась. Следующая подтверждающая гипотеза
требует новых наборов, и в ней стоит отдельно проверить `catch24` и
ограничение покрытия/отбор правил, а не возвращаться к просмотренному
TEST.

## Воспроизведение

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -m pytest -q
python -u scripts/run_rule_evidence_v2_exploratory.py \
  --out artifacts/rule_evidence_v2_exploratory_2026_12_18 \
  --aeon-cache /tmp/opencode/aeon_cache
```
