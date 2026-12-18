# BEACON-R v3: локальные признаки и гибридная аддитивная модель (exploratory)

Ветка: `experiment/beacon-r-v3`, основана на `experiment/beacon-r-v2`. Это
**exploratory development только на внутренней validation**. Официальный TEST
не читался; замороженные протоколы и результаты BEACON-R/v2 сохранены.
Использованы только официальные TRAIN-массивы `Libras`,
`HandMovementDirection`, `Heartbeat`, `EthanolConcentration`.

- Протокол v3 (фиксированный split): [rule_evidence_v3_exploratory_protocol_2026-12-18.md](../../artifacts/rule_evidence_v3_exploratory_protocol_2026-12-18.md).
- Результаты v3: [report.json](../../artifacts/rule_evidence_v3_exploratory_2026_12_18/report.json),
  [summary.csv](../../artifacts/rule_evidence_v3_exploratory_2026_12_18/summary.csv).
- Протокол проверки на 5 split'ах: [rule_evidence_v3_repeated_cv_protocol_2026-12-18.md](../../artifacts/rule_evidence_v3_repeated_cv_protocol_2026-12-18.md).
- Результаты repeated-split: [report.json](../../artifacts/rule_evidence_v3_repeated_cv_2026_12_18/report.json),
  [summary.csv](../../artifacts/rule_evidence_v3_repeated_cv_2026_12_18/summary.csv).
- Код: [rule_evidence_v3.py](../../beaconxai/rule_evidence_v3.py),
  [run_rule_evidence_v3_exploratory.py](../../scripts/run_rule_evidence_v3_exploratory.py),
  [run_rule_evidence_v3_repeated_cv.py](../../scripts/run_rule_evidence_v3_repeated_cv.py).
- Тесты: [test_rule_evidence_v3.py](../../tests/test_rule_evidence_v3.py),
  [test_rule_evidence_v3_runner.py](../../tests/test_rule_evidence_v3_runner.py).
- Все проверки точного аддитивного разложения пройдены
  (`max_abs_error < 1e-14`).

## Что добавлено в v3

1. **Диагностика потолка:** `MiniRocketClassifier` (2000 ядер,
   `class_weight=balanced`) на сырых окнах — не интерпретируемая модель, а
   ориентир достижимого качества.
2. **Локальные/межканальные признаки** (`local_segment`): 4 временных
   сегмента × (7 статистик на канал + средняя/максимальная |corr| между
   каналами), плюс для `C <= 12` парные корреляции и максимальные
   кросс-корреляции по лагам −3…+3. `local_catch24` объединяет их с Catch24.
3. **Гибридная аддитивная архитектура** `HybridRuleArchitecture`:
   `g_c(x) = b_c + Σ_j β_{c,j} z_j(x) + Σ_r w_{r,c} I_r(x)`, где `z_j` —
   top-32 стандартизованных признака (univariate F-score на TRAIN), а `I_r` —
   бинарные индикаторы явных пороговых правил из ансамблевого банка v2.
   Логистический readout L2 (`C=0.5`, `class_weight=balanced`). Это сохраняет
   точное аддитивное объяснение, но добавляет непрерывные величины к битам
   правил.

## Фиксированный split: результаты

Потолок MiniRocket: macro balanced accuracy **0.620**
(Libras 0.872, HandMovement 0.375, Heartbeat 0.764, Ethanol 0.469). На
`HandMovementDirection` он даже ниже простых моделей (0.375), что
подчёркивает шум малой validation (48 объектов).

| Метод | Macro BA | Libras | HandMov. | Heartbeat | Ethanol | Coverage | Acc on accepted |
|---|---:|---:|---:|---:|---:|---:|---:|
| `minirocket_2000` (потолок) | 0.620 | 0.872 | 0.375 | 0.764 | 0.469 | — | — |
| `local_segment:hybrid_stable` | **0.595** | 0.822 | 0.417 | 0.738 | 0.401 | 0.562 | 0.698 |
| `local_segment:hybrid_bank` | 0.583 | 0.828 | 0.417 | 0.697 | 0.389 | 0.679 | 0.672 |
| `local_segment:extra_trees` | 0.567 | 0.878 | 0.354 | 0.621 | 0.416 | — | — |
| `catch24:logistic_regression` | 0.549 | 0.894 | 0.375 | 0.610 | 0.316 | — | — |
| `local_segment:logistic_regression` | 0.529 | 0.839 | 0.438 | 0.561 | 0.278 | — | — |
| `local_segment:v2_bank` | 0.523 | 0.644 | 0.312 | 0.760 | 0.376 | 0.799 | 0.587 |
| `catch24:v2_bank` | 0.483 | 0.617 | 0.354 | 0.665 | 0.295 | 0.721 | 0.566 |

На фиксированном split'е `local_segment:hybrid_stable` обошёл matched
linear baseline на +6.55 п.п., `v2_bank` — на +7.12 п.п., а до потолка
MiniRocket осталось 2.6 п.п. На Libras `catch24:hybrid_stable` дал 0.911
против 0.872 у MiniRocket. Однако строгий exploratory-критерий протокола не
выполнен: улучшение над matched linear baseline достигнуто лишь на 2 из 4
наборов (на Libras и HandMovement гибрид уступил логистической регрессии на
local-признаках), а local-признаки не улучшили фиксированные baseline на
≥3/4 наборов на ≥2 п.п.

## Проверка устойчивости на 5 split'ах

Чтобы проверить, не является ли результат фиксированного split'а удачей,
те же фиксированные методы прогнаны на пяти стратифицированных 70/30
разбиениях официального TRAIN (`seed=20261219…20261223`), без подбора
гиперпараметров.

| Метод | Macro BA, mean ± sd | Libras | HandMov. | Heartbeat | Ethanol |
|---|---:|---:|---:|---:|---:|
| `minirocket_2000` | **0.622 ± 0.020** | 0.880 | 0.358 | 0.796 | 0.454 |
| `local_segment:extra_trees` | 0.568 ± 0.019 | 0.861 | 0.350 | 0.667 | 0.392 |
| `local_segment:logistic_regression` | 0.546 ± 0.013 | 0.803 | 0.392 | 0.650 | 0.341 |
| `local_segment:hybrid_bank` | 0.546 ± 0.023 | 0.790 | 0.367 | 0.677 | 0.349 |
| `local_segment:hybrid_stable` | 0.545 ± 0.030 | 0.800 | 0.375 | 0.670 | 0.334 |
| `current12:extra_trees` | 0.537 ± 0.017 | 0.788 | 0.237 | 0.693 | 0.430 |
| `catch24:logistic_regression` | 0.527 ± 0.014 | 0.851 | 0.263 | 0.653 | 0.342 |
| `catch24:hybrid_stable` | 0.510 ± 0.016 | 0.839 | 0.254 | 0.639 | 0.307 |
| `local_segment:v2_bank` | 0.484 ± 0.034 | 0.542 | 0.312 | 0.705 | 0.377 |

Парные сравнения по 20 клеткам «набор × split»:

- `hybrid_stable` vs `local_segment:logistic_regression`: средняя разность
  **−0.17 п.п.** (sd 7.79), выигрыши **10/20**; `hybrid_bank` — −0.07 п.п.,
  7/20. То есть преимущество гибрида с фиксированного split'а в среднем
  **не воспроизводится**.
- `hybrid_stable` vs `local_segment:v2_bank`: **+6.05 п.п.** (sd 14.07),
  12/20; прирост сосредоточен на Libras (+25.8 п.п.), на Heartbeat и
  Ethanol гибрид уступает rules-only v2.
- `hybrid_stable` vs `minirocket_2000`: **−7.74 п.п.**, 4/20.
- `local_segment:extra_trees` vs `current12:extra_trees`: **+3.06 п.п.**
  (sd 7.53), 12/20; на HandMovement +11.25 п.п., на Libras +7.33, но на
  Heartbeat −2.58 и Ethanol −3.78.
- `local_segment:extra_trees` vs `catch24:logistic_regression`: **+4.05 п.п.**,
  16/20 — локальные признаки полезны как минимум для ExtraTrees.

## Вывод

- **Потолок:** MiniRocket даёт 0.622 macro BA; это заметно выше прежних
  интерпретируемых результатов, особенно на Heartbeat (0.796) и Libras
  (0.880). Значит, резерв в представлении ещё есть, но на HandMovement и
  Ethanol даже MiniRocket слабый (0.358/0.454) — там задача/выборка сами по
  себе трудны.
- **Главный устойчивый факт:** локальные/межканальные признаки улучшают
  ExtraTrees (+3.1 п.п. к current12, +4.1 п.п. к catch24 LR, 16/20 побед) и
  особенно HandMovement; это более надёжный шаг, чем гибридный readout.
- **Гибридная аддитивная модель:** на фиксированном split'е выглядит лучшей
  (0.595), сохраняет точное разложение и даёт 0.698 точности на принятых
  объектах, но на 5 split'ах её среднее 0.545 и преимущество над matched
  linear baseline исчезает. Карточка остаётся громоздкой (23–36 правил + 32
  базовых признака), а покрытие падает до 0.562–0.604. Как самостоятельный
  подтверждённый метод она пока не готова.
- **Практический вывод:** нужно отдельно развивать локальные признаки (и,
  возможно, более сильный интерпретируемый readout с ограничением числа
  базовых признаков/правил), а не считать фиксированный split v3
  подтверждением. Официальный TEST этих наборов не читался и израсходован
  после BEACON-R; адаптация не строилась; для подтверждения нужны новые
  наборы и заранее зафиксированный протокол.

## Воспроизведение

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -m pytest -q
python -u scripts/run_rule_evidence_v3_exploratory.py \
  --out artifacts/rule_evidence_v3_exploratory_2026_12_18 \
  --aeon-cache /tmp/opencode/aeon_cache
python -u scripts/run_rule_evidence_v3_repeated_cv.py \
  --out artifacts/rule_evidence_v3_repeated_cv_2026_12_18 \
  --aeon-cache /tmp/opencode/aeon_cache
```
