# BEACON-R v4: multi-scale local, shapelet и компактный/разреженный гибрид

Ветка: `experiment/beacon-r-v4`, основана на `experiment/beacon-r-v3`. Это
**exploratory development только на внутренней validation**; официальный TEST
не читался. Использованы официальные TRAIN-массивы `Libras`,
`HandMovementDirection`, `Heartbeat`, `EthanolConcentration` и те же пять
стратифицированных 70/30 split'ов, что и в repeated-split проверке v3
(`seed=20261219…20261223`).

- Протокол: [rule_evidence_v4_exploratory_protocol_2026-12-18.md](../../artifacts/rule_evidence_v4_exploratory_protocol_2026-12-18.md).
- Результаты: [report.json](../../artifacts/rule_evidence_v4_exploratory_2026_12_18/report.json),
  [summary.csv](../../artifacts/rule_evidence_v4_exploratory_2026_12_18/summary.csv),
  [frozen_splits.json](../../artifacts/rule_evidence_v4_exploratory_2026_12_18/frozen_splits.json).
- Код: [rule_evidence_v4.py](../../beaconxai/rule_evidence_v4.py),
  [rule_evidence_v3.py](../../beaconxai/rule_evidence_v3.py),
  [run_rule_evidence_v4_exploratory.py](../../scripts/run_rule_evidence_v4_exploratory.py).
- Тесты: [test_rule_evidence_v4.py](../../tests/test_rule_evidence_v4.py),
  [test_rule_evidence_v4_runner.py](../../tests/test_rule_evidence_v4_runner.py).
- Все проверки точного аддитивного разложения пройдены; один прогон — около
  72 секунд.

## Что проверялось

1. **`local_multiscale`** — объединение локальных/межканальных признаков v3 на
   масштабах 2, 4 и 8 сегментов (масштаб включается, если длина сегмента ≥8
   отсчётов).
2. **Shapelet-признаки** — `RandomShapeletTransform` (`n_shapelet_samples=300`,
   `max_shapelets=30`), обученный **только на каждом training split'е**;
   отдельно `shapelet` и объединение `local_shapelet = local_segment + shapelet`.
3. **Компактный и разреженный гибрид:**
   - `compact_hybrid`: 20 деревьев, максимум 4 правила/класс, 12 базовых
     признаков, stability 5 подвыборок, L2-readout;
   - `sparse_hybrid`: то же + elastic-net (`l1_ratio=0.5`, `saga`);
   - `hybrid_v3_stable` — прежняя модель v3 (32 базовых признака, 8 правил/класс).

## Результаты на 5 split'ах

| Метод | Macro BA, mean ± sd | Coverage | Acc on accepted | Правил / базовых |
|---|---:|---:|---:|---:|
| `minirocket_2000` (потолок) | **0.622 ± 0.020** | — | — | — |
| `local_shapelet:extra_trees` | **0.598 ± 0.022** | — | — | — |
| `local_multiscale:extra_trees` | 0.588 ± 0.022 | — | — | — |
| `local_shapelet:logistic_regression` | 0.572 ± 0.025 | — | — | — |
| `local_shapelet:compact_hybrid` | 0.569 ± 0.035 | 0.660 | 0.638 | 17.1 / 12 |
| `local_multiscale:logistic_regression` | 0.568 ± 0.020 | — | — | — |
| `local_segment:extra_trees` | 0.568 ± 0.019 | — | — | — |
| `local_segment:hybrid_v3_stable` | 0.559 ± 0.025 | 0.585 | 0.623 | 24.4 / 32 |
| `local_shapelet:sparse_hybrid` | 0.551 ± 0.034 | 0.659 | 0.622 | 17.1 / 10.3 |
| `local_segment:logistic_regression` | 0.546 ± 0.013 | — | — | — |
| `local_multiscale:compact_hybrid` | 0.531 ± 0.030 | 0.618 | 0.626 | 17.1 / 12 |
| `local_segment:compact_hybrid` | 0.520 ± 0.044 | 0.549 | 0.588 | 14.6 / 12 |
| `shapelet:extra_trees` | 0.513 ± 0.029 | — | — | — |
| `shapelet:logistic_regression` | 0.465 ± 0.030 | — | — | — |

По наборам (balanced accuracy, mean ± sd):

| Метод | Libras | HandMov. | Heartbeat | Ethanol |
|---|---:|---:|---:|---:|
| `minirocket_2000` | 0.880 ± 0.031 | 0.358 ± 0.031 | **0.796 ± 0.031** | 0.454 ± 0.078 |
| `local_shapelet:extra_trees` | **0.880 ± 0.037** | 0.362 ± 0.043 | 0.686 ± 0.064 | 0.464 ± 0.065 |
| `local_shapelet:logistic_regression` | 0.813 ± 0.066 | 0.400 ± 0.044 | 0.618 ± 0.033 | 0.458 ± 0.070 |
| `local_shapelet:compact_hybrid` | 0.732 ± 0.106 | 0.308 ± 0.040 | 0.718 ± 0.030 | 0.519 ± 0.063 |
| `local_shapelet:sparse_hybrid` | 0.694 ± 0.093 | 0.275 ± 0.046 | 0.716 ± 0.035 | 0.520 ± 0.073 |
| `local_multiscale:extra_trees` | 0.856 ± 0.037 | 0.383 ± 0.043 | 0.674 ± 0.045 | 0.438 ± 0.046 |
| `local_multiscale:logistic_regression` | 0.817 ± 0.052 | **0.425 ± 0.041** | 0.618 ± 0.093 | 0.413 ± 0.041 |
| `shapelet:extra_trees` | 0.753 ± 0.055 | 0.242 ± 0.050 | 0.512 ± 0.048 | **0.543 ± 0.043** |

Парные сравнения по 20 клеткам «набор × split»:

- `local_shapelet:extra_trees` vs `local_segment:extra_trees`: **+3.05 п.п.**
  (13/20 побед; Libras +1.89, Hand +1.25, Heartbeat +1.84, Ethanol +7.21).
  Порог протокола ≥15/20 не достигнут, но это лучший не-потолочный
  результат: 0.598 против 0.622 у MiniRocket.
- `local_multiscale:extra_trees` vs `local_segment:extra_trees`: **+2.00 п.п.**
  (11/20); `local_multiscale:LR` vs `local_segment:LR`: **+2.19 п.п.** (14/20).
- Отдельные shapelet-признаки слабы в среднем (0.513 у ET), но дают
  **прорыв на Ethanol**: 0.543 против 0.392 у `local_segment:ET` (+15.1 п.п.,
  5/5 split'ов) и выше MiniRocket (0.454). На Libras shapelet+local ET
  сравнивается с MiniRocket (0.880), на HandMovement лучший результат даёт
  `local_multiscale:LR` (0.425 против 0.358 у MiniRocket).
- Компактный гибрид на `local_shapelet` даёт 0.569 против 0.559 у v3-гибрида
  (+1.07 п.п., 9/20) — меньше порога +2 п.п. и 15/20. При этом он уменьшает
  карточку: 17.1 правила и 12 базовых признаков против 24.4 и 32, повышает
  покрытие (0.660 против 0.585) и точность на принятых (0.638 против 0.623).
  На Heartbeat и Ethanol он лучше (0.718 и 0.519), но на Libras и HandMovement
  хуже линейной модели.
- `sparse_hybrid` не улучшил качество: L1 уменьшил число используемых базовых
  признаков (10.3 из 12) и правил (16.5 из 17.1), но средняя BA упала до
  0.551; разреженность не окупилась.

## Вывод

Строгий exploratory-критерий v4 **не выполнен**: ни одно новое представление
не дало ≥ +2 п.п. при ≥15/20 победах, а компактный/разреженный гибрид не
превзошёл v3-гибрид на +2 п.п. Тем не менее получены два устойчивых
положительных сигнала:

1. **Локальные + shapelet-признаки** — главный рычаг: `local_shapelet:ET`
   выходит на 0.598, почти к потолку MiniRocket 0.622; shapelets резко
   улучшают Ethanol, multi-scale — HandMovement.
2. **Компактный гибрид** сохраняет точное аддитивное разложение, уменьшает
   карточку и повышает покрытие/точность на принятых, но его выигрыш над
   линейной моделью неустойчив (лучше на Heartbeat/Ethanol, хуже на
   Libras/HandMovement).

Официальный TEST не читался и остаётся израсходованным; адаптация не
строилась. Следующий разумный шаг — проверить `local_shapelet` и компактный
гибрид на **новых, более крупных многоканальных наборах** с заранее
зафиксированным протоколом, а не продолжать перебор на этих четырёх наборах.

## Воспроизведение

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -m pytest -q
python -u scripts/run_rule_evidence_v4_exploratory.py \
  --out artifacts/rule_evidence_v4_exploratory_2026_12_18 \
  --aeon-cache /tmp/opencode/aeon_cache
```
