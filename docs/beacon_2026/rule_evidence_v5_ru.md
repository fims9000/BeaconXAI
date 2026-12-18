# BEACON-R v5: внешняя exploratory-проверка на свежих многоканальных наборах

Ветка: `experiment/beacon-r-v5`, основана на `experiment/beacon-r-v4`. Это
**exploratory external check только по официальным TRAIN-массивам**;
официальный TEST не читался. Наборы BEACON-R и их израсходованные TEST не
использовались.

- Протокол: [rule_evidence_v5_external_protocol_2026-12-18.md](../../artifacts/rule_evidence_v5_external_protocol_2026-12-18.md).
- Результаты: [report.json](../../artifacts/rule_evidence_v5_external_2026_12_18/report.json),
  [summary.csv](../../artifacts/rule_evidence_v5_external_2026_12_18/summary.csv),
  [frozen_splits.json](../../artifacts/rule_evidence_v5_external_2026_12_18/frozen_splits.json).
- Код: [run_rule_evidence_v5_external_exploratory.py](../../scripts/run_rule_evidence_v5_external_exploratory.py).
- Тесты: [test_rule_evidence_v5_runner.py](../../tests/test_rule_evidence_v5_runner.py).

## Данные и протокол

Использованы два не участвовавших ранее в BEACON-R/class-description
многоканальных набора:

- **Cricket** (UEA): official TRAIN 108 окон, 6 каналов, длина 1197,
  12 классов; из архива извлечён только `Cricket_TRAIN.ts`.
- **JapaneseVowels_eq** — равнодлинная версия JapaneseVowels из `aeon` 1.5.0:
  official TRAIN 270 окон, 12 каналов, длина 25, 9 классов.

Пять стратифицированных 70/30 split'ов официального TRAIN
(`seed=20261219…20261223`), все признаки и shapelets обучаются только на
training split'е. Настройки моделей унаследованы из v3/v4 без подбора:
`local_shapelet` = `local_segment + RandomShapeletTransform`; компактный
гибрид — 12 базовых признаков, 4 правила/класс, 20 деревьев, stability 5
подвыборок, L2-readout. Контроль — MiniRocket 2000 ядер.

## Результаты

| Метод | Macro BA, mean ± sd | Cricket | JapaneseVowels_eq | Coverage | Acc on accepted |
|---|---:|---:|---:|---:|---:|
| `local_shapelet:extra_trees` | **0.983 ± 0.006** | 1.000 | 0.965 | — | — |
| `minirocket_2000` (ориентир) | 0.982 ± 0.010 | 1.000 | 0.963 | — | — |
| `current12:extra_trees` | 0.980 ± 0.006 | 0.994 | 0.965 | — | — |
| `local_segment:extra_trees` | 0.979 ± 0.003 | 0.994 | 0.963 | — | — |
| `local_multiscale:extra_trees` | 0.978 ± 0.009 | 1.000 | 0.956 | — | — |
| `local_shapelet:logistic_regression` | 0.978 ± 0.008 | 1.000 | 0.956 | — | — |
| `local_segment:logistic_regression` | 0.975 ± 0.003 | 0.994 | 0.956 | — | — |
| `local_segment:hybrid_v3_stable` | 0.960 ± 0.021 | 0.994 | 0.926 | 0.944 | 0.978 |
| `catch24:logistic_regression` | 0.956 ± 0.004 | 0.989 | 0.924 | — | — |
| `local_shapelet:compact_hybrid` | 0.945 ± 0.018 | 0.989 | 0.901 | 0.854 | 0.970 |
| `local_segment:compact_hybrid` | 0.939 ± 0.020 | 0.972 | 0.906 | 0.916 | 0.958 |
| `shapelet:extra_trees` | 0.489 ± 0.040 | 0.497 | 0.482 | — | — |

Точное аддитивное разложение у всех гибридов сохранено. Парные разности
показывают, что на этих двух наборах **потолок уже достигнут простыми
моделями**: `current12:extra_trees` даёт 0.980, `local_shapelet:extra_trees`
— 0.983. Поэтому:

- `local_shapelet:extra_trees` vs `local_segment:extra_trees`: **+0.40 п.п.**
  (2/10 побед; Cricket +0.56, JapaneseVowels +0.25) — внешний критерий
  +2 п.п. на обоих наборах **не выполнен**.
- `local_shapelet:compact_hybrid` vs `local_shapelet:logistic_regression`:
  **−3.27 п.п.** (0/10), vs `local_shapelet:extra_trees`: **−3.77 п.п.**
  (0/10), vs MiniRocket: **−3.64 п.п.** (0/10).
- `local_shapelet:compact_hybrid` vs `local_segment:hybrid_v3_stable`:
  **−1.51 п.п.** (1/10).
- Отдельные shapelet-признаки без локальных оказались плохими
  (0.489 macro BA), хотя в связке `local_shapelet` не ухудшили результат.

## Вывод

Внешняя проверка **не подтвердила** ни преимущества `local_shapelet` над
простыми признаками, ни переносимости компактного гибрида: наборы слишком
лёгкие/насыщенные (простые baseline уже около 0.98, MiniRocket 0.982), а
гибрид на них уступает на 3–4 п.п. Это не обязательно опровергает
внутренние результаты v4 на трудных `Heartbeat`/`Ethanol`, но показывает,
что заявлять общее преимущество нельзя и что эти два набора не подходят
для различения методов.

Официальный TEST не читался; адаптация не строилась. Для содержательной
внешней проверки нужны более трудные многоканальные наборы с запасом по
качеству (например, с большим числом классов/каналов и нетривиальной
динамикой), а не насыщенные задачи, где все методы дают ~0.98.

## Воспроизведение

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -m pytest -q
python -u scripts/run_rule_evidence_v5_external_exploratory.py \
  --out artifacts/rule_evidence_v5_external_2026_12_18 \
  --aeon-cache /tmp/opencode/aeon_cache
```
