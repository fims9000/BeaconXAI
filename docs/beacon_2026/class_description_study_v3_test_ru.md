# BEACON class-description v3: замороженная подтверждающая проверка на официальном TEST

Подтверждающий запуск для [v3](class_description_study_v3_ru.md) в ветке `experiment/class-descriptions`. [Протокол](../../artifacts/class_descriptions_v3_test_protocol_2026-12-18.md) зафиксирован до чтения официального TEST коммитом `618cf7c`. [Отчёт](../../artifacts/class_description_study_v3_test_2026_12_18/report.json), [манифест](../../artifacts/class_description_study_v3_test_2026_12_18/frozen_splits.json), [таблица](../../artifacts/class_description_study_v3_test_2026_12_18/summary.csv), [окружение](../../artifacts/class_description_study_v3_test_2026_12_18/environment.txt) и [ревизия](../../artifacts/class_description_study_v3_test_2026_12_18/revision.txt) сохранены. Официальный TEST этих четырёх наборов ранее не читался в class-description исследовании; после этого запуска он израсходован, повторная настройка на нём запрещена.

## Постановка

Метод v3 (`threshold-only` описания с BIC-штрафом и непрерывным readout отобранных признаков) и все baseline-методы обучены на **полном официальном TRAIN** (включая прежнюю validation-часть; внутренняя validation использовалась только для разработки). Официальный TEST оценён один раз; для основного сравнения заранее выбран компаратор `dependency:full_features` (лучшая простая альтернатива по validation), основное структурное описание — `dependency:class_description`. Выполнены парные стратифицированные bootstrap-интервалы (2000 реплик), парные перестановочные тесты (2000) и точный тест МакНемара по accuracy; для макро-среднего — иерархический парный bootstrap по четырём наборам.

Наборы TEST: `Plane` 105, `LSST` 2466, `ArticularyWordRecognition` 300, `Handwriting` 850 строк.

## Результаты

Сравнение `dependency:class_description` против `dependency:full_features`:

| Набор | Structural balanced acc. | Comparator balanced acc. | Δ balanced acc., п.п. | 95 % bootstrap CI, п.п. | permutation p |
|---|---:|---:|---:|---:|---:|
| `Plane` | 0,955 | 0,922 | +3,38 | [−3,02; +9,26] | 0,426 |
| `LSST` | 0,525 | 0,497 | +2,76 | [+0,26; +5,28] | 0,035 |
| `ArticularyWordRecognition` | 0,970 | 0,960 | +1,00 | [−1,00; +3,00] | 0,565 |
| `Handwriting` | 0,204 | 0,209 | −0,50 | [−3,11; +1,96] | 0,735 |
| **Макро** | 0,663 | 0,647 | **+1,66** | **[−0,16; +3,59]** | **0,085** |

Структурное описание выиграло по balanced accuracy на **3 из 4** наборов, но макро-разность +1,66 п.п. имеет 95 % интервал от −0,16 до +3,59 п.п. и перестановочный p = 0,085. **Подтверждающее превосходство (E1) не установлено.** На `LSST` прирост balanced accuracy статистически заметен (p = 0,035), но accuracy при этом ниже на 4,14 п.п. (МакНемар p = 1,9·10⁻⁵): описание улучшает recall редких классов ценой общей accuracy. На `Handwriting` разность отрицательная.

Среди всех методов по макро-balanced accuracy структурное описание 0,6635 лишь немного выше лучшей простой альтернативы на TEST — `statistical:full_features` 0,6568 (+0,66 п.п.). По устойчивости сохранение качества у структурного описания 0,571 против 0,534 у компаратора (+3,71 п.п.), но максимальное сохранение среди простых методов — 0,878 у `temporal_fragment:prototype_centroid`, то есть устойчивость снова не уникальна.

## Решение по критерию Task 5

Заранее зафиксированный критерий адаптации **не выполнен**:

- требуемый отрыв ≥ +2,0 п.п. не достигнут: макро +1,66 п.п. при CI, включающем 0;
- условие устойчивости не выполнено: 0,571 < 0,878 у лучшего простого метода по сохранению;
- `task5_sufficiency_gate_met = false`, `task5_robustness_gate_met = false`, `task5_adaptation_gate_met = false`.

Итог: **механизм адаптации знаний не разрабатывается**. Это честный частично положительный результат: структурное описание стало лучшим по макро-balanced accuracy и выиграло 3 из 4 наборов, но подтверждающего статистического преимущества и уникальной устойчивости нет. Официальный TEST теперь просмотрен, поэтому повторять или подстраивать этот опыт нельзя. Для дальнейшего движения нужны новые данные и/или принципиально другое описание/представление; сохранённые отрицательные результаты и протоколы не пересматриваются.

## Воспроизводимость

Код: [run_class_description_v3_test.py](../../scripts/run_class_description_v3_test.py), [run_class_description_study.py](../../scripts/run_class_description_study.py), [class_descriptions_study.py](../../beaconxai/class_descriptions_study.py), тесты: [test_class_descriptions_study.py](../../tests/test_class_descriptions_study.py), [test_class_descriptions_runner.py](../../tests/test_class_descriptions_runner.py). Полный набор тестов: `501 passed`.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -m pytest -q
python -u scripts/run_class_description_v3_test.py \
  --out artifacts/class_description_study_v3_test_2026_12_18 \
  --aeon-cache data/aeon_cache
```

Окружение: Python 3.11.15, numpy 2.3.5, scikit-learn 1.8.0, scipy 1.17.1, aeon 1.5.0. Ревизия запуска: `618cf7c7cafd4da0247fc3cb720b8db82e4ac781`. Хеш протокола `0871fde061766a396ab8beb9ce66ac1c3b0afe60ced7cb2ff94c848873c8fc9c`, хеш манифеста `3e29cee6f29222b0a31250b83c22ca73ac0425624f07b7dd34ca6eae37d73ea5`.
