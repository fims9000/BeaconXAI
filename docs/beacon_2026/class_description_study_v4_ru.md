# Class-description study v4: explorative проверка семи улучшений (18 Dec 2026)

Ветка: `experiment/class-descriptions-v4`, основана на
`experiment/class-descriptions` (`309f979`). Это **только exploratory
development на внутренней validation**. Все предыдущие отрицательные и
частичные результаты, включая замороженный v3 TEST (`task5_adaptation_gate_met=false`),
сохранены. **Официальный TEST не читался**: скрипт запрашивает только
официальный `train` и делит его на 70/30 (`seed=20261220`). Это подтверждено в
`report.json` полями `official_test_arrays_read=false` и
`only_official_train_split_requested=true`.

- Протокол до запуска: [class_descriptions_v4_protocol_2026-12-18.md](../../artifacts/class_descriptions_v4_protocol_2026-12-18.md)
  (sha256 `67457f3039bfc75f8e3d776bc04d07545b4d0ef2ac96ba8ad49ebf39cd0b54ec`).
- Результаты: [report.json](../../artifacts/class_description_study_v4_2026_12_18/report.json),
  [summary.csv](../../artifacts/class_description_study_v4_2026_12_18/summary.csv),
  [frozen_splits.json](../../artifacts/class_description_study_v4_2026_12_18/frozen_splits.json).
- Код: [class_descriptions_v4.py](../../beaconxai/class_descriptions_v4.py),
  [power.py](../../beaconxai/power.py),
  [run_class_descriptions_v4_study.py](../../scripts/run_class_descriptions_v4_study.py).
- Тесты: `508 passed`.

## Что реализовано и проверено

1. **Многошкальные/локальные зависимости** (`dependency_multiscale`):
   глобальные и дифф-корреляции, максимальная кросс-корреляция по лагам
   −5…+5, лог-отношения стандартных отклонений/энергий, корреляции
   четырёхполосных спектральных профилей, три временных сегмента и признаки
   графа каналов.
2. **Управляемые временные фрагменты** (`temporal_fragment_supervised`):
   кандидаты ранжируются по взаимной информации между квартильными бинами
   минимального z-нормированного расстояния и классом; берутся 8 фрагментов,
   отношения позиций/расстояний/порядка сохранены.
3. **Stability selection для описаний** (`stability_selection`): 5 подвыборок
   на класс, порог включения 0.6, финальный отбор только по устойчивому пулу;
   Jaccard выбора считается против подвыборочных множеств.
4. **Обучение описаний, инвариантных к преобразованиям**
   (`invariant_training`): обучение на чистом TRAIN плюс пяти
   label-preserving представлениях (шум, амплитуда, временной сдвиг, выпадение
   канала, изменение зависимостей).
5. **Квартильные описания классов** (`binned_onehot`, `binned_continuous`):
   5 бинов на признак, жадный per-class отбор по MI с BIC-штрафом и штрафом
   нестабильности распределения; два readout — one-hot бины и непрерывные
   значения отобранных признаков.
6. **Планирование мощности без TEST**: по bootstrap-SE validation-разности
   v3-описание vs полные зависимостные признаки оценены мощность для эффекта
   +2 п.п. и множитель выборки для 80 % мощности.
7. **Парные bootstrap-CI и permutation p-value** (200 реплик) для каждого
   нового метода против `full_features` и `v3_baseline` той же репрезентации.

## Основные результаты на внутренней validation

Макро-balanced accuracy (4 набора) и среднее сохранение качества по пяти
преобразованиям (`mean robustness retention`):

| Метод | Макро BA | Plane | LSST | Articulary | Handwriting | Retention |
|---|---:|---:|---:|---:|---:|---:|
| `dependency:v3_baseline` | 0.686 | 0.971 | 0.523 | 0.973 | 0.276 | 0.558 |
| `dependency:full_features` | 0.678 | 0.971 | 0.448 | 0.987 | 0.308 | 0.517 |
| `dependency:stability_selection` | 0.685 | 0.971 | 0.505 | 0.987 | 0.276 | 0.553 |
| `dependency:invariant_training` | 0.665 | 0.924 | 0.507 | 0.953 | 0.276 | 0.919 |
| `dependency:binned_continuous` | 0.593 | 0.793 | 0.478 | 0.857 | 0.244 | 0.598 |
| `dependency_multiscale:full_features` | 0.683 | 0.971 | 0.464 | 1.000 | 0.295 | 0.488 |
| `dependency_multiscale:v3_baseline` | 0.657 | 0.895 | 0.519 | 0.977 | 0.237 | 0.553 |
| `dependency_multiscale:stability_selection` | 0.663 | 0.895 | 0.534 | 0.987 | 0.237 | 0.542 |
| `dependency_multiscale:invariant_training` | 0.681 | 0.971 | 0.504 | 0.973 | 0.276 | 0.952 |
| `dependency_multiscale:binned_continuous` | 0.660 | 0.924 | 0.539 | 0.900 | 0.276 | 0.543 |
| `statistical:invariant_training` | 0.630 | 1.000 | 0.519 | 0.833 | 0.167 | 1.036 |
| `temporal_fragment:full_features` | 0.479 | 0.948 | 0.195 | 0.637 | 0.135 | 0.928 |
| `temporal_fragment_supervised:full_features` | 0.438 | 0.943 | 0.160 | 0.570 | 0.077 | 0.932 |
| `temporal_fragment_supervised:v3_baseline` | 0.456 | 0.971 | 0.184 | 0.567 | 0.103 | 0.791 |

### 1–2. Новые представления не улучшили описания

- `dependency_multiscale:full_features` дал 0.683 против 0.678 у старого
  `dependency:full_features` (+0.42 п.п.), но описания на многошкальном
  представлении не превзошли v3: `dependency_multiscale:v3_baseline` 0.657
  против `dependency:v3_baseline` 0.686 (−2.9 п.п.).
- Управляемые фрагменты оказались **хуже** неуправляемых: полный набор 0.438
  против 0.479, v3-описание 0.456 против 0.477. На LSST и Handwriting
  supervised-фрагменты также слабее; отбор по MI не исправил слабость
  fragment-представления.

### 3. Stability selection улучшил устойчивость выбора, но не качество

Макро-качество практически не изменилось: 0.6846 против 0.6859 у v3 (−0.13
п.п.); retention 0.553 против 0.558. Jaccard выбора вырос на `Plane`
(0.520→0.671), `LSST` (0.503→0.509) и `Articulary` (0.255→0.349), но на
`Handwriting` остался низким (0.090→0.081). Этого недостаточно для задачи
стабильных карточек.

### 4. Инвариантное обучение — главный положительный сигнал по устойчивости

Обучение на преобразованных TRAIN-представлениях резко повысило сохранение
качества под сдвигами:

| Метод | clean | noise | amplitude | time_shift | dropout | dependency_change |
|---|---:|---:|---:|---:|---:|---:|
| `dependency:v3_baseline` | 0.686 | 0.293 | 0.686 | 0.576 | 0.050 | 0.099 |
| `dependency:invariant_training` | 0.665 | 0.570 | 0.665 | 0.611 | 0.570 | 0.491 |
| `dependency_multiscale:full_features` | 0.683 | 0.105 | 0.659 | 0.453 | 0.055 | 0.105 |
| `dependency_multiscale:invariant_training` | 0.681 | 0.575 | 0.681 | 0.620 | 0.588 | 0.572 |
| `dependency_multiscale:stability_selection` | 0.663 | 0.337 | 0.663 | 0.430 | 0.050 | 0.124 |
| `statistical:invariant_training` | 0.630 | 0.595 | 0.635 | 0.638 | 0.511 | 0.484 |

`dependency_multiscale:invariant_training` сохраняет почти исходное чистое
качество (0.681 против 0.686 у v3, −0.48 п.п.) при retention 0.952 против
0.558 у v3. Однако это не подтверждённое превосходство по качеству: +2 п.п.
к clean нет, а bootstrap-CI разности с `full_features` на наборах включают
ноль (например, LSST +3.94 п.п., 95 % CI [−1.94; +9.75], p=0.219;
Handwriting −1.92 п.п., CI [−5.13; +1.28], p=0.881). Цена — рост сложности:
union 35–85 признаков, в среднем 3.1–8.3 на класс, Jaccard выбора 0.45–0.61.

### 5. Квартильные описания оказались слабее

Лучший вариант `dependency_multiscale:binned_continuous` дал 0.660 macro BA
(ниже v3 на 2.6 п.п.), `dependency:binned_continuous` — 0.593. One-hot
варианты ещё ниже (0.57–0.66). Рост retention у части fragment-вариантов
обманчив: он получается при низком исходном clean-качестве. Для компактных
описаний квартильные бины не дали выигрыша.

### 6. Планирование мощности

Приблизительная оценка по validation bootstrap-SE (нормальная аппроксимация,
для планирования, не для подтверждения):

| Набор | Δ v3−full, п.п. | SE, п.п. | Мощность при эффекте +2 п.п. | Множитель n для 80 % мощности |
|---|---:|---:|---:|---:|
| Plane | 0.00 | 0.00 | — (вырожденный случай) | — |
| LSST | +7.50 | 2.51 | 0.125 | 12.4× |
| ArticularyWordRecognition | −1.33 | 1.05 | 0.479 | 2.16× |
| Handwriting | −3.21 | 2.28 | 0.141 | 10.2× |

На текущих размерах наборов эффект +2 п.п. имеет низкую мощность, особенно
на LSST и Handwriting. Для подтверждающей проверки нужны новые наборы с
большим числом объектов на класс (или явно кратно большая выборка), а не
повторный запуск на тех же TEST.

## Вывод и решение

- **Критерий v4 не выполнен** (`v4_gate_met=false`): ни один новый метод не
  дал +2 п.п. macro BA над matched `full_features` и v3-описанием с нижней
  границей CI >0 и победами на 3/4 наборах.
- **Практический положительный сигнал:** обучение описаний на
  label-preserving преобразованиях резко повышает устойчивость к шуму,
  выпадению канала и изменению зависимостей при почти сохранённом clean
  качестве для `dependency_multiscale`; это кандидат для следующего
  predeclared исследования на новых данных, но не готовый результат.
- **Отрицательные результаты сохранены:** supervised-фрагменты, квартильные
  описания и (по качеству) stability selection не оправдали себя на этой
  validation; многошкальные зависимости без инвариантного обучения не дали
  выигрыша описаниям.
- **Адаптация не разрабатывается**; официальный TEST четырёх наборов не
  читался в v4 и остаётся израсходованным для этого направления после v3.
  Следующая подтверждающая гипотеза должна проверяться на новых наборах с
  заранее зафиксированным протоколом и достаточной мощностью.

## Воспроизведение

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -m pytest -q
python -u scripts/run_class_descriptions_v4_study.py \
  --out artifacts/class_description_study_v4_2026_12_18 \
  --aeon-cache /tmp/opencode/aeon_cache \
  --bootstrap-replicates 200
```

Полный прогон занимает около 4.4 минут.
