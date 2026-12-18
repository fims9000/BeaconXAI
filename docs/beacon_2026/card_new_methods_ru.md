# Поиск нового положительного метода после отзыва boundary refinement

После стабилизированного контроля (30 random-масок) boundary refinement не
подтвердился. Проверены три новых направления. Только официальные
TRAIN-массивы; официальный TEST не читался. Все результаты exploratory.

## 1. Prototype-donor карточки (средний донор из 10 окон)

Протокол: [card_prototype_donor_protocol_2026-12-19.md](../../artifacts/card_prototype_donor_protocol_2026-12-19.md),
отчёт: [report.json](../../artifacts/card_prototype_donor_2026_12_19/report.json),
скрипт: [run_card_prototype_donor.py](../../scripts/run_card_prototype_donor.py).

Идея: вместо одного сырого донора заменять интервал средним по 10 TRAIN-окнам
целевого класса (2 независимых рабочих прототипа, 2 held-out прототипа,
wrong-class прототипы). ElectricDevices, те же 60 пар, 175 масок, 30-draw
bin/interval controls.

| Endpoint `interval30` | Baseline одиночный донор | Prototype (mean K=10) |
|---|---:|---:|
| Issued | 28/60 | 29/60 |
| `first_fit` strong_ex | 1 | 0 |
| `ranked` strong_ex | 2 | 0 |
| Oracle strong_ex | 2 | 0 |
| Flip-кандидатов | 915 | 1292 |
| Transport PASS | 566 | **917** |
| Specificity interval30 PASS | 21 | **3** |
| Minimality PASS | 159 | 169 |
| Seam PASS | 736 | 1104 |
| Noise stable | 378 | 374 |
| `strong_with_delay` | 0 | 0 |

Прототип резко улучшает transport кандидатов (566→917), но почти полностью
уничтожает specificity (21→3): усреднённый донор делает переключение модели
слишком «общим», и random-маски тоже переключают. **Отрицательный результат.**

## 2. Линейные модели (LogisticRegression на current12 и Catch24)

Протокол: [card_linear_model_protocol_2026-12-19.md](../../artifacts/card_linear_model_protocol_2026-12-19.md),
отчёт: [report.json](../../artifacts/card_linear_model_ablation_2026_12_19/report.json),
скрипт: [run_card_linear_model_ablation.py](../../scripts/run_card_linear_model_ablation.py).

| Модель | Val BA | Issued | `first_fit` interval30 | `ranked` interval30 | oracle | `strong_with_delay` |
|---|---:|---:|---:|---:|---:|---:|
| `current12:LogisticRegression` | 0.602 | 21/60 | 0 | 0 | 0 | 0 |
| `catch24:LogisticRegression` | 0.738 | 18/60 | 0 | 0 | 0 | 0 |

У `catch24:LR` вообще нет ни одного кандидата, проходящего interval30
specificity (`specificity_interval30=0` из 664 кандидатов); у `current12:LR`
3 из 759. Линейная модель переключается слишком легко при случайных правках.
**Отрицательный результат.**

## 3. Калиброванная специфичность (N=100, порог random flip rate ≤ 0.10)

Протокол development:
[card_calibrated_specificity_protocol_2026-12-19.md](../../artifacts/card_calibrated_specificity_protocol_2026-12-19.md),
репликация:
[card_calibrated_replication_protocol_2026-12-19.md](../../artifacts/card_calibrated_replication_protocol_2026-12-19.md).
Отчёты:
[ElectricDevices main](../../artifacts/card_calibrated_specificity_2026_12_19/electric_devices_main.json),
[replication](../../artifacts/card_calibrated_specificity_2026_12_19/electric_devices_replication.json),
[Phalanges](../../artifacts/card_calibrated_specificity_2026_12_19/phalanges_outlines_correct.json).
Скрипт: [run_card_calibrated.py](../../scripts/run_card_calibrated.py).
Валидатор: [validate_method_search_reports.py](../../scripts/validate_method_search_reports.py).

Вместо хрупкого «ноль случайных переключений из N» введён статистически
осмысленный критерий: для каждого кандидата оценивается доля переключений на
**100** случайных интервалах той же геометрии; specificity PASS, если
wrong-class доноры не переключают и `random_flip_rate ≤ 0.10`. Остальные
гейты (transport, minimality, seam, noise) без изменений. Селектор
`ranked_cal` использует рабочий аналог этого критерия (отдельный seed).

| Набор | Issued | `first_fit` strong | `ranked_cal` strong | oracle | `first_fit`/`ranked` zero-100 | `strong_with_delay` |
|---|---:|---:|---:|---:|---:|---:|
| ElectricDevices main | 28/60 | 1 | **2** (+1, 0 lost) | 3 | 0 / 0 | 0 |
| ElectricDevices replication | 32/60 | 1 | **1** | 1 | 0 / 0 | 0 |
| PhalangesOutlinesCorrect | 32/60 | 2 | **2** (gained 1, lost 1) | 3 | 0 / 0 | 0 |
| **Всего 180 пар** | — | **4** | **5** | **7** | **0** | **0** |

- Калиброванный критерий — первый **частично положительный** результат:
  при 100 random-контролях zero-tolerance даёт 0 сильных карточек везде, а
  калиброванный — 5/180 у `ranked_cal` (2/60, 1/60, 2/60), причём на всех
  трёх наборах; oracle 7/180. Это показывает, что прежний zero-tolerance
  критерий был не только шумным, но и избыточно строгим (sample-size
  dependent).
- Прирост селектора `ranked_cal` над `first_fit` мал: только на основных
  split'ах 1→2 (Δ +1,7 п.п., CI [0; +5]); на replication и Phalanges счёт
  равен (на Phalanges меняется состав пар). Суммарно 5 против 4 из 180.
- Улучшение относительно старого `strong_interval30` (4/180 у
  `original_ranked`) также лишь +1 карточка. Это не прорыв, а аккуратная
  замена критерия, восстанавливающая небольшое число валидных карточек.
- `strong_with_delay` остаётся **0/180**: delay-инвариантность не решается
  калибровкой specificity.

## 4. Внешняя проверка калиброванной specificity и чувствительность порога

Протокол: [card_calibrated_external_protocol_2026-12-19.md](../../artifacts/card_calibrated_external_protocol_2026-12-19.md).
Отчёты:
[PPOC](../../artifacts/card_calibrated_specificity_2026_12_19/proximal_phalanx_outline_correct.json),
[Refrigeration](../../artifacts/card_calibrated_specificity_2026_12_19/refrigeration_devices.json).

| Набор (60 пар) | Issued | `first_fit` | `ranked_cal` | oracle | zero-100 |
|---|---:|---:|---:|---:|---:|
| ProximalPhalanxOutlineCorrect (fresh) | 10 | 0 | 0 | 0 | 0 |
| RefrigerationDevices (fresh) | 25 | 1 | 1 | 1 | 0 |
| **Все 5 наборов (300 пар)** | — | **5** | **6** | **8** | **0** |

На двух свежих TRAIN-наборах калиброванный критерий даёт 1/120 strong против
0/120 у zero-tolerance; на PPOC сильных карточек нет (мало issued, 10/60).
Суммарно по пяти наборам (ElectricDevices main+replication, Phalanges, PPOC,
RefrigerationDevices): `ranked_cal` **6/300**, `first_fit` 5/300, oracle
8/300, zero-tolerance 100-draw **0/300**; `strong_with_delay` = 0 везде.
Это подтверждает, что калиброванный критерий возвращает небольшое число
карточек, но не даёт крупного эффекта.

Чувствительность к порогу (тот же 100-draw пул, пересчёт без вызовов модели;
[threshold_sensitivity.json](../../artifacts/card_calibrated_specificity_2026_12_19/threshold_sensitivity.json)):

| Порог random flip rate | `first_fit` | `ranked_cal` | oracle |
|---:|---:|---:|---:|
| 0.00 (zero-tolerance) | 0 | 0 | 0 |
| 0.05 | 3 | 4 | 6 |
| **0.10 (зафиксирован)** | **5** | **6** | **8** |
| 0.15 | 6 | 9 | 12 |
| 0.20 | 6 | 10 | 12 |
| 0.30 | 6 | 11 | 16 |

Критерий монотонно открывает карточки по мере роста порога; `ranked_cal`
≥ `first_fit` при всех порогах, но абсолютные числа малы и зависят от
порога. Порог 0.10 был зафиксирован до внешней проверки; менять его под
результат нельзя. Официальный TEST не читался.

## 5. Local-multiscale ExtraTrees (locally aware features)

Протокол:
[card_local_multiscale_protocol_2026-12-19.md](../../artifacts/card_local_multiscale_protocol_2026-12-19.md),
репликация:
[card_local_multiscale_replication_protocol_2026-12-19.md](../../artifacts/card_local_multiscale_replication_protocol_2026-12-19.md);
отчёты:
[main](../../artifacts/card_local_multiscale_2026_12_19/report.json),
[replication](../../artifacts/card_local_multiscale_2026_12_19/electric_devices_replication/report.json),
[Phalanges](../../artifacts/card_local_multiscale_2026_12_19/phalanges_outlines_correct/report.json).

Модель: `local_multiscale:ExtraTrees` (local features scales 2/4/8,
ExtraTrees balanced; ранее BA 0.764 на ElectricDevices). Причины: глобальные
12 признаков могут размывать позицию, локальные — лучше отражать временные
сегменты.

| Набор | Issued | `first_fit` strong_ex | `ranked_cal` strong_ex | `ranked_cal` strong_with_delay | Oracle | Zero-100 |
|---|---:|---:|---:|---:|---:|---:|
| ElectricDevices main | 28 | 0 | 1 | **1** | 1 | 0 |
| ElectricDevices replication | 29 | 0 | 0 | 0 | 0 | 0 |
| PhalangesOutlinesCorrect | 20 | 1 | 1 | 0 | 1 | 0 |
| **Всего 180 пар** | — | **1** | **2** | **1** | **2** | **0** |

В main локальная модель дала единственную за всё время карточку с
`strong_with_delay=1` (пара `20261219, 676`), но на новых split'ах и на
Phalanges она не воспроизвелась: суммарно 2/180 strong_ex, 1/180
strong_with_delay. Модель улучшила transport-кандидаты (1434 из 1767 в main),
но specificity calibrated прошла лишь 16. Это **слабый/нестабильный сигнал**,
не положительный метод.

## 6. Raw-timepoint ExtraTrees

Протокол:
[card_raw_et_protocol_2026-12-19.md](../../artifacts/card_raw_et_protocol_2026-12-19.md),
отчёт: [report.json](../../artifacts/card_raw_et_2026_12_19/report.json).

Модель ExtraTrees на сырых 96 отсчётах (balanced), BA ~0.68–0.71. Main:
issued 24/60, `first_fit` 1, `ranked_cal` 2, oracle 2, zero-100 0,
`strong_with_delay` 0; 895 кандидатов, specificity calibrated 45,
strong_calibrated 2. Это не лучше current12 (2/60) и с меньшим покрытием —
**отрицательно/нейтрально**.

## Итог поиска

- Prototype donor, линейные модели, raw-timepoint ET — отрицательные;
  local-multiscale ET — слабый нереплицированный сигнал (2/180 strong_ex,
  1/180 strong_with_delay).
- Калиброванная specificity (rate ≤ 0.10, N=100) — **единственный частично
  положительный, статистически более адекватный результат**: 6/300 strong у
  `ranked_cal`, 8/300 oracle, 0/300 у zero-tolerance; на свежих наборах
  1/120. Эффект мал, порог чувствителен, `strong_with_delay` = 0/300 у
  current12.
- Boundary refinement отозван. Prototype donor, линейные модели,
  local-multiscale и raw ET не дали устойчивого крупного прироста.
  **Motif-interval карточки** (одиночные интервалы на уровне отсчётов,
  топ-25 по рабочему margin, калиброванная specificity) дали **40/660
  strong_ex и 6/660 strong_with_delay** на 11 TRAIN-наборах; на 5 общих
  наборах 17/300 против 6/300 у калиброванного bin-метода, oracle 23/420
  на первых семи наборах. На 4 свежих наборах 22/240 против 11/240 у
  `first_fit` (LargeKitchenAppliances 17/60). Это exploratory, но
  первый крупный положительный сдвиг и первые delay-устойчивые карточки.
- **Graded/selective аудит** на тех же 660 парах: pair-matched motif
  `ranked_cal` против calibrated bin-baseline — 40/660 против 22/660
  strong_except_delay (McNemar p=0,0051), selective precision L4+ 47,6%
  при coverage 12,7% против 38,6% при 6,7%, average precision 0,476
  против 0,321. Boundary refinement и старые методы отозваны/слабы;
  официальный TEST не читался, нужна независимая проверка.
