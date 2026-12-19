# Faithfulness: BEACON interval attribution против KernelSHAP и LIME (19 Dec 2026)

Exploratory, только официальные TRAIN-разбиения ElectricDevices; официальный
TEST не читался. Оценка model-agnostic и использует одну и ту же функцию
модели/маску для всех методов.

## Постановка

- ElectricDevices official TRAIN, внутренний split 70/30 seed 20261219,
  модель `FeatureExtraTrees(300)` (12 window features), 12 validation cases
  (`audit._select_cases`).
- K=12 непрерывных сегментов по 8 отсчётов; фон — среднее окно TRAIN;
  скалярный выход — margin предсказанного класса.
- Gate-вектор `g in [0,1]^12` линейно смешивает сегмент между фоном (0) и
  исходным окном (1). Все методы объясняют одну и ту же функцию `f(g)`.
- Метрики: deletion/insertion AUC (нормированные кривые по 12 сегментам),
  comprehensiveness@3, sufficiency@3, stability Spearman при шуме
  `0.10 * train_std` (фиксированный класс), число окон модели и время.
  Evaluation-вызовы одинаковы для всех методов и не входят в стоимость
  объяснения.

## v1: одиночная occlusion — отрицательный результат

Протокол: [faithfulness_protocol_2026-12-19.md](../../artifacts/faithfulness_protocol_2026-12-19.md).
Отчёт: `artifacts/faithfulness_benchmark_2026_12_19/report.{json,md}`.

| Метод | Del AUC↓ | Ins AUC↑ | Compr@3↑ | Suff@3↑ | Stability↑ | Окон/кейс |
|---|---:|---:|---:|---:|---:|---:|
| BEACON occlusion | 0.140 | 0.479 | 0.843 | 0.292 | -0.031 | 14 |
| KernelSHAP 512 | 0.114 | 0.494 | 0.923 | 0.323 | 0.392 | 514 |
| LIME 512 | 0.118 | 0.456 | 0.913 | 0.320 | 0.777 | 512 |
| KernelSHAP 4096 | 0.111 | 0.501 | 0.929 | 0.328 | 0.454 | 4096 |
| LIME 4096 | 0.117 | 0.457 | 0.907 | 0.311 | 0.649 | 4096 |

Одиночная occlusion значимо хуже KernelSHAP по deletion AUC
(+0.026, 95% CI [+0.011,+0.044], Wilcoxon p=0.0034) и stability
(-0.423, p=0.0049), и хуже LIME по deletion AUC (+0.022, p=0.0005).
Причина видна по кейсам: одиночная occlusion не учитывает взаимодействия
сегментов (например, удаление сегмента 4 или 3 по отдельности даёт малый
эффект, а вместе — обвал margin). Это зафиксировано как negative result;
порог/метрика не менялись.

## v2: coalition-replacement Shapley — паритет с SHAP

Протокол: [faithfulness_protocol_v2_2026-12-19.md](../../artifacts/faithfulness_protocol_v2_2026-12-19.md).
Отчёт: `artifacts/faithfulness_benchmark_v2_2026_12_19/report.{json,md}`.
Новый механизм атрибуции: `beaconxai/attribution.py` —
`segment_shapley_attribution` / `BeaconExplainer.explain_segments(method="shapley")`,
стратифицированная взвешенная регрессия Shapley на тех же 12 gate-сегментах
с бюджетом 512 окон (2 endpoint + 510 коалиций), ограничение эффективности
`sum(phi)=f(x)-f(bg)` выполняется точно.

| Метод | Del AUC↓ | Ins AUC↑ | Compr@3↑ | Suff@3↑ | Stability↑ | Окон/кейс |
|---|---:|---:|---:|---:|---:|---:|
| **BEACON Shapley 512** | **0.112** | **0.492** | **0.925** | **0.320** | **0.411** | **512** |
| BEACON occlusion (reference) | 0.140 | 0.479 | 0.843 | 0.292 | -0.031 | 14 |
| KernelSHAP 512 | 0.114 | 0.494 | 0.923 | 0.323 | 0.392 | 514 |
| LIME 512 | 0.118 | 0.456 | 0.913 | 0.320 | 0.777 | 512 |
| KernelSHAP 4096 | 0.111 | 0.501 | 0.929 | 0.328 | 0.454 | 4096 |
| LIME 4096 | 0.117 | 0.457 | 0.907 | 0.311 | 0.649 | 4096 |

Парные сравнения BEACON Shapley 512 минус baseline (paired bootstrap 2000,
12 кейсов, exploratory):

- против **KernelSHAP 512**: deletion AUC `-0.001` CI `[-0.005,+0.002]`
  (p=0.64), insertion `-0.002` CI `[-0.009,+0.006]` (p=0.20),
  comprehensiveness `+0.002` (p=1.0), sufficiency `-0.003` (p=0.63),
  stability `+0.019` CI `[-0.105,+0.134]` (p=0.42) — **паритет**;
- против **LIME 512**: deletion `-0.006` CI `[-0.016,+0.002]` (p=0.73),
  insertion `+0.036` CI `[+0.012,+0.063]` (p=0.014) — лучше,
  stability `-0.366` CI `[-0.571,-0.124]` (p=0.012) — хуже;
- против **KernelSHAP 4096**: deletion `+0.001` CI `[-0.001,+0.003]` (p=1.0),
  insertion `-0.008` CI `[-0.014,-0.002]` (p=0.016) — чуть хуже при 8× меньшем
  бюджете; stability в пределах шума.

Важно: Shapley-карта по построению решает ту же задачу, что KernelSHAP,
поэтому паритет с SHAP ожидаем и не является новым методом атрибуции.
Уникальность BEACON — в исполняемых проверяемых контрфактических карточках,
калиброванной specificity, selective risk и replay, а не в самой Shapley-карте.
12 кейсов слабо мощны; stability-метрика чувствительна к тому, что шум
`0.10*train_std` меняет предсказание модели в 5/12 кейсах; это ограничение
модели, а не только объяснителя. Нужна проверка на свежих данных и большем
числе кейсов/моделей.
