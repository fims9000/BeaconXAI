# BEACON v1 API: модель-агностичный эскплейнер и all-target режим

Первый шаг к механизму уровня SHAP/LIME: вместо набора исследовательских
скриптов появился библиотечный API `BeaconExplainer` с исполняемыми
карточками. Только официальные TRAIN-разбиения; официальный TEST не читался.
Exploratory.

## API

```python
from beaconxai import BeaconExplainer, CardConfig

explainer = BeaconExplainer(
    model, X_train, y_train,
    config=CardConfig(lengths=(5, 7, 9, 12, 16, 20, 24),
                      budget=25, n_random=100,
                      specificity_threshold=0.10),
)
card = explainer.explain(x)                 # фиксированная цель B
card = explainer.explain_best_target(x)     # лучшая цель среди альтернатив
cards = explainer.explain_batch(X_val)      # батч
card.to_dict(); card.to_json(); card.to_markdown()
```

`ExplanationCard` содержит интервалы, доноров, вероятности до/после, все
гейты, калиброванную specificity, уровень L0–L5, `strong_except_delay`,
`strong_with_delay`, `working_confidence W`, причину отказа, число вызовов
модели и конфиг. Модель обёртывается любым объектом с `predict_proba(X)`
для `X` формы `[N,T,C]`.

Файлы: `beaconxai/explainer.py`, экспорт в `beaconxai/__init__.py`,
тесты `tests/test_beacon_explainer.py`.

## All-target development benchmark

Протокол:
[beacon_explainer_alltarget_protocol_2026-12-19.md](../../artifacts/beacon_explainer_alltarget_protocol_2026-12-19.md),
[поправка о длинах](../../artifacts/beacon_explainer_alltarget_protocol_A1_2026-12-19.md),
[мультиклассовые наборы](../../artifacts/beacon_explainer_alltarget_development_protocol_2026-12-19.md).
Скрипт: [run_beacon_explainer_benchmark.py](../../scripts/run_beacon_explainer_benchmark.py).
Отчёты: `artifacts/beacon_explainer_benchmark_2026_12_19/`,
`artifacts/beacon_explainer_extended_2026_12_19/`.

Сравнение fixed-target (вторая по вероятности альтернатива) и all-target
(лучшая альтернатива по уровню L0–L5, затем W) на 60 парах каждого набора:

| Набор / конфиг | Issued fixed→best | Strong fixed→best | Delay strong best | L3+ (transport+spec) | W=1 precision @ coverage |
|---|---:|---:|---:|---:|---:|
| ElectricDevices, 7 длин | 35→50 | 8→**13** (21,7%) | 2 | 20/60 (33,3%) | **81,3% @ 26,7%** |
| ElectricDevices, 15 длин | 37→52 | 4→**15** (25,0%) | 2 | 19/60 (31,7%) | 78,9% @ 31,7% |
| LargeKitchenAppliances, 15 длин | 48→54 | 19→**22** (36,7%) | 0 | 28/60 (46,7%) | 64,7% @ 56,7% |
| RefrigerationDevices | 21→21 | 3→3 (5,0%) | 1 | 4/60 (6,7%) | 37,5% @ 13,3% |
| ScreenType | 25→25 | 2→2 (3,3%) | 1 | 4/60 (6,7%) | 14,3% @ 23,3% |

- `explain_best_target` заметно улучшает ElectricDevices: issued 35→50,
  strong 8→13, mean level 1,30→2,02; на LargeKitchen с двумя классами
  all-target совпадает с fixed-target, но extended lengths дают 22/60 strong.
- На RefrigerationDevices и ScreenType (3 класса, слабая модель) all-target
  почти не меняет результат — механизм пока не даёт 30–50% на всех наборах.
- Кэширование уникальных random-контролей ускорило ED benchmark с ~326s до
  ~117s и снизило среднее число model calls на карточку примерно с 6,5k до
  2,0–2,5k (all-target).

## Честная сверка с критериями результата

- **≥30–50% валидных переносимых карточек:** на ElectricDevices L3+
  (transport + specificity) = 31,7–33,3%, strong L4+ = 21,7–25,0%; на
  LargeKitchen L3+ = 46,7%, L4+ = 36,7%; но на Refrigeration/ScreenType
  L3+ = 6,7%. Пока не выполнено на всех development-наборах.
- **Selective precision ≥80% при coverage ≥25%:** выполнено на
  ElectricDevices с исходными длинами (81,3% @ 26,7%), но не на расширенных
  длинах, LargeKitchen и слабых наборах. Нужна отдельная калиброванная
  confidence-модель (не только W из рабочих гейтов).
- **Faithfulness vs SHAP/LIME:** пока не реализовано; нужен harness
  (deletion/insertion/AOPC, KernelSHAP/LIME baselines, интервальная карта
  важности BEACON).
- **Модель-агностичность и API:** v1 API готов; нужен CLI, визуализация и
  проверка на разных классах моделей.
- **Официальный TEST:** не читался. Перед ним нужно исправить замечания
  red-team: разделить train модели и донорский пул, cluster-level inference,
  matched budget/null controls, предзарегистрированный протокол.

## Следующие шаги

1. Калиброванная selective confidence (cross-fitted на development, порог
   фиксирован) и проверка precision/coverage на новых данных.
2. Faithfulness-бенчмарк против KernelSHAP/LIME (sampling/background/бюджет
   согласованы), плюс интервальная карта важности BEACON.
3. Отдельный donor pool, не виденный моделью; подтверждающий протокол на
   нетронутом official TEST.
4. Расширить поиск кандидатов (multi-interval beam уже опционально доступен;
   на одном split-пробе прироста не дал) и проверить на LargeKitchen/ED.
