# BEACON API, CLI, replay и визуализация

## Python API

```python
import numpy as np
from sklearn.neural_network import MLPClassifier
from beaconxai import (
    BeaconExplainer, CardConfig, SklearnWindowAdapter,
    replay_card, plot_explanation,
)

# X_train: [N, T, C], y_train: метки; донорский банк можно передать отдельно
model = SklearnWindowAdapter(
    MLPClassifier(hidden_layer_sizes=(64,), max_iter=80,
                  early_stopping=True, random_state=0),
    scale=True,
).fit(X_fit, y_fit)

explainer = BeaconExplainer(
    model, X_donor, y_donor,
    config=CardConfig(lengths=(5, 7, 9, 12, 16, 20, 24),
                      budget=25, n_random=100,
                      specificity_threshold=0.10, seed=20261219),
)

card = explainer.explain(x, target=1)          # фиксированная цель
card = explainer.explain_best_target(x)        # working-only выбор цели (default, leak-free)
card = explainer.explain_best_target(x, selection="verified")  # legacy: включает held-out гейты
attr = explainer.explain_segments(x, n_segments=12, method="shapley",
                                  budget=512)   # интервальная Shapley-карта

card.to_dict(); card.to_json(); card.to_markdown()
plot_explanation(card, x, path="card.png")
replay = replay_card(card.to_json(), model, X_donor, y_donor, x)
assert replay["ok"]
```

- Любая модель с `predict_proba([N,T,C])` или callable подходит;
  `SklearnWindowAdapter` оборачивает плоские sklearn-классификаторы
  (`LogisticRegression`, `MLPClassifier`, ...) с опциональным `StandardScaler`.
- `BeaconExplainer` не требует, чтобы `X_train` совпадал с обучающей выборкой
  модели: передайте туда отдельный донорский банк, не виденный моделью.
- `explain_segments(method="occlusion")` — дешёвая одиночная occlusion
  (`n_segments+2` окна); `method="shapley"` (по умолчанию, budget 512) —
  coalition-replacement Shapley-регрессия с точным ограничением эффективности.
- Модель-агностичность проверена на ExtraTrees (12 window features),
  `LogisticRegression` flat и `MLP` flat; см.
  [donor_isolated_model_agnostic_ru.md](donor_isolated_model_agnostic_ru.md).

## CLI

Скрипт [scripts/beacon_explain.py](../../scripts/beacon_explain.py) читает
только official TRAIN split aeon-набора или пользовательский NPZ (официальный
TEST не загружается):

```bash
# объяснить validation-окно ElectricDevices и сохранить JSON/MD/PNG
python scripts/beacon_explain.py explain \
  --aeon-name ElectricDevices --model mlp_flat \
  --split-seed 20261219 --validation-position 0 \
  --all-target --attribution --out-dir /tmp/beacon_card

# воспроизвести и проверить карточку (PASS/FAIL, exit code 1 при mismatch)
python scripts/beacon_explain.py replay \
  --card /tmp/beacon_card/card.json \
  --aeon-name ElectricDevices --model mlp_flat \
  --split-seed 20261219 --validation-position 0

# пользовательские массивы: NPZ с X/windows и y (опционально window),
# либо --window-npy с окном [T,C]
python scripts/beacon_explain.py explain \
  --train-npz my_train.npz --window-npy my_window.npy \
  --model extra_trees_current12 --out-dir /tmp/beacon_out
```

По умолчанию split донорский: 70/30 official TRAIN, затем 70/30
fit/donor, окно — validation; `--all-target` выбирает лучшую альтернативную
цель. По умолчанию `--target-selection working` (выбор цели только по
working-признакам: `issued`, `W`, target probabilities; held-out
transport/seam/final гейты не участвуют). `--target-selection verified` —
legacy-ранжирование по `verification_level`, включающее held-out transport;
использовать только для воспроизведения старых политик, не для несмещённых
оценок (см. [erratum](selection_leakage_correction_ru.md)). Для replay нужно передать те же данные/split-параметры/модель, что и
при explain; конфиг карточки восстанавливается из JSON.

## Что сохраняет explain

- `card.json` — полная `ExplanationCard`: интервалы, доноры, вероятности
  до/после, гейты, specificity, уровень L0–L5, W, конфиг, кандидаты;
- `card.md` — человекочитаемое резюме;
- `card.png` — график окна с подсвеченными интервалами;
- `attribution.json` (с `--attribution`) — интервальная Shapley-карта
  (`signed_scores`, `ranking`, `score_before/background`, `model_calls`).

## Честные ограничения

- Карточка валидна относительно конкретной модели; при слабой модели или
  глобальных признаках, нечувствительных к локальному интервалу
  (`ExtraTrees current12` на T=720), карточек мало (`no_working_interval`).
- `working_confidence W` — композит рабочих гейтов, а не независимая
  калиброванная вероятность; для строгих заявлений нужен frozen-протокол
  на нетронутом TEST.
- CLI/API по умолчанию читает только официальный TRAIN split; отдельные
  замороженные confirmatory TEST-протоколы выполнялись отдельными скриптами
  и описаны в [confirmatory_mpag_test_ru.md](confirmatory_mpag_test_ru.md),
  [confirmatory_synthetic_control_test_ru.md](confirmatory_synthetic_control_test_ru.md),
  [confirmatory_computers_test_ru.md](confirmatory_computers_test_ru.md),
  [confirmatory_dpag_h1_test_ru.md](confirmatory_dpag_h1_test_ru.md),
  [confirmatory_powercons_test_ru.md](confirmatory_powercons_test_ru.md),
  [confirmatory_mtw_h4_test_ru.md](confirmatory_mtw_h4_test_ru.md) и
  других clean/policy-level отчётах. Полный реестр сожжённых TEST —
  [burned_tests.md](../../artifacts/burned_tests.md); аудит старых
  открытий TEST — [test_usage_audit_2026_12_22.md](../../artifacts/test_usage_audit_2026_12_22.md).
