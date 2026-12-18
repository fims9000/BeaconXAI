# ElectricDevices: более трудный набор, catch24 и карточки аудита

Дополнение к прототипу исполняемых карточек. Использован **официальный TRAIN**
UCR `ElectricDevices` (8926 окон, 1 канал, длина 96, 7 классов); **официальный
TEST не читался**. Набор не участвовал в серии BEACON-R/class-description.
Это exploratory-проверка, не подтверждающий тест: одиночный split уже был
замечен при разработке карточек, поэтому repeated-split проверка ниже —
post-hoc описательная.

## 1. Улучшение признаков на трудном наборе

На одном внутреннем split'е `current12 + ExtraTrees` дал accuracy 0.840 и
balanced accuracy 0.785. После этого проверены фиксированные признаки на
пяти стратифицированных 70/30 split'ах официального TRAIN
(`seed=20261219…20261223`), настройки моделей фиксированы заранее:

| Признаки: модель | Balanced accuracy, mean ± sd | Accuracy | Worst-class recall |
|---|---:|---:|---:|
| `current12:extra_trees` | 0.768 ± — | — | — |
| `catch24:extra_trees` | **0.852** | — | — |
| `current12:logistic_regression` | 0.602 | — | — |
| `catch24:logistic_regression` | **0.738** | — | — |
| `local_multiscale:extra_trees` | 0.764 | — | — |
| `local_multiscale:logistic_regression` | 0.719 | — | — |

Парные разности по 5 split'ам:

- `catch24:extra_trees` vs `current12:extra_trees`: **+8.32 п.п.**, выигрыш **5/5**;
- `catch24:logistic_regression` vs `current12:logistic_regression`: **+13.56 п.п.**, **5/5**;
- `local_multiscale:extra_trees` vs `current12:extra_trees`: −0.38 п.п., 1/5.

То есть на трудном и крупном `ElectricDevices` **catch24 даёт устойчивое
улучшение** базовых моделей, а не насыщенный результат, как на Cricket (где
ET уже имел accuracy 1.0). Это улучшение относится к признаковому baseline;
оно не является подтверждённым преимуществом интерпретируемой модели правил.

- Протокол: [electric_devices_catch24_exploratory_protocol_2026-12-18.md](../../artifacts/electric_devices_catch24_exploratory_protocol_2026-12-18.md)
- Результаты: [report.json](../../artifacts/electric_devices_catch24_2026_12_18/report.json)
- Скрипт: [run_electric_devices_feature_check.py](../../scripts/run_electric_devices_feature_check.py)

### 1.1. Не переносится на строгие карточки

Парный аудит на тех же 60 парах (`B` и доноры зафиксированы по
`current12`, только TRAIN) показал, что рост balanced accuracy не улучшил
выход карточек: `catch24:ExtraTrees` (balanced) дал `first_fit` 2/60 strong
(другие пары, без пересечения со старыми двумя), `ranked` 0/60 и oracle
2/60 против 4/60 у `current12`; `catch24` unweighted — 1/60; MiniRocket при
30 issued — 0/60. `strong_with_delay` у всех новых моделей 0/60. Подробно:
[card_audit_model_ablation_ru.md](card_audit_model_ablation_ru.md),
[протокол](../../artifacts/card_audit_model_ablation_protocol_2026-12-18.md),
[результаты](../../artifacts/card_audit_model_ablation_2026_12_18/report.json).

## 2. Audit pack исполняемых карточек на ElectricDevices

На том же трудном наборе (модель `current12:ExtraTrees`, validation accuracy
0.840, balanced accuracy 0.785) по протоколу
[counterfactual_card_pack_electric_devices_protocol_2026-12-18.md](../../artifacts/counterfactual_card_pack_electric_devices_protocol_2026-12-18.md)
собраны три карточки; все три прошли replay:

1. **Полный transport PASS, но specificity FAIL** (`1→5`, маска `[28,38)`):
   два рабочих и два независимых донора переключают модель; минимальность
   пройдена; random same-size masks 0/10; шум 5/5; но **донор другого класса
   также переключает** — значит, модель чувствительна к общему изменению, а не
   к специфичному для класса; verdict: не считать устойчивым классовым
   правилом без дополнительных проверок. Задержка 10 % أيضاً FAIL.
2. **Transport FAIL + specificity FAIL** (`1→4`, маска `[9,19)`):
   рабочие доноры переключают, один из двух held-out — нет; wrong-class не
   переключает, но **7 из 9 случайных масок того же размера переключают**;
   вывод: локальное вмешательство неспецифично и не переносится.
3. **Честный refusal** (`1→6`): 175 масок проверено, ни одна не переключила
   ни одного из двух рабочих доноров; лучшее p целевого класса 0.207/0.277;
   объяснение не выдумывается.

Пакет: [counterfactual_card_pack_electric_devices_2026_12_18/README.md](../../artifacts/counterfactual_card_pack_electric_devices_2026_12_18/README.md).
В нём лежат `card.json`, `card.md`, `card_overview.png` для каждой карточки и
`pack_summary.json`; replay проверяет все три.

## Значение для проекта

- Выбран более трудный свежий набор, где качество модели не 1.0 (`BA=0.785`).
- На нём показано нормальное улучшение признаков: `catch24` поднимает
  `ExtraTrees` на **+8.3 п.п. balanced accuracy** (5/5 split'ов), а
  логистическую регрессию — на **+13.6 п.п.** (5/5), но это улучшение не
  увеличило число строгих карточек (oracle 2/60 против 4/60 у `current12`).
- Карточки на этом наборе содержательны: видны и transport-fail, и
  non-specificity (случайные маски/другой класс), и отказ — то есть аудит не
  сводится к насыщенным 1.0-результатам.
- Ограничение: улучшение `catch24` не проверено на официальном TEST и не
  превращает BEACON-R/гибрид в подтверждённо превосходящую модель; адаптация
  не строилась.
