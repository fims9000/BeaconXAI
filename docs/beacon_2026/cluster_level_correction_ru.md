# Cluster-level поправка к pooled motif-анализу (19 Dec 2026)

Red-team справедливо указал, что pooled exact McNemar `p=0.0051` для
motif vs bin-baseline (40 vs 22 strong из 660 пар) антиконсервативен:
660 пар = 11 датасетов × 5 split-семян × 12 кейсов, причём split-семена
переиспользуют один и тот же official TRAIN pool. Эффективное число
независимых единиц — 11 датасетов, а не 660 пар.

Пересчёт без новых данных:
[analyze_cluster_level_motif.py](../../scripts/analyze_cluster_level_motif.py),
отчёт `artifacts/cluster_level_motif_2026_12_19/report.json`.

- Наивный pooled diff: (40−22)/660 = +2.73 п.п. (архивный p=0.0051 —
  только exploratory, не подтверждающий).
- **Cluster bootstrap** (10 000 ресэмплов датасетов с возвращением,
  взвешенно по числу пар): diff +2.72 п.п., 95% CI **[+0.45; +5.45] п.п.**;
  8 датасетов положительны, 1 ноль, 2 отрицательны.
- **Mean level difference**: +0.020, cluster 95% CI **[−0.192; +0.209]** —
  включает ноль.
- **Leave-one-dataset-out**: минимум +1.83 п.п. (исключая
  LargeKitchenAppliances), максимум +3.33 п.п. (исключая ScreenType);
  эффект не держится на одном датасете, но основной вклад дают
  LargeKitchen (+7 strong), ElectricDevices main (+6), SmallKitchen (+3),
  отрицательный — ScreenType (−2).
- Discipline: 5 split-семян внутри одного датасета всё ещё correlated;
  кластерный CI на 11 кластерах широкий и не заменяет подтверждающий
  протокол на нетронутом TEST; официальный TEST не читался.

Практический вывод для статьи/отчёта: motif-интервалы дали устойчивый по
кластерам, но скромный exploratory-прирост (+2.7 п.п. strong); заявлять
подтверждающую значимость по pooled McNemar нельзя. Текущая линия BEACON —
donor-isolated карточки + model-agnostic API + selective risk; см.
[donor_isolated_model_agnostic_ru.md](donor_isolated_model_agnostic_ru.md).
