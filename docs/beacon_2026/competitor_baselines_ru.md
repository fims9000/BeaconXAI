# Сравнение с конкурентами и equal-budget proxy-базлайнами (19 Dec 2026, TRAIN-only)

Exploratory, только official TRAIN; `official_test_arrays_read: false`.
Протокол: [protocol.md](../../artifacts/competitor_baselines_2026_12_19/protocol.md).
Литературный обзор: [competitor_review.md](../../artifacts/competitor_baselines_2026_12_19/competitor_review.md).
Скрипты: `run_competitor_baselines.py`, `make_summary.py`. Полный отчёт:
`artifacts/competitor_baselines_2026_12_19/report.json` (900 строк),
[summary.md](../../artifacts/competitor_baselines_2026_12_19/summary.md).

## Постановка

- ElectricDevices TRAIN (`T=96`, 7 классов) с `logreg_flat` и `mlp_flat`;
  Wafer TRAIN (`T=152`, 2 класса) с `logreg_flat`.
- 5 seeds, 12 validation cases/split = 180 пар на метод, 5 методов = 900 строк.
- Единый donor-isolated split: `fit_idx` (модель) и `donor_idx` (банк доноров,
  не виденный моделью); одинаковая фиксированная цель (вторая по вероятности
  альтернатива) для всех методов на паре; один и тот же оператор splice
  (`taper=2`).
- Жёсткий cap **5000 входных окон модели на кейс**, включая поиск, гейты и
  финальный `probs_after`. Все 900 строк уложились в бюджет; максимум
  фактических вызовов — **4516**.
- Все методы оцениваются одними и теми же гейтами `BeaconExplainer._audit_selected`
  (2 рабочих + 2 held-out донора, wrong-class доноры, N=100 случайных
  интервалов, seam/range, 5 повторов шума, сдвиг 10%) и одной формулой
  уровней/W.

## Методы

- `beacon_fixed` — штатный BEACON на фиксированной цели (top-25 по рабочему
  margin);
- `random_geometry_matched` — **честная абляция**: та же сетка масок, те же
  доноры, тот же двухэтапный поиск и гейты, но аудируются до 25 случайных
  рабочих успешных кандидатов вместо top-25 по margin;
- `native_guide_occlusion` — прокси Native Guide: saliency/occlusion-оценка
  вместо CAM/DBA, затем donor splice;
- `shap_interval_donor` — прокси SHAP: существующая интервальная
  Shapley-карта (12 сегментов, 512 вызовов) + donor splice;
- `lime_interval_donor` — прокси LIME: tabular LIME (256 samples) + donor
  splice.

Это **прокси**, а не официальные реализации Native Guide (CAM/DBA), DiscoX
(матричный профиль/stumpy по корпусу целевого класса), CoMTE (многомерный
поиск по каналам; здесь данные одномерные), FastPACE/Multi-SpaCE
(torch/TF + autoencoder IOS + тысячи вызовов классификатора). Официальные
реализации без метеринга model calls в этом окружении не запускались.

## Результаты pooled over 180 pairs

| Метод | Raw flip/issued | L3+ | L4+ | L5+ | Max calls |
|---|---:|---:|---:|---:|---:|
| `beacon_fixed` | 150/180 | 74/180 (41.1%) | 63/180 (35.0%) | 10 | 4516 |
| `random_geometry_matched` | 150/180 | **82/180 (45.6%)** | **65/180 (36.1%)** | **12** | 4504 |
| `native_guide_occlusion` | 180/180 | 60/180 (33.3%) | 16/180 (8.9%) | 3 | 750 |
| `shap_interval_donor` | 176/180 | 44/180 (24.4%) | 18/180 (10.0%) | 4 | 1076 |
| `lime_interval_donor` | 148/180 | 34/180 (18.9%) | 1/180 (0.6%) | 0 | 706 |

По комбинациям (L3+/L4+):

- ElectricDevices `logreg_flat`: BEACON 20/16, random-matched 25/17,
  NG 16/3, SHAP 7/3, LIME 5/0;
- ElectricDevices `mlp_flat`: BEACON 26/22, random-matched 29/24, NG 20/1,
  SHAP 9/6, LIME 17/0;
- Wafer `logreg_flat`: BEACON 28/25, random-matched 28/24, NG 24/12,
  SHAP 28/9, LIME 12/1.

## Важнейшие выводы

1. **Сырая валидность обманчива.** Прокси NG/SHAP/LIME часто выдают карточку
   (raw flip 180/180, 176/180, 148/180), иногда короче/ближе, чем BEACON, но
   их L4+ verified-доля мала: 8.9%, 10.0%, 0.6% против 35.0% у BEACON.
   Основные провалы — transport на held-out донорах и noise stability (плюс
   seam у LIME и wrong-class у SHAP). Это подтверждает ценность именно
   **протокола проверки**, а не только генерации переключения.
2. **Честный отрицательный результат: margin-ранжирование BEACON не
   превосходит случайный отбор кандидатов.** `random_geometry_matched` с теми
   же гейтами даёт равные или чуть лучшие verified L3+/L4+ (ED logreg 25/17
   против 20/16; ED MLP 29/24 против 26/22; Wafer 28/24 против 28/25, L5+
   10 против 8) при близкой стоимости (~2.7–2.9k вызовов против ~2.6–2.7k).
   Следовательно, в текущем фиксированном протоколе выигрыш BEACON идёт от
   **gate/audit pipeline и selective-политики**, а не доказанного преимущества
   top-25 по margin. Это надо писать в статье и либо улучшать ранжирование
   (diversity-aware аудит длин/позиций, gate-aware pre-ranking), либо не
   заявлять превосходство ранжирования.

## Ограничения

- Только TRAIN, 5 seed переиспользуют один пул; exploratory.
- Цель фиксированная (вторая альтернатива), не all-target `explain_best_target`;
  all-target reference для ED тех же seed'ов: LogReg L3+ 35/60, L4+ 30/60;
  MLP L3+ 46/60, L4+ 42/60 при ~8.3–8.4k вызовов; Wafer reference с другими
  seed'ами — только контекст.
- Прокси-методы используют splice-оператор BEACON (`taper=2`), а не родные
  операторы конкурентов; LIME ограничен 256 samples; Shapley — 512 вызовов
  на 12 сегментах.
- Время работы — CPU/sklearn, не сопоставимо с GPU/deep-конкурентами.

## Рекомендация для статьи

- Не заявлять SOTA/превосходство над Native Guide/DiscoX/FastPACE/CoMTE без
  запуска официальных реализаций с метерингом вызовов модели.
- Использовать этот equal-budget harness как главную таблицу: raw validity
  отдельно от L3+/L4+/L5+, gate pass rates, sparsity/proximity, calls/time;
  явно помечать NG/SHAP/LIME как прокси.
- Раскрыть negative result `random_geometry_matched` и сфокусировать вклад на
  (i) gate hierarchy/verification protocol, (ii) selective coverage/precision,
  (iii) replayable cards/API, (iv) empirical accuracy ≠ counterfactual
  validity; либо сначала улучшить ранжирование кандидатов и перепроверить.
