# BEACON-XAI: финальная передача пакета (handoff), 23 декабря 2026

## 1. Назначение и границы полномочий

Документ предназначен для человека **Sponsor/Author** и фиксирует состояние
доказательной базы, артефактов, гейтов и открытых решений. Это **не**
разрешение на подачу и не решение агентов о судьбе рукописи.

Агенты в этом цикле **не принимают и не исполняют** решения о:

- подаче рукописи в журнал/конференцию/препринт (submission target);
- авторстве, порядке авторов, corresponding author, аффилиациях и подписях;
- финансировании, грантах, conflict of interest и data availability statement;
- любой внешней коммуникации: письмах редакторам, письмах соавторам, публикации
  препринта, публикации репозитория, постах и выступлениях.

Эти вопросы остаются исключительно за человеком Sponsor/Author. Агенты могут
только готовить черновики, проверять артефакты и перечислять варианты.

## 2. Что доказано

Проведена clean leak-free one-shot TEST-серия: открыто **11** протоколов
(10 завершённых + 1 аварийно остановленный), все соответствующие official TEST
сожжены и внесены в реестр. По замороженному правилу «оба co-primary критерия»
формально положительны **4** протокола, отрицательны **6**, ещё 1 остановлен.

### 2.1. Четыре положительных clean TEST

| Протокол | n | Accuracy | L3+ | L4+ / L5+ | Selective (primary) | Итог |
|---|---:|---:|---:|---:|---|---|
| MiddlePhalanxOutlineAgeGroup (MPAG) | 60 | 0.500 | 29/60 = 48.3% (p=8.15e-7 vs 0.20) | 15/60 = 25.0% / 10/60 = 16.7% | SC-core isotonic: 19/21 = 90.5% @ coverage 35.0% | оба PASS |
| MiddlePhalanxTW / H4 `decomp_T_W` | 128 | 0.500 | 83/128 = 64.8% (p=3.97e-28) | 56/128 = 43.8% / 20/128 = 15.6% | H4 top-25%: 32/32 = 100% @ 25.0%, L4+ 32/32 | оба PASS |
| FloodModeling1_disc / SC6 | 80 | 0.925 | 48/80 = 60.0% (p=5.83e-15) | 46/80 = 57.5% / 13/80 = 16.3% | SC6 top-25%: 19/20 = 95.0% @ 25.0%, L4+ 18/20 | оба PASS |
| FloodModeling3_disc / SC6 (sibling) | 80 | 0.9125 | 38/80 = 47.5% (p=3.10e-8) | 34/80 = 42.5% / 2/80 = 2.5% | SC6 top-25%: 19/20 = 95.0% @ 25.0%, L4+ 16/20 | оба PASS |

Оговорки, без которых числа нельзя выносить в текст:

- **MPAG:** n=60; accuracy 0.500; Wilson lower selective 71.1% < 80% (точечная
  оценка прошла, консервативная граница — нет); перекрытие bone-age семейства;
  два script-ретрая до финального прогона (протокол/модель/порог не менялись);
  TEST сожжён; выбор кандидата post-hoc на TRAIN.
- **MiddlePhalanxTW / H4:** post-hoc TRAIN selection; bone-age family overlap;
  n=128; дисбаланс классов; criterion 2 — post-verification gate-composite
  selection (H4 использует ранг `W`/`ranked_cal`), а не prospective triage;
  criterion 1 (L3+ 64.8%) этим не затронут; erratum по TRAIN counts; TEST сожжён.
- **FloodModeling1_disc / SC6:** post-hoc TRAIN selection; дискретизированный
  вариант FloodModeling; n=80; public TEST 151/51 → выбрано 40/40; criterion 2
  gate-conditioned composite selection (post-edit/gate-признаки SC6), top-25%
  18/20 из класса 1; criterion 1 не затронут; erratum по `W`/TRAIN counts;
  TEST сожжён.
- **FloodModeling3_disc / SC6:** **sibling** к FloodModeling1_disc, то есть
  within-family репликация, а не независимое подтверждение; exploratory
  balanced-dev deviation раскрыто; n=80; SC6 top-25% 20/20 из класса 1
  (class1 L3+ 30/40 против class0 8/40); criterion 2 частично «по построению»;
  criterion 1 не затронут; TEST сожжён.

### 2.2. Шесть отрицательных и один аварийный протокол

- **SyntheticControl:** criterion 1 PASS — L3+ 60/120 = 50.0%, L4+ 47.5%,
  accuracy 0.892; criterion 2 FAIL — W=1 58/86 = 67.4% @ coverage 71.7% < 80%.
- **Computers, consensus k=4:** criterion 1 PASS — L3+ 41/60 = 68.3% (по
  более строгому правилу; transport среди issued 49/55 = 89.1%), accuracy
  0.467, L4+ 63.3%; criterion 2 FAIL — frozen SC6 top-25% 11/15 = 73.3% @ 25%.
  Baseline k=2 на тех же кейсах: L3+ 40/60, L5+ 18 против 8, SC6 13/15 = 86.7%;
  k=4 не дал прироста, default остаётся k=2.
- **DistalPhalanxOutlineAgeGroup (DPAG):** criterion 1 PASS — L3+ 25/55 = 45.5%,
  accuracy 0.636, L4+ 21.8%; criterion 2 FAIL — H1 top-25% 11/14 = 78.6%
  @ 25.5% (промах на один хит).
- **PowerCons:** criterion 1 PASS — L3+ 68/120 = 56.7%, accuracy 0.983,
  L4+ 52.5%, L5+ 25.0%; criterion 2 FAIL — short-mask top-25% 22/30 = 73.3%.
- **AsphaltRegularityUni / PV4:** criterion 1 PASS узко — L3+ 27/80 = 33.75%
  (p=0.00276), accuracy 0.9875, L4+ 30.0%, L5+ 8.75%; criterion 2 FAIL — PV4
  top-25% 12/20 = 60.0% @ 25%; dev 88.9% LOSO / 84.4% WG оказался оптимистичным.
- **FloodModeling2_disc / SC6:** оба критерия FAIL — L3+ 12/55 = 21.8%,
  L4+ 12/55, L5+ 1/55, accuracy 0.9273; SC6 top-25% 11/14 = 78.6% @ 25.5%;
  class0 0/40, class1 12/15; public TEST 186/15 сломал stratified cap.
- **ProximalPhalanxTW:** TEST открыт и остановлен pre-registered abort-правилом
  (`class 0 has only 2 TEST windows (<5)`); оценено 0 карточек, TEST сожжён.
- Дополнительно: внешняя репликация MPAG-рецепта — **0/24** TRAIN-блоков;
  более ранние ElectricDevices, Wafer и LargeKitchenAppliances — policy-level
  результаты с erratum по target-selection leakage, а не независимое
  подтверждение transport.

### 2.3. Audit benchmark и accuracy ≠ validity

`artifacts/audit_benchmark_2026_12_19/report.json` собран только из сохранённых
JSON (без загрузки данных/TEST): **82 строки** = 42 clean development-блока +
15 clean TEST-строк + 10 policy-level TEST + 15 historical all-target
development. На 42 clean dev accuracy не является положительным предиктором
валидности: accuracy vs L3+ — Spearman −0.04 (p=0.805), Pearson −0.18
(p=0.255); accuracy vs L4+ — Spearman −0.27 (p=0.084), Pearson −0.573
(p=7.4e-5). С добавлением clean TEST (n=57) связь слабее: L4+ Spearman −0.137
(p=0.309), Pearson −0.226 (p=0.091); только primary-строки (n=52):
Spearman −0.085 (p=0.549), Pearson −0.185 (p=0.188). Строки не независимы
(общие датасеты/окна/модели), p-значения описательные; честный вывод — не
«закон отрицательной корреляции», а отсутствие положительной связи: высокая
accuracy не гарантирует локально валидные карточки.

## 3. Карта доказательств

- **Протоколы и отчёты:** `artifacts/confirmatory_*_2026_12_*/report.json`
  (13 завершённых + 1 aborted для ProximalPhalanxTW, включая внешние MIT-BIH, Apnea-ECG и UCI 287 negative); протоколы
  `artifacts/confirmatory_*_protocol_*.md`, erratum-файлы
  `artifacts/confirmatory_*_erratum_*.md`; сводные отчёты
  `artifacts/confirmatory_*_test_ru.md` → docs-версии
  [confirmatory docs](confirmatory_mpag_test_ru.md) (и аналогичные файлы).
- **Реестр сожжённых TEST:** [artifacts/burned_tests.md](../../artifacts/burned_tests.md)
  (15 уникальных строк) и [test_usage_audit_2026_12_22.md](../../artifacts/test_usage_audit_2026_12_22.md).
- **Роли, состояние, заявления, источники:** [.research/ROLES.md](../../.research/ROLES.md),
  [STATE.md](../../.research/STATE.md), [CLAIMS.md](../../.research/CLAIMS.md),
  [SOURCES.md](../../.research/SOURCES.md).
- **Ledger и lock:** [ledger.json](../../artifacts/harness_squared_2026_12_22/ledger.json)
  (4 verified_confirmatory, 7 negative, 1 aborted, 7 exploratory, 3 assumptions;
  всего 13 записей) и [config_locked.json](../../.research/config_locked.json)
  + [config_locked.sha256](../../.research/config_locked.sha256).
- **Ревью:** [.research/reviews/](../../.research/reviews/README.md) —
  `review_mtw_positive_2026_12_22.md` (CONDITIONAL PASS), `review_mtw_corrections_2026_12_22.md`,
  `review_flood_positive_2026_12_22.md` (PASS), `review_flood3_positive_2026_12_22.md` (PASS),
  `final_consistency_review_2026_12_23.md`.
- **Тексты:** [paper_draft_en.md](paper_draft_en.md),
  [manuscript_reliability_audit_ru.md](manuscript_reliability_audit_ru.md) и
  [PDF](manuscript_reliability_audit_ru.pdf),
  [practitioner_guide_ru.md](practitioner_guide_ru.md),
  [clean_positive_results_en.md](clean_positive_results_en.md),
  [audit_benchmark_ru.md](audit_benchmark_ru.md).
- **Audit benchmark:** [report.json](../../artifacts/audit_benchmark_2026_12_19/report.json)
  и `scripts/build_audit_benchmark_report.py`.

## 3.1. Gate-blind prospective triage audit (TRAIN-only, 24 Dec 2026)

Проведён `artifacts/prospective_triage_audit_2026_12_24/` (TRAIN-only, сохранённые артефакты, без TEST): primary circularity Δ H4−PV4 на 42 блоках LOSO = −0.003 (CI пересекает 0; L4+ Δ +0.089 (secondary, post-hoc)); LODO не находит жизнеспособной gate-blind политики (PV4 1/7 датасетов; лучший V2_logistic_L4 3/7, порог ≥6/8); split-CRC α=.20 нарушает exchangeability/vacuity; class-conditional gap велик, Mondrian вакуумен. Это отрицательный/условный audit-результат, который усиливает evaluation-protocol вклад и не открывает TEST. Дополнительно `artifacts/presearch_triage_audit_2026_12_24/`: все 6 G0 pre-search scores не проходят правило (LODO 0/8 датасетов; лучший dev mean L3 0.522/0.549 vs PV4 0.681/0.667; call cut 0.9–18.0%); `artifacts/confidence_tier_audit_2026_12_24/`: `MEASUREMENT_CAUTION_NOT_A_METHOD`.

## 4. Статус гейтов и проверки

| Гейт | Статус | Доказательство |
|---|---|---|
| Director | Текущий приоритет — сохранить честные доказательства и выбрать ветку «новые внешние данные/идея» или «финализация»; решение о подаче — только у человека Sponsor | `.research/ROLES.md`, `STATE.md` |
| Scientist plan | Протоколы/критерии заморожены; новых TEST-кандидатов сейчас нет; гипотезы и negative results зафиксированы | `.research/CLAIMS.md`, protocols |
| Data Steward lock | `config_locked.json` + SHA-256 проверены; 15 строк burn-реестра; unburned-проверка выполнена | `.research/config_locked.*`, `artifacts/burned_tests.md` |
| Engineer run | Все confirmatory runners закоммичены; активного запуска нет | `scripts/run_confirmatory_*`, отчёты |
| Evaluator verify | Audit benchmark пересобран: 82 строки; отчёты и negative table сохранены | `artifacts/audit_benchmark_2026_12_19/report.json` |
| Reviewer | Вердикты PASS/CONDITIONAL и финальный consistency review применены | `.research/reviews/` |
| Librarian | STATE/CLAIMS/SOURCES/burn-реестр синхронизированы | `.research/*.md`, `burned_tests.md` |
| Hookkeeper | `harness_squared.py validate` — OK; `pytest -q` — **643 passed**; ссылки — 0 битых | см. ниже |

Команды воспроизведения/проверки (из корня репозитория, в `.venv`):

```bash
.venv/bin/python -m pytest -q
# -> 643 passed, 21 warnings

python scripts/harness_squared.py validate \
  --ledger artifacts/harness_squared_2026_12_22/ledger.json
# -> {"ok": true, "issues": []}

# read-only проверка относительных markdown-ссылок в docs/**/*.md
# -> 1042 проверено, 0 битых (включая этот файл)
```

## 5. Открытые решения — только для Sponsor/Author

1. **Submission target:** журнал/конференция/препринт/arXiv или внутренний
   отчёт; выбрать формат, venue, дедлайн и требования к оформлению.
2. **Авторство и подпись:** состав и порядок авторов, corresponding author,
   аффилиации, CRediT, подпись под cover letter/author agreement.
3. **Финансирование:** гранты, фонды, conflict of interest, data availability,
   благодарности и формулировки о поддержке.
4. **Внешняя коммуникация:** письма редакторам/соавторам, публикация
   репозитория/препринта, посты и выступления.

Агенты не могут принимать эти решения или исполнять их; любые действия
Sponsor/Author выполняет лично после явного одобрения.

## 6. Оставшиеся ограничения и блокеры

- **Датасеты исчерпаны:** доступные классические unburned aeon-датасеты
  исчерпаны (screens 1–8; 108 «неучтённых» ключей `tsc_zenodo`); оставшиеся
  ключи слабые, multivariate C>12, огромные или уже использованные. Нового
  пригодного clean-кандидата сейчас нет.
- **Pre-verification не заменяет H4/SC6:** PV4 дал 12/42 блоков (12/21 eligible),
  на MTW dev 84/90, но на Asphalt TEST — только 60.0%; v2: ни одна политика не
  превзошла H4/SC6, лучшая V2_rankavg_mean — 12/24 dev pass против 9/24, но не
  42-block eligible pass (12/21). PV4/v2 остаются exploratory.
- **Не хватает доказательств:** selectivity на уровне L4+, человеческой оценки
  (human eval), официальных TS-CF baseline (Native Guide, DiscoX, CoMTE,
  FastPACE) на равном бюджете. Сравнения с прокси (NG/SHAP/LIME) имеют неравные
  фактические вызовы модели; SOTA-заявления не поддерживаются. `random_geometry_matched`
  дал 65/180 L4+ против 63/180 у legacy-BEACON — вклад идёт от audit-пайплайна,
  а не от margin-ранжирования.
- **Оговорки серии:** post-hoc выбор датасета/модели/политики на TRAIN; малое n
  (60, 128, 80, 80) и широкие Wilson CI; перекрытие семейств (bone-age;
  FloodModeling1/3 — sibling); дисбаланс классов и обогащение top-25%;
  gate-conditioned composite selection для H4/SC6; «leak-free» означает
  отсутствие утечки TEST-меток и подгонки под TEST, а не prospective triage;
  `W` — композит гейтов, а не калиброванная вероятность; формальных
  selective-risk гарантий (conformal/exchangeability) нет; внешняя репликация —
  0/24; p-значения в benchmark описательные, строки не независимы.

## 7. Рекомендуемые следующие шаги (после решения Sponsor)

Вариант **A — новые внешние данные/идея.** Взять независимый домен/семейство
вне текущего пула aeon или новый механизм, проверить unburned-статус и
test-usage audit, заморозить протокол/критерии до открытия TEST, провести
ревью и один TEST с обязательным burn. Не переиспользовать сожжённые TEST и не
тюнить пороги на них.

Вариант **B — финализация пакета.** Sponsor выбирает submission target,
утверждает авторство/финансирование/подписи; затем финальный аудит claims,
синхронизация EN/RU версий и PDF, финальный прогон `pytest`, `harness_squared.py
validate` и проверки ссылок; подачу и внешнюю коммуникацию выполняет только
человек Sponsor/Author. До этого пакет остаётся в состоянии готовности к
передаче, а не к автоматической отправке.

## 7.1. Внешний MIT-BIH one-shot TEST (25 Dec 2026)

Протокол `artifacts/external_mitbih_protocol_2026_12_25/protocol.md` (Amendment 1: MLII by name; заморожен и закоммичен до TEST), TRAIN-only policy fit на DS1, единственный DS2 TEST открыт и сожжён (строка в `artifacts/burned_tests.md`): **FAIL** — criterion 1 L3+ 9/80 = 11.25% (p=0.987), criterion 2 selective 5/20 = 25.0%; issued 77, L4+ 0, L5+ 0; отчёт `artifacts/external_mitbih_2026_12_25/test_report.json`. Без тюнинга/повторов.

## 7.2. Внешний Apnea-ECG one-shot TEST (25 Dec 2026)

Протокол `artifacts/external_apnea_protocol_2026_12_25/PROTOCOL_DRAFT.md` (FROZEN; T=1500@25 Hz, min_mask_fraction=0.10, pre_edit_saliency, split 20/15), TRAIN-only preflight (val acc 0.530, val L3+ 24/171=14.0%), единственный TEST открыт и сожжён: **FAIL** — criterion 1 L3+ 7/60 = 11.67% (p=0.969), criterion 2 selective 3/15 = 20.0%; issued 50, L4+ 3, L5+ 2; `artifacts/external_apnea_2026_12_25/test_report.json`. Без тюнинга/повторов.

## 7.3. Внешний UCI 287 one-shot TEST (25 Dec 2026)

Протокол `artifacts/external_uci287_2026_12_26/protocol.md` (SHA b39daf0d; T=80 val-selected config, subject split; TEST {11,14,15}) открыт и сожжён: **FAIL** — criterion 1 L3+ 42/200 = 21.0% (p=0.389), criterion 2 selective 20/50 = 40.0%; issued 131/200, L4+ 36, L5+ 7; val L3+ 32%→21% TEST; `artifacts/external_uci287_2026_12_26/test_report.json`. Без тюнинга/повторов.

## 7.4. PTB-XL fold-10 pooled-transport v2 TEST (25 Dec 2026) — PARTIAL POSITIVE

Новый гейт pooled transport m=8/k=4 (fold-9-selected, disclosure) проверен одним one-shot TEST на PTB-XL fold 10 (beat-level T=80): **criterion 1 MET** — L3+^pool 105/200 = 52.5% (p=2.29e-24); criterion 2 FAIL — 3/50 = 6.0% (дефект скоринга политики: unissued −1.0 выше отрицательных issued-логитов). Issued 153/200, pooled transport 120/153, specificity 138/153. Fold 10 сожжён; `artifacts/external_ptbxl_fold10_pool_2026_12_26/test_report.json`.

## 7.5. CinC 2017 pooled-transport v2 TEST (25 Dec 2026) — PARTIAL POSITIVE (репликация)

CinC 2017 (Normal vs AF, record split 0-57/58-69/70-79/TEST 80-99, T=80, ET current12, pooled m=8/k=4, fixed margin policy), один TEST: **criterion 1 MET** — L3+^pool 103/200 = 51.5% (p=4.35e-23); criterion 2 33/50 = 66.0% (fail); issued 173/200, transport 132/173, spec 144/173. TEST сожжён; `artifacts/external_cinc2017_2026_12_26/test_report.json`. Вместе с PTB-XL fold 10 — два внешних PARTIAL positive по criterion 1.

## 8. Обновление после Dreamer v2 / Idea Analyst v2 (24–25 Dec 2026)

После трёх отрицательных TRAIN-only аудитов Dreamer v2 предложил GT-BEACON
(синтетический интервал-инъекционный бенчмарк), occlusion-necessity и m-of-k
donor certification. Idea Analyst v2 рекомендовал **остановить эксперименты и
финализировать текущий evaluation-protocol/audit-пакет**: GT-BEACON не готов к
реализации (`explainer.py` не имеет gate-blind селектора цели, выбор маски
работо-гейт-обусловлен; синтетические GT XAI-бенчмарки уже существуют —
XTSC-Bench, xaitimesynth, TimePNS), пороги H1/H2 произвольны, а occlusion и
m-of-k не дают нового независимого сигнала. GT-BEACON и внешние кандидаты
(MIT-BIH, CinC 2017 AF, Apnea-ECG из `.research/EXTERNAL_DATA_SCOUT.md`)
паркуются как future work. Рекомендация Analyst v2 поддержана координатором;
окончательное решение по submission/авторству/финансированию — за Sponsor.

## 9. Итоговая Q1-позиция и границы (25 Dec 2026)

- **Что есть:** v1 протокол + clean one-shot серия (4 positive / 9 negative / 1 aborted), три TRAIN-only аудита, корпус отрицательных результатов (GT-BEACON BENCH_UNUSABLE, CC-CARD Phase 0 KILL, PTB-XL record-level, UCI313/HAPT blocked), **новая версия гейта pooled-transport v2 (m=8/k=4)** и **два внешних PARTIAL positive по criterion 1**: PTB-XL fold 10 (L3+^pool 105/200 = 52.5%, p=2.29e-24) и CinC 2017 (103/200 = 51.5%, p=4.35e-23). Оба TEST сожжены; без тюнинга.
- **Чего нет:** criterion 2 (selective ≥80% @25%) на свежем независимом домене; v2 выбран на fold 9/val (disclosure); внешние домены — ECG-семейства; HAPT — same-cohort UCI HAR (parked); новых независимых unburned данных нет.
- **Q1-рукопись:** `docs/beacon_2026/paper_q1_v2_en.md` (~4,994 слова) — Reviewer PASS-WITH-MINOR, правки внесены; `paper_q1_v2_review_2026_12_25.md`.
- **Состояние:** `pytest -q` — 858 passed; `harness_squared.py validate` — ok; все TEST сожжены и в `artifacts/burned_tests.md`; рабочее дерево чистое.
- **Следующий шаг:** решение Sponsor о submission/authoring/funding; для закрытия criterion 2 нужен новый независимый внешний корпус (не same-family), который можно прогнать по готовому pooled-v2 + margin-протоколу.
