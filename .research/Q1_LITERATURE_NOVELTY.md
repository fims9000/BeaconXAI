# Q1 literature & novelty audit — `docs/beacon_2026/paper_q1_v2_en.md`

Проверка: 26.12.2026; метаданные — arXiv API, Crossref, PMLR/Springer/NeurIPS. Внешние работы читал по абстрактам/HTML (не полный текст), рукопись — целиком. Не искал: Scopus/WoS, неанглоязычное. V=метаданные сверены; P=частично.

## 1. Ближайшие работы

| Источник | Механизм | Отличие от нашей | Ст. |
|---|---|---|---|
| Paes, Wei, Calmon. Selective Explanations. NeurIPS 2024, DOI 10.52202/079017-1765; arXiv:2405.19562 | выбор атрибуций при заданном покрытии | атрибуции, не CF-карты; нет гейтов, one-shot TEST, selective precision | V |
| Stradiotti, Pesenti, Teso, Davis. LtX/REX. LNCS 2026:188–204, DOI 10.1007/978-3-032-37657-2_11; arXiv:2507.12900 | отказ от плохих объяснений post hoc | атрибуции; реджектор, не правила-гейты; нет transport/specificity/noise, критерия 2 | V |
| Santos et al. TSCFEval. CCIS 2026:98–120, DOI 10.1007/978-3-032-45470-6_5 | модельно-агностичная оценка CF TS (10+ метрик, robustness) | оценка сгенерированных CF; нет донор-изоляции, транспорта, обжига TEST, селекции | V |
| Li, Bahri, Filali Boubrahimi, Hamdi. Bake-Off. ML 115(5):114 (2026), DOI 10.1007/s10994-026-07056-4 | 16 методов × 20 наборов; validity/proximity/sparsity/plausibility | in-distribution; нет held-out transport, селекции | V |
| Chukwu et al. arXiv:2512.14559 (2025) | шумовая устойчивость CF TS (ECG200), позиция | показывает хрупкость; нет гейтов, уровней, specificity | V |
| Löfström, Hjort, Löfström. Guarded Explanations. PMLR 329:422–438 (2026) | conformal-подобный guard отсеивает кандидаты до выпуска | ближайшее к «не выдавать при провале guard»: фактические правила, табличные/синтетика, без гарантии и TS | V |
| Bilkhoo et al. CONFEX. arXiv:2510.19754 (2025) | conformal + MILP для CF с гарантиями | гарантии требуют exchangeability; табличные; политики выпуска нет | V |
| Xu, Guo, Wei. Selective Conformal Risk Control. arXiv:2512.12844 (2025) | селекция + CRC на принятом подмножестве | метод с гарантиями; наш аудит — отрицательный пример | V |
| Jiang et al. Interval Abstractions. AIJ 336:104218 (2024), DOI 10.1016/j.artint.2024.104218 | Δ-robustness: сертификаты при изменениях модели | теория, которой нам не хватает; другая ось (параметры модели) | V |
| Kostrzewa, Zięba. Robust to Which Model Change? arXiv:2609.30918 (2026) | единый протокол: CF против 8 семейств изменений модели | ближайший протокол-бенчмарк; табличные, ось model change, нет селекции | V |
| Shabani Nia, Karkehabadi. Measurable Does Not Imply Transportable. arXiv:2611.25692 (2026) | проспективный аудит транспорта объяснений | не CF, не гейты; рамка проспективного аудита | P |

## 2. Что уже известно
Оценочные фреймворки и бейкоффы CF TS существуют (Kan, Li, TSCFEval); шумовая хрупкость CF TS показана (Chukwu); селективные/отвергающие объяснения — отдельная линия (Paes, Stradiotti, Löfström, Yapicioglu); conformal-гарантии для CF и их провал вне exchangeability известны (Angelopoulos, Barber, CONFEX) — наш аудит §4.2 эмпирический экземпляр, не теорема; протокол устойчивости (Kostrzewa) и проспективный аудит транспорта (Shabani Nia) уже есть в других постановках.

## 3. Пробел, дефициты, что НЕ новизна
Пробел (в просмотренном корпусе не нашёл; «впервые» не утверждаю): связка «донор-изолированная интервальная карта + каскад гейтов (held-out транспорт доноров, specificity против случайных интервалов, seam/range, шум, задержка) + уровни L0–L5 + replay + реестр обожжённых TEST + два ко-первичных критерия» для TS-классификаторов вместе с отрицательными аудитами селективного выпуска.
НЕ новизна: донорская замена (Native Guide), шумовая оценка, specificity-контроли (sanity-check), selective explanations, CRC, conformal-CF, бенчмарк-фреймворк, протокол устойчивости, проспективный аудит, ансамбль/TTA/SHAP/occlusion.

Q1-соответствие: **маргинальное; benchmark/audit, не methods-статья.** Достаточно: one-shot дисциплина, отрицательный ряд, два критерий-1 позитива. Не хватает: (а) теории — определение транспортной валидности как свойства донорской популяции, выборочное распределение, размер/мощность теста, связь specificity ≤0.10 с ошибкой I рода; (б) базовых методов — Native Guide/CoMTE/SETS/TSEvo/Glacier/Multi-SpaCE под теми же гейтами при равном бюджете вызовов, метрики TSCFEval; (в) критерия 2 — селективный выпуск нигде не подтверждён (PTB-XL — ошибка скоринга, CinC 66% — отрицательный результат); (г) независимости — гейт выбран на fold 9, оба теста ЭКГ семейства PhysioNet, общая линия разработки, кластеризация пациентов не в первичном анализе; (д) внешней pre-registration с временной меткой и не-ЭКГ области; (е) артефакта: сплиты, хэши, реестр обжига, replay-код.

## 4. Сверка 17 ссылок с утверждениями
Ошибки:
- №3 Ates: arXiv:2102.09486 — это Komatsu, «Zeta functions of periodic graphs derived from quantum walk». Верно: arXiv:2008.10781; ICAPAI 2021:1–8, DOI 10.1109/ICAPAI49758.2021.9462056. **BROKEN**.
- №6 Bento: авторы неверны; фактические — Bento, Saleiro, Cruz, Figueiredo, Bizarro (Ribeiro, M. отсутствует). **PARTIAL**.
- №10 Kan: «Kan, S.» → Kan, Z. (Ziwen Kan, Shahbaz Rezaei, Xin Liu); только arXiv. **PARTIAL**.
- №16 Stradiotti: Pesenti, D. (Dario), не E.; arXiv:2507.12900v3; LNCS 2026:188–204, DOI 10.1007/978-3-032-37657-2_11. Суть утверждения верна, но это атрибуции/предикторы, не CF-гейты. **PARTIAL**.
- №17 Traub: «Traub, L.» → Traub, J.; NeurIPS 2024:2323–2347, DOI 10.52202/079017-0076. **PARTIAL**.

Верно (V): №1 ICLR 2024; №2 AoAS 19(2):1641–1662; №4 DMKD 38(6):3347–3371; №5 AoS 51(2):816–845; №7 ICCBR:32–47, arXiv:2009.13211; №8 NeurIPS 2017; №9 ML 113:3073–3110; №11 Li, P. = Peiyu Li, ML 115(5):114; №12, №15 без DOI ок; №13 DMLR 1(17):1–58; №14 DMKD 40(5):69, DOI верен.

Утверждения: фраза §1, что бенчмарки «не выполняют… noise checks», **PARTIAL** — TSCFEval (не цитирован) включает Robustness, Chukwu делает шумовой анализ → сузить до «не выполняют донор-изолированный транспорт, специфичность и анализ селективного выпуска». Добавить Paes 2024, TSCFEval 2026, Chukwu 2025, Kostrzewa 2026, Löfström 2026 с фразой о дельте.

## 5. Заголовки
1. **Pooled-Transport Verification of Counterfactual Interval Cards for Time-Series Classifiers: Two Burned One-Shot ECG Tests and an Unresolved Selective-Issuance Criterion** (лучший).
2. Verification Gates for Counterfactual Interval Cards: A One-Shot Audit Protocol for Time-Series Classifiers, with Negative and Partial Results.
3. When Counterfactual Interval Cards Survive Verification: Gate-Conditioned Circularity, Failed Conformal Risk Control, and a Relaxed Pooled Gate on ECG Windows.
4. From Flip to Verified Card: An Audit Protocol for Counterfactual Explanations of Time-Series Classifiers.
5. Donor-Isolated Verification of Counterfactual Interval Cards: One-Shot Audits, a Pooled Gate v2, and Open Selective Issuance.

Позиционирование: мы даём протокол верификации и полный аудит one-shot испытаний: критерий 1 достижим на ЭКГ-окнах под ослабленным пулинговым гейтом, но селективный выпуск (80%/25%) не подтверждён и гейт-слепыми политиками не обеспечивается.
Отклонить: «A New Benchmark for Reliable Counterfactual Explanations», «Certified/Guaranteed Selective Explanations», «First Verification Protocol for TS Counterfactuals», «Robust Counterfactual Explanations via Pooled Transport», «Solved: selective issuance».

## 6. Следующий шаг
1) Исправить №3, №6, №10, №16, №17; сузить фразу про бенчмарки; добавить 4–5 ближайших с дельтой. 2) Сменить заголовок на №1, убрать «External Criterion-1 Positive». 3) Решение координатора: (A) переупаковать как benchmark/audit для DMKD/MLJ с релизом артефакта, теорией и внешней pre-registration на не-ЭКГ домене; либо (B) подтверждающий тест селективного выпуска по §7.
