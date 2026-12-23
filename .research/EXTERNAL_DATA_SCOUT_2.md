# External data scout 2: UCI / OpenML / MONSTER (2026-12-23)

Read-only metadata/API scout; no arrays loaded, no TEST opened, only this file created. Дата проверки: 2026-12-23. Статусы: VERIFIED — страница/API проверены; PARTIAL — только метаданные, счётчики не пересчитаны; BLOCKED — лицензия/критерии.

## (1) Матрица источников

| Кандидат | Источник / DOI, доступ | Лицензия | Домен; n_train/n_test; T; классы | Univariate? repo grep | BEACON-осуществимость; сигнал (по описанию) | Статус |
|---|---|---|---|---|---|---|
| **UCI Chest-Mounted Accelerometer (id 287)** | https://archive.ics.uci.edu/dataset/287/activity+recognition+from+single+chest+mounted+accelerometer ; DOI 10.24432/C56P5J ; UCI zip, без регистрации | CC BY 4.0 (страница UCI) | 15 участников, 7 активностей, 52 Гц; официального split нет (n_train/n_test n/a); сырые 15 CSV; окно можно задать, напр. T=104 (2 с) или 260 (5 с); 7 классов → подмножество 2–6 (напр. ходьба vs стояние) | Да; 0 совпадений в repo (whole-name/DOI grep) | Хорошая: короткое окно, 15 субъектов для subject-disjoint split, ≥5/class вероятно (не проверено); сигнал вероятно сильный/локальный (походка, лестница, поза) | **PARTIAL** |
| **UCI sEMG Basic Hand Movements (id 313)** | https://archive.ics.uci.edu/dataset/313/semg+for+basic+hand+movements ; DOI 10.24432/C5TK53 | CC BY 4.0 | 6 хватов; 2 канала; DB1: 5 субъектов ×6×30=900 проб T=3000 (6 с@500 Гц), DB2: 1 субъект ×6×100×3=1800 проб T=2500 (UCI JSON: 3000×2500; вторичные источники 2700); split нет; окно 300–600; 6 классов | 2 канала → производный 1 канал; 0 точных совпадений; семейство SemgHand* есть в repo | Средняя: короткие окна возможны, 6 классов; но DB1 всего 5 субъектов → тонкий subject-split/донор-пул; сигнал вероятно сильный/локальный (EMG-всплески) | **PARTIAL** |
| **MONSTER InsectSound** | https://huggingface.co/datasets/monster-monash/InsectSound ; arXiv 2502.15122 ; HF public; aeon `monster` loader требует `huggingface_hub` (не установлен) | Конфликт: frontmatter `other`, таблица «Public Domain»; не подтверждено письменно | 10 классов насекомых, 50 000 (aeon metadata 25 000/25 000, 5 фолдов); T=600; 1 канал | Да; в repo только metadata-попытки screen4/6 (не загружен, не burned) | T хороший, но 10 классов → нужен замороженный subset 2–6; random/stratified folds, риск утечки записей не проверен; сигнал вероятно сильный/локальный (аудио) | **PARTIAL / BLOCKED licence** |
| **UCI Epileptic Seizure Recognition (id 388)** | https://archive.ics.uci.edu/dataset/388/epileptic+seizure+recognition ; текущий DOI 10.24432/C5G308 (указанный в задании 10.24432/C5B88F — 404); UCI Status REJECTED/403; производное: https://www.timeseriesclassification.com/description.php?Dataset=EpilepticSeizures , Zenodo DOI 10.5281/zenodo.18956117 | UCI: лицензия не показана (403); TSML-производная CC BY 4.0 | ЭЭГ; 11 500×178 (5 классов ≈2300 каждый; бинарно 2300/9200); TSML split 80 train (40/40) / 11 420 test (19.79% seizure); T=178; 5 классов/бинарно | Да; в repo: aeon `EpilepticSeizures` TRAIN-only screen1 (ET L3 1/5; logreg L3 4/8; val 0.88/0.58), не burned, TEST не читался; UEA `Epilepsy` TEST burned 21.11.2026 (иные данные: 3-канальный HAR, но family overlap) | T короткий, TEST большой; но TRAIN=80, чанки перемешаны без subject ID (риск утечки), TRAIN-скрин слабый; как новый чистый TEST не рекомендуется | **BLOCKED (UCI) / PARTIAL** |
| **UCI HAR (id 240)** | https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones ; DOI 10.24432/C54S4K | CC BY 4.0 | 10 299×561 (6 активностей, 30 субъектов; сырые окна 128 отсчётов) | Многоканальный; **использован в repo** (`uci_har_*`, DATA_PREPARATION.md) | Не fresh, для нового TEST непригоден | **VERIFIED; excluded** |
| **MONSTER AudioMNIST-DS** | https://huggingface.co/datasets/monster-monash/AudioMNIST-DS ; arXiv 2502.15122 | MIT | 30 000; T=4000; 10 классов; 1 канал; speaker-grouped folds | Да; только упоминание в scout1 | T длинный, 10 классов → BLOCKED по критериям (AudioMNIST raw T=47 998) | **VERIFIED metadata; BLOCKED** |
| **OpenML 1DUltrasoundMuscleContractionData (41971)** | https://www.openml.org/d/41971 | CC BY-NC-SA (NC) | 21 набор, 8 добровольцев, A-scan T=3000, бинарно, univariate | 0 совпадений в repo | Licence NC — блокер; T длинный | **BLOCKED licence** |

Дополнительно проверено (отклонено): OpenML tag `time_series` содержит только 9 наборов; полный список 7472 имён OpenML + пересечение с ключами aeon не дали нового unburned univariate TSC (совпадения — JapaneseVowels, ECG5000, Libraries/PenDigits/Libras и др. — aeon/used/burned, либо табличные данные). UCI Epileptic в OpenML отсутствует. `DodgerLoopDay/Game/Weekend` (UCR/aeon, UCI-источник, T=288, univariate, 0 упоминаний в repo, не burned) отклонены: TrainSize 20/78 — слишком мало для donor-isolated split.

## (2) Что уже известно

- Короткие aeon-позитивы (MPAG/MTW, T=80) и ECG-негативы уже проверены; aeon-ключи исчерпаны (screen1–8, 108 keys), MONSTER в TEST не трогали.
- UCI HAR использован; UEA Epilepsy — burned TEST; `EpilepticSeizures` уже проходил слабый TRAIN-скрин (family overlap с UEA Epilepsy/eeg2026).
- MONSTER InsectSound/AudioMNIST — известные бенчмарки.

## (3) Честный пробел и что новизной НЕ является

Пробел: не найдено публично лицензированного unburned univariate набора с коротким T, ≤6 классами и готовым/чистым subject-disjoint TEST. UCI 287 и 313 требуют собственного окна и сплита; InsectSound — разрешения лицензии и subset классов. Новизной **не является**: использование UCI HAR, `EpilepticSeizures`/UEA Epilepsy, MONSTER-бенчмарков, табличных OpenML-наборов, а также стандартные компоненты (ансамбль, TTA, SHAP, occlusion). Создание окон/сплита — инженерия данных, не новая датасет-новизна.

## (4) Пределы обзора и неуверенности

Массивы не загружались; балансы/окна UCI 287/313 не пересчитаны. UCI 388 недоступен (403/REJECTED), DOI из задания не резолвится. Лицензия InsectSound конфликтна, fold-утечка неизвестна. OpenML проверен по API-списку/тегам, не по файлам; это не census, «впервые/никто не использовал» не утверждается.

## (5) Следующий шаг

1) TRAIN-only preflight UCI 287: participant IDs, баланс классов, неперекрывающиеся окна (2 с/5 с), заморозить subject-disjoint split и subset. 2) Preflight sEMG 313 (DB1): число субъектов/доноров. 3) InsectSound — только после письменной лицензии и frozen subset 2–6 классов. 4) `EpilepticSeizures` TEST не открывать при слабом TRAIN-скрине.
