# Распределённый аудит исполняемых карточек (18 Dec 2026)

Первый шаг от трёх показательных карточек к измеримой метрике аудита.
Использованы только официальные TRAIN-массивы, официальный TEST не читался.

- Протокол: [counterfactual_card_audit_protocol_2026-12-18.md](../../artifacts/counterfactual_card_audit_protocol_2026-12-18.md)
- Результаты: [report.json](../../artifacts/counterfactual_card_audit_2026_12_18/report.json),
  [summary.csv](../../artifacts/counterfactual_card_audit_2026_12_18/summary.csv)
- Скрипт: [run_counterfactual_card_audit.py](../../scripts/run_counterfactual_card_audit.py)
- Тесты: [test_counterfactual_card_audit.py](../../tests/test_counterfactual_card_audit.py)

## Что считалось

Три набора (`Cricket`, `JapaneseVowels_eq`, `ElectricDevices`), пять
стратифицированных 70/30 split'ов TRAIN, по 12 валидационных объектов на
split (первый пример каждого истинного класса, затем добор по позиции).
Для каждого объекта запрашивалась пара `A→B`, где `B` — вторая по
вероятности предсказанная альтернатива. Модель — ExtraTrees на `current12`.
Всего 60 пар на набор, **180 пар**.

Для каждой пары искалась маска 1–3 бинов из 175 кандидатов (10 бинов, все
каналы, taper 2, лимит 35 %, TRAIN-доноры: 2 рабочих + 2 held-out). Если
маска не найдена — `refusal`. Иначе проверялись: held-out transport,
specificity (доноры **всех** других классов и 10 случайных масок того же
размера), минимальность, seam/range по TRAIN q99, шум 0.1σ (5 seed'ов,
стабильность ≥0.8) и задержка 10 % (отдельно). `strong_verified` требует
transport, minimality, specificity, seam/range и noise; задержка в него не
входит и отчитывается отдельно.

## Результаты

| Набор | Пар | Покрытие | Refusal | Transport failed | Non-specific | Seam inadmissible | Noise unstable | Strong verified |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cricket | 60 | 0.750 | 15 | 22 | 9 | 13 | 1 | 0 |
| JapaneseVowels_eq | 60 | 0.250 | 45 | 5 | 7 | 3 | 0 | 0 |
| ElectricDevices | 60 | 0.467 | 32 | 15 | 9 | 0 | 2 | 2 |
| **Всего** | **180** | **0.489** | **92** | **42** | **25** | **16** | **3** | **2** |

Дополнительные доли:

| Показатель | Значение |
|---|---:|
| `strong_rate_all` | **0.011** (2/180) |
| `strong_rate_issued` | **0.023** (2/88) |
| transport среди выданных | 0.523 |
| specificity среди выданных | 0.489 |
| minimality среди выданных | 1.000 (после prune) |
| seam/range PASS среди выданных | **0.261** |
| noise stable среди выданных | **0.307** |
| delay PASS среди выданных | **0.057** |
| wrong-class donor переключает (среди выданных) | 0.420 |
| random mask переключает (среди выданных) | 0.227 |
| среднее число оценок модели на пару | 226.5 (276.6 среди выданных) |

Две `strong_verified` карточки обе на `ElectricDevices`:

- seed `20261220`, validation position 4, `0→3`, маска `[9]`, seam ratio 0.488, noise 4/5, delay FAIL;
- seed `20261222`, validation position 442, `5→3`, маска `[0,5]`, seam ratio 0.041, noise 5/5, delay FAIL.

## Что это значит

1. **Аудит работает как система статусов**, но текущий протокол выбора маски
   дал мало сильных карточек: 1.1% от всех пар и 2.3% от выданных.
2. **Главные ограничители:**
   - отказы: 51% пар (особенно JapaneseVowels_eq — 75%);
   - transport среди выданных всего 52%;
   - specificity: 42% выданных имеют wrong-class flip, 23% — random-mask flip;
   - seam/range: только 26% выданных проходят (на Cricket 4.4%);
   - noise: 31% выданных стабильны;
   - delay: 5.7% выданных (маска не переносится при сдвиге).
3. **Где можно улучшать измеримо** (базовые числа для сравнения):
   - выбирать среди успешных масок не первую по размеру, а лучшую по
     specificity/seam/noise/margin — это должно поднять `strong_rate_issued`
     без изменения покрытия;
   - включить seam q99 и specificity-контроль в ранжирование кандидатов;
   - расширить пространство кандидатов/выравнивание границ для снижения
     отказов и seam-провалов;
   - проверить улучшенную модель (`catch24:ExtraTrees` на ElectricDevices) и
     сравнить распределение статусов с `current12`;
   - добавить выровненный по сдвигу delay-контроль вместо только неизменной
     маски.
4. Пока это **exploratory baseline**: 180 пар на трёх наборах, один модель
   `current12:ExtraTrees`; официальный TEST не читался, подтверждающих
   выводов нет.

## Воспроизведение

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -u scripts/run_counterfactual_card_audit.py \
  --out artifacts/counterfactual_card_audit_2026_12_18 \
  --aeon-cache /tmp/opencode/aeon_cache
```
