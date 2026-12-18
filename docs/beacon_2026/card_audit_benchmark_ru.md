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
стабильность ≥0.8) и задержка 10 % (отдельно). Требуется `strong_except_delay`: issued, transport, minimality, specificity,
seam/range и noise. Задержка в него **не входит** и отчитывается отдельно;
`strong_with_delay` дополнительно требует неизменную маску после сдвига
10 % (см. ниже). Все доли приведены с указанием знаменателя.

## Результаты

Воронка по упорядоченным гейтам (pass / fail / skip; skip — не дошли до
гейта из-за отказа или предыдущего fail):

| Гейт | Pass | Fail | Skip | Знаменатель |
|---|---:|---:|---:|---:|
| Issued | 88 | 92 | 0 | 180 |
| Transport | 46 | 42 | 92 | 88 issued |
| Minimality | 46 | 0 | 134 | 46 transport-pass |
| Specificity | 21 | 25 | 134 | 46 transport-pass & minimal |
| Seam/range | 5 | 16 | 159 | 21 specificity-pass |
| Noise | 2 | 3 | 175 | 5 seam-pass |

Итоговые метрики (это не гейты воронки, знаменатель 180):
`strong_except_delay` = **2/180** (fail 178, skip 0);
`strong_with_delay` = **0/180**. `strong_with_delay` требует также
неизменную маску после сдвига 10%.

Итоговые статусы (сумма = 180): `refusal` 92, `transport_failed` 42,
`non_specific` 25, `seam_inadmissible` 16, `noise_unstable` 3,
`strong_except_delay` 2. По наборам:

| Набор | Пар | Issued | Refusal | Transport failed | Non-specific | Seam inadmissible | Noise unstable | `strong_except_delay` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Cricket | 60 | 45 | 15 | 22 | 9 | 13 | 1 | 0 |
| JapaneseVowels_eq | 60 | 15 | 45 | 5 | 7 | 3 | 0 | 0 |
| ElectricDevices | 60 | 28 | 32 | 15 | 9 | 0 | 2 | 2 |
| **Всего** | **180** | **88** | **92** | **42** | **25** | **16** | **3** | **2** |

Сырые доли (с явными знаменателями):

| Показатель | Значение |
|---|---:|
| `strong_except_delay` / все пары | **0,011** (2/180) |
| `strong_except_delay` / issued | **0,023** (2/88) |
| `strong_with_delay` / все пары | **0,000** (0/180) |
| transport PASS / issued | 46/88 = 0,523 |
| specificity PASS / issued | 43/88 = 0,489 |
| specificity PASS / transport-pass & minimal | 21/46 = 0,457 |
| minimality / issued | 1,000 (после prune) |
| seam/range PASS / issued | 23/88 = 0,261 |
| seam/range PASS / specificity-pass | 5/21 = 0,238 |
| noise stable / issued | 27/88 = 0,307 |
| noise stable / seam-pass | 2/5 = 0,400 |
| delay PASS / issued | 5/88 = 0,057 |
| wrong-class donor переключает / issued | 37/88 = 0,420 |
| random mask переключает / issued | 20/88 = 0,227 |
| среднее число оценок модели на пару | 226,5 |

Две карточки `strong_except_delay` обе на `ElectricDevices`:

- seed `20261220`, validation position 4, `0→3`, маска `[9]`, seam ratio 0,488, noise 4/5, delay FAIL;
- seed `20261222`, validation position 442, `5→3`, маска `[0,5]`, seam ratio 0,041, noise 5/5, delay FAIL.

Обе не проходят `strong_with_delay` (0/180). Валидатор
[validate_report.py](../../scripts/validate_report.py) проверяет инварианты
сумм, статусов, воронки и вложенности `strong_with_delay ⊆ strong_except_delay ⊆ issued`.

## Что это значит

1. **Аудит работает как система статусов**, но текущий протокол выбора маски
   дал мало сильных карточек: 2/180 от всех пар и 2/88 от выданных при
   требовании без delay; при требовании неизменной маски после сдвига —
   0/180.
2. **Главные ограничители (по воронке):**
   - отказы: 92/180 (51,1%), особенно JapaneseVowels_eq — 45/60;
   - transport: 46/88 выданных;
   - specificity: 21/46 прошедших transport&minimal;
   - seam/range: 5/21 прошедших specificity;
   - noise: 2/5 прошедших seam;
   - delay=unchanged: 0/2 strong_except_delay; но equivariant-режим см.
     [абляцию](card_audit_ablation_ru.md).
3. **Где можно улучшать измеримо** (базовые числа для сравнения):
   - выбирать среди успешных масок не первую по размеру, а лучшую по
     specificity/seam/noise/margin — это поднимает `strong_except_delay_rate`
     без изменения покрытия (см. абляцию: 2/60 -> 3/60, oracle 4/60);
   - включить seam q99 и specificity-контроль в ранжирование кандидатов;
   - расширить пространство кандидатов/выравнивание границ для снижения
     отказов и seam-провалов;
   - проверить улучшенную модель (`catch24:ExtraTrees` на ElectricDevices) и
     сравнить распределение статусов с `current12`;
   - докладывать delay в трёх режимах (неизменная маска / маска+сигнал
     сдвинуты / пересчёт на сдвинутом сигнале).
4. Пока это **exploratory baseline**: 180 пар на трёх наборах, один модель
   `current12:ExtraTrees`; официальный TEST не читался, подтверждающих
   выводов нет.

## Следующий шаг: абляция селектора и oracle

На `ElectricDevices` выполнена абляция `first_fit` vs `ranked` (только
рабочие доноры, раздельные seed'ы контролов) vs oracle по всем 175 маскам,
а также три delay-режима:
[card_audit_ablation_ru.md](card_audit_ablation_ru.md). Кратко: `first_fit`
2/60 strong_except_delay, `ranked` 3/60, oracle 4/60; `strong_with_delay`
0/60 у селекторов и 1/60 у oracle. При совместном сдвиге сигнала и маски
переключение сохраняется в 50–57% против 4–11% у неподвижной маски; пересчёт
`first_fit` на сдвинутом сигнале — 32,1% в обоих режимах.

## Воспроизведение

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
python -u scripts/run_counterfactual_card_audit.py \
  --out artifacts/counterfactual_card_audit_2026_12_18 \
  --aeon-cache /tmp/opencode/aeon_cache
```
