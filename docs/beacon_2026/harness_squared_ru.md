# Harness в квадрате: как улучшать научную задачу без «правильного ответа»

Статус: рабочий подход + исполняемый скелет (`scripts/harness_squared.py`,
`artifacts/harness_squared_2026_12_22/ledger.json`). Никаких новых TEST не
открывает; только фиксирует состояние и проверяет гейты.

## 1. Главное различие: скилл ≠ луп ≠ скрипт

- **Скрипт** делает рутину: хэши, проверку burn-реестра, валидацию ledger,
  сборку отчёта, preflight, тесты. Детерминированно, без LLM-токенов и без
  «творчества». Всю повторяемую рутину нужно отдавать скрипту.
- **Скилл** — это компактная процедурная память: когда какой скрипт/гейт
  применять, какие ошибки уже были, как формулировать claim. Он читается
  прогрессивно: сначала metadata/короткий `SKILL.md`, затем reference — только
  если реально нужен. Скилл не должен тащить в контекст весь репозиторий.
- **Луп** — это оркестратор/ритм (state machine), а не хранилище знаний. Он
  двигает цикл по гейтам, запускает ограниченных субагентов, останавливается
  на ревью/заморозке/TEST и обновляет состояние на диске.

Вывод: не «дать агенту доступ ко всему», а выдать **минимальный контракт
контекста**: пути к файлам, SHA, краткие summary (≤300–500 слов), критерии
гейта. Тяжёлые данные читаются точечно скриптами; субагенты получают
изолированный контекст и пишут результат в файл.

## 2. Зачем «в квадрате»

В задачах без единственно правильного ответа (научный поиск, выбор гипотез)
нельзя просто максимизировать метрику: легко получить самообман из-за
утечки, post-hoc выбора или циркулярности. Поэтому harness проверяет не
только результат, но и **процесс получения результата**:

1. явно разделяет требования, факты, гипотезы и предположения;
2. фиксирует протокол/критерии до открытия TEST;
3. требует независимого ревью и сохраняет отрицательные результаты;
4. ведёт реестр сожжённых TEST и ledger утверждений со статусами;
5. считает улучшением не только «плюс», но и честный отказ/сужение
   неопределённости.

## 3. Цикл software factory

| Этап | Вход | Действие | Гейт/артефакт |
|---|---|---|---|
| FRAME | запрос | цель, ограничения, definition of done; требования vs предположения | `PLAN.md`, `ledger.json` (requirements/assumptions) |
| SURVEY | литература/метаданные | какие данные/идеи доступны; проверка prior TEST access | `SOURCES.md`, `test_usage_audit` |
| HYPOTHESIZE | пробел | 1–5 фальсифицируемых гипотез с метрикой и baseline | запись в ledger (`exploratory`) |
| DEV | только official TRAIN | строгий guard, кросс-фит, dev, все отрицательные результаты | feature JSON + `summary.md` |
| RED-TEAM | артефакты dev | независимый reviewer: утечки, цикличность, selection bias | `review_*.md` (PASS/CONDITIONAL/FAIL) |
| FREEZE | исправления | протокол+скрипт+модель+хэши одним коммитом до TEST | protocol SHA, clean tree |
| TEST | замороженный протокол | один запуск, сразу burn-строка | report + `burned_tests.md` |
| RETRO | report/review | обновить ledger/доки; решить следующий цикл | `validate` OK, next_steps |

## 4. Как этим пользоваться

```bash
# проверить, что ledger не врёт: файлы/хэши/burn-строки на месте
python scripts/harness_squared.py validate \
  --ledger artifacts/harness_squared_2026_12_22/ledger.json

# краткий статус: сколько verified/exploratory/negative/assumption
python scripts/harness_squared.py status \
  --ledger artifacts/harness_squared_2026_12_22/ledger.json

# шаблоны PLAN/CLAIMS/SOURCES/RUN_LOG для нового цикла
python scripts/harness_squared.py template --dir artifacts/new_cycle --goal "..."
```

Статусы утверждений в ledger:

- `assumption` — предположение/риск, evidence не требуется;
- `exploratory` — TRAIN-only исследование, evidence обязательно;
- `negative` — отрицательный результат, evidence обязательно;
- `aborted` — TEST открыт и остановлен; нужна burn-строка;
- `verified_confirmatory` — только после замороженного one-shot TEST:
  нужны dataset, protocol, report, evidence и burn-строка; хэши проверяются.

## 5. Что считаем улучшением

- Новый `verified_confirmatory` результат при замороженном протоколе и
  независимом ревью — сильнейшее улучшение.
- Уточнение/опровержение гипотезы, уменьшение цикличности, честный
  `negative`/`aborted` с сохранёнными артефактами — тоже улучшение процесса.
- Запрещено: менять критерии после TEST, использовать сожжённый TEST для
  тюнинга, скрывать отрицательные результаты, заявлять SOTA/причинность/human
  validity без доказательств.

Текущее состояние BEACON-XAI в ledger: 2 verified_confirmatory (MPAG,
MiddlePhalanxTW/H4), 2 negative (DPAG, PowerCons), 1 aborted
(ProximalPhalanxTW), 1 exploratory (PV4), 3 assumptions (W/циркулярность,
post-hoc выбор, исчерпание кандидатов).

## Роли и гейты автономного цикла

Формальные роли (Sponsor/Author, Lab Director, Research Scientist, Data Steward, Experiment Engineer, Evaluator, Independent Reviewer/Codex read-only, Librarian, Hookkeeper) и gate-цепочка зафиксированы в `.research/ROLES.md`; состояние, claims, источники, lock-манифест и reviews — в `.research/STATE.md`, `.research/CLAIMS.md`, `.research/SOURCES.md`, `.research/config_locked.json` (+ `.sha256`) и `.research/reviews/`.
