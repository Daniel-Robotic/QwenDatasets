# Конфиги версии v1: генерация набора для обучения

Эта папка содержит готовые конфиги для полного пилота **v1 на 60 входов** (`v1`)
под каждого провайдера, а также профиль проверки совместимости экспорта с обучением.

> Важно: `qwen-sg` **генерирует, проверяет и экспортирует набор данных** в JSONL,
> но сам не запускает обучение модели. Обучение выполняется вашим внешним тренером
> (например, через отдельное окружение из `tools/unsloth-check/`).
> `configs/v1_training.yaml` нужен для команды `qwen-sg check-training`, которая
> проверяет, что экспорт совместим с выбранным шаблоном обучения.
>
> Версия контракта теперь **`v1`** везде: в `contract_version`, JSON-ответах,
> схемах, промптах, БД и OpenSpec. Старые `sg-1`/`sg-2` относятся только к
> прошлым прототипам и текущих конфигов `v1_*` не касаются.

## 1. Какой файл выбрать

| Файл | Провайдер | Что это | Что заменить / сделать |
|---|---|---|---|
| `v1_pilot.yaml` | `offline` | Бесплатный offline-прогон 60 входов без сети и ключей | Ничего. Это проверка механики, а не качества внешней модели |
| `v1_codex.yaml` | Codex CLI (`codex_cli`, подписка) | Полный пилот через подписку Codex | `model`; один раз `codex login` |
| `v1_codex_astra.yaml` | Codex CLI (`codex_cli`, подписка) | Рабочий итеративный профиль GPT-6.3 Astra: до 5 исправлений графа и 2 обоснования | Готов к запуску: `codex login`, затем `uv run qwen-sg generate --config configs/v1_codex_astra.yaml --run-id v1-codex-astra` |
| `v1_codex_astra_5000.yaml` | Codex CLI (`codex_cli`, подписка) | Накопительный профиль Codex Astra на 5000 принятых с отдельной БД и согласованными квотами | См. `preflight` и рецепт в корневом `README.md`; платные/квотные вызовы только после согласования |
| `v1_claude.yaml` | Claude Code CLI (`claude_cli`, подписка) | Полный пилот через подписку Claude | `model`; один раз `claude /login` или `claude setup-token` |
| `v1_opencode.yaml` | OpenCode Go (подписка) | Полный пилот через OpenCode Go | `model`; `export OPENCODE_GO_API_KEY=...`; отключить overage в настройках Go |
| `v1_api_key.yaml` | [Polza](#polza), OpenAI-совместимый API | Платный пилот на 60 входов | Задать `POLZA_API_KEY` в окружении, сверить тариф и лимит |
| `v1_antigravity.yaml` | Google/Antigravity через `gemini_cli` | Полный пилот через официальный Google Gemini CLI | `model`; вход в Gemini CLI. Отдельного драйвера `agy`/Antigravity CLI в проекте пока нет |
| `v1_training.yaml` | `check-training` | Профиль проверки совместимости экспорта с обучением | Реальные локальные `tokenizer_path`, `tokenizer_revision`, `chat_template_sha256` |

Остальные файлы в папке (`pilot.yaml`, `cobot_pilot.yaml`, `scale.yaml`,
`providers.example.yaml`, `training.yaml`) — стандартные/legacy-примеры из репозитория
для старых `sg-1`/`sg-2`. Для своей генерации используйте файлы `v1_*`.

## 2. Быстрый запуск

Выполняйте команды из корня проекта:

```bash
cd /path/to/QwenDatasets
```

### 2.1. Бесплатная проверка всего конвейера

```bash
uv run qwen-sg preflight --config configs/v1_pilot.yaml
uv run qwen-sg generate --config configs/v1_pilot.yaml --offline --run-id v1-offline
uv run qwen-sg validate --run-id v1-offline --config configs/v1_pilot.yaml
uv run qwen-sg export --run-id v1-offline --config configs/v1_pilot.yaml --out runs/v1-offline/export
```

Ожидается: `generate` завершается со `status: completed`, `accepted: 60`, `rejected: 0`.
Экспорт появится в `runs/v1-offline/export`.

### 2.2. Реальный прогон через выбранного провайдера

Пример для Codex; для другого провайдера замените имя файла, `--profile` и `--run-id`:

```bash
# 1. Заполните model в configs/v1_codex.yaml
#    (см. раздел 3 ниже) и войдите в CLI один раз: codex login

# 2. Статическая проверка (без сети и без траты квоты)
uv run qwen-sg providers check --config configs/v1_codex.yaml

# 3. Один минимальный реальный запрос. Тратит минимальную квоту!
#    Запускайте только когда готовы к реальному вызову.
uv run qwen-sg providers probe --profile codex --config configs/v1_codex.yaml

# 4. Реальная генерация 60 входов
uv run qwen-sg generate --config configs/v1_codex.yaml --run-id v1-codex

# 5. Продолжение, если прогон прервался
uv run qwen-sg status --run-id v1-codex --config configs/v1_codex.yaml
uv run qwen-sg resume --run-id v1-codex --config configs/v1_codex.yaml

# 6. Проверка и экспорт
uv run qwen-sg validate --run-id v1-codex --config configs/v1_codex.yaml
uv run qwen-sg coverage --run-id v1-codex --config configs/v1_codex.yaml
uv run qwen-sg token-limits --run-id v1-codex --config configs/v1_codex.yaml
uv run qwen-sg export --run-id v1-codex --config configs/v1_codex.yaml --out runs/v1-codex/export
```

`run-id` должен быть уникальным для нового прогона. SQLite по умолчанию:
`runs/qwen_sg.sqlite3`; разные `run-id` хранятся в одной БД независимо.

### 2.3. Проверка совместимости с обучением

После экспорта:

```bash
uv run qwen-sg check-training \
  --run-id v1-codex \
  --profile configs/v1_training.yaml \
  --export-dir runs/v1-codex/export \
  --database runs/qwen_sg.sqlite3
```

Пока в `v1_training.yaml` стоят `REPLACE_*` и несуществующий путь токенизатора, команда
честно вернёт `status: unverified`, `real_stack_verified: false`,
`publication_allowed: false` и код 1 — это ожидаемо. Для настоящей проверки укажите
реальные локальные ресурсы и версии в `v1_training.yaml` (см. раздел 5).

## 3. Поля конфига прогона (`v1_codex.yaml` и остальные `v1_*.yaml`)

Все комментарии в самих YAML-файлах повторяют эти значения. Меняйте только то,
что помечено «заменить».

### 3.1. Верхний уровень

| Поле | Что означает | Что вставлять |
|---|---|---|
| `seed` | Зерно детерминированной генерации сцен и групп | Обычно `42`; другое число даст другой набор |
| `target_cases` | Сколько публичных входов должно быть принято в корпусе | Для полного пилота v1 — `60` |
| `max_candidates` | Максимум перебираемых кандидатов, должен быть `>= target_cases` | `600` |
| `contract_version` | Технический идентификатор контракта OpenSpec | Всегда `v1`; не меняйте на `sg-1`/`sg-2` |
| `profile_version` | Версия профиля 31 пары планировщиков `iiwa_arm` | `iiwa_arm_31-1.0` |
| `vocabulary` | Версия словаря семейств/операций | `v1-families-1` |
| `planner_profile` | Имя профиля пар планировщиков | `iiwa_arm_31` |
| `preference_rules_version` | Версия эвристических правил выбора планировщика | `v1-preferences-1` |
| `prompt_version` | Версия текстов промптов ролей; все поставляемые `v1_*.yaml` для новых запусков должны совпадать с `PROMPT_VERSION` (`v1-prompts-7`), иначе `preflight`/`generate` отклоняют запуск до вызова провайдера | `v1-prompts-7` (компактный справочник 31 пары в program/check/rationale, ограничения без имён алгоритмов в task/task_check, исправление task `task:repair-direct`, публичные факты участка и версия справочника `v1-planner-guide-2` в отпечатке) |
| `coverage` | Режим покрытия; `pilot` разрешает только пилот, не полный 50k-релиз | `pilot` |
| `splits` | Распределение 60 входов по train/validation/test | `{train: 36, validation: 12, test: 12}`; сумма = `target_cases` |
| `status_counts` | Распределение статусов ответов | `{ready: 50, blocked: 5, clarification_required: 5}`; сумма = 60 |
| `ready_family_counts` | Распределение ready-входов по семействам | `{transfer: 20, handover: 10, tool_use: 10, composite: 10}`; сумма = 50 |
| `database_path` | Путь к SQLite-файлу с прогонами, случаями, попытками и трассами | `runs/qwen_sg.sqlite3` или свой путь |
| `assembly_catalog` | Имя каталога сборки из пакета | Оставьте `assembly.yaml` |
| `allow_metered_fallback` | Разрешает ли скрытый переход на другой платный профиль | `false` — запрещено, безопасно |

### 3.2. Секция `providers`

Имя профиля (`codex`, `claude`, `opencode`, `my_api`, ...) используется в `routes`
и в команде `providers probe --profile <имя>`.

| Поле | Что означает | Что вставлять |
|---|---|---|
| `driver` | Какой клиент/протокол вызывает модель | `codex_cli`, `claude_cli`, `gemini_cli`, `openai_compatible` |
| `auth` | Способ авторизации | `cli_login` для CLI-подписок, `api_key_env` для ключа из переменной окружения |
| `billing` | Тип оплаты | `subscription` для подписок, `metered` для оплаты по токенам |
| `model` | Точное имя модели у провайдера | **Заменить** `REPLACE_*` на реальное имя модели вашей подписки/API |
| `concurrency` | Число параллельных вызовов профиля | Для подписки безопасно `1` |
| `base_url` | Адрес OpenAI-совместимого API до `/v1` | Только в `v1_api_key.yaml` (и OpenCode — фиксированный Go URL). Не указывайте `/chat/completions` |
| `api_key_env` | Имя переменной окружения с ключом, не сам ключ | В `v1_api_key.yaml` — `POLZA_API_KEY`; ключ в YAML не писать |
| `overage_disabled_confirmed` | Подтверждение, что в OpenCode Go отключена доплата/Use balance | В `v1_opencode.yaml` — `true` после реального отключения overage |
| `executable` | Необязательный путь к исполняемому файлу CLI | Например `/path/to/gemini`; по умолчанию ищется `codex`/`claude`/`gemini` в `PATH` |
| `timeout_seconds` | Необязательный тайм-аут именно этого профиля (HTTP/CLI-вызов) | Если не указать, автоматически берётся `budget.request_timeout_seconds`; явное значение переопределяет его для профиля |
| `usd_per_million.input` | Цена за 1 млн входных токенов у вашего API-провайдера | Для `v1_api_key.yaml`: **заменить** на цену вашего тарифа |
| `usd_per_million.output` | Цена за 1 млн выходных токенов | Для `v1_api_key.yaml`: **заменить** на цену вашего тарифа |

Секреты в YAML не записываются: только имя переменной в `api_key_env` и экспорт
ключа в терминале перед запуском.

### 3.3. Секция `routes`

Каждая роль v1 должна быть назначена существующему профилю из `providers`:

| Роль | Что делает |
|---|---|
| `task` | Придумывает формулировку задания оператора |
| `task_check` | Независимо проверяет формулировку задания |
| `program` | Строит ситуационный граф (ответ контракта `v1`) |
| `program_check` | Независимо проверяет граф — **обязательна** для `v1` |
| `rationale` | Пишет краткое публичное обоснование |
| `rationale_check` | Проверяет обоснование |

В готовых конфигах все роли идут в один профиль. Можно указать разные профили
для разных ролей, но каждый профиль должен существовать в `providers`.

### 3.4. Секция `budget`

| Поле | Что означает | Что вставлять |
|---|---|---|
| `max_usd` | Денежный лимит всего прогона; при исчерпании генерация остановится | В `v1_api_key.yaml` указан лимит `10.00` USD; проверьте его перед запуском |
| `max_attempts_per_stage` | Сколько всего попыток (включая исправления и транспортные повторы) разрешено на этап | `v1_codex_astra.yaml`: `6`; `v1_api_key.yaml`: `2`; у старых профилей можно оставить `1` |
| `max_program_repairs` | Сколько полных новых ответов `program` разрешено после публичных ошибок статики, открытых проверок, `program_check` или постановки; входит в общий `max_attempts_per_stage` и ограничен 0–5 | `5` в `v1_codex_astra.yaml` (при `max_attempts_per_stage: 6`); `1` для проверочного/малого запуска; `0` по умолчанию в старых конфигах |
| `max_rationale_repairs` | Сколько отдельных исправлений обоснования при неизменном графе разрешено; 0–2, меньше `max_attempts_per_stage` | `2` в `v1_codex_astra.yaml`; `0` по умолчанию |
| `pause_after_rejections` | Пауза после стольких окончательных отказов подряд при оставшихся входах; отдельные неудачные попытки одного кейса не считаются, принятый кейс сбрасывает счётчик | `5` для Polza; `0` отключает правило в старых конфигах |
| `request_timeout_seconds` | Тайм-аут одного вызова модели/CLI; он же наследуется профилем, если у того не задан `timeout_seconds` | Для реальных провайдеров в шаблонах стоит `300` секунд: большой граф `program` может отвечать дольше 60 секунд |
| `retry_backoff_seconds` | Пауза перед повтором при временной ошибке | `0.05` |
| `max_input_per_call` | Верхний лимит входных токенов одного вызова | `65536`; **это не обрезка**: при превышении будет ошибка `context_overflow` |
| `max_output_per_call` | Резерв выходных токенов на вызов | `8192`; ответ не обрезается |

### 3.5. Секция `export`

| Поле | Что означает | Что вставлять |
|---|---|---|
| `variants` | Какие варианты пар публиковать | `[direct, reasoning]`: чистый JSON и JSON с rationale |
| `rationale_max_tokens` | Лимит длины краткого обоснования | `256` |
| `shard_cases` | Порог шардирования JSONL по частям | `5000` |
| `max_seq_length` | Целевая длина последовательности для проверки обучения | `16384`; согласуйте с `v1_training.yaml` |

## 4. Что именно менять для каждого провайдера

### Codex — `configs/v1_codex.yaml` и рабочий `configs/v1_codex_astra.yaml`

Старый `configs/v1_codex.yaml` оставлен без изменений (`max_attempts_per_stage: 1`, без исправлений). Рабочий итеративный профиль Astra уже настроен (`model: gpt-6.3-astra`, `max_attempts_per_stage: 6`, `max_program_repairs: 5`, `max_rationale_repairs: 2`) и запускается штатным CLI:

```bash
codex login
uv run qwen-sg providers check --config configs/v1_codex_astra.yaml
uv run qwen-sg preflight --config configs/v1_codex_astra.yaml
uv run qwen-sg generate --config configs/v1_codex_astra.yaml --run-id v1-codex-astra
uv run qwen-sg validate --run-id v1-codex-astra --config configs/v1_codex_astra.yaml
uv run qwen-sg export --run-id v1-codex-astra --config configs/v1_codex_astra.yaml --out runs/v1-codex-astra/export
```

Драйвер Codex проверяет версию и обязательные флаги по `codex exec --help`, включая `--json`, `--ephemeral`, `--sandbox read-only` и `--model`, и запускает CLI в изолированной временной папке с read-only песочницей и очищенным окружением без ключей. Реальные платные/подписочные вызовы без отдельного решения не запускаются.

Для CLI-подписок `providers check` может вернуть `unverified` и код 1: вход и квота
статически не проверяются. `providers probe` делает один минимальный реальный вызов.

### Claude — `configs/v1_claude.yaml`

```yaml
model: REPLACE_CLAUDE_MODEL  # заменить на модель вашей подписки Claude
```

```bash
claude /login    # или: claude setup-token
uv run qwen-sg providers check --config configs/v1_claude.yaml
uv run qwen-sg providers probe --profile claude --config configs/v1_claude.yaml
uv run qwen-sg generate --config configs/v1_claude.yaml --run-id v1-claude
```

### OpenCode Go — `configs/v1_opencode.yaml`

```yaml
model: REPLACE_OPENCODE_MODEL  # заменить на модель вашей подписки OpenCode Go
# base_url уже указан: https://opencode.ai/inference/go/openai/v1
# api_key_env уже указан: OPENCODE_GO_API_KEY
# overage_disabled_confirmed: true — подтвердите, что в настройках Go отключена доплата
```

```bash
export OPENCODE_GO_API_KEY='ваш_ключ'
uv run qwen-sg providers check --config configs/v1_opencode.yaml
uv run qwen-sg providers probe --profile opencode --config configs/v1_opencode.yaml
uv run qwen-sg generate --config configs/v1_opencode.yaml --run-id v1-opencode
```

Если у вас не Go-подписка, а OpenCode Console/Zen с расходуемым балансом: это
отдельный `metered`-профиль. Возьмите `v1_api_key.yaml`, укажите
`base_url: https://opencode.ai/inference/openai/v1`, ключ в `api_key_env`,
модель, тариф и `budget.max_usd`.

### Polza

В [v1_api_key.yaml](v1_api_key.yaml) все шесть этапов используют `polza_ai`.
Адрес и модель уже указаны. Подписка CLI не нужна. Задайте `POLZA_API_KEY`
в окружении процесса запуска. Из корня проекта выполните две проверки без сети:

```bash
uv run qwen-sg preflight --config configs/v1_api_key.yaml
uv run qwen-sg providers check --config configs/v1_api_key.yaml
```

Ожидается `ok: true` в обоих отчётах. При `auth_required` проверьте доступность
переменной в этом же процессе. Эти проверки не подтверждают действительность ключа.
При необходимости один платный запрос проверит доступ:
`uv run qwen-sg providers probe --profile polza_ai --config configs/v1_api_key.yaml`.

**Платная генерация:** сверьте `usd_per_million` с тарифом и `budget.max_usd`
с допустимыми расходами. Выберите новый `run-id` для изменённых промптов или каталога.

```bash
uv run qwen-sg generate --config configs/v1_api_key.yaml --run-id polza3
uv run qwen-sg status --config configs/v1_api_key.yaml --run-id polza3
uv run qwen-sg validate --config configs/v1_api_key.yaml --run-id polza3
```

Прогресс идёт в stderr. Следите за числом **принятых** кейсов: «готово» включает
отклонённые. Для продолжения того же прогона с прежними настройками используйте
`resume` вместо `generate`. При `uncertain` или `uncertain_attempts` сначала
сверьте запрос и списание у провайдера. `--abandon-uncertain` разрешает повтор
с риском повторной оплаты. `resume` пропускает уже отклонённые кейсы.

### Диагностика, ограниченная коррекция и `--smoke`

- `status` и итог `generate` для v1 дополнительно показывают `completed_cases`, `first_attempt_accepted`, `accepted_after_repair`, `repair_count`, `uncertain_requests`, `acceptance_fraction`, `acceptance_threshold_met`, `acceptance_reasons`, `acceptance_warnings`, `acceptance_gate` (единый расчёт доли принятых с фактической дробью и эффектом исправлений), `tokens`, `cost_usd` с признаками `cost_estimated`/`tokens_estimated`, `diagnostic_summary`, полный `diagnostic_details`, `pause_reason`, `consecutive_rejections`, `events` и `smoke_report`.
- Диагностика хранится по кейсу/этапу/попытке. В `diagnostic_summary` код учитывается один раз на кейс, этап и попытку (например, шесть одинаковых `INVALID_OUTCOME` и один другой код дают по единице), а все семь записей с путями остаются в `diagnostic_details`; исходная и окончательная версии различаются по номеру попытки/роли. Секреты в сообщениях редактируются.
- Коррекция `program` разрешена только по публичным ошибкам статического валидатора, открытых проверок, санитизированной публичной `program_check` и согласованности постановки (`max_program_repairs` до 5, внутри общего лимита этапа). В запрос передаются исходный публичный вход, предыдущий ответ как данные и только публичные коды, пути и пояснения; произвольный вывод проверяющего (`evidence`) и скрытые поля не передаются. Публичная `program_check` выполняется до закрытой приёмки, а исправленная версия проходит независимую проверку заново. Каждая версия хранится отдельно с номером попытки, расходом и результатом проверки; экспортируется только принятая версия, успешные `task`/`task_check` не повторяются. `answer_status_mismatch`, ошибки закрытых трасс и прочие скрытые причины коррекцию не запускают. При повторной невалидности, исчерпании квоты, превышении контекста или недоступном резерве бюджета дополнительный запрос не отправляется; причина фиксируется.
- После `pause_after_rejections` окончательных отказов подряд прогон получает `paused` с причиной `consecutive_rejections` до следующего запроса. Явный `resume` продолжает с первого необработанного входа, начинает новый отсчёт и сохраняет событие. Приоритет у неопределённой оплаты и исчерпания бюджета.
- Малый проверочный запуск `--smoke` использует отдельный `run-id` и фиксированные 8 входов пилота (`v1-{transfer,handover,tool,composite}-b0-parent/continuation`, по паре initial/replan на семейство). Он проходит штатные проверки v1, не запускает полный пилот, запрещает обучающий экспорт и full release. Отчёт по семействам и парам находится в `smoke_report`; `validate --run-id <smoke>` проверяет только smoke-отчёт. Условия успеха: все 8 входов обработаны, в каждом из четырёх семейств есть хотя бы один принятый ответ, нерешённых `uncertain` нет. Ноль принятых в семействе или нерешённый `uncertain` помечают проверку как неуспешную.
- Стоимость `--smoke`: 4 initial-входа по 6 ролей и 4 replan-входа по 4 роли дают 40 базовых вызовов. При `max_program_repairs: 1` возможно до 8 коррекций (в профиле Astra с `max_program_repairs: 5` и `max_attempts_per_stage: 6` стоимость реального пилота выше; запускайте только после отдельного согласования бюджета). С учётом повторов на всех этапах при `max_attempts_per_stage: 2` планируйте до 80 попыток, включая коррекции. Лимит по тарифам конфигурации задаётся `budget.max_usd` в `configs/v1_api_key.yaml` (сейчас `10.00` USD); фактические токены, стоимость и признак оценки смотрите в `status` после прогона. `preflight` и `providers check` сетевых запросов не делают; без `POLZA_API_KEY` платный запуск не начнётся. Решение о полном пилоте на 60 входов принимается отдельно после просмотра отчёта `--smoke`; малый запуск не считается выполнением квот пилота.
- Одноразовая очистка старых запусков `polza` и `polza2` выполняется только явной командой, не внутри `generate`/`resume`:
  `uv run qwen-sg cleanup-runs --config configs/v1_api_key.yaml --run-id polza --run-id polza2 --runs-dir runs`.
  Она проверяет активную блокировку, в одной транзакции удаляет строки обоих `run_id` из всех связанных таблиц и `runs`, сохраняет сторонние запуски, БД и WAL/SHM, затем удаляет `runs/polza` и `runs/polza2`; при ошибке транзакция откатывается, повторный запуск идемпотентен.

Точная команда малого платного запуска после согласования расходов и очистки:

```bash
export POLZA_API_KEY='...'   # не записывайте ключ в проект и терминал истории
uv run qwen-sg preflight --config configs/v1_api_key.yaml
uv run qwen-sg providers check --config configs/v1_api_key.yaml
uv run qwen-sg generate --config configs/v1_api_key.yaml --run-id polza-smoke-1 --smoke
uv run qwen-sg status --config configs/v1_api_key.yaml --run-id polza-smoke-1
uv run qwen-sg validate --config configs/v1_api_key.yaml --run-id polza-smoke-1
```

### Локальный обзор результатов (`review`)

После завершения, паузы или ошибки v1-прогона локально создаётся структура
`runs/<run-id>/review.md` и `runs/<run-id>/cases/<case-id>/` (`review.md`,
`input.json`, `answer.json`, `rationale.txt`, `validation.json`, `graph.svg`,
`traces/<trace-id>.json`). Тот же обзор можно собрать без ключей API и без
вызовов провайдера по уже сохранённой БД:

```bash
uv run qwen-sg review --run-id polza-smoke-1 --database runs/qwen_sg.sqlite3
uv run qwen-sg review --run-id <run-id> --database <path> --runs-dir runs
```

- Команда открывает SQLite строго только на чтение (`mode=ro`) и не меняет
  БД, `preview/` и обучающий экспорт; повторный запуск идемпотентен.
- В обзоре есть источник (фикстуры или API), приёмка по семействам, число
  полных пар и отдельных подготовленных продолжений, причины отказов и
  список незавершённых случаев. Карточка случая отвечает: что попросили,
  что уже произошло, что осталось, почему выбраны действия, что проверили,
  что может пойти не так; при отклонении до графа фиктивные граф и трассы не
  создаются.
- `graph.svg` не содержит скриптов, внешних ресурсов и ссылок; подписи
  экранированы, фактический маршрут выделен толщиной, подписью «МАРШРУТ» и
  `data-route="true"`, общие переходы `*` и лимиты `max_visits` показаны
  отдельно, текстовый эквивалент маршрута есть в `review.md` и SVG.
- Для старых сохранённых ответов (например `polza-smoke-1`) локальная
  повторная проверка по новым правилам показывается отдельно и не меняет
  исходный вердикт и исходные данные прогона.

### Polza runs

История двух предыдущих запусков до их очистки (фикстуры и разбор сохранены в `tests/fixtures/improve_v1/` и этом файле). После подготовки и проверки фикстур записи `polza` и `polza2` со всеми зависимыми данными удалены из рабочей `runs/qwen_sg.sqlite3`; каталоги `runs/polza` и `runs/polza2` отсутствуют, другие файлы и БД не удалялись:

- `polza`: после отправки `program` произошёл тайм-аут. У профиля было 60 с,
  у общего лимита — 120 с. Теперь профиль наследует общий лимит (300 с).
- `polza2`: 0 принятых из 7 завершённых, ещё один `program` остался `uncertain`.
  Во всех пяти невалидных графах были неверные и непокрытые исходы и неправильный
  `exhausted_to`. В трёх встречались действия вне каталога. Полный список хранится
  в `assembly_checks` для `graph_static`; `cases.reason` показывает первые пять ошибок.
- Ещё два ответа `tool_use` получили `blocked` вместо `ready`. В исходном задании
  модель предложила перенос вместо отметки маркером. В продолжении она сочла
  ручную замену маркера недоступной.

Словарь исходов и правила графа уже уточнены, у `tool_use` удалены лишние
линейные движения. Теперь инструкция до `program` сверяется с публичным каталогом
(`task_catalog_mismatch`, согласованность объекта/зон/выполненной цели/обхода), а
`program` после публичных ошибок статики, открытых проверок скорректированной
`program_check` и постановки получает ограниченную коррекцию (`max_program_repairs`
0–5, по умолчанию `0`; `5` в `v1_codex_astra.yaml`). `answer_status_mismatch` и
ошибки закрытых трасс по-прежнему не исправляются автоматически. Для обучения
единый расчёт доли выпуска для обычного фиксированного пилота требует не менее
98% принятых уникальных кандидатов среди всех оценённых; `release-check` без
подтверждённой доли (в том числе по `--coverage-json` без run-id) не разрешает
выпуск, а противоречивые флаги `allowed` отклоняются. В режиме накопления
(явном `accumulation: true` или автоматическом при `target_cases != 60`, включая
5000) после набора нужного числа уникальных принятых кандидатов доля ниже 98%
остаётся в статистике и выводится предупреждением
`acceptance_below_threshold_informational`, но сама по себе не блокирует
`validate`, `release-check` и экспорт; при недоборе, незавершённом прогоне или
`uncertain` блокировки сохраняются, экспортируются только принятые случаи.
Сравните долю принятых и частоту ошибок по кейсам на новом `run-id`.

### Смена OpenAI-совместимого API

Заменить пять мест:

```yaml
base_url: https://ВАШ-АДРЕС/v1      # без /chat/completions
api_key_env: MY_API_KEY              # имя переменной с ключом
model: ВАША-МОДЕЛЬ
usd_per_million:
  input: 1.0                         # ваша цена за 1M входных токенов
  output: 4.0                        # ваша цена за 1M выходных токенов
budget:
  max_usd: 5.00                      # ваш денежный лимит на прогон
```

При переименовании профиля обновите все записи `routes` и имя в `--profile`.

Если это локальный сервер без ключа на loopback (например `http://127.0.0.1:8000/v1`):
поставьте `auth: none`, `billing: local`, удалите `api_key_env`, цены `0` и уберите
необходимость `max_usd`.

### Google/Antigravity — `configs/v1_antigravity.yaml`

```yaml
model: REPLACE_ANTIGRAVITY_MODEL  # модель вашей Google-подписки
# при необходимости:
# executable: /полный/путь/к/gemini
```

```bash
uv run qwen-sg providers check --config configs/v1_antigravity.yaml
uv run qwen-sg providers probe --profile antigravity --config configs/v1_antigravity.yaml
uv run qwen-sg generate --config configs/v1_antigravity.yaml --run-id v1-antigravity
```

Ограничение: в проекте есть драйвер `gemini_cli` для официального Google Gemini CLI,
но отдельного драйвера для бинарника `agy` / Antigravity CLI пока нет. Если у вас
именно `agy`, этот профиль не подойдёт — используйте `v1_api_key.yaml` через доступный
OpenAI-совместимый endpoint или сначала добавьте отдельный драйвер в проект.

## 5. Профиль проверки обучения `v1_training.yaml`

`check-training` проверяет экспортированные пары `direct`/`reasoning`: шаблон без
generation prompt, сохранность JSON/reasoning, границы `labels` (`-100` только вне
обучаемой части), отсутствие переполнения `max_seq_length`, точные ревизии
токенизатора/шаблона и версии Transformers/Unsloth. Он не скачивает токенизатор и
веса.

| Поле | Что означает | Что вставлять |
|---|---|---|
| `version` | Версия формата профиля проверки | Оставьте `training-profile-1` |
| `backend` | Откуда брать токенизатор/рендерер | `local` для реальной проверки; `fixture` — только механика тестов; `auto` выбирает fixture при наличии `fixture_dir` |
| `tokenizer_path` | Путь к локальному каталогу/файлу токенизатора Qwen | **Заменить** на реальный существующий локальный путь |
| `tokenizer_revision` | Точная ревизия/хэш локального токенизатора | **Заменить** `REPLACE_WITH_LOCAL_TOKENIZER_SHA256_REVISION` на реальное значение |
| `chat_template_sha256` | SHA-256 файла `chat_template.json` вашего токенизатора | **Заменить** `REPLACE_WITH_LOCAL_CHAT_TEMPLATE_SHA256` на реальный хэш |
| `max_transformers_version` | Максимально допустимая версия установленного `transformers` | `4.55.0`, если ваше окружение не новее; иначе поставьте свою допустимую |
| `max_unsloth_version` | Максимально допустимая версия установленного `unsloth` | `2025.10.0` или ваша допустимая |
| `max_seq_length` | Предельная длина полной обучающей последовательности | `8192`; должно быть согласовано с `export.max_seq_length` и возможностями модели |
| `model` | Имя целевой модели для отчёта | Например `Qwen/Qwen3-0.6B`; файлы модели здесь не загружаются |
| `base_model` | Базовое имя модели для отчёта/обучения | То же имя или ваша базовая модель |
| `seed` | Зерно обучения | `42` |
| `training.modes` | Какие пары проверять | `[direct, reasoning]` |
| `training.max_seq_length` | Длина последовательности обучения | Согласуйте с верхним `max_seq_length` |
| `training.use_generation_prompt` | Использовать ли generation prompt в шаблоне | `false` — обучающий шаблон без него |
| `training.lora_rank` | Ранг LoRA для вашего тренера | `16` — пример; `check-training` веса не создаёт |
| `training.lora_alpha` | Масштаб LoRA | `32` |
| `training.learning_rate` | Скорость обучения | `0.0002` |
| `training.batch_size` | Размер батча на устройство | `1` |
| `training.gradient_accumulation_steps` | Шаги накопления градиента | `8` |

## 6. Ограничения и честный статус

- Пилот v1 рассчитан на **60 входов**, а не на 50 000. `coverage: pilot` и
  `max_candidates: 600`; полный масштабный выпуск этим профилем не разрешён.
- `v1_pilot.yaml` и режим `--offline` проверяют только механику конвейера на
  детерминированных фикстурах; они не подтверждают качество внешней модели.
- `providers check` не делает сетевых запросов и не тратит квоту. `providers probe`
  делает ровно один минимальный реальный запрос и расходует минимальную квоту.
- Ключи API и токены не записывайте в YAML и не коммитьте. Используйте переменные
  окружения и `export` в терминале.
- `physical_feasibility` не оценивается: проверяется символьная/событийная
  корректность, а не геометрия, траектории или выполнимость на реальном роботе.
- Реальное обучение модели, ROS и платные вызовы в рамках подготовки этих конфигов
  не запускались. Первый реальный вызов делайте через `providers probe` и следите
  за статусом `status`/`resume` и лимитом `budget.max_usd` (для платного API).
