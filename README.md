# QwenDatasets · `qwen-sg` v1

`qwen-sg` — автономный генератор, валидатор и экспортёр ситуационных программ выполнения заданий робота для обучающих данных Qwen. Текущий контракт — **v1**: модель получает публичный вход (сцена, робот, зоны, каталог 31 пары планировщиков и требования) и возвращает строгий JSON-ответ со статусом `ready`, `blocked` или `clarification_required`; для `ready` это ситуационный граф с ролями `task`, `task_check`, `program`, `program_check`, `rationale`, `rationale_check`, публичной диагностикой и ограниченными исправлениями графа/обоснования.

Проект **не запускает обучение модели, ROS, MoveIt, Gazebo или реального робота**. `physical_feasibility` всегда `not_evaluated`: проверяются структура, ссылки, предикаты, события и символическое исполнение, а не геометрия или выполнимость на стенде. Старые контракты `sg-1` и `sg-2` (Lightweight Cobot) сохранены отдельно и не смешиваются с `v1`.

## Получение кода

Репозиторий публичный:

```bash
git clone https://github.com/Daniel-Robotic/QwenDatasets.git
cd QwenDatasets
```

Все команды ниже выполняются из корня `QwenDatasets`.

## Требования и установка

| Требование | Зачем | Проверка |
|---|---|---|
| Linux/macOS, Python 3.12 (`>=3.12,<3.13`) | закреплено в `pyproject.toml` | `python3 --version` |
| `uv` | синхронизация окружения и запуск `uv run` | `uv --version` |
| Codex CLI | только для реальной генерации через `codex_cli`; вход — `codex login` | `codex --version` |
| `openspec` CLI | опционально, для проверки спецификаций | `openspec --version` |

```bash
uv sync --locked
uv run qwen-sg --help
uv run pytest -q
```

`uv sync --locked` создаёт `.venv` по `uv.lock`. Каталоги `runs/`, `bench_runs/`, `.venv/`, SQLite-файлы и кэши исключены из git (`.gitignore`). Для реального Codex-профиля заранее выполните `codex login`; ключи и токены в YAML не записываются.

## Быстрый автономный старт (без сети, ключей и платных вызовов)

Бесплатный offline-профиль `configs/v1_pilot.yaml` проверяет весь конвейер на детерминированных фикстурах: 60 входов, split `36/12/12`, статусы `50 ready / 5 blocked / 5 clarification_required`, готовый `completed`. Это проверка механики, **не качества внешней модели**.

```bash
uv run qwen-sg preflight --config configs/v1_pilot.yaml
uv run qwen-sg generate --config configs/v1_pilot.yaml --offline --run-id v1-offline-demo
uv run qwen-sg status --run-id v1-offline-demo --config configs/v1_pilot.yaml
uv run qwen-sg validate --run-id v1-offline-demo --config configs/v1_pilot.yaml
uv run qwen-sg coverage --run-id v1-offline-demo --config configs/v1_pilot.yaml
uv run qwen-sg token-limits --run-id v1-offline-demo --config configs/v1_pilot.yaml
uv run qwen-sg export --run-id v1-offline-demo --config configs/v1_pilot.yaml \
  --out runs/v1-offline-demo/export
uv run qwen-sg review --run-id v1-offline-demo --config configs/v1_pilot.yaml
```

Ожидается `preflight.ok: true`, `generate.status: completed`, `accepted: 60`, `rejected: 0`, `validate.passed: true`, экспорт в `runs/v1-offline-demo/export/` и обзор в `runs/v1-offline-demo/review.md`. Для нового прогона всегда берите новый `--run-id`; путь к БД задаётся в профиле (`database_path`) или через `--database`/`--config`.

## Профили v1 и бюджет

| Файл | Назначение | Что сделать перед запуском |
|---|---|---|
| `configs/v1_pilot.yaml` | Offline-пилот 60 входов без сети и ключей | Ничего; только механика |
| `configs/v1_codex_astra.yaml` | Рабочий итеративный профиль Codex `gpt-6.3-astra`: до 5 исправлений графа и 2 обоснования | `codex login`; проверить квоту подписки |
| `configs/v1_codex_astra_5000.yaml` | Накопительный профиль Codex Astra на **5000 принятых**, отдельная БД и квоты под детерминированный поток | `codex login`; согласовать квоту/объём; см. рецепт ниже |
| `configs/v1_codex.yaml` | Базовый Codex-профиль, одна попытка на этап | Заменить `model: REPLACE_CODEX_MODEL`; `codex login` |
| `configs/v1_api_key.yaml` | Polza AI, OpenAI-совместимый платный API | `export POLZA_API_KEY=...`; сверить тариф и `budget.max_usd` |
| `configs/v1_claude.yaml` | Claude Code CLI (`claude_cli`, подписка) | Заменить `model`; `claude /login` или `claude setup-token` |
| `configs/v1_opencode.yaml` | OpenCode Go (`openai_compatible`, подписка) | Заменить `model`; `export OPENCODE_GO_API_KEY=...`; отключить доплату и подтвердить `overage_disabled_confirmed: true` |
| `configs/v1_antigravity.yaml` | Google через официальный Gemini CLI (`gemini_cli`) | Заменить `model`; войти в Gemini CLI; это не отдельный драйвер `agy` |
| `configs/v1_training.yaml` | Профиль `check-training` | Указать реальные локальные путь/ревизии токенизатора и шаблона |

Подробные поля и ограничения — в [`configs/README.md`](configs/README.md); новые профили должны сохранять `contract_version: v1`, совпадающий `prompt_version` (`v1-prompts-7` в текущем коде) и `allow_metered_fallback: false`.

### Codex: реальный запуск и бюджет

Подписка Codex не передаёт ключи в проект: CLI запускается в изолированной временной папке с read-only sandbox и очищенным окружением; адаптер проверяет версию и обязательные флаги.

```bash
codex login
uv run qwen-sg preflight --config configs/v1_codex_astra.yaml
uv run qwen-sg providers check --config configs/v1_codex_astra.yaml
# Один минимальный реальный вызов расходует квоту подписки:
uv run qwen-sg providers probe --profile codex --config configs/v1_codex_astra.yaml
# Реальная генерация (платная/квотная; только после согласования):
uv run qwen-sg generate --config configs/v1_codex_astra.yaml --run-id v1-codex-astra
```

`preflight` и `providers check` сети не используют. Для CLI-подписок `providers check` ожидаемо возвращает `status: unverified` и код `1`, если бинарник найден, но вход/квота статически не проверяются; это не ошибка конфигурации. `providers probe` делает ровно один минимальный запрос. Малый проверочный запуск `--smoke` использует фиксированные 8 входов, запрещает обучающий экспорт/full release и не заменяет 60-входовый пилот:

```bash
uv run qwen-sg generate --config configs/v1_codex_astra.yaml --run-id v1-codex-smoke-1 --smoke
uv run qwen-sg status --run-id v1-codex-smoke-1 --config configs/v1_codex_astra.yaml
uv run qwen-sg validate --run-id v1-codex-smoke-1 --config configs/v1_codex_astra.yaml
```

### Polza: реальный запуск и бюджет

В `configs/v1_api_key.yaml` настроен профиль `polza_ai`: `base_url: https://polza.ai/api/v1`, модель `deepseek/deepseek-v4.1-flash-1214`, цены `usd_per_million: {input: 0.029241, output: 0.14}`, `budget.max_usd: 10.00`, `max_attempts_per_stage: 2`, `max_program_repairs: 1`, `pause_after_rejections: 5`. Ключ берётся только из `POLZA_API_KEY`.

```bash
export POLZA_API_KEY='...'   # не записывайте ключ в файлы и историю команд
uv run qwen-sg preflight --config configs/v1_api_key.yaml
uv run qwen-sg providers check --config configs/v1_api_key.yaml
# Один платный минимальный запрос (по отдельному решению):
uv run qwen-sg providers probe --profile polza_ai --config configs/v1_api_key.yaml
# Платный smoke на 8 входов, затем status/validate:
uv run qwen-sg generate --config configs/v1_api_key.yaml --run-id polza-smoke-1 --smoke
uv run qwen-sg status --run-id polza-smoke-1 --config configs/v1_api_key.yaml
uv run qwen-sg validate --run-id polza-smoke-1 --config configs/v1_api_key.yaml
```

`preflight` и `providers check` не делают сетевых запросов; `providers probe` и `generate` без `--offline` платные. Проверяйте актуальный тариф и `budget.max_usd` до запуска; при исчерпании бюджета прогон останавливается, а фактические токены/стоимость и признаки оценки (`cost_estimated`, `tokens_estimated`) видны в `status`. Стоимость `--smoke` консервативно планируется как 40 базовых вызовов (4 initial × 6 ролей + 4 replan × 4 роли) плюс возможные исправления/повторы; лимит `budget.max_usd` остаётся верхней защитой. Для смены OpenAI-совместимого API меняйте `base_url` (до `/v1`, без `/chat/completions`), `api_key_env`, `model`, `usd_per_million` и `budget.max_usd`; локальный loopback без ключа требует `auth: none`, `billing: local` и нулевых цен. Ключи в YAML не пишутся.

### Точный рецепт на 5000 принятых (Codex Astra)

Профиль [`configs/v1_codex_astra_5000.yaml`](configs/v1_codex_astra_5000.yaml) — отдельный накопительный запуск, а не 50k-релиз:

- `target_cases: 5000`, `max_candidates: 50000`, `accumulation: true`, `coverage: full`;
- `splits: {train: 3200, validation: 900, test: 900}`;
- `status_counts: {ready: 4168, blocked: 416, clarification_required: 416}`;
- `ready_family_counts: {transfer: 1666, handover: 834, tool_use: 834, composite: 834}`;
- отдельная БД `runs/qwen_sg_v1_codex_astra_5000.sqlite3` (не трогает `runs/qwen_sg.sqlite3`);
- `prompt_version: v1-prompts-7`, `profile_version: iiwa_arm_31-1.0`, модель `gpt-6.3-astra`, те же 6 ролей на профиль `codex`;
- бюджет попыток: `max_attempts_per_stage: 6`, `max_program_repairs: 5`, `max_rationale_repairs: 2`, `pause_after_rejections: 5`, тайм-аут 300 с.

Квоты не круглые намеренно: детерминированный поток кандидатов идёт блоками по 12 (10 `ready`, 1 `blocked`, 1 `clarification_required`), а 5000 = 416 полных блоков + 8 `ready`-входов; при таких `splits` проверенный расчёт заполняет квоты без дефицитов. Если изменить цель/квоты, сначала прогоните `preflight` и убедитесь, что расчёт квот согласован.

Проверка **без сети и без вызовов модели**:

```bash
uv sync --locked
uv run qwen-sg preflight --config configs/v1_codex_astra_5000.yaml
# Ожидается: ok: true, target_cases: 5000, network_requests: 0,
# generation_started: false, errors: []
uv run qwen-sg providers check --config configs/v1_codex_astra_5000.yaml
# Статически проверит наличие codex; для подписки status: unverified и код 1 — нормально.
```

Реальное накопление (только после отдельного согласования квоты/расходов; в этом репозитории 5000 не генерировались):

```bash
codex login
# 1. Отдельный новый run-id; прежние прогоны и БД не переиспользуйте.
uv run qwen-sg generate --config configs/v1_codex_astra_5000.yaml \
  --run-id v1-codex-astra-5000
# 2. Наблюдение и продолжение после паузы/прерывания:
uv run qwen-sg status --run-id v1-codex-astra-5000 \
  --config configs/v1_codex_astra_5000.yaml
uv run qwen-sg resume --run-id v1-codex-astra-5000 \
  --config configs/v1_codex_astra_5000.yaml
# 3. Проверки и экспорт:
uv run qwen-sg validate --run-id v1-codex-astra-5000 \
  --config configs/v1_codex_astra_5000.yaml
uv run qwen-sg release-check --config configs/v1_codex_astra_5000.yaml \
  --run-id v1-codex-astra-5000 \
  --database runs/qwen_sg_v1_codex_astra_5000.sqlite3
uv run qwen-sg export --run-id v1-codex-astra-5000 \
  --config configs/v1_codex_astra_5000.yaml \
  --out runs/v1-codex-astra-5000/export
uv run qwen-sg review --run-id v1-codex-astra-5000 \
  --config configs/v1_codex_astra_5000.yaml
```

После набора 5000 уникальных принятых случаев прогон получает `completed`; `validate`/`release-check`/`export` всё равно проверяют полный выпуск (31 пара, матрица целей, обязательные трассы, покрытие train/test, отсутствие дублей/`uncertain`). Для цели >60 `export` требует успешный `release-check`; если он показывает дефициты покрытия, исправляйте профиль/покрытие, а не обходите проверку. При паузе `pause_after_rejections` явный `resume` продолжает с первого необработанного входа и начинает новый отсчёт; при `uncertain` сначала сверьте оплату у провайдера.

## Как устроены данные и проверки v1

### Splits, статусы, пары и варианты

- **Splits**: `train`, `validation`, `test` — распределение входов по ролям обучения/проверки; целые группы и базовые сцены не пересекаются между split, `test_only`-рецепты допустимы только в `test`. Размеры задаются `splits` и суммируются в `target_cases` (для пилота `36/12/12`).
- **Статусы ответа**: `ready` (граф), `blocked` (публичная причина отказа), `clarification_required` (публичный вопрос). Это не статус прогона: прогон имеет `completed`, `paused`, `failed`, `interrupted` или `running`.
- **Пары планировщиков**: ровно 31 пара профиля `iiwa_arm_31` (`(pipeline, planner)`) с матрицей совместимых типов целей, предпочтениями и справочником `v1-planner-guide-2`; полный выпуск проверяет все 31 пару, а не только число записей.
- **Пары случаев initial/replan**: связанные входы `parent_case_id`; полные пары учитываются в `complete_pairs`, а подготовленные продолжения без принятого родителя — в `prepared_continuations`. `replan` продолжает подтверждённое изменение, не повторяя успешные этапы.
- **Варианты экспорта**: `direct` — канонический JSON ответа v1; `reasoning` — канонический JSON-обёртка `{"answer": <ответ v1>, "rationale": "<краткое публичное обоснование>"}` (в v1 без `thinking`-тегов sg-2). Для обоих вариантов совпадают публичные `system`/`user`, split, порядок строк и канонический ответ; обоснование проверяется локально и не меняет граф.

### Добор, порог 98% и `uncertain`

- **Накопление (добор)** включается явным `accumulation: true` или автоматически при `target_cases != 60` (кроме smoke). Конвейер берёт детерминированный поток кандидатов, отбрасывает дубли (точные и смысловые), копит уникальные принятые случаи до `target_cases` и сохраняет отказы/дубликаты в статистике. При исчерпании `max_candidates` или потока прогон ставится на паузу (`max_candidates_exhausted`/`candidate_stream_exhausted`), а не объявляется завершённым.
- **Порог 98%**: для фиксированного пилота 60 без накопления требуется не менее `98/100` принятых уникальных кандидатов среди всех оценённых уникальных; дробь точная целочисленная, без округления, отказы входят в знаменатель, версии/повторы не считаются новыми задачами. В режиме накопления после набора `target_cases` доля ниже 98% остаётся в `acceptance_fraction`/`acceptance_gate` и выводится предупреждением `acceptance_below_threshold_informational` в `acceptance_warnings`, но сама по себе не блокирует `validate`, `release-check` и экспорт. Недобор, незавершённый прогон, `uncertain`, дубли и нарушения покрытия блокируют выпуск в обоих режимах.
- **`uncertain`**: если запрос отправлен, но исход/списание неизвестны (тайм-аут/обрыв), попытка остаётся `uncertain`, прогон приостанавливается и не повторяет оплату автоматически. Сверьте запрос и списание у провайдера; только явное решение `resume --abandon-uncertain` разрешает повтор с риском двойной оплаты. `resume` пропускает уже финализированные `accepted`/`rejected` случаи и сохранённые успешные попытки.

### Блокировки, `status`, `resume`, диагностика

- **Блокировка прогона**: один владелец на `run_id` хранится в SQLite (`run_locks`); параллельный `generate`/`resume` того же `run_id` завершается `run_locked` (код 1). Устаревшая блокировка мёртвого процесса освобождается; разные `run_id` независимы.
- **`status`**: печатает JSON с прогрессом (`accepted`/`rejected`/`completed_cases`), дефицитами квот, попытками по этапам, резервами/расходами, `uncertain_attempts`, `acceptance_gate`/`acceptance_warnings`, `diagnostic_summary`/`diagnostic_details`, `pause_reason`, `consecutive_rejections`, `events`, `smoke_report`; `export_allowed: true` только при `completed`.
- **`resume`**: использует сохранённую в БД конфигурацию и fingerprint; изменение контента конфига/каталога/промптов требует нового `run_id` (`run_config_mismatch`). Повышение бюджета при `resume` допустимо только явно и с причиной: `--raise-budget-usd` или `--raise-budget-tokens` вместе с `--budget-reason`; уменьшение запрещено. После `paused` из-за `consecutive_rejections` явный `resume` продолжает с первого необработанного входа, пишет событие и обнуляет счётчик.
- **Диагностика и коррекция**: диагностика хранится по кейсу/этапу/попытке; `diagnostic_summary` считает код один раз на кейс/этап/попытку, `diagnostic_details` сохраняет все записи с путями, секреты редактируются. `program` можно исправлять только по публичным ошибкам статики, открытых проверок, санитизированной `program_check` и согласованности постановки (`max_program_repairs` 0–5, `max_rationale_repairs` 0–2, оба меньше `max_attempts_per_stage`). Закрытые отказы (`answer_status_mismatch`, скрытые трассы) исправление не запускают; каждая версия графа хранится отдельно, экспортируется только принятая. `program_check` обязателен для всех статусов v1.

### `validate`, `release-check`, `export`

- **`validate --run-id <id> --config <yaml>`**: проверяет схему/канон, квоты split/статусов/семейств, целостность групп и базовых сцен, статусы и пары, дубли/смысловые повторы, ссылки и трассы, `test_only`, `uncertain`/завершённость, acceptance gate и (для `coverage: full` или `target_cases > 60`) полный выпуск. Код 1 при `passed: false`.
- **`release-check --config <yaml> --run-id <id> --database <db>`** (или взаимоисключающий `--coverage-json`): проверяет полный выпуск v1 — 31 пару, матрицу «пара × тип цели», отрицательные тесты валидатора/целей, матрицу операций, обязательные трассы и покрытие ветвей, справочник/учебные случаи/контрольные сцены, фактическое исполнение всех пар в `train` и `test`, acceptance gate и `coverage: full` для целей >60. Для v1 `--snapshot` не используется; smoke-прогон запрещён. `allowed: true` только при отсутствии причин и дефицитов.
- **`export --run-id <id> --config <yaml> --out <dir>`**: повторно проверяет корпус, варианты и контрольные суммы, затем атомарно публикует `export/direct/<split>.jsonl`, `export/reasoning/<split>.jsonl` (при `split > shard_cases` — `part-00000.jsonl`, ...), а также `manifest.json`, `report.json`, `records.jsonl`, `test_inputs.jsonl`, `test_answers.jsonl`. Экспортируются только принятые случаи; для `target_cases > 60` экспорт заблокирован без успешного полного `release-check`. Повторный экспорт тех же данных в отдельный каталог побайтово совпадает.

## Где лежат результаты

- **SQLite**: путь из `database_path` профиля (по умолчанию `runs/<...>.sqlite3`; для 5000 — `runs/qwen_sg_v1_codex_astra_5000.sqlite3`): прогоны, случаи, попытки, резервы, проверки, трассы, диагностика, снимки промптов, кандидаты, блокировки, события и отчёты.
- **Экспорт**: `runs/<run-id>/export/` (или `--out`): `manifest-2` с хешами, позициями `direct`/`reasoning`, `layout` (`flat`/`sharded`), `acceptance_gate`/предупреждениями, версиями и `physical_feasibility: not_evaluated`; варианты `direct/` и `reasoning/`; закрытые `test_inputs.jsonl` (только публичные входы) и `test_answers.jsonl`; `report.json`, `records.jsonl`.
- **Локальный обзор**: `runs/<run-id>/review.md` и `runs/<run-id>/cases/<case-id>/` (`review.md`, `input.json`, `answer.json`, `rationale.txt`, `validation.json`, `graph.svg`, `traces/`). Собирается автоматически после завершения/паузы/ошибки и командой `review`; `review` читает SQLite только на чтение и не меняет прогон.
- **Оценка**: `evaluate --run-id <id> --predictions <jsonl> [--variant direct|reasoning]` и `compare` оценивают предсказания на закрытом `test` независимым эталоном; результаты фикстур не являются качеством Qwen. `check-training` проверяет пары `direct`/`reasoning` на шаблон обучения, границы меток и `max_seq_length`; без реального локального токенизатора возвращает `unverified`/`real_stack_verified: false`.
- **Нагрузочная проверка**: `uv run python tools/bench_scale.py --cases 50000 --workers 8 --offline` пишет синтетический `benchmark_fixture` в `bench_runs/`; это **не данные Qwen и не обучающий корпус**.

## Тесты и проверки

```bash
uv run pytest -q
uv run ruff check .
uv run qwen-sg preflight --config configs/v1_pilot.yaml
uv run qwen-sg preflight --config configs/v1_codex_astra_5000.yaml
openspec validate build-situational-dataset --strict
```

Ключевые наборы тестов v1: `tests/test_v1_pilot_e2e.py` (сквозной offline-пилот, экспорт, review), `tests/test_v1_iterative_generation.py` (добор, квоты, дедупликация, resume, 50k синтетика без API), `tests/test_v1_repair_acceptance.py` (исправления, диагностика, acceptance gate 98%, блокировки/`uncertain`), `tests/test_v1_graph_assurance.py`, `tests/test_v1_graph_runtime.py`, `tests/test_v1_case_consistency.py`, `tests/test_v1_prompts.py`, `tests/test_v1_eval_release.py`, `tests/test_v1_planner_guide.py`, `tests/test_v1_planner_selection_integration.py`, `tests/test_v1_improvements.py`, `tests/test_cli.py`, `tests/test_cli_providers.py`. Для реального шаблона обучения используйте отдельное окружение и инструкцию [`tools/unsloth-check/README.md`](tools/unsloth-check/README.md), а не основное offline-окружение.

## Другие контракты и прототипы (не v1)

### `sg-1` (исходный прототип)

Отдельный контракт `sg-1` со своими `configs/pilot.yaml`, `configs/scale.yaml`, `configs/providers.example.yaml`, `configs/training.yaml`, схемами, этапами `task/task_check/program/rationale/rationale_check`, форматом `reasoning` с одним блоком `thinking` и профилями учителей через LangChain. `configs/scale.yaml` — иллюстративный профиль 50 000 (40k/5k/5k), его пути `models/...` и `REPLACE_*` не поставляются и честно дают `local_resource_missing`; `bench_scale.py` проверяет только диспетчер/БД/индекс/экспорт на синтетических записях. Подробности и старые команды — в [`configs/README.md`](configs/README.md) и [build-situational-dataset/design.md](openspec/changes/build-situational-dataset/design.md).

### `sg-2` (Lightweight Cobot, частичный снимок)

`configs/cobot_pilot.yaml` использует частичный снимок `cobot_registry_partial.yaml` (5 пар, 26 пробелов, `coverage: partial`, `binding_status: binding_unverified`), поэтому пилот разрешён, но полный выпуск запрещён (`full_release_allowed: false`, причины `partial_snapshot`, `registry_incomplete`, `pair_goal_uncovered` и др.). `physical_feasibility: not_evaluated`; реальные ROS/MoveIt/Cobot/Gazebo не запускались. Офлайн-импорт локальных JSON `/api/v1` в версионированный снимок без сети, копирования координат и секретов: `qwen-sg import-snapshot --docs-dir <dir> --out <new.yaml> --profile-version <ver> --code-version <rev>`; приёмка — `release-check --config configs/cobot_pilot.yaml [--snapshot <yaml>] [--run-id <id> --database <db> | --coverage-json <json>]`. Команды `coverage`/`token-limits` поддерживают sg-2; тесты — `tests/test_sg2_*.py`, `tests/test_scale.py`, `tests/test_bench_scale.py`. Подробности — в [adapt-cobot-motion/design.md](openspec/changes/adapt-cobot-motion/design.md) и [build-situational-dataset/design.md](openspec/changes/build-situational-dataset/design.md).

## Подробности и исходные спецификации

- Контракт v1 и справочник планировщиков: [generate-v1-graphs/design.md](openspec/changes/generate-v1-graphs/design.md), [prompts.md](openspec/changes/generate-v1-graphs/prompts.md), [release.md](openspec/changes/generate-v1-graphs/release.md), [planner-guide.md](openspec/changes/teach-v1-planner-selection/planner-guide.md), [verify-v1-graph-execution/design.md](openspec/changes/verify-v1-graph-execution/design.md).
- Итеративная генерация, добор, 98%, 5000 и разбор отказов: [improve-v1-iterative-generation/design.md](openspec/changes/improve-v1-iterative-generation/design.md), [repair-replay.md](openspec/changes/improve-v1-iterative-generation/repair-replay.md), [astra-ten.md](openspec/changes/improve-v1-iterative-generation/astra-ten.md), [v1-scalable-corpus/spec.md](openspec/changes/improve-v1-iterative-generation/specs/v1-scalable-corpus/spec.md), [fix-v1-codex-rejections](openspec/changes/fix-v1-codex-rejections/proposal.md).
- Поля профилей, бюджет и legacy-команды: [`configs/README.md`](configs/README.md).
- Реальный шаблон обучения: [`tools/unsloth-check/README.md`](tools/unsloth-check/README.md).

> [!IMPORTANT]
> Реальные платные/подписочные вызовы, `providers probe` и генерация без `--offline` расходуют квоту или деньги. Запускайте их только после отдельного согласования; не записывайте ключи и токены в репозиторий, не сбрасывайте `uncertain` автоматически и не изменяйте существующие `runs/` вручную.
