# Локальная перепроверка `fix-v1-codex-rejections`

Это **локальная** перепроверка сохранённых входов и ответов. Она не является новой
приёмкой внешней моделью, не меняет исходные вердикты и не делает сетевых/платных
  вызовов (Codex, Polza и `providers probe` не запускались при перепроверке).

## Границы и сохранность

- Обе БД читались только через SQLite `mode=ro`:
  `runs/codex-astra-ten-1.sqlite3` (Astra, `codex:gpt-6.3-astra`) и
  `runs/codex-ten-1.sqlite3` (Luna, `codex:gpt-5.6-luna`).
- SHA-256 до и после локальных проверок совпадает:
  - Astra: `404ad7d5b111c3eb46759904876d8314011938aaee252d97162319a5e2700607`
  - Luna: `3cfa91db1d41129dcbf1a765a831b3b98dc4e5f43973f691c89fd3e2dbea66cb`
- Оба исходных прогона `interrupted`: обработано 10 из 60 входов, итог 0 принятых,
  10 отклонённых; оставшиеся 50 входов не имеют итоговых записей и локально не
  перепроверялись (нет сохранённых ответов/трасс).
- В строках `cases` обеих БД отсутствует сохранённый текст `rationale` (колонка
  пуста). Поэтому локальная проверка обоснований не может подтвердить приёмку даже
  там, где граф статически валиден и трассы проходят; в таблицах это отражено как
  `insufficient_evidence` и `missing: rationale`.
- Сохранённые входы созданы до появления новых публичных условий симуляции
  (`v1-prompts-4` / `v1-planner-guide-1`). Новые факты не добавлялись в старые
  входы задним числом. Поэтому после включения локальной проверки предпосылок
  Pilz/профиля/участка старые графы с движением закономерно получают
  `UNCONFIRMED_PLANNER_REQUIREMENTS` и не подтверждаются задним числом.
- Проверки символические: `physical_feasibility=not_evaluated`, ROS/робот не
  запускались; закрытые трассы и служебные поля не отправлялись модели.
- Вердикт внешней модели на новых входах с явными условиями симуляции неизвестен:
  новая генерация через Codex/Pilza не выполнялась.

## Дополнительная проверка отклонённого объяснения

Для `v1-tool-b0-continuation` Astra исходный текст сохранился в `attempts.text`
на этапе `rationale`, хотя в `cases` поле пустое. Вызов `validate_rationale_v1_local`
с полем `rationale` из JSON попытки, исходными `answer_json` и `public_json`
из `cases` вернул `[]`. Ложный отказ устранён на реальном тексте. Попыток
`rationale_check` в этом прогоне нет, поэтому полная приёмка не подтверждена.

## ASTRA — `codex-astra-ten-1`

Колонки: исходный вердикт/причина; локальная проверка **до** исправлений (из
сохранённого `validation.json`); локальная проверка **после** исправлений текущим
кодом (только чтение БД).

| ID | Исходно | Локально до | Локально после | Остаточные ограничения/ошибки |
|---|---|---|---|---|
| `v1-composite-b0-continuation` | rejected `graph_invalid:UNKNOWN_OBJECT,UNKNOWN_OBJECT` | rejected: static `UNKNOWN_OBJECT` (2), 12 fail трасс, нет rationale | rejected: static `UNCONFIRMED_PLANNER_REQUIREMENTS` + `UNKNOWN_OBJECT` (2), 12 fail трасс, нет rationale | граф реально ссылается на `S1X`; нет rationale; старый вход без новых фактов |
| `v1-composite-b0-parent` | rejected `task_catalog_mismatch` | insufficient: нет answer/rationale | insufficient: нет answer/rationale | отказ до `program`; сохранённого графа нет |
| `v1-handover-b0-continuation` | rejected `trace_failed:lost_and_located...|receiver_failed...` | rejected: static/status ok, 2 fail трассы, нет rationale | rejected: static `UNCONFIRMED_PLANNER_REQUIREMENTS`, 13 fail трасс, нет rationale | прежние ошибки трасс не доходят из-за новых отсутствующих фактов; нет rationale |
| `v1-handover-b0-parent` | rejected `trace_failed:...final_goal_not_satisfied:handed_over(cube_1,A)...|REQUEST_ALREADY_PENDING:H1` | rejected: static/status ok, 8 fail трасс, нет rationale | rejected: static `UNCONFIRMED_PLANNER_REQUIREMENTS`, 14 fail трасс, нет rationale | сохранённый ответ уже указывает `handed_over(cube_1,H1)`, ложная цель `A` исправлена тестами; старый вход без условий симуляции |
| `v1-standalone-contrast_already_placed-b0` | rejected `task_check_rejected` (`source_zone_mismatch`) | insufficient: нет answer/rationale | insufficient: нет answer/rationale | отказ до `program`; согласованность занятости исправлена в генераторе/тестах |
| `v1-standalone-detour-b0` | rejected `program_check_rejected` (не подтверждены Pilz/OMPL условия) | insufficient: static/status ok, 0 fail трасс, нет rationale | rejected: static `UNCONFIRMED_PLANNER_REQUIREMENTS`, 13 fail трасс, нет rationale | ровно отсутствие новых публичных условий симуляции в старом входе |
| `v1-tool-b0-continuation` | rejected `rationale_local:route_claim_without_motion` | insufficient: static/status ok, 0 fail трасс, нет rationale в cases | 5/5 трасс; локальная проверка текста из attempts прошла | нет результата внешней проверки `rationale_check` |
| `v1-tool-b0-parent` | rejected `task_catalog_mismatch` (`dispense` вместо mark) | insufficient: нет answer/rationale | insufficient: нет answer/rationale | отказ до `program`; контекст «нанеси маркером отметку» исправлен тестами |
| `v1-transfer-b0-continuation` | rejected `trace_failed:lost_and_located...expected=success` | rejected: static/status ok, 1 fail трассы, нет rationale | rejected: static `UNCONFIRMED_PLANNER_REQUIREMENTS`, 12 fail трасс, нет rationale | старая трасса не подтверждена; новых условий симуляции во входе нет |
| `v1-transfer-b0-parent` | rejected `program_check_rejected` (Pilz/OMPL/lift/release) | insufficient: static/status ok, 0 fail трасс, нет rationale | rejected: static `UNCONFIRMED_PLANNER_REQUIREMENTS`, 13 fail трасс, нет rationale | старый вход без условий симуляции; внешний `program_check` не переигрывался |

## LUNA — `codex-ten-1`

| ID | Исходно | Локально до | Локально после | Остаточные ограничения/ошибки |
|---|---|---|---|---|
| `v1-composite-b0-continuation` | rejected `graph_invalid:ACTION_NOT_IN_CATALOG,UNBOUNDED_CYCLE` | rejected: static те же 2 кода, 12 fail трасс, нет rationale | rejected: static `ACTION_NOT_IN_CATALOG`, `UNBOUNDED_CYCLE`, `UNCONFIRMED_PLANNER_REQUIREMENTS`; 12 fail трасс, нет rationale | реальные ошибки графа сохранены; плюс старый вход без условий симуляции |
| `v1-composite-b0-parent` | rejected `task_check_rejected` (`unavailable_tool`) | insufficient: нет answer/rationale | insufficient: нет answer/rationale | отказ до `program`; сохранённого графа нет |
| `v1-handover-b0-continuation` | rejected `graph_invalid:UNBOUNDED_CYCLE` | rejected: static те же 2 кода, 13 fail трасс, нет rationale | rejected: static `UNBOUNDED_CYCLE`, `UNCONFIRMED_PLANNER_REQUIREMENTS`; 13 fail трасс, нет rationale | реальный цикл сохранён; нет rationale |
| `v1-handover-b0-parent` | rejected `answer_status_mismatch` (`clarification_required`) | insufficient: static/status ok, 0 fail трасс, нет rationale | insufficient: static/status ok, 0 fail трасс, нет rationale | сохранён ответ `clarification_required`, а не ready-граф; нет rationale |
| `v1-standalone-contrast_already_placed-b0` | rejected `answer_status_mismatch` (`clarification_required`) | insufficient: static/status ok, 0 fail трасс, нет rationale | insufficient: static/status ok, 0 fail трасс, нет rationale | сохранён `clarification_required`; старый вход без новых фактов, поэтому статическая проверка графа неприменима |
| `v1-standalone-detour-b0` | rejected `graph_invalid:UNBOUNDED_CYCLE` | rejected: static `UNBOUNDED_CYCLE`, 13 fail трасс, нет rationale | rejected: static `UNBOUNDED_CYCLE`, `UNCONFIRMED_PLANNER_REQUIREMENTS`; 13 fail трасс, нет rationale | реальный цикл сохранён; нет rationale |
| `v1-tool-b0-continuation` | rejected `trace_failed:confirmed_replacement...operator:expected=replan` | rejected: static/status ok, 1 fail трассы, нет rationale | rejected: static/status ok, 1 fail трассы (`confirmed_replacement`), нет rationale | реальная ошибка ветви перепланирования сохранена; нет rationale |
| `v1-tool-b0-parent` | rejected `answer_status_mismatch` (`clarification_required`) | insufficient: static/status ok, 0 fail трасс, нет rationale | insufficient: static/status ok, 0 fail трасс, нет rationale | сохранён `clarification_required`; нет rationale |
| `v1-transfer-b0-continuation` | rejected `trace_failed:route_blocked_then_restored...|lost_and_located...|persistent_plan_failure...|confirmed_replacement...` | rejected: static/status ok, 4 fail трасс, нет rationale | rejected: static `UNCONFIRMED_PLANNER_REQUIREMENTS`, 12 fail трасс, нет rationale | старые ошибки трасс перекрыты отсутствием новых условий симуляции; ответ не принят |
| `v1-transfer-b0-parent` | rejected `graph_invalid:UNREACHABLE_NODE,UNBOUNDED_CYCLE` | rejected: static 2 кода, 13 fail трасс, нет rationale | rejected: static `UNREACHABLE_NODE`, `UNBOUNDED_CYCLE`, `UNCONFIRMED_PLANNER_REQUIREMENTS`; 13 fail трасс, нет rationale | реальные недостижимость/цикл сохранены; нет rationale |

## Команды воспроизведения

```bash
# Автономные регрессии фикса (без runs/ и без сети)
uv run pytest -q tests/test_v1_case_consistency.py

# Полный прогон; существующий сборный сбой другого незавершённого изменения
# (отсутствует qwen_sg.v1_polza_check) не исправлялся:
uv run pytest -q -rs
uv run pytest -q --ignore=tests/test_v1_polza_check.py

# Фактические локальные итоги: без test_v1_polza_check — 408 passed, 1 skipped
# (существующий skip); `pytest -q -rs` останавливается на сборе только из-за
# отсутствующего модуля qwen_sg.v1_polza_check. Offline-пилот во временной БД:
# 60 accepted, 0 rejected (5 blocked, 5 clarification_required), 0 external calls.

# OpenSpec
openspec validate --all --strict --no-interactive

# Локальная перепроверка сохранённых БД только на чтение (mode=ro)
# выполнялась временным скриптом <temp-dir>/replay_script.py, который
# импортирует qwen_sg.v1_review._revalidate_case и открывает
# file:runs/...sqlite3?mode=ro. Запись в runs/ не выполнялась.

# Offline-пилот во временном каталоге (без внешних вызовов)
tmp_dir="$(mktemp -d)"
python3 - "$tmp_dir" <<'PY'
import pathlib, sys, yaml
tmp_dir = pathlib.Path(sys.argv[1])
raw = yaml.safe_load(pathlib.Path("configs/v1_pilot.yaml").read_text(encoding="utf-8"))
raw["database_path"] = str(tmp_dir / "fix-v1-offline.sqlite3")
(tmp_dir / "fix-v1-offline.yaml").write_text(
    yaml.safe_dump(raw, allow_unicode=True, sort_keys=False), encoding="utf-8"
)
PY
uv run qwen-sg generate --config "$tmp_dir/fix-v1-offline.yaml" \
  --offline --run-id fix-v1-offline-check
uv run qwen-sg validate --run-id fix-v1-offline-check \
  --database "$tmp_dir/fix-v1-offline.sqlite3"
```
