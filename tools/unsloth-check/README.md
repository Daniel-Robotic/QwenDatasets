# tools/unsloth-check — отдельное окружение для реальной проверки шаблона

Основное окружение проекта остаётся offline: `transformers` и `unsloth` в него
не входят, веса и токенизаторы не скачиваются.

## Подготовка отдельного окружения (вручную, по необходимости)

```bash
uv venv tools/unsloth-check/.venv
uv pip install --python tools/unsloth-check/.venv/bin/python \
  -r tools/unsloth-check/requirements.txt
```

Пакет `qwen_sg` можно использовать из основного каталога без установки:

```bash
PYTHONPATH=src tools/unsloth-check/.venv/bin/python -m qwen_sg.cli \
  check-training --run-id pilot --profile configs/training.yaml \
  --export-dir runs/pilot/export
```

Или установить проект editable в это окружение (`uv pip install --python
tools/unsloth-check/.venv/bin/python -e .`). Сеть для скачивания весов не
используется: путь `tokenizer_path` в профиле должен указывать на уже
существующий локальный каталог токенизатора Qwen. Точные ревизии
`tokenizer_revision` (sha256 локальных файлов) и `chat_template_sha256`
записываются в профиль заранее; превышение `max_transformers_version` или
`max_unsloth_version` исключает пары из публикации.

Если локального токенизатора/пакетов нет, команда честно печатает статус
`unverified` и список `missing` — это не подтверждение совместимости. Для
проверки механики без реального стека используется детерминированная
фикстура `tests/fixtures/unsloth_fixture/` (`backend: fixture`), результат
которой явно помечается `verification_source: fixture` и
`real_stack_verified: false`.
