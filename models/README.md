# Модели

Профили `text` и `voice` читают только локальные файлы. Сеть не открывается.

- `models/llm/Qwen3-1.7B-Q4_K_M.gguf`
- `models/asr/whisper-tiny`
- `models/tts/en/en_US-lessac-medium.onnx`
- `models/tts/en/en_US-lessac-medium.onnx.json`

Команда ниже только проверяет, что файлы уже лежат по этим путям. Она ничего не скачивает:

```bash
uv run python scripts/prepare_models.py
```

Обычный pytest модели не грузит. Отдельная проверка живого runtime:

```bash
uv run pytest -m smoke
```

Если файла нет, smoke пропускается. Этот пропуск не считается приёмкой профиля.
