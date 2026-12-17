# Перенос проекта на macOS (Apple Silicon)

Архив содержит исходный код, учебный датасет, две сохранённые модели, notebook, CSV/JSON/HTML-отчёты и изображения. Оригинальные результаты экспериментов получены на Windows и сохранены. В архиве нет виртуального окружения. Перед публикацией на GitHub запускать обучение, Docker или устанавливать Python не требуется.

## Просмотр результатов без запуска

- [Итоговый аудит](07_final_audit.md)
- [Сводка проекта](08_project_summary.md)
- Отчёты: `reports/`; исходники: `src/`; скриншоты: `presentation/screenshots/`.

## Воспроизведение на macOS

Исходное окружение использовало Python 3.11. Создайте отдельный venv из корня проекта:
```bash
python3.11 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m pip check
./.venv/bin/python -m pytest
```

Файл `requirements-lock.txt` отражает Windows-окружение, поэтому его не следует автоматически устанавливать на macOS. Совместимость всех пинов и бинарных библиотек arm64 в ходе подготовки архива не проверялась. При ошибке сначала диагностируйте зависимость, сохранённые модели и метрики не меняйте. Не запускайте `src/train.py` без необходимости: он выполняет полный поиск гиперпараметров.

Для демонстрации на отдельном ноутбуке сначала проверьте, что порты 8000 и 9090 свободны и Docker Desktop запущен. Не останавливайте процессы других проектов. В первом терминале:
```bash
./.venv/bin/python src/metrics_exporter.py serve --host 0.0.0.0 --port 8000
```
Во втором:
```bash
docker compose -p ml-monitoring-credit up -d
./.venv/bin/python src/metrics_exporter.py set-scenario stress_test
```
Примерно через 20 секунд проверьте http://127.0.0.1:9090/alerts. Верните сценарий командой:
```bash
./.venv/bin/python src/metrics_exporter.py set-scenario reference
docker compose -p ml-monitoring-credit down
```
Экспортёр в первом терминале остановите Ctrl+C. Эта инструкция адаптирована из ранее проверенного запуска Windows. На macOS запуск ещё не подтверждён.
