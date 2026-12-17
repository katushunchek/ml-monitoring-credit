# ML Monitoring — German Credit Risk

Учебный проект магистратуры по прикладному искусственному интеллекту: воспроизводимая подготовка и мониторинг модели кредитного риска на датасете German Credit (`credit-g`).

Датасет исторический, небольшой и используется только в учебных целях. Статистические различия между группами сами по себе не доказывают дискриминацию.

## Материалы для проверки

Все шесть шагов задания выполнены в учебном эксперименте. Сохранённые результаты доступны без повторного обучения.

- [Итоговый аудит](docs/07_final_audit.md) и [сводка проекта](docs/08_project_summary.md).
- [На macOS / Apple Silicon](docs/09_mac_restore.md): перенос и команды запуска.
- `presentation/screenshots/`: доказательства работы Prometheus.
- `reports/drift/evidently/`: отчёты Evidently; `reports/fairness/`: групповые метрики.
- `notebooks/`: выполненные Jupyter Notebook.

Первоначальные эксперименты выполнены на Windows. Здесь сохранены результаты, без переноса виртуального окружения.

## Статус

Выполнены подготовка данных, обучение исходных моделей, симуляция дрифта, мониторинг Evidently, fairness-аудит и экспорт метрик в Prometheus.

- Этап 1: загрузка German Credit, подготовка `class` и `sex`, EDA.
- Этап 2: разделение Train / Reference / Current, DummyClassifier, две модели CatBoost, эталонный F1 основной модели на Reference.
- Этап 3: пять сценариев дрифта на замороженных моделях. Эталонный F1 CatBoost Full на Reference остаётся 0,5.
- Этап 4: отчёты Evidently 0.7.23 по 20 входным признакам, цели и сохранённым предсказаниям CatBoost Full. Порог dataset drift — доля 0,5. Модели заново не обучались.
- Этап 5: Fairlearn 0.15.0, групповые метрики и различия по `sex` для CatBoost Full и Reduced на Reference и сценариях дрифта. Модели заново не обучались.
- Этап 6: экспорт метрик CatBoost Full в Prometheus 3.17.0 и правила алертов. Grafana и Alertmanager не подключались. Модели заново не обучались.

Финальная проверка перед защитой: [docs/07_final_audit.md](docs/07_final_audit.md). Сводка проекта: [docs/08_project_summary.md](docs/08_project_summary.md). Перечень файлов: [docs/artifact_index.md](docs/artifact_index.md).

## Как воспроизвести этап 1

Команды запускаются из корня проекта интерпретатором уже созданного окружения Python 3.11. Глобальный Python не используется.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name ml-monitoring-credit --display-name "Python (ml-monitoring-credit)"
.\.venv\Scripts\python.exe src\download_data.py
.\.venv\Scripts\python.exe src\prepare_data.py
.\.venv\Scripts\python.exe src\eda.py
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=ml-monitoring-credit notebooks\01_data_exploration.ipynb
```

Повторный запуск `download_data.py` читает `data/raw/credit_g.csv` и не обращается к OpenML. Флаг `--force` скачивает файл заново. Перед записью CSV скрипт проверяет, что round-trip не изменил значения.

Для графиков из терминала удобно задать `MPLBACKEND=Agg`, чтобы Matplotlib не открывал окно.

## Как воспроизвести этап 2

Команды запускаются из корня тем же интерпретатором. Зависимости заново не устанавливаются. `src/train.py` заново проходит сетку из 120 обучений CatBoost. Повторный просмотр notebook сетку не повторяет: `train_models(force=False)` читает сохранённые модели.

```powershell
$env:PYTHONUTF8 = "1"
$env:MPLBACKEND = "Agg"
.\.venv\Scripts\python.exe src\split_data.py
.\.venv\Scripts\python.exe src\train.py
.\.venv\Scripts\python.exe src\evaluate.py
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=ml-monitoring-credit notebooks\02_model_training.ipynb
```

Разделение: Train 600, Reference 200, Current 200, `random_state=42`, стратификация по `class`. Основная модель мониторинга — `models/catboost_full.cbm`. Порог классификации 0,5. Эталонный F1 этой модели на Reference записан в `reports/metrics/primary_model_reference_f1.json`.

CatBoost Reduced не называется справедливой моделью: исключение `personal_status` не убирает возможную косвенную информацию о поле. Проверка справедливости на этом этапе не выполняется.

Подробный разбор: [docs/02_model_training.md](docs/02_model_training.md).

## Как воспроизвести этап 3

Модели заново не обучаются. Train, Reference и Current не перезаписываются.

```powershell
$env:PYTHONUTF8 = "1"
$env:MPLBACKEND = "Agg"
.\.venv\Scripts\python.exe src\simulate_drift.py
.\.venv\Scripts\python.exe src\evaluate_drift.py
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=ml-monitoring-credit notebooks\03_drift_simulation.ipynb
```

Сценарии лежат в `data/drift/`. Метрики — в `reports/drift/`. Подробный разбор: [docs/03_drift_simulation.md](docs/03_drift_simulation.md).

## Как воспроизвести этап 4

Зависимости заново не устанавливаются. Модели заново не обучаются. Train, Reference, Current и CSV сценариев не перезаписываются. Скрипт читает сохранённые предсказания CatBoost Full.

```powershell
$env:PYTHONUTF8 = "1"
$env:MPLBACKEND = "Agg"
.\.venv\Scripts\python.exe src\evidently_monitoring.py
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=ml-monitoring-credit notebooks\04_evidently_monitoring.ipynb
```

Отчёты HTML и JSON, а также сводные CSV — в `reports/drift/evidently/`. Графики — в `presentation/figures/`. Notebook читает уже сохранённые сводки и вызывает расчёт только если `monitoring_summary.csv` отсутствует.

Используется публичный API Evidently 0.7: `Report`, `DataDriftPreset`, `ValueDrift`, `Dataset`, `DataDefinition`. Методы и пороги выбирает библиотека. Описание API: [документация Evidently](https://docs.evidentlyai.com/), [методы data drift](https://docs.evidentlyai.com/metrics/customize_data_drift), [Data Definition](https://docs.evidentlyai.com/docs/library/data_definition).

Подробный разбор результатов: [docs/04_evidently_monitoring.md](docs/04_evidently_monitoring.md).

## Как воспроизвести этап 5

Зависимости заново не устанавливаются. Модели заново не обучаются. Evidently повторно не запускается. Train, Reference, Current, сценарии и сохранённые предсказания не перезаписываются.

```powershell
$env:PYTHONUTF8 = "1"
$env:MPLBACKEND = "Agg"
.\.venv\Scripts\python.exe src\fairness_monitoring.py
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=ml-monitoring-credit notebooks\05_fairness_monitoring.ipynb
```

Таблицы лежат в `reports/fairness/`. Графики — в `presentation/figures/`. Аудит использует Fairlearn 0.15: `MetricFrame`, `selection_rate`, `true_positive_rate`, `false_positive_rate`, `demographic_parity_difference`, `demographic_parity_ratio`, `equalized_odds_difference`, `equalized_odds_ratio`, `equal_opportunity_difference`. Положительный класс — `bad = 1`. Описание метрик: [Fairlearn](https://fairlearn.org/).

`sex` — ось сравнения, а не вход модели. Исключение `personal_status` в CatBoost Reduced не называется достижением справедливости. Пороги 0,1 и правило 80% как вердикт не применяются.

Подробный разбор: [docs/05_fairness_monitoring.md](docs/05_fairness_monitoring.md).

## Как воспроизвести этап 6

Зависимости заново не ставятся. Модели, выборки, Evidently и Fairlearn заново не считаются. Нужны уже созданное `.venv`, Docker Desktop и локальный образ `prom/prometheus:v3.17.0`.

Первое окно держит экспортёр. Второе поднимает только проект Compose `ml-monitoring-credit`.

```powershell
$env:PYTHONUTF8 = "1"
$env:MPLBACKEND = "Agg"
.\.venv\Scripts\python.exe src\stress_test.py
.\.venv\Scripts\python.exe src\metrics_exporter.py serve --host 0.0.0.0 --port 8000
```

```powershell
docker compose -p ml-monitoring-credit up -d
.\.venv\Scripts\python.exe -m pytest
```

Чтобы увидеть алерт, в третьем окне включите стресс-тест:

```powershell
.\.venv\Scripts\python.exe src\metrics_exporter.py set-scenario stress_test
```

Подождите около 20 секунд и откройте `http://127.0.0.1:9090/alerts`. Затем верните reference:

```powershell
.\.venv\Scripts\python.exe src\metrics_exporter.py set-scenario reference
```

Экспортёр слушает `0.0.0.0:8000`, чтобы контейнер достал его через `host.docker.internal`. Интерфейс Prometheus открыт только на `http://127.0.0.1:9090`. Смена сценария пишется в `monitoring/scenario_state.json` и не требует перезапуска Prometheus. Порог деградации F1 — 0,45, то есть 90% эталона 0,5. Это демонстрационная настройка. Подробный разбор: [docs/06_prometheus_monitoring.md](docs/06_prometheus_monitoring.md).

## Данные этапа 1

- Источник: OpenML `fetch_openml(data_id=31, as_frame=True)`. В scikit-learn 1.9 числовой `data_id` уже выбирает конкретную версию, поэтому `version` вместе с ним не передаётся. Фактически загружена версия 1, имя `credit-g`, статус `active`.
- Целевая переменная: `good = 0`, `bad = 1`. Положительный класс для будущего F1 — `bad` (высокий кредитный риск).
- Признак `sex` извлекается из `personal_status` явным словарём. Неизвестная категория останавливает подготовку. Исходный `personal_status` сохраняется.
- На этом этапе нет one-hot encoding, масштабирования, балансировки и удаления строк или признаков.

Подробный разбор: [docs/01_dataset_analysis.md](docs/01_dataset_analysis.md).

## Структура

```text
data/raw/                  исходный credit-g.csv и метаданные загрузки
data/processed/            таблица после кодирования цели и извлечения sex
data/splits/               Train, Reference и Current
data/drift/                пять сценариев на основе Current и stress_test.csv
notebooks/                 исследовательские notebook
src/                       загрузка, подготовка, обучение, оценка и симуляция дрифта
models/                    catboost_full.cbm и catboost_reduced.cbm
reports/eda/               таблицы и JSON этапа 1
reports/drift/             сценарии дрифта, изменение F1 и отчёты Evidently
reports/fairness/          групповые метрики и различия по sex
reports/metrics/           метрики разделения, кросс-валидации и качества
reports/monitoring/        стресс-тест и ответы API Prometheus
monitoring/                конфиг Prometheus, правила и файл сценария
tests/                     проверки данных
presentation/figures/      графики 300 DPI
docs/                      аналитический отчёт
```

## Зависимости

Прямые зависимости закреплены в `requirements.txt`. Полный снимок окружения — `requirements-lock.txt`.

Два закрепления сделаны из-за реальных конфликтов, а не «на всякий случай»:

- `pandas==2.3.3`. Pandas 3.1.2 устанавливается, но Evidently 0.7.23 падает при импорте: из `pandas.core.dtypes.common` удалена функция `infer_dtype_from_object`. `pip check` эту ошибку не видит.
- `plotly==5.24.1`. Evidently 0.7.23 требует `plotly<6`, а незакреплённая зависимость CatBoost разрешилась бы в Plotly 7.x.

На следующих этапах для Evidently используется публичный API версии 0.7: `evidently.Report`, `evidently.presets`, `evidently.metrics`, `DataDefinition`, `Dataset`. Модуль `evidently.legacy` в прикладном коде смешиваться с этим API не будет.
