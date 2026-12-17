# Экспорт метрик в Prometheus и алерты

Экспортёр отдаёт заранее посчитанные метрики CatBoost Full, Prometheus их забирает и сам вычисляет правила. Это лабораторная симуляция мониторинга сохранённых результатов, а не промышленная система онлайн-инференса. Состояние firing в Prometheus не означает отправку уведомления: Grafana и Alertmanager в проект не входят, Telegram и почта не настраивались.

Модель не переобучалась. Evidently и Fairlearn повторно не запускались. Числа качества, дрифта и fairness читаются из уже сохранённых отчётов. F1 дополнительно пересчитывается по сохранённым `y_true` и `y_pred`. Стресс-тест — единственный новый расчёт: он один раз прогоняет сохранённую модель по перемешанным признакам.

## 1. Архитектура

На Windows работает процесс экспортёра из `.venv`. В Docker Desktop работает только контейнер `ml-monitoring-credit-prometheus`. Prometheus публикует интерфейс на `127.0.0.1:9090` и забирает метрики с `host.docker.internal:8000`. Контейнер `navigator-postgres` не изменялся.

```text
monitoring/scenario_state.json
        │  смена сценария без перезапуска Prometheus
        ▼
src/metrics_exporter.py          HTTP GET /metrics
        │  prometheus_client, Gauge
        ▼
Prometheus 3.17.0                scrape 5 с, evaluation 5 с
        │  alert_rules.yml
        ▼
состояния inactive / pending / firing
```

Это pull-модель. Экспортёр никуда не отправляет метрики. Prometheus по расписанию сам открывает `/metrics` и забирает текст. Если экспортёр недоступен, у задания `ml-monitoring` появляется `up = 0`. Это не подменяется значением F1.

Образ зафиксирован тегом `prom/prometheus:v3.17.0`, не `latest`. Фактический digest образа: `sha256:a6f2ddb4d32d78318cb4b13444db5bc15121785be19b74599ae1067a9a20761c`. Ответ `/api/v1/status/buildinfo`: версия 3.17.0, revision `09044a3c117f4690a75518ae0ef591a9c7181939`, дата сборки `20261211-08:25:24`. История TSDB лежит в именованном volume `ml-monitoring-credit-prometheus-data`.

Описание Prometheus: [обзор](https://prometheus.io/docs/introduction/overview/), [начало работы](https://prometheus.io/docs/prometheus/latest/getting_started/). Клиент Python: [prometheus-client](https://github.com/prometheus/client_python), [документация клиента](https://prometheus.github.io/client_python/).

## 2. Gauge, /metrics и временные ряды

Gauge — величина, которую можно заменить и меньшим, и большим числом. F1 текущей порции именно такой: при смене сценария новое значение затирает предыдущее. Counter здесь не подходит, потому что он рассчитан на неубывающий счётчик.

Фрагмент живого `/metrics` на сценарии reference:

```text
ml_model_f1{model="catboost_full"} 0.5
ml_model_f1_threshold{model="catboost_full"} 0.45
ml_age_drift{model="catboost_full"} NaN
ml_current_scenario{model="catboost_full",scenario="reference"} 1.0
```

Строка состоит из имени, необязательных меток и числа. Перед ней Prometheus-клиент пишет `# HELP` и `# TYPE ... gauge`.

Временной ряд — это имя вместе с набором меток. У F1 метка только `model="catboost_full"`. Сценарий в неё не входит, поэтому переход reference → stress_test → reference остаётся одной линией, а не семью разными рядами. Текущий сценарий вынесен в `ml_current_scenario`: ровно семь рядов, по одному на имя из фиксированного списка, и единица стоит только у активного.

`ml_model_f1_threshold` — порог алерта, эталонный F1 × 0,9. Для эталона 0,5 это 0,45. Порог классификации по-прежнему 0,5 и в эту метрику не записывается.

Если для сценария величины нет, gauge получает NaN. Следующий scrape заменяет старое число, а не оставляет его «текущим». Ноль на место пропуска не ставится. У reference и stress_test нет отчёта Evidently, поэтому доли и флаги дрифта там NaN. У stress_test нет fairness-аудита, поэтому три fairness-gauge тоже NaN. Сравнение с NaN в PromQL ложно, поэтому отсутствующий F1 не превращается в алерт «F1 = 0».

Экспортируются:

| Метрика | Смысл |
| --- | --- |
| `ml_model_f1` | F1 класса bad текущей порции |
| `ml_model_reference_f1` | эталон 0,5 |
| `ml_model_accuracy`, `precision`, `recall`, `roc_auc`, `log_loss` | качество той же порции |
| `ml_model_f1_threshold` | 0,45 |
| `ml_feature_drift_share`, `ml_feature_drift_count` | входные признаки с дрифтом по сохранённому Evidently |
| `ml_dataset_drift`, `ml_age_drift`, `ml_target_drift`, `ml_prediction_drift` | 1 или 0, если отчёт есть |
| `ml_fairness_demographic_parity_difference` | модуль разности selection rate |
| `ml_fairness_equal_opportunity_difference` | модуль разности TPR |
| `ml_fairness_equalized_odds_difference` | большая из разностей TPR и FPR |
| `ml_batch_size`, `ml_batch_bad_share` | размер порции и доля фактического bad |
| `ml_batch_processed_timestamp_seconds` | unix-время смены порции |
| `ml_current_scenario` | какой сценарий активен |

`row_id`, пол и поля клиента в метки не попадают.

Интервал сбора `scrape_interval` — как часто Prometheus забирает `/metrics`: здесь 5 секунд. `scrape_timeout` поставлен 4 секунды, потому что он должен быть короче интервала сбора. Интервал вычисления `evaluation_interval` — как часто Prometheus проверяет правила: тоже 5 секунд. Это демонстрационные интервалы, а не промышленный регламент.

PromQL — язык запросов по рядам. Правило деградации:

```promql
ml_model_f1{model="catboost_full"} < ml_model_reference_f1{model="catboost_full"} * 0.9
```

Одинаковая метка `model` сопоставляет левый и правый ряды. `{{ $value }}` в подписи алерта — значение левой части, то есть текущий F1. Основы запросов: [PromQL](https://prometheus.io/docs/prometheus/latest/querying/basics/). Типы метрик: [metric types](https://prometheus.io/docs/concepts/metric_types/).

## 3. Сценарии и Docker Compose

Список: `reference`, `control`, `age_drift`, `control_matched`, `target_drift`, `combined_drift`, `stress_test`. Имя пишется в `monitoring/scenario_state.json`. Экспортёр перечитывает файл примерно раз в секунду и публикует новый снимок и новое время порции. Prometheus перезапускать не нужно.

Docker Compose поднимает один сервис проекта `ml-monitoring-credit`: официальный Prometheus, конфиг и правила только для чтения, данные в своём volume. Команда `docker compose -p ml-monitoring-credit` не управляет контейнерами других проектов.

Порты 8000 и 9090 перед запуском были свободны, поэтому предпочтительные порты не сдвигались. Prometheus слушает только localhost.

## 4. Порог F1 и состояния правила

Эталонный F1 CatBoost Full на Reference равен 0,5. Порог правила — 90% эталона:

\[
0{,}5 \times 0{,}9 = 0{,}45
\]

Живой запрос `ml_model_reference_f1 * 0.9` вернул 0,45. Снижение на 10% — демонстрационная инженерная настройка. Это не статистически обоснованный банковский норматив и не порог отказа в кредите.

Правило с `for: 15s` устроено так:

| Состояние | Когда |
| --- | --- |
| inactive | условие ложно или ряда нет |
| pending | условие стало истинным, но 15 секунд ещё не прошли |
| firing | условие остаётся истинным непрерывно 15 секунд |

`for` задерживает переход в firing. Обратно, в inactive, правило возвращается на следующей проверке после того, как условие стало ложным, без повторных 15 секунд.

Ни один из ранее сохранённых сценариев этот порог не пересекает. Самый низкий F1 среди них — age_drift, 0,49504950495049505. Поэтому деградация проверялась на стресс-тесте, а не сдвигом порога.

Правила Prometheus только вычисляют состояние. Alertmanager забирает уже firing-алерты и решает, куда их отправить. Его в проекте нет, так что доставка уведомлений не реализована. Состояние видно на странице Alerts и в `/api/v1/rules`. Описание правил: [alerting rules](https://prometheus.io/docs/prometheus/latest/configuration/alerting_rules/).

Дополнительные правила, тоже с `for: 15s`:

- `AgeDriftDetected`: `ml_age_drift == 1`. Это флаг сохранённого отчёта Evidently, не новый тест.
- `TargetDriftDetected`: `ml_target_drift == 1`.
- `ExporterUnavailable`: `up{job="ml-monitoring"} == 0`. Пока экспортёр отвечает, правило inactive. Его срабатывание при `up = 0` проверено `promtool test rules`, без остановки живого экспортёра.

## 5. Стресс-тест

`src/stress_test.py` копирует Current и независимо переставляет каждый из 20 входных признаков CatBoost Full. Генератор — `numpy` `default_rng(42)`. Seed задан до расчёта и после просмотра метрик не менялся. `row_id`, `class`, `class_label` и `sex` остаются на своих строках. Исходный Current и файл `models/catboost_full.cbm` по байтам не изменились. `fit` не вызывается.

Такой сценарий рвёт связь признаков с целевой переменной. Это искусственная порча данных, а не реалистичный прогноз поведения клиентов и не сценарий дрифта населения.

Фактический результат на 200 строках, порог классификации 0,5, положительный класс bad:

| Метрика | Значение |
| --- | --- |
| F1 | 0,16091954 |
| Accuracy | 0,635 |
| Precision | 0,25925926 |
| Recall | 0,11666667 |
| ROC-AUC | 0,50904762 |
| Log loss | 0,71206468 |
| TN, FP, FN, TP | 120, 20, 53, 7 |

Доля фактического bad осталась 0,3: метки не перемешивались. F1 ниже 0,45, поэтому отдельная подставная метрика не создавалась. Число 0,16091954 — качество сохранённой модели на испорченных признаках, а не тестовая константа.

Файлы: `data/drift/stress_test.csv`, `reports/monitoring/stress_test_metrics.json`, `stress_test_predictions.csv`, `stress_test_metadata.json`.

## 6. Что показал живой Prometheus

Проверка шла через HTTP API, а не через чтение YAML. Цель `ml-monitoring` была `up`, адрес сбора `http://host.docker.internal:8000/metrics`. Prometheus ответил `Prometheus Server is Ready.`

Сценарий reference, 13 декабря 2026, 16:25:02 +03: `ModelF1Degradation` был inactive. Запрос F1 вернул 0,5.

После перехода на `stress_test`:

- 16:25:08 +03 — pending, в подписи текущий F1 равен 0,16091954, `activeAt` = 2026-12-13T13:25:03Z;
- 16:25:25 +03 — firing у того же `activeAt`. Между наблюдением pending и firing прошло около 16 секунд, что согласуется с `for: 15s` и интервалом проверки 5 секунд.

Возврат на reference, 16:25:33 +03: `ModelF1Degradation` снова inactive. Отдельной задержки на восстановление не было.

Дальше те же ответы API показали дополнительные правила:

- на `age_drift` в 16:25:59 +03 `AgeDriftDetected` был firing, а `ModelF1Degradation` оставался inactive: F1 0,495049504950495 выше 0,45;
- на `target_drift` в 16:26:24 +03 `TargetDriftDetected` был firing, `AgeDriftDetected` уже inactive, F1-алерт тоже inactive.

F1, снятый с Prometheus по сценариям: reference 0,5; control 0,5192307692307693; age_drift 0,495049504950495; control_matched 0,5; target_drift 0,5934065934065934; combined_drift 0,5617977528089888; stress_test 0,16091954.

Скриншоты живого интерфейса лежат в `presentation/screenshots/`: график `ml_model_f1`, страница targets и страница alerts в состояниях inactive и firing.

`promtool check config`, `promtool check rules` и `promtool test rules` завершились с SUCCESS. В модульном тесте правил низкий F1 доходит до firing на 25-й секунде, F1 age_drift не доходит, отсутствующий ряд F1 не создаёт алерт, а `up = 0` доводит `ExporterUnavailable` до firing. Вывод записан в `reports/monitoring/promtool_results.txt`.

На коротком замере `control` флаг дрифта цели уже стал 0, но `TargetDriftDetected` ещё несколько секунд оставался firing: новое значение доезжает со следующим сбором. Это видно в `monitoring_timeline.csv` и не скрывалось.

Первая запись `exporter_metrics.txt` успела снять ещё `combined_drift`, потому что ожидание «все алерты inactive» выполнилось раньше, чем Prometheus забрал уже reference. Файл затем перезаписан живым `/metrics` уже устойчивого reference: F1 0,5 и `ml_age_drift` равен NaN. Ранний ответ с `ml_age_drift = 1` сохранён в `prometheus_query_results.json` под ключом `age_drift_before_reference_scrape`.

## 7. Задержка меток и границы лаборатории

В реальном контуре признаки заявки появляются сразу, а фактический `bad` или `good` — позже, иногда через месяцы. Пока `y_true` нет, F1 посчитать нельзя. Экспортёр в таком случае должен отдавать NaN, а не 0 и не последний удачный F1. Иначе алерт деградации либо молчит на старом числе, либо ложно загорается на нуле. В этой лабораторной системе метки уже есть у всех сохранённых порций, включая стресс-тест, поэтому NaN здесь демонстрируется на дрифте и fairness, а не на опоздавшем `y_true`. Метка времени порции показывает, когда снимок сменили, и сама по себе не заменяет алерт свежести.

Ограничения:

- экспортёр читает сохранённые отчёты и предсказания. Это лабораторная симуляция, а не онлайн-инференс по новым заявкам;
- одна учебная модель и ручное или демонстрационное переключение порций, а не поток заявок;
- исторический German Credit, 200 или 100 строк в порции;
- порог 10% и `for: 15s` выбраны, чтобы срабатывание было видно на защите, а не как норматив;
- интервал 5 секунд для продакшена слишком частый и здесь нужен только для короткой демонстрации;
- флаги дрифта и fairness не пересчитываются при отдаче метрик;
- стресс-тест ломает таблицу специально;
- нет Alertmanager, поэтому firing не уходит во внешний канал;
- нет проверки, что экспортёр жив, кроме правила `up == 0`, и оно на работающем процессе остаётся inactive.

## 8. Команды Windows PowerShell

Из корня проекта, интерпретатор существующего `.venv`. Зависимости заново не ставятся. Обучение, Evidently и Fairlearn не запускаются.

```powershell
$env:PYTHONUTF8 = "1"
$env:MPLBACKEND = "Agg"
.\.venv\Scripts\python.exe src\stress_test.py
.\.venv\Scripts\python.exe src\metrics_exporter.py serve --host 0.0.0.0 --port 8000
```

Во втором окне:

```powershell
docker compose -p ml-monitoring-credit up -d
```

Смена сценария, пока экспортёр уже запущен:

```powershell
.\.venv\Scripts\python.exe src\metrics_exporter.py set-scenario stress_test
.\.venv\Scripts\python.exe src\metrics_exporter.py set-scenario reference
.\.venv\Scripts\python.exe src\metrics_exporter.py demo --step-seconds 30
```

`demo` по очереди записывает все семь сценариев. Пока она идёт, ручная запись в тот же файл состояния с ней пересекается. Для ручной демонстрации алерта достаточно `set-scenario`.

Проверка правил тем же образом, что и у запущенного Prometheus:

```powershell
docker run --rm --entrypoint promtool -v "${PWD}\monitoring:/etc/prometheus:ro" prom/prometheus:v3.17.0 check config /etc/prometheus/prometheus.yml
docker run --rm --entrypoint promtool -v "${PWD}\monitoring:/etc/prometheus:ro" prom/prometheus:v3.17.0 check rules /etc/prometheus/alert_rules.yml
docker run --rm --entrypoint promtool -v "${PWD}\monitoring:/etc/prometheus:ro" prom/prometheus:v3.17.0 test rules /etc/prometheus/alert_rules_test.yml
```

Остановить только этот проект, не трогая остальные контейнеры:

```powershell
docker compose -p ml-monitoring-credit stop
```
