# Перечень файлов

Каталог собран по дереву проекта без .venv, .git, __pycache__, .pytest_cache, .ipynb_checkpoints и кэша OpenML. У каждого файла указано назначение.

## Корень

| Файл | Назначение |
| --- | --- |
| .gitignore | Исключения Git: окружение, кэши, секреты. |
| README.md | Статус проекта и команды воспроизведения для Windows PowerShell. |
| docker-compose.yml | Prometheus 3.17.0 проекта ml-monitoring-credit. |
| pytest.ini | Путь к тестам и корень импорта. |
| requirements-lock.txt | Полный снимок окружения. |
| requirements.txt | Прямые зависимости с закреплёнными версиями. |

## src

| Файл | Назначение |
| --- | --- |
| src/__init__.py | Пакет src. |
| src/baseline.py | DummyClassifier как нижняя точка сравнения. |
| src/capture_monitoring.py | Съём ответов Prometheus API. |
| src/download_data.py | Загрузка credit-g через fetch_openml. |
| src/eda.py | Таблицы и графики разведочного анализа. |
| src/evaluate.py | Метрики Reference и Current. |
| src/evaluate_drift.py | Качество замороженных моделей на сценариях. |
| src/evidently_monitoring.py | Отчёты Evidently по сохранённым выборкам. |
| src/fairness_monitoring.py | Аудит Fairlearn по sex. |
| src/metrics.py | Формулы бинарных метрик и запись таблиц. |
| src/metrics_exporter.py | Экспорт Gauge и переключение сценария. |
| src/monitoring_data.py | Снимок метрик из сохранённых отчётов. |
| src/paths.py | Пути к данным, моделям и отчётам. |
| src/plot_drift.py | Графики сценариев дрифта. |
| src/plot_evidently.py | Графики решений Evidently. |
| src/plot_fairness.py | Графики групповых метрик. |
| src/plot_monitoring.py | Графики F1, алертов и стресс-теста. |
| src/plot_training.py | Графики обучения и качества. |
| src/prepare_data.py | Кодирование class и извлечение sex. |
| src/schema.py | Списки признаков, порог 0,5 и запрет утечки. |
| src/simulate_drift.py | Пять сценариев, включая age +5 и смену доли bad. |
| src/split_data.py | Разделение Train, Reference и Current. |
| src/stress_test.py | Искусственное перемешивание признаков, seed 42. |
| src/style.py | Общий стиль графиков. |
| src/train.py | Обучение и загрузка двух моделей CatBoost. |

## data

| Файл | Назначение |
| --- | --- |
| data/drift/age_drift.csv | Сценарий дрифта, построенный из Current. |
| data/drift/combined_drift.csv | Сценарий дрифта, построенный из Current. |
| data/drift/control.csv | Сценарий дрифта, построенный из Current. |
| data/drift/control_matched.csv | Сценарий дрифта, построенный из Current. |
| data/drift/stress_test.csv | Копия Current с независимо перемешанными признаками. |
| data/drift/target_drift.csv | Сценарий дрифта, построенный из Current. |
| data/processed/credit_g_processed.csv | Таблица после кодирования цели и извлечения sex. |
| data/raw/credit_g.csv | Исходная выгрузка OpenML и метаданные загрузки. |
| data/raw/credit_g_source.json | Исходная выгрузка OpenML и метаданные загрузки. |
| data/splits/.gitkeep | Train, Reference или Current. |
| data/splits/current.csv | Train, Reference или Current. |
| data/splits/reference.csv | Train, Reference или Current. |
| data/splits/train.csv | Train, Reference или Current. |

## models

| Файл | Назначение |
| --- | --- |
| models/.gitkeep | Пустой маркер каталога. |
| models/catboost_full.cbm | Сохранённая модель CatBoost, без повторного обучения при загрузке. |
| models/catboost_reduced.cbm | Сохранённая модель CatBoost, без повторного обучения при загрузке. |

## notebooks

| Файл | Назначение |
| --- | --- |
| notebooks/01_data_exploration.ipynb | Notebook этапа с сохранёнными выводами. |
| notebooks/02_model_training.ipynb | Notebook этапа с сохранёнными выводами. |
| notebooks/03_drift_simulation.ipynb | Notebook этапа с сохранёнными выводами. |
| notebooks/04_evidently_monitoring.ipynb | Notebook этапа с сохранёнными выводами. |
| notebooks/05_fairness_monitoring.ipynb | Notebook этапа с сохранёнными выводами. |

## reports

| Файл | Назначение |
| --- | --- |
| reports/drift/.gitkeep | Сводка сценария дрифта или качество замороженной модели. |
| reports/drift/drift_confusion_matrices.json | Сводка сценария дрифта или качество замороженной модели. |
| reports/drift/drift_model_metrics.csv | Сводка сценария дрифта или качество замороженной модели. |
| reports/drift/evidently/age_statistical_tests.csv | Сводка сценария дрифта или качество замороженной модели. |
| reports/drift/evidently/diagnostic_control_matched_vs_target_drift.html | HTML-отчёт Evidently. |
| reports/drift/evidently/diagnostic_control_matched_vs_target_drift.json | JSON-снимок Evidently. |
| reports/drift/evidently/diagnostic_control_vs_age_drift.html | HTML-отчёт Evidently. |
| reports/drift/evidently/diagnostic_control_vs_age_drift.json | JSON-снимок Evidently. |
| reports/drift/evidently/diagnostic_target_drift_vs_combined_drift.html | HTML-отчёт Evidently. |
| reports/drift/evidently/diagnostic_target_drift_vs_combined_drift.json | JSON-снимок Evidently. |
| reports/drift/evidently/evidently_dataset_summary.csv | Сводка сценария дрифта или качество замороженной модели. |
| reports/drift/evidently/evidently_feature_drift.csv | Сводка сценария дрифта или качество замороженной модели. |
| reports/drift/evidently/evidently_prediction_drift.csv | Сводка сценария дрифта или качество замороженной модели. |
| reports/drift/evidently/evidently_target_drift.csv | Сводка сценария дрифта или качество замороженной модели. |
| reports/drift/evidently/monitoring_summary.csv | Сводка сценария дрифта или качество замороженной модели. |
| reports/drift/evidently/prediction_reference_vs_age_drift.html | HTML-отчёт Evidently. |
| reports/drift/evidently/prediction_reference_vs_age_drift.json | JSON-снимок Evidently. |
| reports/drift/evidently/prediction_reference_vs_combined_drift.html | HTML-отчёт Evidently. |
| reports/drift/evidently/prediction_reference_vs_combined_drift.json | JSON-снимок Evidently. |
| reports/drift/evidently/prediction_reference_vs_control.html | HTML-отчёт Evidently. |
| reports/drift/evidently/prediction_reference_vs_control.json | JSON-снимок Evidently. |
| reports/drift/evidently/prediction_reference_vs_control_matched.html | HTML-отчёт Evidently. |
| reports/drift/evidently/prediction_reference_vs_control_matched.json | JSON-снимок Evidently. |
| reports/drift/evidently/prediction_reference_vs_target_drift.html | HTML-отчёт Evidently. |
| reports/drift/evidently/prediction_reference_vs_target_drift.json | JSON-снимок Evidently. |
| reports/drift/evidently/reference_vs_age_drift.html | HTML-отчёт Evidently. |
| reports/drift/evidently/reference_vs_age_drift.json | JSON-снимок Evidently. |
| reports/drift/evidently/reference_vs_combined_drift.html | HTML-отчёт Evidently. |
| reports/drift/evidently/reference_vs_combined_drift.json | JSON-снимок Evidently. |
| reports/drift/evidently/reference_vs_control.html | HTML-отчёт Evidently. |
| reports/drift/evidently/reference_vs_control.json | JSON-снимок Evidently. |
| reports/drift/evidently/reference_vs_control_matched.html | HTML-отчёт Evidently. |
| reports/drift/evidently/reference_vs_control_matched.json | JSON-снимок Evidently. |
| reports/drift/evidently/reference_vs_target_drift.html | HTML-отчёт Evidently. |
| reports/drift/evidently/reference_vs_target_drift.json | JSON-снимок Evidently. |
| reports/drift/evidently/target_reference_vs_age_drift.html | HTML-отчёт Evidently. |
| reports/drift/evidently/target_reference_vs_age_drift.json | JSON-снимок Evidently. |
| reports/drift/evidently/target_reference_vs_combined_drift.html | HTML-отчёт Evidently. |
| reports/drift/evidently/target_reference_vs_combined_drift.json | JSON-снимок Evidently. |
| reports/drift/evidently/target_reference_vs_control.html | HTML-отчёт Evidently. |
| reports/drift/evidently/target_reference_vs_control.json | JSON-снимок Evidently. |
| reports/drift/evidently/target_reference_vs_control_matched.html | HTML-отчёт Evidently. |
| reports/drift/evidently/target_reference_vs_control_matched.json | JSON-снимок Evidently. |
| reports/drift/evidently/target_reference_vs_target_drift.html | HTML-отчёт Evidently. |
| reports/drift/evidently/target_reference_vs_target_drift.json | JSON-снимок Evidently. |
| reports/drift/f1_changes.csv | Сводка сценария дрифта или качество замороженной модели. |
| reports/drift/scenario_metadata.json | Сводка сценария дрифта или качество замороженной модели. |
| reports/drift/scenario_predictions.csv | Сводка сценария дрифта или качество замороженной модели. |
| reports/drift/scenario_summary.csv | Сводка сценария дрифта или качество замороженной модели. |
| reports/eda/dataset_summary.json | Таблица разведочного анализа. |
| reports/eda/feature_description.csv | Таблица разведочного анализа. |
| reports/eda/missing_values.csv | Таблица разведочного анализа. |
| reports/eda/numerical_correlation.csv | Таблица разведочного анализа. |
| reports/eda/numerical_statistics.csv | Таблица разведочного анализа. |
| reports/eda/sex_distribution.csv | Таблица разведочного анализа. |
| reports/eda/target_by_sex.csv | Таблица разведочного анализа. |
| reports/eda/target_distribution.csv | Таблица разведочного анализа. |
| reports/fairness/.gitkeep | Групповые метрики или интервалы Fairlearn. |
| reports/fairness/fairness_bootstrap_intervals.csv | Групповые метрики или интервалы Fairlearn. |
| reports/fairness/fairness_confusion_matrices.json | Групповые метрики или интервалы Fairlearn. |
| reports/fairness/fairness_drift_comparison.csv | Групповые метрики или интервалы Fairlearn. |
| reports/fairness/fairness_metrics.csv | Групповые метрики или интервалы Fairlearn. |
| reports/fairness/fairness_model_comparison.csv | Групповые метрики или интервалы Fairlearn. |
| reports/fairness/fairness_summary.json | Групповые метрики или интервалы Fairlearn. |
| reports/fairness/group_metrics.csv | Групповые метрики или интервалы Fairlearn. |
| reports/final_audit.json | Файл проекта. |
| reports/metrics/.gitkeep | Метрики разделения, кросс-валидации или качества. |
| reports/metrics/baseline_metrics.json | Метрики разделения, кросс-валидации или качества. |
| reports/metrics/best_params_full.json | Метрики разделения, кросс-валидации или качества. |
| reports/metrics/best_params_reduced.json | Метрики разделения, кросс-валидации или качества. |
| reports/metrics/classification_reports.json | Метрики разделения, кросс-валидации или качества. |
| reports/metrics/confusion_matrices.json | Метрики разделения, кросс-валидации или качества. |
| reports/metrics/current_predictions.csv | Метрики разделения, кросс-валидации или качества. |
| reports/metrics/cv_results_full.csv | Метрики разделения, кросс-валидации или качества. |
| reports/metrics/cv_results_reduced.csv | Метрики разделения, кросс-валидации или качества. |
| reports/metrics/feature_importance_full.csv | Метрики разделения, кросс-валидации или качества. |
| reports/metrics/feature_importance_reduced.csv | Метрики разделения, кросс-валидации или качества. |
| reports/metrics/model_comparison.csv | Метрики разделения, кросс-валидации или качества. |
| reports/metrics/model_metadata.json | Метрики разделения, кросс-валидации или качества. |
| reports/metrics/primary_model_reference_f1.json | Метрики разделения, кросс-валидации или качества. |
| reports/metrics/reference_predictions.csv | Метрики разделения, кросс-валидации или качества. |
| reports/metrics/split_distribution.csv | Метрики разделения, кросс-валидации или качества. |
| reports/metrics/split_summary.json | Метрики разделения, кросс-валидации или качества. |
| reports/monitoring/alert_age_drift_firing.json | Ответ /api/v1/rules в момент наблюдения алерта. |
| reports/monitoring/alert_firing.json | Ответ /api/v1/rules в момент наблюдения алерта. |
| reports/monitoring/alert_inactive_before.json | Ответ /api/v1/rules в момент наблюдения алерта. |
| reports/monitoring/alert_pending.json | Ответ /api/v1/rules в момент наблюдения алерта. |
| reports/monitoring/alert_recovered.json | Ответ /api/v1/rules в момент наблюдения алерта. |
| reports/monitoring/alert_target_drift_firing.json | Ответ /api/v1/rules в момент наблюдения алерта. |
| reports/monitoring/exporter_metrics.txt | Ответ Prometheus, promtool или журнал интеграционной проверки. |
| reports/monitoring/exporter_metrics_stress.txt | Ответ Prometheus, promtool или журнал интеграционной проверки. |
| reports/monitoring/integration_test_summary.json | Ответ Prometheus, promtool или журнал интеграционной проверки. |
| reports/monitoring/monitoring_timeline.csv | Ответ Prometheus, promtool или журнал интеграционной проверки. |
| reports/monitoring/prometheus_query_results.json | Ответ Prometheus, promtool или журнал интеграционной проверки. |
| reports/monitoring/prometheus_rules.json | Ответ Prometheus, promtool или журнал интеграционной проверки. |
| reports/monitoring/prometheus_targets.json | Ответ Prometheus, promtool или журнал интеграционной проверки. |
| reports/monitoring/prometheus_version.json | Ответ Prometheus, promtool или журнал интеграционной проверки. |
| reports/monitoring/promtool_results.txt | Ответ Prometheus, promtool или журнал интеграционной проверки. |
| reports/monitoring/stress_test_metadata.json | Результат стресс-теста сохранённой модели. |
| reports/monitoring/stress_test_metrics.json | Результат стресс-теста сохранённой модели. |
| reports/monitoring/stress_test_predictions.csv | Результат стресс-теста сохранённой модели. |

## monitoring

| Файл | Назначение |
| --- | --- |
| monitoring/.gitkeep | Пустой маркер каталога. |
| monitoring/alert_rules.yml | Правила Prometheus или их модульный тест. |
| monitoring/alert_rules_test.yml | Правила Prometheus или их модульный тест. |
| monitoring/prometheus.yml | Интервалы сбора и адрес экспортёра. |
| monitoring/scenario_state.json | Текущий сценарий экспортёра. Меняется без правки кода. |

## tests

| Файл | Назначение |
| --- | --- |
| tests/test_data.py | Проверки pytest для соответствующего этапа. |
| tests/test_drift_simulation.py | Проверки pytest для соответствующего этапа. |
| tests/test_evaluation.py | Проверки pytest для соответствующего этапа. |
| tests/test_evidently_monitoring.py | Проверки pytest для соответствующего этапа. |
| tests/test_fairness_monitoring.py | Проверки pytest для соответствующего этапа. |
| tests/test_metrics_exporter.py | Проверки pytest для соответствующего этапа. |
| tests/test_split.py | Проверки pytest для соответствующего этапа. |
| tests/test_stress_test.py | Проверки pytest для соответствующего этапа. |
| tests/test_training.py | Проверки pytest для соответствующего этапа. |

## docs

| Файл | Назначение |
| --- | --- |
| docs/01_dataset_analysis.md | Отчёт этапа 1: данные, цель, sex, ограничения. |
| docs/02_model_training.md | Отчёт этапа 2: разделение, CatBoost, эталонный F1. |
| docs/03_drift_simulation.md | Отчёт этапа 3: сценарии дрифта и изменение качества. |
| docs/04_evidently_monitoring.md | Отчёт этапа 4: тесты Evidently и их ограничения. |
| docs/05_fairness_monitoring.md | Отчёт этапа 5: групповые метрики по sex. |
| docs/06_prometheus_monitoring.md | Отчёт этапа 6: экспортёр, Prometheus и алерты. |
| docs/07_final_audit.md | Финальный аудит соответствия, чисел и формулировок. |
| docs/08_project_summary.md | Сводка всех этапов с фактическими числами. |
| docs/artifact_index.md | Этот перечень файлов. |

## presentation

| Файл | Назначение |
| --- | --- |
| presentation/figures/age_by_target.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/age_distribution.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/age_drift_distribution.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/baseline_model_comparison.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/confusion_matrix_full_current.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/confusion_matrix_full_reference.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/confusion_matrix_reduced_current.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/confusion_matrix_reduced_reference.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/credit_amount_by_target.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/credit_amount_distribution.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/credit_duration_distribution.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/cross_validation_results.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/dataset_split.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/drift_f1_comparison.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/drift_f1_delta.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/drift_metrics_comparison.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/drift_prediction_distribution.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/drift_vs_f1.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/evidently_age_comparison.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/evidently_drift_heatmap.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/evidently_drifted_features.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/evidently_prediction_comparison.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/evidently_target_comparison.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/fairness_confidence_intervals.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/fairness_group_f1.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/fairness_group_sizes.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/fairness_model_comparison.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/fairness_selection_rate.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/fairness_tpr_fpr.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/fairness_under_drift.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/feature_importance_full.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/feature_importance_reduced.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/feature_types.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/missing_values.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/model_metrics_comparison.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/monitoring_scenario_comparison.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/monitoring_summary.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/numerical_correlation_heatmap.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/precision_recall_curve_comparison.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/prometheus_alert_timeline.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/prometheus_f1_timeline.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/roc_curve_comparison.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/sex_distribution.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/split_age_distribution.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/split_sex_distribution.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/split_target_distribution.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/stress_test_comparison.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/target_by_sex.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/target_distribution.png | График 300 DPI по сохранённым таблицам. |
| presentation/figures/target_drift_distribution.png | График 300 DPI по сохранённым таблицам. |
| presentation/screenshots/prometheus_alerts_firing.png | Реальный снимок интерфейса Prometheus. |
| presentation/screenshots/prometheus_alerts_inactive.png | Реальный снимок интерфейса Prometheus. |
| presentation/screenshots/prometheus_f1_graph.png | Реальный снимок интерфейса Prometheus. |
| presentation/screenshots/prometheus_targets.png | Реальный снимок интерфейса Prometheus. |

Всего файлов в перечне: 230. Файл docs/artifact_index.md входит в это число.
