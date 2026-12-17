# Финальный аудит перед защитой

Проверка выполнена по сохранённым файлам. Модели заново не обучались, кросс-валидация, Evidently и Fairlearn заново не запускались, пороги, выборки и числа результатов не менялись. Функциональность не расширялась.

Машиночитаемый итог: `reports/final_audit.json`.

## 1. Соответствие заданию

| Требование | Реализация | Подтверждение | Итог |
| --- | --- | --- | --- |
| German Credit через `fetch_openml` | `src/download_data.py`: `fetch_openml(data_id=31, as_frame=True)` | `data/raw/credit_g.csv`, `data/raw/credit_g_source.json` | выполнено |
| Обучение CatBoost | `src/train.py`, модели `models/catboost_full.cbm` и `models/catboost_reduced.cbm` | `reports/metrics/model_comparison.csv`, `best_params_full.json`, `best_params_reduced.json` | выполнено |
| Сдвиг age на +5 лет | `src/simulate_drift.py`, `AGE_SHIFT_YEARS = 5` | `data/drift/age_drift.csv`: каждая строка старше Current ровно на 5 | выполнено |
| Изменение распределения целевых классов | `target_drift` и `combined_drift` | доля bad 0,60 на 100 строках против 0,30 в Current | выполнено |
| Обнаружение дрифта через Evidently | `src/evidently_monitoring.py`, Evidently 0.7.23 | `reports/drift/evidently/monitoring_summary.csv` и HTML/JSON-отчёты | выполнено |
| Fairness по sex | `src/fairness_monitoring.py`, Fairlearn 0.15.0 | `reports/fairness/fairness_metrics.csv` | выполнено |
| Экспорт F1 в Prometheus | `src/metrics_exporter.py`, `monitoring/prometheus.yml` | `reports/monitoring/exporter_metrics.txt`, `prometheus_query_results.json` | выполнено |
| Реальное срабатывание алерта | `monitoring/alert_rules.yml`, `for: 15s` | `alert_inactive_before.json`, `alert_pending.json`, `alert_firing.json`, `alert_recovered.json` | выполнено |

Положительный класс везде `bad = 1`. Порог классификации 0,5. Эталонный F1 CatBoost Full на Reference равен 0,5. Порог алерта — 0,5 × 0,9 = 0,45.

## 2. Согласованность

Сверка 13 декабря 2026 прочитала CSV, JSON и предсказания и пересчитала F1 по сохранённым `y_true` и `y_pred`. Все 36 проверок сошлись.

- Train 600 (bad 180), Reference 200 (bad 60), Current 200 (bad 60). Три выборки не пересекаются и вместе дают 1000 `row_id`.
- В признаки Full и Reduced не входят `class`, `class_label`, `sex`, `row_id`. `personal_status` есть только у Full.
- Матрица Full на Reference: TN 128, FP 12, FN 36, TP 24. Пересчёт по `reference_predictions.csv` совпал с `model_comparison.csv`.
- F1 пяти сценариев дрифта совпал у `drift_model_metrics.csv`, `monitoring_summary.csv` и пересчёта по `scenario_predictions.csv`.
- Fairness Reference: 200 строк, 65 female и 135 male.
- Стресс-тест: F1 файла 0,16091954 совпал с пересчётом по `stress_test_predictions.csv` в пределах 1e-6. Матрица 120, 20, 53, 7. Метки и `row_id` совпали с Current, столбец `age` перемешан.
- Prometheus вернул те же F1: reference 0,5; control 0,5192307692307693; age_drift 0,495049504950495; control_matched 0,5; target_drift 0,5934065934065934; combined_drift 0,5617977528089888; stress_test 0,16091954.
- Запрос `ml_model_reference_f1 * 0.9` вернул 0,45. Состояния правила: inactive, pending, firing, снова inactive.

В Markdown и на графиках те же величины округлены до трёх знаков: 0,519, 0,495, 0,593, 0,562. Полная точность остаётся в CSV и JSON. Средний CV F1 в `best_params_full.json` равен 0,47160966, в тексте этапа 2 он округлён до 0,472. Для Reduced 0,4984793 округлено до 0,498.

Notebook хранят выводы по тем же таблицам. Повторно они в этом аудите не исполнялись: исполнение заново запустило бы расчёты, которые задание запретило повторять.

## 3. Формулировки

Большая часть оговорок уже стояла в документах этапов 1–6: p-value не назван вероятностью истинности H0, пересекающиеся выборки не названы независимыми, p = 0 у `purpose` объяснён нулевой ожидаемой частотой, множественные сравнения без поправки названы, рост F1 при смене доли класса не назван улучшением модели, исключение `personal_status` не названо справедливостью, стресс-тест назван искусственным, firing не назван отправкой уведомления.

Исправлено то, что читалось слишком уверенно или устарело после следующих этапов:

- В `docs/05_fairness_monitoring.md` и `notebooks/05_fairness_monitoring.ipynb` большой разрыв Reduced на `control_matched` больше не объявляется случайным шумом. Написано, что он может быть связан с составом подвыборки и неопределённостью маленького знаменателя.
- Там же bootstrap-интервал абсолютной разности прямо назван не проверкой гипотезы о равенстве групп.
- В `docs/04_evidently_monitoring.md` и в notebook этапа 4 добавлено: отсутствие обнаруженного дрифта не доказывает идентичность распределений. Определение p-value в notebook приведено к вероятности статистики при верной H0 и независимых выборках.
- В `docs/02_model_training.md` и `docs/03_drift_simulation.md` убрана формулировка, будто fairness ещё не считался. Аудит этапа 5 указан, а вывод «исключение столбца не гарантирует справедливости» сохранён.
- В `docs/06_prometheus_monitoring.md` прямо сказано, что экспортёр сохранённых результатов — лабораторная симуляция, а не онлайн-инференс, и что firing не означает уведомление Alertmanager.

Числа в этих абзацах не менялись.

## 4. Графики и скриншоты

Открыты все 54 PNG в `presentation/figures` и `presentation/screenshots`. Пустых файлов нет: минимальное стандартное отклонение пикселей около 25,7. У графиков проекта внешняя кромка белая, подписи в край не упираются. Стиль общий: DejaVu Sans, светлый фон, подписи на русском.

Сверенные с таблицами изображения: матрица Full на Reference показывает 128, 12, 36, 24; сводка Evidently показывает те же F1, доли и флаги, что `monitoring_summary.csv`; интервалы fairness подписаны 1000/1000.

Скриншоты интерфейса Prometheus настоящие. На `prometheus_alerts_firing.png` экземпляр `ModelF1Degradation` находится в состоянии FIRING. В блоке правила на этом снимке описание всё ещё содержит шаблон `{{ $value }}`: интерфейс показывает текст правила, а подставленное значение 0,16091954 записано в `alert_firing.json`. Это ограничение снимка, а не подмена ответа API.

## 5. Воспроизводимость

`README.md` содержит команды PowerShell для каждого этапа, путь к `.venv`, `docker compose -p ml-monitoring-credit` и раздельные команды `set-scenario stress_test` и `set-scenario reference` с паузой около 20 секунд. Образ Prometheus зафиксирован как `prom/prometheus:v3.17.0`. Порты в инструкции совпадают с `docker-compose.yml` и `monitoring/prometheus.yml`: экспортёр 8000, Prometheus только на `127.0.0.1:9090`.

Повторный полный `pytest` в этом аудите: **65 passed**, 10 предупреждений, 39,67 с. Предупреждения идут из установленных Evidently и Litestar, не из тестов проекта. `pip check`: `No broken requirements found`. Кросс-валидация и обучение не запускались.

## 6. Предупреждения, которые не скрыты

- Десять предупреждений pytest остаются в зависимостях.
- Первая запись `exporter_metrics.txt` во время интеграционного прогона успела снять ещё `combined_drift`. Файл затем перезаписан живым `/metrics` сценария reference. Ранний ответ `ml_age_drift = 1` сохранён в `prometheus_query_results.json` как `age_drift_before_reference_scrape`.
- На коротком замере `control` правило `TargetDriftDetected` ещё несколько секунд оставалось firing, пока не доехал следующий сбор. Это есть в `monitoring_timeline.csv`.
- `ExporterUnavailable` на живом экспортёре не зажигался. Переход в firing при `up = 0` проверен только `promtool test rules`.
- Двадцать тестов признаков идут без поправки на множественные сравнения. Часть `FAIL` в control ожидаема при пороге 0,05.
- p-value 0 у `purpose` в паре control_matched / target_drift — артефакт нулевой ожидаемой частоты, а не мера экстремального дрифта.
- Dataset drift ни разу не обнаружен. Это не доказательство одинаковых распределений.
- Рост F1 на target_drift сопровождается падением Accuracy и ростом Log Loss.
- Самый большой fairness-разрыв сидит на 33 женщинах и 14 метках bad. Его нельзя ни объявить шумом, ни свойством модели.
- Порог алерта 10% и `for: 15s` — демонстрационные настройки.
- Система читает сохранённые отчёты. Это не промышленный онлайн-инференс и не отправка уведомлений.

## 7. Что не менялось

Не переобучались модели, не повторялась кросс-валидация, не запускались заново Evidently и Fairlearn, не менялись порог 0,5, порог 0,45, выборки и сохранённые метрики. Grafana не добавлялась. Презентация не создавалась.
