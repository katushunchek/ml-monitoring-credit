"""Схема German Credit и явные словари преобразования.

Описания признаков пересказаны по документации Statlog / UCI German Credit
и не подменяют наблюдаемые в файле статистики.
"""

from __future__ import annotations

OPENML_DATA_ID = 31
OPENML_NAME = "credit-g"
# В scikit-learn 1.9 data_id уже указывает конкретную версию OpenML.
# Параметр version вместе с числовым data_id передавать нельзя.

TARGET_COLUMN = "class"
POSITIVE_CLASS_LABEL = "bad"
POSITIVE_CLASS = 1

CLASS_MAP = {
    "good": 0,
    "bad": 1,
}

# Явное сопоставление. Ключ, которого нет в данных, допустим.
# Значение, которого нет в словаре, останавливает подготовку.
SEX_MAP = {
    "male div/sep": "male",
    "male single": "male",
    "male mar/wid": "male",
    "female div/dep/mar": "female",
    "female single": "female",
}

SEX_ORDER = ["female", "male"]
CLASS_LABEL_ORDER = ["good", "bad"]

EXPECTED_FEATURE_COLUMNS = [
    "checking_status",
    "duration",
    "credit_history",
    "purpose",
    "credit_amount",
    "savings_status",
    "employment",
    "installment_commitment",
    "personal_status",
    "other_parties",
    "residence_since",
    "property_magnitude",
    "age",
    "other_payment_plans",
    "housing",
    "existing_credits",
    "job",
    "num_dependents",
    "own_telephone",
    "foreign_worker",
]

NUMERIC_FEATURES = [
    "duration",
    "credit_amount",
    "installment_commitment",
    "residence_since",
    "age",
    "existing_credits",
    "num_dependents",
]

# Явный список признаков модели. Исключение «всего, кроме цели» не используется.
ROW_ID_COLUMN = "row_id"
LEAKAGE_COLUMNS = ("class", "class_label", "sex", "row_id")
CATEGORICAL_FEATURES = [
    column for column in EXPECTED_FEATURE_COLUMNS if column not in NUMERIC_FEATURES
]
MODEL_FEATURES_FULL = list(EXPECTED_FEATURE_COLUMNS)
MODEL_FEATURES_REDUCED = [
    column for column in EXPECTED_FEATURE_COLUMNS if column != "personal_status"
]
PRIMARY_MODEL_NAME = "catboost_full"
COMPARISON_MODEL_NAME = "catboost_reduced"
CLASSIFICATION_THRESHOLD = 0.5
RANDOM_STATE = 42
N_CV_SPLITS = 5

CATBOOST_FIXED_PARAMS = {
    "loss_function": "Logloss",
    "random_seed": RANDOM_STATE,
    "verbose": False,
    "allow_writing_files": False,
    "thread_count": 4,
    "task_type": "CPU",
}
CATBOOST_GRID = {
    "depth": (4, 5, 6),
    "iterations": (300, 500),
    "learning_rate": (0.03, 0.05),
}

AGE_BIN_WIDTH_YEARS = 5
DURATION_BIN_WIDTH_MONTHS = 6
CREDIT_AMOUNT_BIN_WIDTH = 1000

FEATURE_DESCRIPTIONS = {
    "checking_status": (
        "Состояние расчётного счёта. Категории кодируют отрицательный баланс, "
        "небольшой положительный остаток, остаток от 200 денежных единиц и выше "
        "либо отсутствие расчётного счёта."
    ),
    "duration": "Запрошенный срок кредита в месяцах.",
    "credit_history": (
        "Кредитная история: отсутствие кредитов или полностью погашенные кредиты, "
        "погашенные кредиты в этом банке, действующие кредиты без просрочки, "
        "прошлые задержки и критические счета либо кредиты в других организациях."
    ),
    "purpose": "Заявленная цель кредита.",
    "credit_amount": (
        "Сумма кредита. В документации исходного исследования единица измерения — "
        "немецкая марка; в самом столбце код валюты не хранится."
    ),
    "savings_status": "Сбережения или ценные бумаги либо отсутствие сведений о них.",
    "employment": "Продолжительность текущей занятости, включая категорию безработных.",
    "installment_commitment": (
        "Размер платежа относительно располагаемого дохода. "
        "В исходной кодировке это компактная целочисленная шкала."
    ),
    "personal_status": (
        "Совмещённая кодировка пола и семейного положения. Столбец сохраняется "
        "без изменений. Признак sex извлекается из него отдельным явным словарём."
    ),
    "other_parties": "Другой участник договора: нет, созаёмщик или поручитель.",
    "residence_since": "Как давно клиент живёт по текущему адресу. Компактный порядковый код.",
    "property_magnitude": (
        "Наиболее существенное известное имущество: недвижимость, страхование жизни, "
        "автомобиль или отсутствие сведений об имуществе."
    ),
    "age": "Возраст клиента в полных годах.",
    "other_payment_plans": "Другие рассрочки: банк, магазин или их отсутствие.",
    "housing": "Жильё: собственность, аренда или бесплатное проживание.",
    "existing_credits": "Число действующих кредитов клиента в этом банке.",
    "job": (
        "Квалификация и тип занятости: от отсутствия работы и неквалифицированного "
        "труда до квалифицированной работы и управления."
    ),
    "num_dependents": "Число лиц, которых клиент содержит.",
    "own_telephone": (
        "Зарегистрирован ли телефон на имя клиента. Признак относится к практике "
        "сбора данных начала 1990-х годов."
    ),
    "foreign_worker": "Отметка, является ли клиент иностранным работником.",
    "class": (
        "Целевая переменная кредитного риска. В исходном файле метки good и bad. "
        "После подготовки good = 0 и bad = 1. Положительный класс для будущего F1 — bad."
    ),
    "class_label": (
        "Исходная текстовая метка класса. Сохранена рядом с числовым кодом, "
        "чтобы преобразование цели можно было проверить построчно."
    ),
    "sex": (
        "Пол, извлечённый из personal_status для будущего fairness-аудита. "
        "Не заменяет исходный столбец. Неизвестная категория останавливает подготовку."
    ),
}
