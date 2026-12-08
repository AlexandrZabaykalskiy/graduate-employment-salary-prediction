import hashlib
import json
import os
import pickle
import warnings
from datetime import datetime
from typing import Any, Mapping

import pandas as pd

ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), "artifacts")

NUMERIC_FEATURES = (
    "count_graduate",
    "percent_combine_work_and_study",
    "average_age",
    "year",
)

CATEGORICAL_FEATURES = (
    "okato",
    "gender",
    "education_level",
    "specialty_code",
    "specialty_section",
    "university",
)

MODEL_FILES = {
    "salary": "average_salary_fact_med.pkl",
    "employment": "percent_employed.pkl",
}

MONTH_COLS = [
    "Январь", "Февраль", "Март", "Апрель",
    "Май", "Июнь", "Июль", "Август",
    "Сентябрь", "Октябрь", "Ноябрь", "Декабрь",
]


def _load_inflation_df() -> pd.DataFrame:
    infl = pd.read_csv(os.path.join(ARTIFACTS_DIR, "infl.csv"))
    infl.columns = [infl.columns[0]] + [col[1:] for col in infl.columns[1:]]
    return infl


def inflation_from_2025_to_current_month_start(inflation_df: pd.DataFrame) -> float:
    """Накопленная инфляция с начала 2025 до начала текущего месяца (доля, не %)."""
    now = datetime.now()
    current_year = now.year
    current_month = now.month
    factors = []

    for _, row in inflation_df.iterrows():
        year = int(row["Год"])
        if year < 2025 or year > current_year:
            continue

        if year == current_year:
            months_to_use = MONTH_COLS[: current_month - 1]
        else:
            months_to_use = MONTH_COLS

        for col in months_to_use:
            value = row[col]
            if pd.isna(value):
                continue
            factors.append(1 + float(value) / 100)

    if not factors:
        return 0.0

    total_factor = 1.0
    for factor in factors:
        total_factor *= factor
    return total_factor - 1.0


def _load_categorical_info() -> dict:
    path = os.path.join(ARTIFACTS_DIR, "categorical_features_info.json")
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return {
        feat: {
            "values": info["unique_values"],
            "allowed": set(info["unique_values"]),
            "default": info.get("most_frequent_value"),
        }
        for feat, info in raw.items()
        if feat in CATEGORICAL_FEATURES
    }


def validate_categorical(categorical: Mapping[str, Any]) -> None:
    errors = []
    for feat in CATEGORICAL_FEATURES:
        value = str(categorical.get(feat, ""))
        if feat not in CATEGORICAL_INFO:
            continue
        if value not in CATEGORICAL_INFO[feat]["allowed"]:
            errors.append(f"{feat}={value!r}")
    if errors:
        raise ValueError(
            "Недопустимые категориальные значения: " + ", ".join(errors)
        )


def _load_categories() -> dict | None:
    path = os.path.join(ARTIFACTS_DIR, "categorical_categories.pkl")
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def _prepare_features(
    numeric: Mapping[str, Any],
    categorical: Mapping[str, Any],
    categories: dict | None,
) -> pd.DataFrame:
    X = pd.DataFrame([{**numeric, **categorical}], columns=NUMERIC_FEATURES + CATEGORICAL_FEATURES)

    for col in NUMERIC_FEATURES:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    for col in CATEGORICAL_FEATURES:
        X[col] = X[col].astype("string").fillna("unknown").astype("category")
        train_cats = None
        if categories and col in categories:
            train_cats = categories[col]
        elif col in CATEGORICAL_INFO:
            train_cats = CATEGORICAL_INFO[col]["values"]
        if train_cats is not None:
            X[col] = X[col].cat.set_categories(train_cats)

    return X


def _load_models() -> dict:
    models = {}
    digests = {}
    for name, filename in MODEL_FILES.items():
        path = os.path.join(ARTIFACTS_DIR, filename)
        with open(path, "rb") as f:
            raw = f.read()
            digests[name] = hashlib.md5(raw).hexdigest()
            models[name] = pickle.loads(raw)
    if len(set(digests.values())) == 1:
        warnings.warn(
            "average_salary_fact_med.pkl и percent_employed.pkl — один и тот же файл. "
            "Пересохраните модель занятости из обучения.",
            stacklevel=2,
        )
    return models


CATEGORIES = _load_categories()
CATEGORICAL_INFO = _load_categorical_info()
MODELS = _load_models()
INFLATION_DF = _load_inflation_df()


def get_categorical_options() -> dict:
    return {
        feat: {"values": info["values"], "default": info["default"]}
        for feat, info in CATEGORICAL_INFO.items()
    }


def predict_all(numeric: Mapping[str, Any], categorical: Mapping[str, Any]) -> dict:
    validate_categorical(categorical)
    X = _prepare_features(numeric, categorical, CATEGORIES)
    predictions = {name: float(model.predict(X)[0]) for name, model in MODELS.items()}
    predictions["employment"] = predictions["employment"] / 100

    inflation_rate = inflation_from_2025_to_current_month_start(INFLATION_DF)
    salary_base = predictions["salary"]
    predictions["salary"] = salary_base * (1 + inflation_rate)

    return {
        "predictions": predictions,
        "salary_base": salary_base,
        "inflation_rate": inflation_rate,
    }
