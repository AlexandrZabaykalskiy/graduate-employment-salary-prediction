import os
import math

from flask import Flask, jsonify, render_template, request

from inference import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    get_categorical_options,
    predict_all,
)

app = Flask(__name__)


def _parse_payload(data: dict) -> tuple[dict, dict]:
    if not isinstance(data, dict):
        raise ValueError("JSON object required")
    numeric = data.get("numeric")
    categorical = data.get("categorical")
    if not isinstance(numeric, dict) or not isinstance(categorical, dict):
        raise ValueError("Request must contain 'numeric' and 'categorical'")

    missing_num = [f for f in NUMERIC_FEATURES if f not in numeric]
    missing_cat = [f for f in CATEGORICAL_FEATURES if f not in categorical]
    if missing_num or missing_cat:
        raise ValueError(f"Missing: numeric={missing_num}, categorical={missing_cat}")

    clean_numeric = {}
    for feature in NUMERIC_FEATURES:
        try:
            value = float(numeric[feature])
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"Invalid numeric value: {feature}") from None
        if isinstance(numeric[feature], bool) or not math.isfinite(value):
            raise ValueError(f"Invalid numeric value: {feature}")
        clean_numeric[feature] = value
    if not 0 <= clean_numeric["percent_combine_work_and_study"] <= 100:
        raise ValueError("Процент должен быть от 0 до 100")
    if clean_numeric["count_graduate"] < 1 or not clean_numeric["count_graduate"].is_integer():
        raise ValueError("Число выпускников должно быть положительным целым")
    if not 0 < clean_numeric["average_age"] <= 120:
        raise ValueError("Средний возраст должен быть больше 0 и не больше 120")
    if not 1900 <= clean_numeric["year"] <= 2100 or not clean_numeric["year"].is_integer():
        raise ValueError("Год должен быть целым числом от 1900 до 2100")
    clean_categorical = {}
    for feature in CATEGORICAL_FEATURES:
        if not isinstance(categorical[feature], str) or not categorical[feature].strip():
            raise ValueError(f"Invalid categorical value: {feature}")
        clean_categorical[feature] = categorical[feature]
    return clean_numeric, clean_categorical


@app.route("/api/categorical-options")
def categorical_options():
    return jsonify(get_categorical_options())


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        data = request.get_json(silent=True)
        numeric, categorical = _parse_payload(data)
        return jsonify(predict_all(numeric, categorical))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "Internal prediction error"}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
