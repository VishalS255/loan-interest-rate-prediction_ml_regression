from pathlib import Path

import joblib
from flask import Flask, jsonify, render_template, request

from features import NUMBER_FIELDS, SELECT_FIELDS, build_features, validate

MODEL_PATH = Path(__file__).parent / "models" / "InterestPredAppModel.joblib"
MODEL_MAE = 2.6  # average error on the held-out test set, in percentage points

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024

model = joblib.load(MODEL_PATH)
model.set_params(model__n_jobs=1)  # one row at a time; keeps small servers happy


def predict_rate(values):
    return round(float(model.predict(build_features(values))[0]), 2)


@app.route("/", methods=["GET", "POST"])
def index():
    values = {name: example for name, *_, example in NUMBER_FIELDS}
    rate, errors = None, {}
    if request.method == "POST":
        values = request.form.to_dict()
        clean, errors = validate(values)
        if not errors:
            rate = predict_rate(clean)
    page = render_template(
        "index.html", number_fields=NUMBER_FIELDS, select_fields=SELECT_FIELDS,
        values=values, errors=errors, rate=rate, mae=MODEL_MAE)
    return page, 400 if errors else 200


@app.post("/api/predict")
def api_predict():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify(error="Send a JSON object."), 400
    clean, errors = validate(data)
    if errors:
        return jsonify(errors=errors), 400
    return jsonify(interest_rate=predict_rate(clean), typical_error=MODEL_MAE)


@app.get("/health")
def health():
    return jsonify(status="ok")


if __name__ == "__main__":
    app.run(port=5000)
