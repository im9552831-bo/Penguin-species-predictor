import os
import sqlite3
from datetime import datetime

from flask import Flask, flash, g, redirect, render_template, request, url_for


app = Flask(__name__)
app.config["SECRET_KEY"] = "change-this-secret-key"
app.config["DATABASE"] = os.path.join(app.root_path, "predictions.db")

MODEL_PATH = os.path.join(app.root_path, "best_model1.pkl")
FEATURE_COLUMNS = [
    "island",
    "bill_length_mm",
    "bill_depth_mm",
    "flipper_length_mm",
    "body_mass_g",
    "sex",
]
ISLANDS = {"Biscoe": 0, "Dream": 1, "Torgersen": 2}
SEXES = {"Female": 0, "Male": 1}
SPECIES = {0: "Adelie", 1: "Chinstrap", 2: "Gentoo"}
model = None


def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(app.config["DATABASE"])
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(error):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    db = sqlite3.connect(app.config["DATABASE"])
    db.execute(
        """
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            island TEXT NOT NULL,
            bill_length_mm REAL NOT NULL,
            bill_depth_mm REAL NOT NULL,
            flipper_length_mm REAL NOT NULL,
            body_mass_g REAL NOT NULL,
            sex TEXT NOT NULL,
            predicted_species TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """
    )
    db.commit()
    db.close()


def load_model():
    global model
    if model is None:
        import joblib

        model = joblib.load(MODEL_PATH)
    return model


def form_data():
    return {
        "island": request.form["island"],
        "bill_length_mm": float(request.form["bill_length_mm"]),
        "bill_depth_mm": float(request.form["bill_depth_mm"]),
        "flipper_length_mm": float(request.form["flipper_length_mm"]),
        "body_mass_g": float(request.form["body_mass_g"]),
        "sex": request.form["sex"],
    }


def predict_species(data):
    features = [
        ISLANDS[data["island"]],
        data["bill_length_mm"],
        data["bill_depth_mm"],
        data["flipper_length_mm"],
        data["body_mass_g"],
        SEXES[data["sex"]],
    ]
    classifier = load_model()
    try:
        import pandas as pd

        sample = pd.DataFrame([features], columns=FEATURE_COLUMNS)
    except ImportError:
        sample = [features]
    prediction = classifier.predict(sample)[0]
    return SPECIES.get(int(prediction), str(prediction))


def get_prediction(prediction_id):
    prediction = get_db().execute(
        "SELECT * FROM predictions WHERE id = ?", (prediction_id,)
    ).fetchone()
    if prediction is None:
        return None
    return prediction


@app.route("/")
def index():
    predictions = get_db().execute(
        "SELECT * FROM predictions ORDER BY updated_at DESC, id DESC"
    ).fetchall()
    return render_template("index.html", predictions=predictions)


@app.route("/predict", methods=["GET", "POST"])
def predict():
    prediction_result = None
    entered_data = None
    if request.method == "POST":
        try:
            entered_data = form_data()
            prediction_result = predict_species(entered_data)
        except Exception as error:
            flash(f"Unable to make prediction: {error}")
    return render_template(
        "predict.html", prediction_result=prediction_result, entered_data=entered_data
    )


@app.route("/create", methods=["GET", "POST"])
def create():
    if request.method == "POST":
        try:
            data = form_data()
            predicted_species = predict_species(data)
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            get_db().execute(
                """
                INSERT INTO predictions (
                    island, bill_length_mm, bill_depth_mm, flipper_length_mm,
                    body_mass_g, sex, predicted_species, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    data["island"],
                    data["bill_length_mm"],
                    data["bill_depth_mm"],
                    data["flipper_length_mm"],
                    data["body_mass_g"],
                    data["sex"],
                    predicted_species,
                    now,
                    now,
                ),
            )
            get_db().commit()
            flash("Prediction saved successfully.")
            return redirect(url_for("index"))
        except Exception as error:
            flash(f"Unable to save prediction: {error}")
    return render_template("form.html", prediction=None, action="Create")


@app.route("/edit/<int:prediction_id>", methods=["GET", "POST"])
def edit(prediction_id):
    prediction = get_prediction(prediction_id)
    if prediction is None:
        flash("Prediction not found.")
        return redirect(url_for("index"))
    if request.method == "POST":
        try:
            data = form_data()
            predicted_species = predict_species(data)
            now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            get_db().execute(
                """
                UPDATE predictions
                SET island = ?, bill_length_mm = ?, bill_depth_mm = ?,
                    flipper_length_mm = ?, body_mass_g = ?, sex = ?,
                    predicted_species = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    data["island"],
                    data["bill_length_mm"],
                    data["bill_depth_mm"],
                    data["flipper_length_mm"],
                    data["body_mass_g"],
                    data["sex"],
                    predicted_species,
                    now,
                    prediction_id,
                ),
            )
            get_db().commit()
            flash("Prediction updated successfully.")
            return redirect(url_for("index"))
        except Exception as error:
            flash(f"Unable to update prediction: {error}")
    return render_template("form.html", prediction=prediction, action="Update")


@app.route("/delete/<int:prediction_id>", methods=["POST"])
def delete(prediction_id):
    get_db().execute("DELETE FROM predictions WHERE id = ?", (prediction_id,))
    get_db().commit()
    flash("Prediction deleted successfully.")
    return redirect(url_for("index"))


with app.app_context():
    init_db()


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5001, debug=False, use_reloader=False)
