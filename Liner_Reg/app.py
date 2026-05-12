# app.py

from flask import Flask, render_template, request
import pandas as pd
from sklearn.linear_model import LinearRegression

app = Flask(__name__)

# =========================
# DATA LOAD
# =========================

df = pd.read_csv("data - data.csv")

# column rename
df = df.rename(columns={
    "x":"height",
    "y":"weight"
})

# =========================
# INPUT & OUTPUT
# =========================

x = df[["height"]]
y = df["weight"]

# =========================
# MODEL TRAIN
# =========================

model = LinearRegression()
model.fit(x, y)

# =========================
# HOME PAGE
# =========================

@app.route("/")
def home():
    return render_template("index.html")

# =========================
# PREDICTION PAGE
# =========================

@app.route("/predict", methods=["POST"])
def predict():

    height = float(request.form["height"])

    prediction = model.predict([[height]])

    output = round(prediction[0], 2)

    return render_template(
        "index.html",
        prediction=output
    )

# =========================
# RUN FLASK
# =========================

if __name__ == "__main__":
    app.run(debug=True)