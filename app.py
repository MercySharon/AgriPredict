from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load model & encoders
model = joblib.load("trained_models/crop_yield_model.pkl")
label_encoders = joblib.load("trained_models/label_encoders.pkl")

market_model = joblib.load("trained_models/market_price_model.pkl")
market_encoders = joblib.load("trained_models/market_price_encoders.pkl")

#drop down values
crop_names = list(label_encoders["Crop"].classes_)
state_names = list(label_encoders["State"].classes_)

commodities = list(market_encoders["commodity"].classes_)
states = list(market_encoders["state"].classes_)
markets = list(market_encoders["market"].classes_)

# Rainfall averages (state-wise)
state_rainfall = {
    "Andhra Pradesh": 916.38,
    "Arunachal Pradesh": 2609.75,
    "Assam": 2095.07,
    "Bihar": 1163.21,
    "Chhattisgarh": 1267.05,
    "Delhi": 632.90,
    "Goa": 3352.63,
    "Gujarat": 784.80,
    "Haryana": 466.91,
    "Himachal Pradesh": 1147.49,
    "Jammu and Kashmir": 1191.77,
    "Jharkhand": 1183.17,
    "Karnataka": 1181.84,
    "Kerala": 2877.61,
    "Madhya Pradesh": 1003.35,
    "Maharashtra": 1176.20,
    "Manipur": 1546.95,
    "Meghalaya": 4043.08,
    "Mizoram": 2435.76,
    "Nagaland": 1545.55,
    "Odisha": 1445.28,
    "Puducherry": 1432.71,
    "Punjab": 508.96,
    "Sikkim": 2570.34,
    "Tamil Nadu": 931.16,
    "Telangana": 996.25,
    "Tripura": 2302.77,
    "Uttar Pradesh": 758.27,
    "Uttarakhand": 1422.90,
    "West Bengal": 1721.62
}

# ================= HOME PAGE =================
@app.route("/")
def home():
    return render_template("home.html")

# ================= CROP YIELD PAGE =================
@app.route("/crop-yield", methods=["GET", "POST"])
def crop_yield():
    prediction = None

    if request.method == "POST":
        crop = request.form["crop"]
        state = request.form["state"]
        area = float(request.form["area"])

        crop_enc = label_encoders["Crop"].transform([crop])[0]
        state_enc = label_encoders["State"].transform([state])[0]
        rainfall = state_rainfall[state]

        input_data = np.array([[crop_enc, state_enc, area, rainfall]])
        prediction = round(model.predict(input_data)[0], 2)

    return render_template(
        "crop_yield.html",
        crops=crop_names,
        states=state_names,
        prediction=prediction
    )

# ================= MARKET PRICE PAGE =================
#@app.route("/market-price")
#def market_price():
#return render_template("market_price.html")
@app.route("/market-price", methods=["GET", "POST"])
def market_price():
    prediction = None

    if request.method == "POST":
        commodity = request.form["commodity"]
        state = request.form["state"]
        market = request.form["market"]
        month = int(request.form["month"])
        year = int(request.form["year"])

        # Encode categorical inputs
        c = market_encoders["commodity"].transform([commodity])[0]
        s = market_encoders["state"].transform([state])[0]
        m = market_encoders["market"].transform([market])[0]

        input_data = np.array([[c, s, m, month, year]])
        prediction = round(market_model.predict(input_data)[0], 2)

    return render_template(
        "market_price.html",
        commodities=commodities,
        states=states,
        markets=markets,
        prediction=prediction
    )


if __name__ == "__main__":
    app.run(debug=True)
