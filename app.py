from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import joblib
from datetime import datetime, timedelta
app = Flask(__name__)
CORS(app)

# ==========================
# LOAD MODEL
# ==========================

model = joblib.load(
   "actual_ml.pkl"
)

# ==========================
# LOAD ENCODERS
# ==========================

encoders = joblib.load(
    "encoders.pkl"
)

print("\n===== ENCODERS LOADED =====")
print(type(encoders["Commodity"]))
print(type(encoders["State"]))
print(type(encoders["District"]))
print(type(encoders["Market"]))

print("\n===== SAMPLE CLASSES =====")
print("Commodity:", encoders["Commodity"].classes_[:20])
print("State:", encoders["State"].classes_[:20])
print("District:", encoders["District"].classes_[:20])
print("Market:", encoders["Market"].classes_[:20])

# ==========================
# LOAD DATASET
# ==========================

df = pd.read_csv(
    "all_commodities.csv"
)
# ==========================
# ADD AVG FEATURES
# ==========================

df['commodity_avg_price'] = (
    df.groupby('Commodity')['Modal Price']
      .transform('mean')
)

df['market_avg_price'] = (
    df.groupby('Market')['Modal Price']
      .transform('mean')
)
print("\n===== DATASET LOADED =====")
print(df.shape)

# ==========================
# HOME
# ==========================

@app.route("/")
def home():
    return "Flask Server Running"

# ==========================
# PREDICT
# ==========================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        data = request.json

        print("\n===== RAW REQUEST =====")
        print(data)

        commodity = str(data["Commodity"]).strip()
        state = str(data["State"]).strip()
        district = str(data["District"]).strip()
        market = str(data["Market"]).strip()
        arrival_qty = float(data["ArrivalQuantity"])

        print("\n===== INPUT RECEIVED =====")
        print("Commodity :", commodity)
        print("State     :", state)
        print("District  :", district)
        print("Market    :", market)
        print("Arrival   :", arrival_qty)

        print("\n===== MATCH CHECK =====")
        print("Commodity Exists:", commodity in encoders["Commodity"].classes_)
        print("State Exists:", state in encoders["State"].classes_)
        print("District Exists:", district in encoders["District"].classes_)
        print("Market Exists:", market in encoders["Market"].classes_)

        if commodity not in encoders["Commodity"].classes_:
            return jsonify({
                "error": f"Commodity '{commodity}' not found"
            })

        if state not in encoders["State"].classes_:
            return jsonify({
                "error": f"State '{state}' not found"
            })

        if district not in encoders["District"].classes_:
            return jsonify({
                "error": f"District '{district}' not found"
            })

        if market not in encoders["Market"].classes_:
            return jsonify({
                "error": f"Market '{market}' not found"
            })

        commodity_enc = int(
            encoders["Commodity"].transform([commodity])[0]
        )

        state_enc = int(
            encoders["State"].transform([state])[0]
        )

        district_enc = int(
            encoders["District"].transform([district])[0]
        )

        market_enc = int(
            encoders["Market"].transform([market])[0]
        )

        print("\n===== ENCODED VALUES =====")
        print("Commodity :", commodity_enc)
        print("State     :", state_enc)
        print("District  :", district_enc)
        print("Market    :", market_enc)

        latest = df[
            (df["Commodity"] == commodity_enc) &
            (df["State"] == state_enc) &
            (df["District"] == district_enc) &
            (df["Market"] == market_enc)
        ]

        print("\n===== MATCHING ROWS =====")
        print(len(latest))

        if latest.empty:
            return jsonify({
                "error": "No matching data found"
            })

        latest = latest.sort_values(
            by=["month", "day"]
        ).iloc[-1]

        print("\n===== LATEST RECORD =====")
        print(latest)

        lag_1 = latest["lag_1"] if pd.notna(latest["lag_1"]) else 0
        lag_7 = latest["lag_7"] if pd.notna(latest["lag_7"]) else 0
        rolling_7 = latest["rolling_7"] if pd.notna(latest["rolling_7"]) else 0

        commodity_avg_price = float(
            latest["commodity_avg_price"]
        )

        market_avg_price = float(
            latest["market_avg_price"]
        )

        input_df = pd.DataFrame([{
            "State": state_enc,
            "District": district_enc,
            "Market": market_enc,
            "Commodity": commodity_enc,
            "Variety": int(latest["Variety"]),
            "Grade": int(latest["Grade"]),
            "Arrival Quantity": float(arrival_qty),
            "day": int(latest["day"]),
            "month": int(latest["month"]),
            "dayofweek": int(latest["dayofweek"]),
            "lag_1": float(lag_1),
            "lag_7": float(lag_7),
            "rolling_7": float(rolling_7),
            "commodity_avg_price": commodity_avg_price,
            "market_avg_price": market_avg_price
        }])

        input_df = input_df[[
            "State",
            "District",
            "Market",
            "Commodity",
            "Variety",
            "Grade",
            "Arrival Quantity",
            "day",
            "month",
            "dayofweek",
            "lag_1",
            "lag_7",
            "rolling_7",
            "commodity_avg_price",
            "market_avg_price"
        ]]

        print("\n===== MODEL INPUT =====")
        print(input_df)
        print(input_df.dtypes)

        prediction = model.predict(input_df)

        predicted_price = round(
            float(prediction[0]),
            2
        )

        future_predictions = []

        today = datetime.now()

        for i in range(1, 8):

            future_date = today + timedelta(days=i)

            future_input = input_df.copy()

            future_input["day"] = future_date.day
            future_input["month"] = future_date.month
            future_input["dayofweek"] = future_date.weekday()

            future_price = round(
                float(model.predict(future_input)[0]),
                2
            )

            future_predictions.append({
                "date": future_date.strftime("%Y-%m-%d"),
                "price": future_price
            })

        return jsonify({
            "predicted_price": predicted_price,
            "next_7_days": future_predictions
        })

    except Exception as e:

        import traceback

        print(traceback.format_exc())

        return jsonify({
            "error": str(e)
        }), 500

# ==========================
# RUN
# ==========================

if __name__ == "__main__":
    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )