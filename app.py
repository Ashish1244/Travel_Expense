from flask import Flask, request, jsonify, render_template
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)

# Keep flights.csv, hotels.csv and users.csv in the same folder as this file.
# Models are trained automatically when this file starts.


def prepare_data(file_name, drop_columns, categorical_columns, target):
    data = pd.read_csv(file_name)
    data = data.drop(columns=drop_columns)
    X = data.drop(columns=[target])
    y = data[target]
    categories = {col: X[col].dropna().unique().tolist() for col in categorical_columns}
    X = pd.get_dummies(X, columns=categorical_columns, drop_first=True)
    return X, y, categories


# -------------------- Train flight price model --------------------

X_flight, y_flight, flight_categories = prepare_data(
    "flights.csv",
    ["travelCode", "userCode", "date"],
    ["from", "to", "flightType", "agency"],
    "price"
)

flight_columns = X_flight.columns
flight_model = HistGradientBoostingRegressor()
flight_model.fit(X_flight, y_flight)


# -------------------- Train hotel price model --------------------

X_hotel, y_hotel, hotel_categories = prepare_data(
    "hotels.csv",
    ["travelCode", "userCode", "date"],
    ["name", "place"],
    "price"
)

hotel_columns = X_hotel.columns
hotel_model = HistGradientBoostingRegressor()
hotel_model.fit(X_hotel, y_hotel)


# -------------------- Train gender classification model --------------------

users = pd.read_csv("users.csv")
users = users.drop(columns=["code", "name"])
users["gender"] = users["gender"].map({"male": 0, "female": 1, "none": 2})

X_user = users.drop(columns=["gender"])
y_user = users["gender"]

user_categories = {"company": X_user["company"].dropna().unique().tolist()}
X_user = pd.get_dummies(X_user, columns=["company"], drop_first=True)
user_columns = X_user.columns

scaler = StandardScaler()
X_user_scaled = scaler.fit_transform(X_user)

gender_model = HistGradientBoostingClassifier()
gender_model.fit(X_user_scaled, y_user)

gender_labels = {0: "male", 1: "female", 2: "none"}


# Use the categories learned during training so one-row requests get the
# same dummy columns as the training data.
def encode_input(data, categorical_columns, categories, expected_columns):
    for column in categorical_columns:
        data[column] = pd.Categorical(data[column], categories=categories[column])

    data = pd.get_dummies(
        data,
        columns=categorical_columns,
        drop_first=True
    )
    return data.reindex(columns=expected_columns, fill_value=0)


# -------------------- API endpoints --------------------

@app.route("/", methods=["GET"])
def home():
    return render_template(
        "index.html",
        flight_categories=flight_categories,
        hotel_categories=hotel_categories,
        user_categories=user_categories
    )


@app.route("/predict/flight", methods=["POST"])
def predict_flight():
    data = request.get_json(silent=True) or {}

    # Send: from, to, flightType, time, distance, agency
    input_data = pd.DataFrame([data])
    input_data = encode_input(
        input_data,
        ["from", "to", "flightType", "agency"],
        flight_categories,
        flight_columns
    )

    prediction = flight_model.predict(input_data)[0]
    return jsonify({"predicted_flight_price": round(float(prediction), 2)})


@app.route("/predict/hotel", methods=["POST"])
def predict_hotel():
    data = request.get_json(silent=True) or {}

    # Send: name, place, days, total
    input_data = pd.DataFrame([data])
    input_data = encode_input(
        input_data,
        ["name", "place"],
        hotel_categories,
        hotel_columns
    )

    prediction = hotel_model.predict(input_data)[0]
    return jsonify({"predicted_hotel_price": round(float(prediction), 2)})


@app.route("/predict/gender", methods=["POST"])
def predict_gender():
    data = request.get_json(silent=True) or {}

    # Send: company, age
    input_data = pd.DataFrame([data])
    input_data = encode_input(
        input_data,
        ["company"],
        user_categories,
        user_columns
    )

    input_scaled = scaler.transform(input_data)
    prediction = int(gender_model.predict(input_scaled)[0])

    return jsonify({
        "predicted_gender": gender_labels[prediction],
        "class_number": prediction
    })


if __name__ == "__main__":
    app.run(host = "0.0.0.0", debug=True)
