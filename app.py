from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

with open("best_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("encoders.pkl", "rb") as f:
    encoders = pickle.load(f)


def safe_encode(col_name, value, default_value):
    if col_name in encoders:
        if value in encoders[col_name].classes_:
            return encoders[col_name].transform([value])[0]
        else:
            return encoders[col_name].transform([default_value])[0]
    return 0


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    probability = None

    if request.method == "POST":
        A1 = int(request.form["A1_Score"])
        A2 = int(request.form["A2_Score"])
        A3 = int(request.form["A3_Score"])
        A4 = int(request.form["A4_Score"])
        A5 = int(request.form["A5_Score"])
        A6 = int(request.form["A6_Score"])
        A7 = int(request.form["A7_Score"])
        A8 = int(request.form["A8_Score"])
        A9 = int(request.form["A9_Score"])
        A10 = int(request.form["A10_Score"])

        age = int(request.form["age"])

        gender = safe_encode("gender", request.form["gender"], "m")
        ethnicity = safe_encode("ethnicity", request.form["ethnicity"], "?")
        jaundice = safe_encode("jaundice", request.form["jaundice"], "no")
        austim = safe_encode("austim", request.form["austim"], "no")
        contry_of_res = safe_encode("contry_of_res", request.form["contry_of_res"], "India")
        used_app_before = safe_encode("used_app_before", request.form["used_app_before"], "no")
        relation = safe_encode("relation", request.form["relation"], "Self")

        input_df = pd.DataFrame([{
            "A1_Score": A1,
            "A2_Score": A2,
            "A3_Score": A3,
            "A4_Score": A4,
            "A5_Score": A5,
            "A6_Score": A6,
            "A7_Score": A7,
            "A8_Score": A8,
            "A9_Score": A9,
            "A10_Score": A10,
            "age": age,
            "gender": gender,
            "ethnicity": ethnicity,
            "jaundice": jaundice,
            "austim": austim,
            "contry_of_res": contry_of_res,
            "used_app_before": used_app_before,
            "relation": relation
        }])

        prob = model.predict_proba(input_df)[0]
        asd_probability = prob[1]

        probability = round(asd_probability * 100, 2)

        if asd_probability >= 0.40:
            prediction = "Autism Detected (ASD)"
        else:
            prediction = "No Autism Detected"

        print("ASD Probability:", probability)

    return render_template("index.html", prediction=prediction, probability=probability)


if __name__ == "__main__":
    app.run(debug=False)