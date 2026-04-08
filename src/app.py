from __future__ import annotations

from flask import Flask, jsonify, render_template, request
from .predict import predict_attrition

app = Flask(__name__, template_folder="../templates")


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if request.is_json:
        data = request.get_json()
        prediction, probability = predict_attrition(data)
        return jsonify(
            {
                "attrition_prediction": prediction,
                "attrition_probability": round(probability, 4),
            }
        )

    form_data = {
        "Age": int(request.form["Age"]),
        "MonthlyIncome": int(request.form["MonthlyIncome"]),
        "DistanceFromHome": int(request.form["DistanceFromHome"]),
        "TotalWorkingYears": int(request.form["TotalWorkingYears"]),
        "YearsAtCompany": int(request.form["YearsAtCompany"]),
        "YearsInCurrentRole": int(request.form["YearsInCurrentRole"]),
        "YearsSinceLastPromotion": int(request.form["YearsSinceLastPromotion"]),
        "YearsWithCurrManager": int(request.form["YearsWithCurrManager"]),
        "Education": int(request.form["Education"]),
        "EnvironmentSatisfaction": int(request.form["EnvironmentSatisfaction"]),
        "JobInvolvement": int(request.form["JobInvolvement"]),
        "JobLevel": int(request.form["JobLevel"]),
        "JobSatisfaction": int(request.form["JobSatisfaction"]),
        "NumCompaniesWorked": int(request.form["NumCompaniesWorked"]),
        "PercentSalaryHike": int(request.form["PercentSalaryHike"]),
        "PerformanceRating": int(request.form["PerformanceRating"]),
        "RelationshipSatisfaction": int(request.form["RelationshipSatisfaction"]),
        "StockOptionLevel": int(request.form["StockOptionLevel"]),
        "TrainingTimesLastYear": int(request.form["TrainingTimesLastYear"]),
        "WorkLifeBalance": int(request.form["WorkLifeBalance"]),
        "BusinessTravel": request.form["BusinessTravel"],
        "Department": request.form["Department"],
        "EducationField": request.form["EducationField"],
        "Gender": request.form["Gender"],
        "JobRole": request.form["JobRole"],
        "MaritalStatus": request.form["MaritalStatus"],
        "OverTime": request.form["OverTime"],
    }

    prediction, probability = predict_attrition(form_data)
    label = "Likely to Leave" if prediction == 1 else "Likely to Stay"

    return render_template(
        "index.html",
        prediction_text=f"Prediction: {label}",
        probability_text=f"Attrition Probability: {probability:.2%}",
    )


if __name__ == "__main__":
    app.run(debug=True)
