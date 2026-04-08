# Employee Attrition Prediction Portfolio Project

## Overview
This project is an end-to-end machine learning portfolio project that predicts employee attrition using the IBM HR Analytics Employee Attrition dataset. It is designed to demonstrate practical skills in data cleaning, exploratory data analysis, feature engineering, model training, model evaluation, feature interpretation, and local deployment with Flask.

## Business Problem
Employee attrition creates operational disruption, increased hiring costs, and productivity loss. The goal of this project is to build a classification model that predicts whether an employee is likely to leave and identify the main factors associated with attrition.

## Dataset
This project is designed for the IBM HR Analytics Employee Attrition dataset.

**Expected file name:**
`WA_Fn-UseC_-HR-Employee-Attrition.csv`

**Upload location inside this project:**
`data/WA_Fn-UseC_-HR-Employee-Attrition.csv`

## Project Workflow
1. Load and clean HR data
2. Perform exploratory data analysis
3. Engineer features and encode categorical variables
4. Train a Random Forest classifier
5. Evaluate performance using classification metrics
6. Interpret results with feature importance
7. Save model artifacts for inference
8. Deploy the model locally with Flask

## Key Insights
Based on the exploratory analysis:
- Sales Representatives had the highest attrition rate at about 39.8%
- Employees who left had lower average monthly income than those who stayed
- Employees working overtime were nearly 3 times more likely to leave

## Project Structure
```text
attrition-portfolio/
│── data/
│   └── WA_Fn-UseC_-HR-Employee-Attrition.csv
│── images/
│   └── feature_importance.png
|   |__ dashboard.png
│── models/
│   ├── attrition_model.pkl
│   └── model_columns.pkl
│── notebooks/
│   └── attrition_analysis.ipynb
│── src/
│   ├── preprocess.py
│   ├── train.py
│   ├── predict.py
│   └── app.py
│── templates/
│   └── index.html
│── README.md
│── requirements.txt
│── .gitignore
```

## Setup Instructions
### 1. Create and activate a virtual environment
On Windows:
```bash
python -m venv venv
venv\Scripts\activate
```

On Mac/Linux:
```bash
python3 -m venv venv
source venv/bin/activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Add the dataset
Place the CSV file here:
```text
data/WA_Fn-UseC_-HR-Employee-Attrition.csv
```

### 4. Train the model
```bash
python src/train.py
```

### 5. Run the Flask app
```bash
python src/app.py
```
## Dashboard

![Attrition Dashboard](images/dashboard.png)

## Feature Importance

![Feature Importance](images/feature_importance.png)


## Future Improvements
- Compare Random Forest with XGBoost and Logistic Regression
- Add hyperparameter tuning
- Deploy to Render or Railway
- Add drift monitoring and retraining workflow
