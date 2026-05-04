import joblib
import streamlit as st
import pandas as pd


# =========================
# LOAD MODELS (CACHED)
# =========================
@st.cache_resource(show_spinner=False)
def load_models():
    models = joblib.load("model/all_models.pkl")
    scaler = joblib.load("model/scaler.pkl")
    return models, scaler


# =========================
# FEATURE ENGINEERING
# =========================
def create_features(df):

    expense_cols = [
        "Groceries", "Transport", "Eating_Out", "Entertainment",
        "Utilities", "Healthcare", "Education"
    ]

    df["Total_Expense"] = df[expense_cols].sum(axis=1)

    df["Expense_to_Income"] = df["Total_Expense"] / (df["Income"] + 1)
    df["Groceries_Ratio"] = df["Groceries"] / (df["Income"] + 1)
    df["Transport_Ratio"] = df["Transport"] / (df["Income"] + 1)
    df["Healthcare_Ratio"] = df["Healthcare"] / (df["Income"] + 1)

    return df


# =========================
# BUSINESS RULES ENGINE
# =========================
def apply_business_rules(input_data, predictions):

    # =========================
    # BASIC VALUES
    # =========================
    total_expense = (
        input_data.get("Groceries", 0) +
        input_data.get("Transport", 0) +
        input_data.get("Eating_Out", 0) +
        input_data.get("Entertainment", 0) +
        input_data.get("Utilities", 0) +
        input_data.get("Healthcare", 0) +
        input_data.get("Education", 0)
    )

    income = input_data.get("Income", 0)

    # =========================
    # RULE 1: Overspending → No savings
    # =========================
    if total_expense > income:
        return {k: 0 for k in predictions}

    # =========================
    # RULE 2: Zero expense → zero savings
    # =========================
    mapping = {
        "Groceries": "Potential_Savings_Groceries",
        "Transport": "Potential_Savings_Transport",
        "Eating_Out": "Potential_Savings_Eating_Out",
        "Entertainment": "Potential_Savings_Entertainment",
        "Utilities": "Potential_Savings_Utilities",
        "Healthcare": "Potential_Savings_Healthcare",
        "Education": "Potential_Savings_Education"
    }

    for key, pred_key in mapping.items():
        if input_data.get(key, 0) == 0:
            predictions[pred_key] = 0

    # =========================
    # RULE 3: No negative predictions
    # =========================
    for k in predictions:
        if predictions[k] < 0:
            predictions[k] = 0

    # =========================
    # RULE 4: Cap by actual expense
    # =========================
    for key, pred_key in mapping.items():
        if pred_key in predictions:
            if predictions[pred_key] > input_data.get(key, 0):
                predictions[pred_key] = input_data.get(key, 0)

    # =========================
    # RULE 5: Total savings cap
    # =========================
    total_predicted = sum(predictions.values())
    actual_savings = income - total_expense

    if actual_savings <= 0:
        return {k: 0 for k in predictions}

    if total_predicted > actual_savings:
        scale = actual_savings / total_predicted
        for k in predictions:
            predictions[k] *= scale

    # =========================
    # RULE 6: Remove noise (<10)
    # =========================
    for k in predictions:
        if predictions[k] < 10:
            predictions[k] = 0

    # =========================
    # RULE 7: Essential vs non-essential
    # =========================
    non_essential = [
        "Potential_Savings_Eating_Out",
        "Potential_Savings_Entertainment"
    ]

    essential = [
        "Potential_Savings_Healthcare",
        "Potential_Savings_Education"
    ]

    for k in predictions:
        if k in non_essential:
            predictions[k] *= 1.2
        elif k in essential:
            predictions[k] *= 0.6

    # =========================
    # RULE 8: Low income scaling
    # =========================
    if income < 5000:
        for k in predictions:
            predictions[k] *= 0.5

    # =========================
    # RULE 9: High expense penalty
    # =========================
    if total_expense > 0.9 * income:
        for k in predictions:
            predictions[k] *= 0.6

    return predictions


# =========================
# MAIN PREDICT FUNCTION
# =========================
def predict(data_dict):

    models, scaler = load_models()

    df = pd.DataFrame([data_dict])

    # Feature engineering
    df = create_features(df)

    # Align columns with training
    df = df.reindex(columns=scaler.feature_names_in_, fill_value=0)

    # Scale
    scaled = scaler.transform(df)

    # Model predictions
    predictions = {}
    for key in models:
        predictions[key] = float(models[key].predict(scaled)[0])

    # Apply business rules
    predictions = apply_business_rules(data_dict, predictions)

    return predictions