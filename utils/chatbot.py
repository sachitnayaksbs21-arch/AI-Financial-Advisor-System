import joblib

# =========================
# LOAD NLP MODEL
# =========================
model = joblib.load("model/intent_model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")


def get_intent(user_input):
    X = vectorizer.transform([user_input])
    return model.predict(X)[0]


def generate_response(user_input, predictions, user_data=None):

    user_input = user_input.lower()
    intent = get_intent(user_input)

    # =========================
    # 🔥 KEYWORD OVERRIDE (FIX)
    # =========================
    if "income" in user_input:
        intent = "income"
    elif "advice" in user_input or "suggest" in user_input:
        intent = "advice"

    # =========================
    # SAFETY CHECK
    # =========================
    if not user_data:
        return {
            "reply": "⚠️ Please enter your data in Prediction tab first.",
            "suggestions": ["Go to Prediction tab"]
        }

    # =========================
    # COMMON VALUES
    # =========================
    income = user_data.get("Income", 0)

    expenses = sum([
        user_data.get("Groceries", 0),
        user_data.get("Transport", 0),
        user_data.get("Eating_Out", 0),
        user_data.get("Entertainment", 0),
        user_data.get("Utilities", 0),
        user_data.get("Healthcare", 0),
        user_data.get("Education", 0)
    ])

    savings = income - expenses

    # =========================
    # GREETING
    # =========================
    if intent == "greeting":
        return {
            "reply": "👋 Hello! I'm your AI Financial Advisor.",
            "suggestions": ["How can I save money?", "Give insights"]
        }

    # =========================
    # INCOME
    # =========================
    elif intent == "income":
        return {
            "reply": f"💰 Your income is ₹{income}",
            "suggestions": ["Compare income and expense", "Saving goal"]
        }

    # =========================
    # EXPENSE
    # =========================
    elif intent == "expense":
        return {
            "reply": f"💸 Total expenses: ₹{expenses}",
            "suggestions": ["How can I save money?", "Compare income"]
        }

    # =========================
    # COMPARE
    # =========================
    elif intent == "compare":
        return {
            "reply": f"📊 Income: ₹{income}\nExpenses: ₹{expenses}\nSavings: ₹{savings}",
            "suggestions": ["Improve finances"]
        }

    # =========================
    # PERCENTAGE (FIX NEGATIVE)
    # =========================
    elif intent == "percentage":
        percent = (savings / income) * 100 if income > 0 else 0
        if savings < 0:
            percent = 0

        return {
            "reply": f"📊 Savings rate: {percent:.1f}%",
            "suggestions": ["Improve finances"]
        }

    # =========================
    # BUDGET ALERT
    # =========================
    elif "budget" in user_input:
        if expenses > income:
            msg = "🚨 You are overspending!"
        elif expenses > 0.8 * income:
            msg = "⚠️ Spending is high (>80%)"
        else:
            msg = "✅ Spending is under control"

        return {"reply": msg}

    # =========================
    # HIGHEST EXPENSE
    # =========================
    elif intent == "highest":
        exp_dict = {k: v for k, v in user_data.items() if k != "Income"}
        max_cat = max(exp_dict, key=exp_dict.get)

        return {
            "reply": f"📉 Highest expense: {max_cat} (₹{exp_dict[max_cat]})",
            "suggestions": ["Reduce this expense"]
        }

    # =========================
    # ADVICE
    # =========================
    elif intent == "advice":
        return {
            "reply": "💡 Reduce Eating_Out, track expenses, follow 50-30-20 rule.",
            "suggestions": ["Plan my savings"]
        }

    # =========================
    # GOAL
    # =========================
    elif intent == "goal":
        target = int(0.2 * income)
        return {
            "reply": f"🎯 Save at least ₹{target} monthly",
            "suggestions": ["Plan my savings"]
        }

    # =========================
    # PLANNING
    # =========================
    elif intent == "planning":
        exp_dict = {k: v for k, v in user_data.items() if k != "Income"}
        max_cat = max(exp_dict, key=exp_dict.get)

        target = int(0.2 * income)

        return {
            "reply": (
                f"📅 Plan:\n"
                f"• Target: ₹{target}\n"
                f"• Current: ₹{int(savings)}\n"
                f"👉 Reduce {max_cat}"
            ),
            "suggestions": ["Improve finances"]
        }

    # =========================
    # REQUIRE PREDICTIONS
    # =========================
    if not predictions:
        return {
            "reply": "⚠️ Please generate predictions first.",
            "suggestions": ["Go to Prediction tab"]
        }

    clean_preds = {
        k.replace("Potential_Savings_", ""): v
        for k, v in predictions.items()
    }

    total_savings = sum(clean_preds.values())
    sorted_cats = sorted(clean_preds.items(), key=lambda x: x[1], reverse=True)

    top_cat, top_val = sorted_cats[0]

    # =========================
    # SAVE
    # =========================
    if intent == "save":
        return {
            "reply": f"💡 Save most in {top_cat} (~₹{int(top_val)})",
            "suggestions": ["Improve finances"]
        }

    elif intent == "improve":
        return {
            "reply": f"📈 Reduce {top_cat}",
            "suggestions": ["Insights"]
        }

    elif intent == "overspend":
        return {
            "reply": f"⚠️ Overspending in {top_cat}",
            "suggestions": ["How to save"]
        }

    elif intent == "insight":
        text = "📊 Top savings:\n"
        for cat, val in sorted_cats[:3]:
            text += f"• {cat}: ₹{int(val)}\n"

        return {
            "reply": text,
            "suggestions": ["Improve finances"]
        }

    elif intent == "score":
        if total_savings > 3000:
            score = "Excellent 💯"
        elif total_savings > 2000:
            score = "Good 👍"
        elif total_savings > 1000:
            score = "Average ⚠️"
        else:
            score = "Poor ❌"

        return {
            "reply": f"📊 Financial health: {score}",
            "suggestions": ["Improve finances"]
        }

    return {
        "reply": "🤔 Try asking about savings or expenses.",
        "suggestions": ["How can I save money?"]
    }