import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from utils.predict import predict
from utils.chatbot import generate_response

st.set_page_config(page_title="AI Financial Advisor", layout="wide")

# =========================
#  UI CSS
# =========================
st.markdown("""
<style>

/* Background */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0f172a, #020617);
    color: white;
}

/* Title */
h1 {
    color: #38bdf8;
    text-align: center;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #020617;
}

/* Chat text size */
.chat-text {
    font-size: 14px;
    line-height: 1.4;
}

/* User bubble */
.user-msg {
    background: #2563eb;
    padding: 8px 12px;
    border-radius: 10px;
    display: inline-block;
    color: white;
    max-width: 70%;
    font-size: 14px;
}

/* Bot bubble */
.bot-msg {
    background: #1e293b;
    padding: 8px 12px;
    border-radius: 10px;
    display: inline-block;
    color: white;
    max-width: 70%;
    font-size: 14px;
}

/* Reduce spacing */
.chat-row {
    margin: 5px 0;
}

</style>
""", unsafe_allow_html=True)

# =========================
# 🔥 HEADER
# =========================
st.markdown("""
<h1>💰 AI Financial Advisor</h1>
<p style='text-align:center;color:#94a3b8'>
Smart insights • ML-powered predictions • Financial optimization
</p>
""", unsafe_allow_html=True)

# =========================
# LOAD DATA
# =========================
df = pd.read_csv("data/data.csv")

df = df.loc[:, ~df.columns.str.contains("Potential")]

# =========================
# SIDEBAR FILTER
# =========================
st.sidebar.header("Filters")
min_income = st.sidebar.slider("Min Income", 0, 50000, 0)
df_filtered = df[df["Income"] >= min_income]

# =========================
# TABS
# =========================
tab1, tab2, tab3 = st.tabs(["📊 Dashboard", "👤 Prediction", "🤖 AI Assistant"])

# =========================
# 📊 TAB 1: DASHBOARD
# =========================
with tab1:

    st.subheader("📊 Key Metrics")

    col1, col2, col3 = st.columns(3)

    avg_income = df_filtered["Income"].mean()

    total_expense = df_filtered[[
        "Groceries","Transport","Eating_Out","Entertainment",
        "Utilities","Healthcare","Education"
    ]].sum(axis=1).mean()

    avg_savings = avg_income - total_expense

    # KPI Cards
    col1.markdown(f"""
    <div style="background: linear-gradient(135deg,#22c55e,#16a34a);
    padding:20px;border-radius:15px;text-align:center;color:white;">
    <h4>💰 Avg Income</h4>
    <h2>₹{int(avg_income)}</h2>
    </div>
    """, unsafe_allow_html=True)

    col2.markdown(f"""
    <div style="background: linear-gradient(135deg,#ef4444,#dc2626);
    padding:20px;border-radius:15px;text-align:center;color:white;">
    <h4>💸 Avg Expense</h4>
    <h2>₹{int(total_expense)}</h2>
    </div>
    """, unsafe_allow_html=True)

    col3.markdown(f"""
    <div style="background: linear-gradient(135deg,#3b82f6,#2563eb);
    padding:20px;border-radius:15px;text-align:center;color:white;">
    <h4>📈 Avg Savings</h4>
    <h2>₹{int(avg_savings)}</h2>
    </div>
    """, unsafe_allow_html=True)

    # Charts
    col1, col2 = st.columns(2)

    # Bar Chart
    with col1:
        st.subheader("Spending by Category")

        avg_expense = df_filtered[[
            "Groceries","Transport","Eating_Out","Entertainment"
        ]].mean()

        fig, ax = plt.subplots()
        avg_expense.plot(
            kind="bar",
            ax=ax,
            color=["#38bdf8","#6366f1","#22c55e","#f59e0b"]
        )

        ax.set_title("Average Spending by Category", color="white")
        ax.set_xlabel("Category", color="white")
        ax.set_ylabel("Amount", color="white")

        ax.tick_params(axis='x', colors='white', rotation=45)
        ax.tick_params(axis='y', colors='white')

        ax.set_facecolor("#020617")
        fig.patch.set_facecolor("#020617")

        st.pyplot(fig)

    # Pie Chart
    with col2:
        st.subheader("Expense Distribution")

        fig, ax = plt.subplots()
        ax.pie(
            avg_expense.values,
            labels=avg_expense.index,
            autopct="%1.1f%%",
            colors=["#38bdf8","#6366f1","#22c55e","#f59e0b"],
            textprops={'color': "white"}
        )

        ax.set_title("Expense Distribution", color="white")

        fig.patch.set_facecolor("#020617")
        st.pyplot(fig)


    # =========================
    # Feature Analysis
    # =========================
    st.subheader("📊 Feature Analysis")

    numeric_df = df_filtered.select_dtypes(include=["number"])

    selected_feature = st.selectbox(
        "Select Feature",
        numeric_df.columns
    )

    fig, ax = plt.subplots()

    numeric_df[selected_feature].hist(bins=30, ax=ax, color="#38bdf8")

    ax.set_title(f"{selected_feature} Distribution", color="white")
    ax.set_xlabel(selected_feature, color="white")
    ax.set_ylabel("Frequency", color="white")

    ax.tick_params(colors='white')

    fig.patch.set_facecolor("#020617")
    ax.set_facecolor("#020617")

    st.pyplot(fig)

    # =========================
    # 🔥 Correlation Heatmap
    # =========================
    st.subheader("Feature Correlation")

    fig, ax = plt.subplots(figsize=(10,6))

    sns.heatmap(
        numeric_df.corr(),
        cmap="coolwarm",
        annot=True,
        fmt=".2f",
        linewidths=0.5,
        ax=ax
    )

    ax.set_title("Correlation Matrix", color="white")
    ax.tick_params(axis='x', colors='white', rotation=45)
    ax.tick_params(axis='y', colors='white')

    fig.patch.set_facecolor("#020617")

    st.pyplot(fig)

# =========================
# 👤 TAB 2: PREDICTION
# =========================
with tab2:
    st.header("Enter Your Financial Data")

    col1, col2 = st.columns(2)

    with col1:
        income = st.number_input("Income", 0)
        groceries = st.number_input("Groceries", 0)
        transport = st.number_input("Transport", 0)
        eating_out = st.number_input("Eating Out", 0)

    with col2:
        entertainment = st.number_input("Entertainment", 0)
        utilities = st.number_input("Utilities", 0)
        healthcare = st.number_input("Healthcare", 0)
        education = st.number_input("Education", 0)

    if st.button("Predict Savings"):

        input_data = {
            "Income": income,
            "Groceries": groceries,
            "Transport": transport,
            "Eating_Out": eating_out,
            "Entertainment": entertainment,
            "Utilities": utilities,
            "Healthcare": healthcare,
            "Education": education
        }
        st.session_state["user_data"] = input_data

        predictions = predict(input_data)

        st.subheader("Predicted Savings")
        st.json(predictions)

        fig, ax = plt.subplots()
        ax.bar(predictions.keys(), predictions.values(), color="#22c55e")

        ax.set_title("Predicted Savings by Category", color="white")
        ax.set_xlabel("Category", color="white")
        ax.set_ylabel("Savings", color="white")

        plt.xticks(rotation=45)

        fig.patch.set_facecolor("#020617")
        ax.set_facecolor("#020617")

        st.pyplot(fig)

        st.session_state["predictions"] = predictions

# =========================
# 🤖 TAB 3: CHATBOT
# =========================
with tab3:
    st.header("🤖 AI Assistant")

    # =========================
    # 🔥 INIT SESSION
    # =========================
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {"role": "bot", "text": "Hi 👋 I’m your AI Financial Advisor. Ask me anything!"}
        ]

    # =========================
    # 📊 FINANCIAL SNAPSHOT
    # =========================
    st.subheader("📊 Your Financial Snapshot")

    if "predictions" in st.session_state:
        preds = st.session_state["predictions"]
        total = int(sum(preds.values()))

        col1, col2, col3 = st.columns(3)

        col1.metric("💰 Savings", f"₹{total}")
        col2.metric("📉 Top Area", max(preds, key=preds.get).replace("Potential_Savings_", ""))
        col3.metric("📊 Status", "Good 👍" if total > 2000 else "⚠️ Improve")

    # =========================
    # 💬 CHAT AREA
    # =========================
    st.markdown("### 💬 Chat")

    chat_container = st.container()

    with chat_container:
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                st.markdown(f"""
                    <div class='chat-row' style='text-align:right'>
                        <div class='user-msg'>🧑 {msg['text']}</div>
                    </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                    <div class='chat-row' style='text-align:left'>
                        <div class='bot-msg'>🤖 {msg['text']}</div>
                    </div>
                """, unsafe_allow_html=True)

    # =========================
    # ⚡ QUICK ACTIONS
    # =========================
    st.caption("💡 Tip: Use quick actions for faster insights")

    quick_actions = [
        "How can I save money?",
        "Where am I overspending?",
        "Give insights",
        "What is my financial score?",
        "Plan my savings"
    ]

    cols = st.columns(len(quick_actions))

    for i, action in enumerate(quick_actions):
        if cols[i].button(action, key=f"qa_{i}"):

            preds = st.session_state.get("predictions", {})
            user_data = st.session_state.get("user_data", {})

            # ✅ FIXED: use action instead of user_input
            response = generate_response(action, preds, user_data)

            st.session_state.messages.append({"role": "user", "text": action})
            st.session_state.messages.append({"role": "bot", "text": response["reply"]})

            st.session_state["suggestions"] = response.get("suggestions", [])
            st.rerun()

    # =========================
    # 🧠 INPUT BOX (ENTER FIX)
    # =========================
    st.markdown("---")

    if "submit" not in st.session_state:
        st.session_state.submit = False

    with st.form(key="chat_form", clear_on_submit=True):
        col1, col2 = st.columns([9,1])

    with col1:
        user_input = st.text_input(
            "",
            placeholder="Ask about savings, expenses..."
        )

    with col2:
        send = st.form_submit_button("➤")

    if send and user_input:
        st.session_state.submit = True
        st.session_state.last_input = user_input

    # =========================
    # 🔥 HANDLE INPUT
    # =========================
    if st.session_state.get("submit", False):

        preds = st.session_state.get("predictions", {})
        user_data = st.session_state.get("user_data", {})

        user_input = st.session_state.get("last_input")

        response = generate_response(user_input, preds, user_data)

        st.session_state.messages.append({"role": "user", "text": user_input})
        st.session_state.messages.append({"role": "bot", "text": response["reply"]})

        st.session_state["suggestions"] = response.get("suggestions", [])

        # Reset flag (IMPORTANT)
        st.session_state.submit = False

        # Force rerun to update UI instantly
        st.rerun()