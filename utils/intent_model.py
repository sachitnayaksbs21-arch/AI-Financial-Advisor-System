from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
import joblib

# =========================
# TRAINING DATA (EXPANDED)
# =========================
texts = [

    # GREETING
    "hi", "hello", "hey", "hii", "good morning", "good evening",

    # SAVE
    "how can i save money",
    "save money tips",
    "reduce expenses",
    "how to save more",
    "ways to save money",
    "suggest saving tips",

    # OVERSPENDING
    "where am i overspending",
    "spending too much",
    "too much expense",
    "am i overspending",
    "which category is high expense",
    "where do i spend more",

    # IMPROVE
    "how to improve finances",
    "improve my finances",
    "make finances better",
    "how to manage money",
    "how to control spending",
    "financial improvement plan",

    # INSIGHTS
    "give insights",
    "show analysis",
    "financial summary",
    "show report",
    "give me insights",
    "analyze my data",

    # SCORE
    "what is my financial score",
    "check financial health",
    "how good is my finance",
    "my financial status",
    "financial condition",
    "am i financially stable",
    "what is my financial score",
    "financial score",
    "financial health",
    "how is my financial condition",
    "am i financially good",
    "check my financial status",

    # EXPENSE
    "what is my total expense",
    "how much i spend",
    "total spending",
    "calculate my expenses",
    "monthly expenses",
    "how much do i spend",

    # COMPARE
    "compare income and expense",
    "income vs expense",
    "difference between income and expense",
    "show income and expense",
    "compare my finance",

    # PERCENTAGE
    "saving percentage",
    "saving rate",
    "what percent i save",
    "how much percent i save",
    "my savings percentage",
    "calculate savings percentage",
    "what is my saving percentage",

    # HIGHEST EXPENSE
    "highest expense",
    "where do i spend most",
    "which expense is highest",
    "top expense category",
    "largest spending category",

    # ADVICE
    "give financial advice",
    "suggest something",
    "what should i do",
    "give suggestions",
    "how to plan money",

    # GOAL
    "saving goal",
    "how much should i save",
    "set saving target",
    "monthly saving goal",
    "what should be my goal",

    # INCOME QUERY
    "what is my income",
    "my income",
    "tell my income",
    "show my income",

    #planning
    "plan my savings",
    "give me a plan",
    "create budget plan",
    "monthly plan",
    "financial plan",
    "how to plan savings",
    "how to achieve my goal",
    "budget planning"
]

labels = [

    # GREETING
    "greeting","greeting","greeting","greeting","greeting","greeting",

    # SAVE
    "save","save","save","save","save","save",

    # OVERSPEND
    "overspend","overspend","overspend","overspend","overspend","overspend",

    # IMPROVE
    "improve","improve","improve","improve","improve","improve",

    # INSIGHT
    "insight","insight","insight","insight","insight","insight",

    # SCORE
    "score","score","score","score","score","score","score","score","score","score","score","score",

    # EXPENSE
    "expense","expense","expense","expense","expense","expense",

    # COMPARE
    "compare","compare","compare","compare","compare",

    # PERCENTAGE
    "percentage","percentage","percentage","percentage","percentage","percentage","percentage",

    # HIGHEST
    "highest","highest","highest","highest","highest",

    # ADVICE
    "advice","advice","advice","advice","advice",

    # GOAL
    "goal","goal","goal","goal","goal",

    # INCOME
    "income","income","income","income",

    #planning
    "planning","planning","planning","planning",
    "planning","planning","planning","planning"
]

# =========================
# TRAIN MODEL
# =========================
vectorizer = TfidfVectorizer(ngram_range=(1,2))
X = vectorizer.fit_transform(texts)

model = MultinomialNB()
model.fit(X, labels)

# =========================
# SAVE MODEL
# =========================
joblib.dump(model, "model/intent_model.pkl")
joblib.dump(vectorizer, "model/vectorizer.pkl")

print("✅ Intent model trained successfully with expanded dataset!")