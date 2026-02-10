import streamlit as st
import pandas as pd
import numpy as np

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

# ---------------- Page Config ----------------
st.set_page_config(page_title="Placement Prediction System", layout="centered")

st.title("🎓 Placement Prediction System")
st.write("Supervised Ensemble Learning using Random Forest & Gradient Boosting")

# ---------------- Load Dataset ----------------
@st.cache_data
def load_data():
    return pd.read_csv("placementdata.csv")

data = load_data()

st.write("### Dataset Columns")
st.write(data.columns.tolist())

# ---------------- Target Column ----------------
TARGET_COL = "PlacementStatus"

# Safety check (VERY IMPORTANT)
if TARGET_COL not in data.columns:
    st.error(f"❌ Column '{TARGET_COL}' not found in dataset")
    st.stop()

# Encode target column
le = LabelEncoder()
data[TARGET_COL] = le.fit_transform(data[TARGET_COL])
# Placed -> 1, Not Placed -> 0

# ---------------- Features & Labels ----------------
X = data.drop(TARGET_COL, axis=1).select_dtypes(include=np.number)
y = data[TARGET_COL]

if X.empty:
    st.error("❌ No numeric feature columns found")
    st.stop()

# ---------------- Train-Test Split ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------- Scaling ----------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------- Models ----------------
rf = RandomForestClassifier(n_estimators=100, random_state=42)
gb = GradientBoostingClassifier(random_state=42)

# ⚠️ estimator names must be lowercase & no spaces
model = VotingClassifier(
    estimators=[
        ("rf", rf),
        ("gb", gb)
    ],
    voting="hard"
)

model.fit(X_train_scaled, y_train)

# ---------------- Sidebar Inputs ----------------
st.sidebar.header("📥 Student Details")

input_values = []
for col in X.columns:
    val = st.sidebar.number_input(
        label=col,
        min_value=float(X[col].min()),
        max_value=float(X[col].max()),
        value=float(X[col].mean())
    )
    input_values.append(val)

# ---------------- Prediction ----------------
if st.sidebar.button("🔍 Predict Placement"):
    input_array = np.array(input_values).reshape(1, -1)
    input_scaled = scaler.transform(input_array)
    prediction = model.predict(input_scaled)

    if prediction[0] == 1:
        st.success("✅ Student is **LIKELY TO BE PLACED**")
    else:
        st.error("❌ Student is **NOT LIKELY TO BE PLACED**")

# ---------------- Accuracy ----------------
accuracy = model.score(X_test_scaled, y_test)
st.metric("📊 Model Accuracy", f"{accuracy * 100:.2f}%")

st.caption("Supervised Ensemble Learning | Streamlit App")
