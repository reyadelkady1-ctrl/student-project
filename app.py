import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

st.set_page_config(page_title="Student Success Prediction", layout="centered")

st.title("🎓 Student Success Prediction System")
st.write("Predict whether a student will PASS or FAIL using AI")

st.sidebar.header("📥 Enter Student Data")

study_hours = st.sidebar.slider("Study Hours (per day)", 0, 12, 3)
attendance = st.sidebar.slider("Attendance (%)", 0, 100, 60)
midterm = st.sidebar.slider("Midterm Score", 0, 100, 50)
sleep_hours = st.sidebar.slider("Sleep Hours", 0, 12, 6)

X = np.array([
    [1, 30, 40, 5],
    [2, 40, 50, 5],
    [3, 50, 55, 6],
    [4, 60, 60, 6],
    [5, 70, 65, 7],
    [6, 75, 70, 7],
    [7, 80, 75, 7],
    [8, 85, 80, 6],
    [9, 90, 85, 6],
    [10, 95, 90, 5]
])

y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])

model = LogisticRegression()
model.fit(X, y)

if st.button("Predict Result 🚀"):
    input_data = np.array([[study_hours, attendance, midterm, sleep_hours]])
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("📊 Prediction Result")

    if prediction == 1:
        st.success(f"✅ PASS with probability {probability*100:.2f}%")
        st.balloons()
    else:
        st.error(f"❌ FAIL with probability {100 - probability*100:.2f}%")

st.subheader("📈 Data Visualization")

fig, ax = plt.subplots()
ax.scatter(X[:, 0], X[:, 2])
ax.set_xlabel("Study Hours")
ax.set_ylabel("Midterm Score")
ax.set_title("Study Hours vs Midterm Score")

st.pyplot(fig)

st.info("This system uses Logistic Regression (AI) to predict student success based on input features.")