import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# ---------------------------------
# PAGE SETTINGS
# ---------------------------------

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered"
)

# ---------------------------------
# LOAD DATA
# ---------------------------------

df = pd.read_csv("student_data.csv")

# Features
X = df[['Hours', 'Attendance', 'Assignment', 'Internal', 'Sleep']]

# Target
y = df['Marks']

# Train model
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

# Accuracy
score = model.score(X_test, y_test)

# ---------------------------------
# SIDEBAR
# ---------------------------------

st.sidebar.title("📌 Project Info")

st.sidebar.write("AI-Based Student Performance Prediction System")

st.sidebar.write(f"Model Accuracy: {round(score*100,2)}%")

# ---------------------------------
# TITLE
# ---------------------------------

st.title("🎓 Student Performance Predictor")

st.write("Predict student marks using Machine Learning")

# ---------------------------------
# INPUT SECTION
# ---------------------------------

st.subheader("Enter Student Details")

hours = st.slider("Study Hours", 0, 12, 5)

attendance = st.slider("Attendance Percentage", 0, 100, 75)

assignment = st.slider("Assignment Score", 0, 100, 60)

internal = st.slider("Internal Marks", 0, 100, 60)

sleep = st.slider("Sleep Hours", 0, 12, 6)

# ---------------------------------
# PREDICTION
# ---------------------------------

# ---------------------------------
# PREDICTION
# ---------------------------------

if st.button("Predict Marks"):

    result = model.predict([
        [hours, attendance, assignment, internal, sleep]
    ])

    marks = max(0, min(100, round(result[0], 2)))

    # Predicted Marks
    st.success(f"🎯 Predicted Marks: {marks}")

    # ---------------------------------
    # PASS / FAIL
    # ---------------------------------

    if marks >= 50:
        st.success("✅ Result: PASS")
    else:
        st.error("❌ Result: FAIL")

    # ---------------------------------
    # PERFORMANCE CATEGORY
    # ---------------------------------

    if marks >= 90:
        performance = "Excellent"
        st.info("🏆 Performance: Excellent")

    elif marks >= 75:
        performance = "Very Good"
        st.info("🌟 Performance: Very Good")

    elif marks >= 50:
        performance = "Average"
        st.warning("📘 Performance: Average")

    else:
        performance = "Needs Improvement"
        st.error("⚠ Performance: Needs Improvement")

    # ---------------------------------
    # ACADEMIC RISK DETECTION
    # ---------------------------------

    st.subheader("🚨 Academic Risk Analysis")

    if attendance < 75 or marks < 50:
        st.error("High Academic Risk Detected")

    elif marks < 70:
        st.warning("Moderate Academic Risk")

    else:
        st.success("Low Academic Risk")

    # ---------------------------------
    # ATTENDANCE ALERT
    # ---------------------------------

    st.subheader("📅 Attendance Analysis")

    if attendance < 75:
        st.error("Attendance is below required level")

    elif attendance < 85:
        st.warning("Attendance can be improved")

    else:
        st.success("Good attendance record")

    # ---------------------------------
    # STUDY SUGGESTIONS
    # ---------------------------------

    st.subheader("🧠 Personalized Study Suggestions")

    suggestions = []

    if hours < 4:
        suggestions.append("Increase daily study hours")

    if attendance < 75:
        suggestions.append("Improve classroom attendance")

    if assignment < 60:
        suggestions.append("Focus more on assignments")

    if internal < 60:
        suggestions.append("Improve internal test preparation")

    if sleep < 6:
        suggestions.append("Maintain healthy sleep schedule")

    if marks >= 85:
        suggestions.append("Excellent performance. Maintain consistency")

    # Display suggestions
    for tip in suggestions:
        st.write("✔", tip)

    # ---------------------------------
    # SMART REPORT CARD
    # ---------------------------------

    st.subheader("📄 Smart Student Report")

    report = pd.DataFrame({
        "Feature": [
            "Study Hours",
            "Attendance",
            "Assignment Score",
            "Internal Marks",
            "Sleep Hours",
            "Predicted Marks",
            "Performance"
        ],
        "Value": [
            hours,
            attendance,
            assignment,
            internal,
            sleep,
            marks,
            performance
        ]
    })

    st.table(report)

st.subheader("📊 Dataset")

st.dataframe(df)

# ---------------------------------
# GRAPH
# ---------------------------------

st.subheader("📈 Study Hours vs Marks")

fig, ax = plt.subplots()

ax.scatter(df['Hours'], df['Marks'])

ax.set_xlabel("Study Hours")
ax.set_ylabel("Marks")

st.pyplot(fig)