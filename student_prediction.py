import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load dataset
df = pd.read_csv("student_data.csv")

print("\nSTUDENT DATASET\n")
print(df)

# Features
X = df[['Hours', 'Attendance', 'Assignment', 'Internal', 'Sleep']]

# Target
y = df['Marks']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = LinearRegression()

# Train model
model.fit(X_train, y_train)

# Accuracy
score = model.score(X_test, y_test)

print("\nMODEL ACCURACY:", round(score * 100, 2), "%")

# User Input
print("\nENTER STUDENT DETAILS\n")

hours = float(input("Study Hours: "))
attendance = float(input("Attendance %: "))
assignment = float(input("Assignment Score: "))
internal = float(input("Internal Marks: "))
sleep = float(input("Sleep Hours: "))

# Prediction
result = model.predict([[hours, attendance, assignment, internal, sleep]])

marks = round(result[0], 2)

print("\nPREDICTED MARKS:", marks)

# Pass/Fail
if marks >= 50:
    print("RESULT: PASS")
else:
    print("RESULT: FAIL")

# Performance Category
if marks >= 90:
    print("PERFORMANCE: Excellent")
elif marks >= 75:
    print("PERFORMANCE: Very Good")
elif marks >= 50:
    print("PERFORMANCE: Average")
else:
    print("PERFORMANCE: Needs Improvement")

# -------------------------------
# GRAPH 1 - Hours vs Marks
# -------------------------------

plt.figure(figsize=(6,4))

plt.scatter(df['Hours'], df['Marks'])

plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Study Hours vs Marks")

plt.show()

# -------------------------------
# GRAPH 2 - Attendance vs Marks
# -------------------------------

plt.figure(figsize=(6,4))

plt.plot(df['Attendance'], df['Marks'])

plt.xlabel("Attendance")
plt.ylabel("Marks")
plt.title("Attendance vs Marks")

plt.show()

# -------------------------------
# GRAPH 3 - Correlation Heatmap
# -------------------------------

plt.figure(figsize=(8,6))

sns.heatmap(df.corr(), annot=True)

plt.title("Feature Correlation Heatmap")

plt.show()