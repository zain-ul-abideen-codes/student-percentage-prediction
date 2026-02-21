# 1️⃣ Import Libraries
from statistics import LinearRegression
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 2️⃣ Load CSV
df = pd.read_csv("students.csv")

# 3️⃣ Calculate Total & Percentage
df["Total"] = df["Math"] + df["English"] + df["Science"]
df["Percentage"] = df["Total"] / 300 * 100

# 4️⃣ Print DataFrame
print("Full Dataset:\n", df)



# 5️⃣ Top Student
top_student = df.sort_values("Percentage", ascending=False).iloc[0:2]
print("\nTop Student:")
print(top_student)


# 6️⃣ Filtering
print("\nStudents with Percentage > 85:")
print(df[df["Percentage"] > 85])

print("\nStudents with Attendance < 80:")
print(df[df["Attendance"] < 80])


# 7️⃣ Average Marks | # Basic Statistics
print("\nAverage Marks:")
print(df[["Math", "English", "Science"]].mean())


# 8️⃣ Correlation & Scatter Plot | Data Visualization
numeric_cols = ["Math", "English", "Science", "Attendance", "Total", "Percentage"]
print("\nCorrelation between numeric columns:")
print(df[numeric_cols].corr())

plt.scatter(df["Attendance"], df["Total"])
plt.title("Attendance vs Total Marks")
plt.xlabel("Attendance")
plt.ylabel("Total Marks")
plt.show()


# 9️⃣ Subject Toppers
top_math = df.loc[df["Math"].idxmax()]
top_english = df.loc[df["English"].idxmax()]
top_science = df.loc[df["Science"].idxmax()]

print("\nTop in Math:", top_math["Name"])
print("Top in English:", top_english["Name"])
print("Top in Science:", top_science["Name"])


# 🔟 Bar Chart: Subject-wise Student Marks
subjects = ["Math", "English", "Science"]
df[subjects].plot(kind="bar")
plt.title("Student Marks Comparison")
plt.xlabel("Student")
plt.ylabel("Marks")
plt.xticks(range(len(df)), df["Name"], rotation=45)
plt.show()


# 1️⃣1️⃣ ML Ready Dataset
X = df[["Math", "English", "Science", "Attendance"]]
y = df["Percentage"]

print("\nFeatures (X):\n", X)
print("\nTarget (y):\n", y)


# 1️⃣2️⃣ Linear Regression | Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression()
model.fit(X_train, y_train)


# 1️⃣3️⃣ Prediction
y_pred = model.predict(X_test)


# 1️⃣4️⃣ Evaluate Model
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nMean Squared Error:", mse)
print("R2 Score:", r2)

# 1️⃣5️⃣ Compare Predictions with Actual
comparison = pd.DataFrame({"Actual": y_test, "Predicted": y_pred})
print("\nActual vs Predicted:\n", comparison)

# 1️⃣6️⃣ Regression Line Visualization
plt.scatter(y_test, y_pred, color='purple')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', linewidth=2)
plt.title("Actual vs Predicted Percentage")
plt.xlabel("Actual Percentage")
plt.ylabel("Predicted Percentage")
plt.show()

# 1️⃣7️⃣ Interactive Prediction for New Student
print("\n--- Predict Percentage for New Student ---")

# User input
math = float(input("Enter Math marks: "))
english = float(input("Enter English marks: "))
science = float(input("Enter Science marks: "))
attendance = float(input("Enter Attendance: "))

# Create DataFrame for single student
new_student = pd.DataFrame({
    "Math": [math],
    "English": [english],
    "Science": [science],
    "Attendance": [attendance]
})

# Predict percentage
predicted_percentage = model.predict(new_student)
print(f"\nPredicted Percentage for this student: {predicted_percentage[0]:.2f}%")








