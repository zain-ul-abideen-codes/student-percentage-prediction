import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, classification_report

# 1️⃣ Load CSV
df = pd.read_csv("grade.csv")
print("Dataset:\n", df)

# 2️⃣ Features & Target
X = df[["Math", "English", "Science", "Attendance"]]
y = df["Grade"]

# 3️⃣ Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4️⃣ Train Model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# 5️⃣ Predict
y_pred = model.predict(X_test)

# 6️⃣ Evaluate
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 7️⃣ Visualize Grades Distribution
df["Grade"].value_counts().plot(kind="bar", color=['green','blue','red'])
plt.title("Grade Distribution")
plt.xlabel("Grade")
plt.ylabel("Number of Students")
plt.show()

# 8️⃣ Predict for New Student using user input
print("\n--- Predict Grade for a New Student ---")

math = float(input("Enter Math marks: "))
english = float(input("Enter English marks: "))
science = float(input("Enter Science marks: "))
attendance = float(input("Enter Attendance: "))

new_student = pd.DataFrame({
    "Math": [math],
    "English": [english],
    "Science": [science],
    "Attendance": [attendance]
})

predicted_grade = model.predict(new_student)[0]
print(f"\nPredicted Grade for this student: {predicted_grade}")
