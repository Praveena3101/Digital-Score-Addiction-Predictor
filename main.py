import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Step 1: Load dataset

data = pd.read_csv("addiction_data.csv")

# Step 2: Encode target labels (Low, Medium, High → 0,1,2)

le = LabelEncoder()
data['AddictionLevel'] = le.fit_transform(data['AddictionLevel'])

# Step 3: Features and target

X = data[['ScreenTime', 'Unlocks', 'SocialMediaTime', 'NightUsage', 'AppSwitches']]
y = data['AddictionLevel']

# Step 4: Split dataset

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Step 5: Train model

model = DecisionTreeClassifier(max_depth=4)
model.fit(X_train, y_train)

# Step 6: Test model

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)

# Step 7: Take user input

print("\nEnter user data:")
screen_time = float(input("Screen Time (hours): "))
unlocks = int(input("Unlocks: "))
social_time = float(input("Social Media Time (hours): "))
night_usage = int(input("Night Usage (1=Yes, 0=No): "))
app_switches = int(input("App Switches: "))

# Step 8: Prediction

user_data = [[screen_time, unlocks, social_time, night_usage, app_switches]]
prediction = model.predict(user_data)

# Convert back to label

result = le.inverse_transform(prediction)

# Step 9: Basic Suggestion

print("\nPredicted Addiction Level:", result[0])

# Explain WHY

if screen_time > 5:
    print("Reason: High screen time detected")
if night_usage == 1:
    print("Reason: Late night usage detected")
if social_time > 2:
    print("Reason: High social media usage")

# Suggestions

if result[0] == "High":
    print("Suggestion: Reduce screen time and avoid late-night usage.")
elif result[0] == "Medium":
    print("Suggestion: Try to limit social media usage.")
else:
    print("Good! Maintain your usage habits.")

import matplotlib.pyplot as plt

# Count each addiction level

counts = data['AddictionLevel'].value_counts()

# Plot

plt.bar(['Low', 'Medium', 'High'], counts.sort_index())
plt.title("Addiction Level Distribution")
plt.xlabel("Level")
plt.ylabel("Count")
plt.show()
