# Road Accident Severity Prediction
# Roll No: 23

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.ensemble import GradientBoostingClassifier


# load the dataset
df = pd.read_csv("RTA Dataset.csv")
print(df.head())


# checking shape and columns
print(df.shape)
print(df.columns)
df.info()

# check missing values
print(df.isnull().sum())


# dropping columns that have too many missing values
df.drop(['Defect_of_vehicle', 'Service_year_of_vehicle'], axis=1, inplace=True)

# fill missing values with mode
df.fillna(df.mode().iloc[0], inplace=True)

# verify no more null values
print(df.isnull().sum())


# --- graph 1: accident severity bar chart ---
plt.figure(figsize=(8,5))
ax = sns.countplot(
    x='Accident_severity',
    data=df,
    hue='Accident_severity',
    palette='Set2',
    legend=False
)
plt.title("Accident Severity Distribution", fontsize=14)
plt.xlabel("Accident Severity Level", fontsize=12)
plt.ylabel("Number of Accidents", fontsize=12)
ax.set_xticks([0,1,2])
ax.set_xticklabels(['Fatal Injury', 'Serious Injury', 'Slight Injury'])
for p in ax.patches:
    ax.annotate(f'{int(p.get_height())}',
                (p.get_x() + p.get_width()/2., p.get_height()),
                ha='center', va='bottom', fontsize=10)
plt.tight_layout()
plt.show()

# pie chart for severity
df['Accident_severity'].value_counts().plot(kind='pie', autopct='%1.1f%%')
plt.title("Accident Severity Distribution (Percentage)")
plt.ylabel('')
plt.show()

# top 10 causes of accidents
top_causes = df['Cause_of_accident'].value_counts().head(10)
plt.figure(figsize=(16,8))
ax = sns.barplot(
    x=top_causes.values,
    y=top_causes.index,
    hue=top_causes.index,
    palette='viridis',
    legend=False
)
plt.title("Top 10 Causes of Accidents", fontsize=14)
plt.xlabel("Number of Accidents", fontsize=12)
plt.ylabel("Cause of Accident", fontsize=12)
for i, v in enumerate(top_causes.values):
    ax.text(v + 10, i, str(v), va='center')
plt.subplots_adjust(left=0.35)
plt.show()

# weather conditions graph
weather_counts = df['Weather_conditions'].value_counts()
plt.figure(figsize=(14,7))
ax = sns.barplot(
    x=weather_counts.values,
    y=weather_counts.index,
    hue=weather_counts.index,
    palette='coolwarm',
    legend=False
)
plt.title("Accidents by Weather Conditions", fontsize=14)
plt.xlabel("Number of Accidents", fontsize=12)
plt.ylabel("Weather Conditions", fontsize=12)
for i, v in enumerate(weather_counts.values):
    ax.text(v + 5, i, str(v), va='center')
plt.subplots_adjust(left=0.35)
plt.show()

# accidents by day of week
mapping = {
    0: 'Monday', 1: 'Tuesday', 2: 'Wednesday',
    3: 'Thursday', 4: 'Friday', 5: 'Saturday', 6: 'Sunday'
}
df['Day_of_week'] = df['Day_of_week'].map(mapping)
order = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
day_counts = df['Day_of_week'].value_counts().reindex(order)
fig, ax = plt.subplots(figsize=(12,6))
colors = ['#4CAF50','#2196F3','#FFC107','#9C27B0','#FF9800','#F44336','#E91E63']
bars = ax.bar(order, day_counts.values, color=colors, edgecolor='black')
ax.set_title('Accidents by Day of Week', fontsize=15)
ax.set_ylabel('Number of Accidents')
ax.set_xlabel('Day')
for bar in bars:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2, height + 20,
            str(int(height)), ha='center', fontsize=9)
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

# road surface conditions
mapping2 = {
    0: 'Dry',
    1: 'Wet or Damp',
    2: 'Snow',
    3: 'Flood over 3cm',
    4: 'Frost or Ice'
}
df['Road_surface_conditions'] = df['Road_surface_conditions'].map(mapping2)
road_counts = df['Road_surface_conditions'].value_counts()
plt.figure(figsize=(12,6))
ax = sns.barplot(
    x=road_counts.index,
    y=road_counts.values,
    hue=road_counts.index,
    palette='Set3',
    legend=False
)
plt.title("Road Surface Conditions", fontsize=14)
plt.xlabel("Road Surface Conditions", fontsize=12)
plt.ylabel("Number of Accidents", fontsize=12)
plt.xticks(rotation=30)
for i, v in enumerate(road_counts.values):
    ax.text(i, v + 50, str(v), ha='center')
plt.tight_layout()
plt.show()

# boxplot - vehicles involved vs severity
sns.boxplot(x='Accident_severity', y='Number_of_vehicles_involved', data=df)
plt.title("Vehicles Involved vs Accident Severity")
plt.show()

# age band of driver
plt.figure(figsize=(8,5))
ax = sns.countplot(
    x='Age_band_of_driver',
    data=df,
    hue='Age_band_of_driver',
    palette='Set2',
    legend=False
)
plt.title("Accidents by Age Band", fontsize=14)
plt.xlabel("Age Band")
plt.ylabel("Number of Accidents")
plt.xticks(rotation=20)
for p in ax.patches:
    ax.annotate(str(int(p.get_height())),
                (p.get_x() + p.get_width()/2., p.get_height()),
                ha='center', va='bottom')
plt.tight_layout()
plt.show()

# histogram of vehicles involved
df['Number_of_vehicles_involved'].hist()
plt.title("Distribution of Vehicles Involved")
plt.show()


# feature engineering - creating risk index
df["Risk_Index"] = df["Number_of_casualties"] * 2 + df["Number_of_vehicles_involved"]


# label encoding - converting text columns to numbers
le = LabelEncoder()
for col in df.select_dtypes(include=['object', 'string']).columns:
    df[col] = le.fit_transform(df[col])

print(df.head())


# separating features and target
X = df.drop('Accident_severity', axis=1)
y = df['Accident_severity']

# train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print("Training size:", len(X_train))
print("Testing size:", len(X_test))


# model 1 - Naive Bayes
model_nb = GaussianNB()
model_nb.fit(X_train, y_train)
pred_nb = model_nb.predict(X_test)
acc_nb = accuracy_score(y_test, pred_nb)
print("Naive Bayes Accuracy:", acc_nb)

# model 2 - KNN
model_knn = KNeighborsClassifier(n_neighbors=5)
model_knn.fit(X_train, y_train)
pred_knn = model_knn.predict(X_test)
acc_knn = accuracy_score(y_test, pred_knn)
print("KNN Accuracy:", acc_knn)

# model 3 - Gradient Boosting
model_gb = GradientBoostingClassifier(n_estimators=100, random_state=42)
model_gb.fit(X_train, y_train)
pred_gb = model_gb.predict(X_test)
acc_gb = accuracy_score(y_test, pred_gb)
print("Gradient Boosting Accuracy:", acc_gb)

# comparing all models
print("\nModel Comparison:")
print("Naive Bayes:", acc_nb)
print("KNN:", acc_knn)
print("Gradient Boosting:", acc_gb)


# bar chart for model comparison
models = ['Naive Bayes', 'KNN', 'Gradient Boosting']
accuracies = [acc_nb, acc_knn, acc_gb]
plt.figure(figsize=(8,5))
bars = plt.barh(models, accuracies)
plt.title("Model accuracy comparison", fontsize=14)
plt.xlabel("Accuracy")
plt.xlim(0.75, 0.90)
for i, v in enumerate(accuracies):
    plt.text(v + 0.002, i, f"{v*100:.0f}%", va='center')
plt.show()


# confusion matrix
cm = confusion_matrix(y_test, pred_gb)
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix - Gradient Boosting")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# classification report
print(classification_report(y_test, pred_gb))

# feature importance
importance = pd.Series(model_gb.feature_importances_, index=X.columns)
importance = importance.sort_values(ascending=False)
importance.head(10).plot(kind='bar')
plt.title("Top 10 Important Features")
plt.show()
