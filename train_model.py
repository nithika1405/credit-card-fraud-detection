import pandas as pd
import joblib
import os

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix


train_df = pd.read_csv("../dataset/fraudTrain.csv")
test_df = pd.read_csv("../dataset/fraudTest.csv")

print("Datasets Loaded Successfully")


selected_features = [
    'category',
    'amt',
    'gender',
    'lat',
    'long',
    'city_pop',
    'unix_time',
    'merch_lat',
    'merch_long'
]

target = 'is_fraud'

train_df = train_df[selected_features + [target]]
test_df = test_df[selected_features + [target]]


combined = pd.concat(
    [train_df.drop(target, axis=1),
     test_df.drop(target, axis=1)],
    axis=0
)

combined = pd.get_dummies(
    combined,
    columns=['category', 'gender']
)

X_train = combined.iloc[:len(train_df)]
X_test = combined.iloc[len(train_df):]

y_train = train_df[target]
y_test = test_df[target]


model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

print("Training Started...")

model.fit(X_train, y_train)

print("Training Completed")


predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nAccuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))


os.makedirs("../models", exist_ok=True)

joblib.dump(
    model,
    "../models/fraud_model.pkl"
)

joblib.dump(
    X_train.columns.tolist(),
    "../models/features.pkl"
)

print("\nModel Saved Successfully")