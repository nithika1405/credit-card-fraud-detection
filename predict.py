import joblib
import pandas as pd

model = joblib.load("models/fraud_model.pkl")
encoders = joblib.load("models/label_encoders.pkl")

sample = {
    'cc_num': 1234567890123456,
    'merchant': 'fraud_Rippin, Kub and Mann',
    'category': 'shopping_pos',
    'amt': 1500,
    'gender': 'F',
    'zip': 10001,
    'lat': 40.0,
    'long': -73.0,
    'city_pop': 500000,
    'job': 'Teacher'
}

df = pd.DataFrame([sample])

for col in ['merchant', 'category', 'gender', 'job']:
    df[col] = encoders[col].transform(df[col])

prediction = model.predict(df)

if prediction[0] == 1:
    print("Fraud Transaction")
else:
    print("Legitimate Transaction")