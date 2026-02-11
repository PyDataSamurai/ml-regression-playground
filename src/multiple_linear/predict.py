import joblib
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]
model_path = BASE_DIR/"models"/"multiple_linear.pkl"

model = joblib.load(model_path)
print("Model loaded!")

while True:
    user_input = input("Enter RAM, SSD, CPU score (comma seperated) or 'q' to quit: ")
    if user_input.lower() == "q":
        print("Quitting...")
        break
    ram,ssd,cpu = map(float,user_input.split(","))

    x_new = pd.DataFrame([{
        "ram": ram,
        "ssd": ssd,
        "cpu_score": cpu
    }])

    prediction = model.predict(x_new)[0]
    print(f"Prediction price: {prediction:.2f}")