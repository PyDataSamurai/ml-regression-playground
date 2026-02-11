import pandas as pd
import joblib

model = joblib.load("../../models/linear_regression.pkl")

print("💻 Laptop Price Predictor (Linear Regression)")
print("Type 'q' to quit\n")

while True:
    user_input = input("Enter RAM (GB): ")

    if user_input.lower() == "q":
        print("Bye 👋")
        break

    try:
        ram = float(user_input)
    except ValueError:
        print("❌ Please enter a valid number\n")
        continue

    X_new = pd.DataFrame({"ram": [ram]})
    predicted_price = model.predict(X_new)[0]

    print(f"💰 Predicted Price: {predicted_price:.0f}\n")
