import pandas as pd
import joblib
import matplotlib.pyplot as plt

df = pd.read_excel("../data/simple_linear/laptop_prices_1000.xlsx")

X = df[["ram"]]
y = df["laptop_price"]

model = joblib.load("../../models/linear_regression.pkl")

plt.scatter(X, y, label="Real Data")
plt.plot(X, model.predict(X), color="red", label="Regression Line")

plt.xlabel("RAM (GB)")
plt.ylabel("Laptop Price")
plt.legend()
plt.show()
