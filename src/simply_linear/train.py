import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os

# -------- Load data --------
df = pd.read_excel("../data/simple_linear/laptop_prices_1000.xlsx")

X = df[["ram"]]
y = df["laptop_price"]

# -------- Train / Test Split --------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# -------- Train model --------
model = LinearRegression()
model.fit(X_train, y_train)

# -------- Evaluate --------
y_pred = model.predict(X_test)
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2:", r2_score(y_test, y_pred))

# -------- Save model --------
os.makedirs("../../models", exist_ok=True)
joblib.dump(model, "../../models/linear_regression.pkl")

print("✅ Linear Regression model trained and saved")
