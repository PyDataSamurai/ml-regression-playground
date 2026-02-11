import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split


def main():
    # =========================
    # 1. Load dataset
    # =========================
    df = pd.read_excel("../../data/multiple_linear/laptop_prices_1000_multi.xlsx")

    x = df[["ram", "ssd", "cpu_score"]]
    y = df["price"]

    # =========================
    # 2. Train / Test split
    # =========================
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.3, random_state=42
    )

    # =========================
    # 3. Load trained model
    # =========================
    model = joblib.load("../../models/multiple_linear.pkl")

    # =========================
    # 4. Predict
    # =========================
    y_pred = model.predict(x_test)

    # =========================
    # 5. Residual Plot
    # =========================
    residuals = y_test - y_pred

    plt.figure(figsize=(8, 5))
    plt.scatter(y_pred, residuals)
    plt.axhline(0, color="red", linestyle="--")

    plt.xlabel("Predicted Price")
    plt.ylabel("Residual (Actual - Predicted)")
    plt.title("Residual Plot - Multiple Linear Regression")

    plt.show()


if __name__ == "__main__":
    main()
