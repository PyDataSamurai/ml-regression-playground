import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import joblib

# Load Data
df=pd.read_excel("../../data/multiple_linear/laptop_prices_1000_multi.xlsx")

# Features & target
x= df[["ram","ssd","cpu_score"]]
y = df["price"]

# Split
x_train, x_test, y_train, y_test = train_test_split(x,y,test_size=0.3,random_state=42)

# Model
model = LinearRegression()
model.fit(x_train,y_train)

# Evaluation
y_pred = model.predict(x_test)
print("MSE:",mean_squared_error(y_test,y_pred))
print("R2:",r2_score(y_test,y_pred))

# Save model
joblib.dump(model,"../../models/multiple_linear.pkl")
print("Model saved")