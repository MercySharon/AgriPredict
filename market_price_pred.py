import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# 1. Loading & combine datasets
df1 = pd.read_csv("datasets/marketPrice1.csv")
df2 = pd.read_csv("datasets/marketPrice2.csv")
df3 = pd.read_csv("datasets/marketPrice3.csv")

df = pd.concat([df1, df2, df3], ignore_index=True)


# 2. only required columns
df = df[[
    "commodity",
    "state",
    "market",
    "arrival_date",
    "modal_price"
]]

df = df.dropna()

# 3. Date features
df["arrival_date"] = pd.to_datetime(df["arrival_date"], errors="coerce")
df = df.dropna()

df["month"] = df["arrival_date"].dt.month
df["year"] = df["arrival_date"].dt.year

# 4. Encoding categorical features
encoders = {}
for col in ["commodity", "state", "market"]:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le


# 5. Features & Target
X = df[[
    "commodity",
    "state",
    "market",
    "month",
    "year"
]]

y = df["modal_price"]

# 6. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# 7. Training model
model = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)


# 8. Evaluation
y_pred = model.predict(X_test)

print("\nMarket Price Model Performance:")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2 Score:", r2_score(y_test, y_pred))

#save the model for further use
joblib.dump(model, "trained_models/market_price_model.pkl")
joblib.dump(encoders, "trained_models/market_price_encoders.pkl")

print("✅ Clean market price model saved (no leakage)")