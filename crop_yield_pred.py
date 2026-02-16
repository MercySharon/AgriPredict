import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os

# 1. Loading dataset
df = pd.read_csv("datasets/crop_yield(19690).csv")

print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())


# 2. Selecting only required columns
df = df[[
    "Crop",
    "State",
    "Area",
    "Annual_Rainfall",
    "Yield"
]]

# Removing invalid rows
df = df.dropna()
df = df[df["Yield"] > 0]
df = df[df["Area"] > 0]

# 3. Encoding categorical columns
label_encoders = {}

for col in ["Crop", "State"]:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# 4. Features & target
X = df[[
    "Crop",
    "State",
    "Area",
    "Annual_Rainfall"
]]
y = df["Yield"]


# 5. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# 6. Train model
model = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

# 7. Evaluation
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nModel Performance:")
print(f"MAE  : {mae:.2f}")
print(f"RMSE : {rmse:.2f}")
print(f"R2   : {r2:.4f}")

# 8. Feature importance
importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
}).sort_values(by="Importance", ascending=False)

print("\nFeature Importance:")
print(importance_df)


# 9. Saving model & encoders for app.py
os.makedirs("trained_models", exist_ok=True)

joblib.dump(model, "trained_models/crop_yield_model.pkl")
joblib.dump(label_encoders, "trained_models/label_encoders.pkl")

print("\nModel and encoders saved successfully.")
