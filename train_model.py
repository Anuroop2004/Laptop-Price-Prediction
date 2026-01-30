import pandas as pd
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Load dataset
df = pd.read_csv("cleaned_laptops.csv")

# Split features & target
X = df.drop("Price", axis=1)   # change if target name is different
y = df["Price"]

categorical = ["Discount", "Brands", "processor"]
numerical = [
    "ratings",
    "Original_price",
    "number_of_ratings",
    "number_of_reviews",
    "RAM",
    "Storage"
]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("num", "passthrough", numerical)
    ]
)

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(random_state=42))
])

# Train
model.fit(X, y)

# Save model
joblib.dump(model, "model.pkl")
print("✅ model.pkl created successfully")
