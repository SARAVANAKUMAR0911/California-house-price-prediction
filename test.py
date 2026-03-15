from sklearn.datasets import fetch_california_housing
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
import lightgbm as lgb
import pickle

# Dataset load
data = fetch_california_housing()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['Price'] = data.target

# Feature Engineering
df['RoomsPerPerson'] = df['AveRooms'] / df['AveOccup']
df['BedsPerRoom'] = df['AveBedrms'] / df['AveRooms']
df['PopPerHouse'] = df['Population'] / df['AveOccup']
df['IncomePerRoom'] = df['MedInc'] / df['AveRooms']

X = df.drop('Price', axis=1)
y = df['Price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# LightGBM
print("Training Final Model... ⏳")
lgb_model = lgb.LGBMRegressor(
    n_estimators=2000,
    max_depth=10,
    learning_rate=0.02,
    num_leaves=100,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_samples=20,
    reg_alpha=0.1,
    reg_lambda=0.1,
    random_state=42,
    verbose=-1
)
lgb_model.fit(X_train, y_train)

lgb_r2 = r2_score(y_test, lgb_model.predict(X_test))
rmse = np.sqrt(mean_squared_error(y_test, lgb_model.predict(X_test)))

print("\n--- Final Project Results ---")
print("R2 Score :", round(lgb_r2 * 100, 2), "%")
print("RMSE     :", round(rmse, 4))

# Model Save
with open('house_price_model.pkl', 'wb') as f:
    pickle.dump(lgb_model, f)
print("\nModel Saved! ✅ - house_price_model.pkl")