import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import PolynomialFeatures, LabelEncoder
from sklearn.metrics import mean_squared_error, r2_score
import joblib

# Load the data
df = pd.read_csv('Housing.csv')

# Explore the data
print("Data shape:", df.shape)
print("Data info:")
print(df.info())
print("Data description:")
print(df.describe())

# Preprocess: Encode categorical variables
categorical_cols = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea']
for col in categorical_cols:
    df[col] = df[col].map({'yes': 1, 'no': 0})

# Encode furnishingstatus
furnishing_map = {'unfurnished': 0, 'semi-furnished': 1, 'furnished': 2}
df['furnishingstatus'] = df['furnishingstatus'].map(furnishing_map)

# Feature engineering: Polynomial features for numeric variables
numeric_cols = ['area', 'bedrooms', 'bathrooms', 'stories', 'parking']
poly = PolynomialFeatures(degree=2, include_bias=False)
poly_features = poly.fit_transform(df[numeric_cols])
poly_feature_names = poly.get_feature_names_out(numeric_cols)
# Exclude the original features to avoid duplicates
df_poly = pd.DataFrame(poly_features[:, len(numeric_cols):], columns=poly_feature_names[len(numeric_cols):], index=df.index)
df = pd.concat([df, df_poly], axis=1)

# Interaction terms (example: area * bedrooms)
df['area_bedrooms'] = df['area'] * df['bedrooms']
df['area_bathrooms'] = df['area'] * df['bathrooms']

# Define features and target
features = ['area', 'bedrooms', 'bathrooms', 'stories', 'mainroad', 'guestroom', 'basement',
            'hotwaterheating', 'airconditioning', 'parking', 'prefarea', 'furnishingstatus'] + \
           list(poly_feature_names) + ['area_bedrooms', 'area_bathrooms']
X = df[features]
y = df['price']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)
print("Linear Regression MSE:", mean_squared_error(y_test, y_pred_lr))
print("Linear Regression R2:", r2_score(y_test, y_pred_lr))

# Ridge Regression with GridSearchCV
ridge = Ridge()
param_grid = {'alpha': [0.1, 1, 10, 100]}
grid_search = GridSearchCV(ridge, param_grid, cv=5, scoring='neg_mean_squared_error')
grid_search.fit(X_train, y_train)
best_ridge = grid_search.best_estimator_
y_pred_ridge = best_ridge.predict(X_test)
print("Best Ridge alpha:", grid_search.best_params_)
print("Ridge Regression MSE:", mean_squared_error(y_test, y_pred_ridge))
print("Ridge Regression R2:", r2_score(y_test, y_pred_ridge))

# Save the best model
joblib.dump(best_ridge, 'ridge_model.pkl')
joblib.dump(features, 'features.pkl')
print("Model saved as ridge_model.pkl")
