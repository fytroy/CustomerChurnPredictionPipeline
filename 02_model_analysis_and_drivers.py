import pandas as pd
import pyodbc
import sqlalchemy
import urllib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from imblearn.over_sampling import SMOTE
from scipy.sparse import hstack

# --- 1. DEFINE CONSTANTS & CONNECTION ---
SERVER_NAME = r'localhost\SQLEXPRESS'
DATABASE_NAME = 'CustomerChurnDB'
TABLE_NAME = 'raw_customer_data'

print("Connecting to SQL Server...")
try:
    connection_string = (
        f"DRIVER={{ODBC Driver 17 for SQL Server}};"
        f"SERVER={SERVER_NAME};"
        f"DATABASE={DATABASE_NAME};"
        f"Trusted_Connection=yes;"
    )
    quoted_conn_str = urllib.parse.quote_plus(connection_string)
    engine = sqlalchemy.create_engine(
        f"mssql+pyodbc:///?odbc_connect={quoted_conn_str}"
    )

except Exception as e:
    print(f"Error connecting to database: {e}")
    exit()

# --- 2. LOAD CLEAN DATA ---
print(f"Loading clean data from '{TABLE_NAME}'...")
try:
    df = pd.read_sql_table(TABLE_NAME, con=engine)
    print(f"Successfully loaded {len(df)} rows.")
except Exception as e:
    print(f"Error loading data: {e}")
    exit()
finally:
    engine.dispose()
    print("Database connection closed.")


# --- 3. PREPARE DATA FOR MODELING ---
print("Preparing data for modeling...")

# Define our target (y) and features (X)
TARGET_COLUMN = 'churned'
y = df[TARGET_COLUMN]

# Drop columns that are not predictive features (IDs, names)
X = df.drop(columns=[TARGET_COLUMN, 'row_id', 'customer_id', 'surname'])

# Identify which columns are categorical (text) and which are numeric
numeric_features = X.select_dtypes(include=['int64', 'float64']).columns
categorical_features = X.select_dtypes(include=['object']).columns

print(f"\nFound {len(numeric_features)} numeric features: {list(numeric_features)}")
print(f"Found {len(categorical_features)} categorical features: {list(categorical_features)}")

# --- 4. SPLIT DATA ---
# Split *before* any processing
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 5. BUILD AND APPLY PRE-PROCESSING (MANUAL NUMPY BYPASS) ---
print("\nApplying manual pre-processing...")

# --- Process Numeric Features ---
print("Scaling numeric features...")
numeric_transformer = StandardScaler()
X_train_num_scaled = numeric_transformer.fit_transform(X_train[numeric_features].values)
X_test_num_scaled = numeric_transformer.transform(X_test[numeric_features].values)

# --- Process Categorical Features ---
print("One-hot encoding categorical features...")
categorical_transformer = OneHotEncoder(handle_unknown='ignore')
X_train_cat_encoded = categorical_transformer.fit_transform(X_train[categorical_features].values)
X_test_cat_encoded = categorical_transformer.transform(X_test[categorical_features].values)

# --- Get Feature Names After Encoding ---
# We need this to label our feature importances later
numeric_feature_names = list(numeric_features)
categorical_feature_names = list(categorical_transformer.get_feature_names_out(categorical_features))
all_feature_names = numeric_feature_names + categorical_feature_names


# --- Combine Processed Features ---
print("Combining processed numeric and categorical features...")
X_train_processed = hstack((X_train_num_scaled, X_train_cat_encoded))
X_test_processed = hstack((X_test_num_scaled, X_test_cat_encoded))

print("Pre-processing complete.")

# --- 6. APPLY SMOTE ---
print(f"\nOriginal training data target distribution:\n{y_train.value_counts()}")
smote = SMOTE(random_state=42)
print("Applying SMOTE to training data...")
X_train_resampled, y_train_resampled = smote.fit_resample(X_train_processed, y_train)
print(f"New resampled training data target distribution:\n{pd.Series(y_train_resampled).value_counts()}")


# --- 7. TRAIN THE MODEL ---
print("\nTraining the Random Forest model...")
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train_resampled, y_train_resampled)
print("Model training complete.")

# --- 8. EVALUATE THE MODEL ---
print("\n--- Model Evaluation ---")
y_pred = model.predict(X_test_processed)
print(f"Overall Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\n--- Confusion Matrix ---")
print(confusion_matrix(y_test, y_pred))
print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred, target_names=['Stayed (0)', 'Churned (1)']))


# --- 9. NEW: PHASE 3 - FEATURE IMPORTANCE ---
print("\n--- Phase 3: Top 5 Churn Drivers (Feature Importance) ---")

# Get importances from the trained model
importances = model.feature_importances_

# Create a series to map feature names to their importance scores
feature_importance_series = pd.Series(importances, index=all_feature_names)

# Sort by importance and print the top 5
top_5_features = feature_importance_series.nlargest(5)

print("The 5 most important features for predicting churn are:\n")
print(top_5_features)