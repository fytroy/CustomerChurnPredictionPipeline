import pandas as pd
import pyodbc
import sqlalchemy
import urllib
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from scipy.sparse import hstack
import joblib # For saving the model
import warnings

warnings.filterwarnings('ignore')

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
print(f"Loading 100% of clean data from '{TABLE_NAME}'...")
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
print("Preparing full dataset for training...")

TARGET_COLUMN = 'churned'
y = df[TARGET_COLUMN]
X = df.drop(columns=[TARGET_COLUMN, 'row_id', 'customer_id', 'surname'])

numeric_features = X.select_dtypes(include=['int64', 'float64']).columns
categorical_features = X.select_dtypes(include=['object']).columns

# --- 4. BUILD AND FIT PRE-PROCESSORS (MANUAL NUMPY BYPASS) ---
# We fit our pre-processors on 100% of the data

print("\nFitting final pre-processors on 100% of data...")

# --- Process Numeric Features ---
print("Fitting numeric scaler...")
numeric_transformer = StandardScaler()
# Fit *and* transform the full dataset
X_num_scaled = numeric_transformer.fit_transform(X[numeric_features].values)

# --- Process Categorical Features ---
print("Fitting categorical encoder...")
categorical_transformer = OneHotEncoder(handle_unknown='ignore')
# Fit *and* transform the full dataset
X_cat_encoded = categorical_transformer.fit_transform(X[categorical_features].values)

# --- Combine Processed Features ---
print("Combining all processed features...")
X_processed = hstack((X_num_scaled, X_cat_encoded))

print("Pre-processing complete.")

# --- 5. APPLY SMOTE ---
# We balance the entire dataset before final training
print(f"\nOriginal full dataset target distribution:\n{y.value_counts()}")
smote = SMOTE(random_state=42)
print("Applying SMOTE to full dataset...")
X_resampled, y_resampled = smote.fit_resample(X_processed, y)
print(f"New resampled training data target distribution:\n{pd.Series(y_resampled).value_counts()}")

# --- 6. TRAIN THE FINAL MODEL ---
print("\nTraining the FINAL Random Forest model on 100% of data...")
# These are the settings from our "best" model (Step 3)
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_resampled, y_resampled)
print("Model training complete.")

# --- 7. SAVE THE MODEL AND PRE-PROCESSORS ---
print("\nSaving model and pre-processors to disk...")
joblib.dump(model, 'churn_model.pkl')
joblib.dump(numeric_transformer, 'numeric_scaler.pkl')
joblib.dump(categorical_transformer, 'categorical_encoder.pkl')

print("--- DEPLOYMENT ARTIFACTS SAVED ---")
print("1. churn_model.pkl (The trained model)")
print("2. numeric_scaler.pkl (The scaler for numeric data)")
print("3. categorical_encoder.pkl (The encoder for categorical data)")
print("-----------------------------------")