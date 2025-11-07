import pandas as pd
import pyodbc
import sqlalchemy
import urllib
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from imblearn.over_sampling import SMOTE
from scipy.sparse import hstack
import warnings

# Suppress warnings for cleaner output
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

TARGET_COLUMN = 'churned'
y = df[TARGET_COLUMN]
X = df.drop(columns=[TARGET_COLUMN, 'row_id', 'customer_id', 'surname'])

numeric_features = X.select_dtypes(include=['int64', 'float64']).columns
categorical_features = X.select_dtypes(include=['object']).columns

print(f"\nFound {len(numeric_features)} numeric features: {list(numeric_features)}")
print(f"Found {len(categorical_features)} categorical features: {list(categorical_features)}")

# --- 4. SPLIT DATA ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- 5. BUILD AND APPLY PRE-PROCESSING (MANUAL NUMPY BYPASS) ---
# We process the Train and Test sets separately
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

# --- Combine Processed Features ---
print("Combining processed numeric and categorical features...")
X_train_processed = hstack((X_train_num_scaled, X_train_cat_encoded))
X_test_processed = hstack((X_test_num_scaled, X_test_cat_encoded))

print("Pre-processing complete.")

# --- 6. APPLY SMOTE ---
# We create our final, balanced training dataset
print(f"\nOriginal training data target distribution:\n{y_train.value_counts()}")
smote = SMOTE(random_state=42)
print("Applying SMOTE to training data...")
X_train_resampled, y_train_resampled = smote.fit_resample(X_train_processed, y_train)
print(f"New resampled training data target distribution:\n{pd.Series(y_train_resampled).value_counts()}")


# --- 7. DEFINE THE HYPERPARAMETER GRID ---
# These are the settings GridSearchCV will test
# We use a smaller grid to run faster
param_grid = {
    'n_estimators': [100, 200],         # Number of trees
    'max_depth': [10, 20, None],       # How deep trees can grow
    'min_samples_leaf': [1, 2, 4]      # Min samples at a leaf node
}

# --- 8. SETUP AND RUN THE GRID SEARCH ---
# This searches for the best parameters to maximize RECALL
print("\n--- Starting Hyperparameter Tuning (This will take a few minutes...) ---")

# We are now tuning the model *directly* on the processed, resampled data
grid_search = GridSearchCV(
    estimator=RandomForestClassifier(random_state=42, n_jobs=-1),
    param_grid=param_grid,
    cv=3,
    scoring='recall', # Our main goal is to maximize recall for the '1' class
    n_jobs=-1,
    verbose=1 # This will print updates as it works
)

# Run the search on our processed and resampled training data
grid_search.fit(X_train_resampled, y_train_resampled)

print("--- Tuning Complete ---")

# --- 9. EVALUATE THE BEST MODEL ---
print(f"\nBest parameters found: {grid_search.best_params_}")

print("\n--- Model Evaluation (Best Tuned Model) ---")
# Get predictions from the *best* found model, using the *test* data
best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test_processed)

print(f"Overall Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\n--- Confusion Matrix ---")
cm = confusion_matrix(y_test, y_pred)
print(cm)
print("\nInterpreting the Matrix (1 = Churned):")
print(f"True Negatives (TN): {cm[0, 0]} (Correctly predicted 'Stayed')")
print(f"False Positives (FP): {cm[0, 1]} (Incorrectly predicted 'Churned')")
print(f"False Negatives (FN): {cm[1, 0]} (Incorrectly predicted 'Stayed') <-- THE WORST ERROR!")
print(f"True Positives (TP): {cm[1, 1]} (Correctly predicted 'Churned')")

print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred, target_names=['Stayed (0)', 'Churned (1)']))