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
from imblearn.pipeline import Pipeline as ImbPipeline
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

# --- 5. BUILD PRE-PROCESSING & MODEL PIPELINE ---
# For tuning, it's easier to put all steps back into a single Pipeline
# We'll use the robust manual pre-processing *inside* the pipeline structure

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# 1. Create the preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ],
    remainder='drop'
)

# 2. Create the full pipeline with SMOTE and RandomForest
# We can't use the NumPy bypass here, so we cross our fingers
# that the library bugs from the last project don't reappear.
pipeline = ImbPipeline(steps=[
    ('preprocessor', preprocessor),
    ('smote', SMOTE(random_state=42)),
    ('classifier', RandomForestClassifier(random_state=42, n_jobs=-1))
])

# --- 6. DEFINE THE HYPERPARAMETER GRID ---
# These are the settings GridSearchCV will test
param_grid = {
    'classifier__n_estimators': [100, 200],         # Number of trees
    'classifier__max_depth': [10, 20, None],       # How deep trees can grow
    'classifier__min_samples_leaf': [1, 2, 4],     # Min samples at a leaf node
    'classifier__class_weight': ['balanced', None] # A setting to help with imbalanced data
}

# --- 7. SETUP AND RUN THE GRID SEARCH ---
# This searches for the best parameters to maximize RECALL
print("\n--- Starting Hyperparameter Tuning (This will take a few minutes...) ---")

# cv=3 means 3-fold cross-validation
# scoring='recall' tells it our main goal is to maximize recall for the '1' class
grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=3,
    scoring='recall',
    n_jobs=-1,
    verbose=1 # This will print updates as it works
)

try:
    # Run the search on our training data
    grid_search.fit(X_train, y_train)
except AttributeError:
    print("\n--- ATTRIBUTE ERROR ENCOUNTERED ---")
    print("This is the old scikit-learn bug. We must tune manually.")
    print("Please tell me you see this message, and I will provide the manual tuning script.")
    exit()


print("--- Tuning Complete ---")

# --- 8. EVALUATE THE BEST MODEL ---
print(f"\nBest parameters found: {grid_search.best_params_}")

print("\n--- Model Evaluation (Best Tuned Model) ---")
# Get predictions from the *best* found model
y_pred = grid_search.predict(X_test)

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