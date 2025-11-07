import joblib
import pandas as pd
import numpy as np
from scipy.sparse import hstack
import warnings

warnings.filterwarnings('ignore')

# --- 1. LOAD DEPLOYMENT ARTIFACTS ---
print("Loading model and pre-processors...")
try:
    model = joblib.load('churn_model.pkl')
    numeric_scaler = joblib.load('numeric_scaler.pkl')
    categorical_encoder = joblib.load('categorical_encoder.pkl')
    print("All artifacts loaded successfully.")
except FileNotFoundError:
    print("--- ERROR ---")
    print("Could not find model files. Please run '07_train_final_model.py' first.")
    exit()

# --- 2. DEFINE THE PREDICTION FUNCTION ---

def predict_churn(customer_data):
    """
    Predicts the churn risk for a single new customer.

    Args:
    customer_data (dict): A dictionary containing the customer's data.

    Returns:
    str: 'Will Churn' or 'Will Stay'
    """
    print(f"\nScoring new customer...")

    # Create a DataFrame from the input dictionary (it must be 2D)
    customer_df = pd.DataFrame([customer_data])

    # Define the feature lists (must match training)
    numeric_features = [
        'credit_score', 'age', 'tenure_years', 'balance', 'num_products',
        'has_credit_card', 'is_active_member', 'estimated_salary'
    ]

    categorical_features = ['geography', 'gender']

    try:
        # --- 3. APPLY PRE-PROCESSING ---

        # 3.1 Process Numeric Features
        customer_num = customer_df[numeric_features].values
        customer_num_scaled = numeric_scaler.transform(customer_num)

        # 3.2 Process Categorical Features
        customer_cat = customer_df[categorical_features].values
        customer_cat_encoded = categorical_encoder.transform(customer_cat)

        # 3.3 Combine Processed Features
        customer_processed = hstack((customer_num_scaled, customer_cat_encoded))

        # --- 4. MAKE PREDICTION ---
        prediction_code = model.predict(customer_processed)[0]
        prediction_proba = model.predict_proba(customer_processed)[0]

        # --- 5. RETURN RESULT ---
        if prediction_code == 1:
            result = 'Will Churn'
            probability = prediction_proba[1]
        else:
            result = 'Will Stay'
            probability = prediction_proba[0]

        print(f"--- Prediction Complete ---")
        print(f"Result: {result} (Probability: {probability:.2%})")
        return result

    except Exception as e:
        print(f"An error occurred during prediction: {e}")
        return None

# --- 6. EXAMPLE USAGE ---
if __name__ == "__main__":

    # Example 1: High-Risk Customer
    # Based on our "Top 5 Drivers": High Age, Many Products, High Balance
    high_risk_customer = {
        'credit_score': 650,
        'age': 50,  # <-- High risk factor
        'tenure_years': 3,
        'balance': 150000, # <-- High risk factor
        'num_products': 4, # <-- High risk factor
        'has_credit_card': 1,
        'is_active_member': 0, # Inactive members are a risk
        'estimated_salary': 80000,
        'geography': 'Germany', # Geography might be a factor
        'gender': 'Female'
    }

    predict_churn(high_risk_customer)

    # Example 2: Low-Risk Customer
    # Young, active, reasonable balance and product count
    low_risk_customer = {
        'credit_score': 750,
        'age': 30, # <-- Low risk factor
        'tenure_years': 5,
        'balance': 50000,
        'num_products': 2, # <-- Safe number of products
        'has_credit_card': 1,
        'is_active_member': 1, # Active members stay
        'estimated_salary': 100000,
        'geography': 'France',
        'gender': 'Male'
    }

    predict_churn(low_risk_customer)