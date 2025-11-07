import pandas as pd
import sqlalchemy
import urllib
import pyodbc

# --- 1. DEFINE CONSTANTS ---
# This is a well-known public dataset for bank churn
DATA_URL = 'https://raw.githubusercontent.com/sharmaroshan/Churn-Modelling-Dataset/master/Churn_Modelling.csv'

# Your SQL Server connection
SERVER_NAME = r'localhost\SQLEXPRESS'
DATABASE_NAME = 'CustomerChurnDB'
TABLE_NAME = 'raw_customer_data'

print(f"Connecting to SQL Server: {SERVER_NAME}...")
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

# --- 2. EXTRACT ---
print(f"Extracting data from {DATA_URL}...")
try:
    df = pd.read_csv(DATA_URL)
    print(f"Successfully extracted {len(df)} rows.")

except Exception as e:
    print(f"Error extracting data: {e}")
    exit()

# --- 3. TRANSFORM (Minimal) ---
# The dataset is already very clean, but let's standardize column names
print("Transforming data (standardizing column names)...")
# Rename some columns for easier use
df = df.rename(columns={
    'RowNumber': 'row_id',
    'CustomerId': 'customer_id',
    'Surname': 'surname',
    'CreditScore': 'credit_score',
    'Geography': 'geography',
    'Gender': 'gender',
    'Age': 'age',
    'Tenure': 'tenure_years',
    'Balance': 'balance',
    'NumOfProducts': 'num_products',
    'HasCrCard': 'has_credit_card',
    'IsActiveMember': 'is_active_member',
    'EstimatedSalary': 'estimated_salary',
    'Exited': 'churned'  # 'Exited' is our target variable (1 = yes, 0 = no)
})
print("Transform complete.")

# --- 4. LOAD (To SQL Server) ---
print(f"Loading data into SQL Server table '{TABLE_NAME}'...")
try:
    # We'll replace the table each time for development
    df.to_sql(TABLE_NAME,
              con=engine,
              if_exists='replace',
              index=False)

    print("Load complete.")

    # Verification
    with engine.connect() as connection:
        result = connection.execute(
            sqlalchemy.text(f"SELECT COUNT(*) FROM {TABLE_NAME}")
        )
        count = result.scalar()
        print(f"Verification: Your table '{TABLE_NAME}' now contains {count} rows.")

except Exception as e:
    print(f"Error loading data to SQL Server: {e}")
finally:
    engine.dispose()
    print("Database connection closed.")