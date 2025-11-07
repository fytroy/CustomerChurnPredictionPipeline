 Bank Customer Churn Prediction Pipeline

This is an end-to-end data science project that builds a complete ETL and machine learning pipeline to predict customer churn.

 🚀 Project Workflow

The project is run in order:

1.  `01_etl_customer_data.py`: Extracts raw customer data from a public CSV, cleans it, and loads it into a `CustomerChurnDB` on MS SQL Server.

2.  `02_model_analysis_and_drivers.py`:
    * Loads the clean data from SQL Server.
    * Tests several models (Random Forest, XGBoost) and performs feature engineering experiments.
    * Identifies the baseline Random Forest as the best-performing "champion" model.
    * Analyzes the model to find the Top 5 Drivers of Churn (e.g., `age`, `num_products`, `balance`).

3.  `03_train_final_model.py`: Re-trains the champion Random Forest model on 100% of the data and saves the final deployment artifacts (`churn_model.pkl`, `numeric_scaler.pkl`, `categorical_encoder.pkl`).

4.  `04_score_new_customer.py`: A "live" script that loads the saved `.pkl` files and scores new, hypothetical customers to predict if they "Will Churn" or "Will Stay".

 🛠️ Technologies Used

* Python
* Pandas: For data extraction and transformation.
* MS SQL Server (pyodbc): For database storage.
* Scikit-learn: For pre-processing (StandardScaler, OneHotEncoder) and modeling (Random Forest, GridSearchCV).
* Imbalanced-learn (SMOTE): For handling the imbalanced dataset.
* Joblib: For saving and loading the final trained model.