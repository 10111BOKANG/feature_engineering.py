# Feature Engineering for Customer Churn Analysis
# Author: BOKANG

import pandas as pd
import numpy as np

# ==============================
# 1. Load Data
# ==============================
customer_data = pd.read_csv("client_data.csv")
price_data = pd.read_csv("price_data.csv")
churn_data = pd.read_csv("churn_data.csv")

# ==============================
# 2. Remove Irrelevant Columns
# ==============================
# Drop columns with only 1 unique value
for col in customer_data.columns:
    if customer_data[col].nunique() <= 1:
        customer_data.drop(columns=[col], inplace=True)

for col in price_data.columns:
    if price_data[col].nunique() <= 1:
        price_data.drop(columns=[col], inplace=True)

# ==============================
# 3. Date Feature Engineering
# ==============================
if 'signup_date' in customer_data.columns:
    customer_data['signup_date'] = pd.to_datetime(customer_data['signup_date'], errors='coerce')
    customer_data['signup_year'] = customer_data['signup_date'].dt.year
    customer_data['signup_month'] = customer_data['signup_date'].dt.month

if 'price_date' in price_data.columns:
    price_data['price_date'] = pd.to_datetime(price_data['price_date'], errors='coerce')
    price_data['price_year'] = price_data['price_date'].dt.year
    price_data['price_month'] = price_data['price_date'].dt.month

# ==============================
# 4. Aggregate Pricing Features
# ==============================
if 'customer_id' in price_data.columns:
    price_agg = price_data.groupby('customer_id').agg({
        'price': ['mean', 'max', 'min']
    }).reset_index()

    price_agg.columns = ['customer_id', 'avg_price', 'max_price', 'min_price']

# ==============================
# 5. Merge Datasets
# ==============================
data = customer_data.merge(churn_data, on='customer_id', how='left')

if 'customer_id' in price_agg.columns:
    data = data.merge(price_agg, on='customer_id', how='left')

# ==============================
# 6. Create New Features
# ==============================
# Price range
if 'max_price' in data.columns and 'min_price' in data.columns:
    data['price_range'] = data['max_price'] - data['min_price']

# Example usage feature
if 'consumption' in data.columns:
    data['log_consumption'] = np.log1p(data['consumption'])

# ==============================
# 7. Save Processed Dataset
# ==============================
data.to_csv("engineered_data.csv", index=False)

print("Feature engineering complete. File saved as engineered_data.csv")
