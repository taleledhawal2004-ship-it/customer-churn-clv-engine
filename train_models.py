import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
import joblib

# 1. Generate Synthetic Enterprise E-Commerce Customer Data
np.random.seed(42)
n_records = 1500

tenure_months = np.random.randint(1, 48, size=n_records)
monthly_spend = np.random.uniform(500.0, 15000.0, size=n_records)
total_orders = np.random.randint(1, 100, size=n_records)
support_tickets = np.random.randint(0, 12, size=n_records)
discount_usage_pct = np.random.uniform(0.0, 80.0, size=n_records)
days_since_last_order = np.random.randint(1, 180, size=n_records)

# Logic for Churn Probability
churn_score = (
    (support_tickets * 0.18) +
    (days_since_last_order * 0.015) -
    (tenure_months * 0.04) -
    (total_orders * 0.02) +
    np.random.normal(0, 0.5, size=n_records)
)
churn_binary = (churn_score > 0.8).astype(int)

# Logic for Customer Lifetime Value (CLV in INR)
clv = (
    (monthly_spend * 12 * (tenure_months / 12)) +
    (total_orders * 250) -
    (support_tickets * 300) -
    (discount_usage_pct * 50) +
    np.random.normal(0, 1000, size=n_records)
)
clv = np.clip(clv, 2000, 500000)

df = pd.DataFrame({
    'TenureMonths': tenure_months,
    'MonthlySpend': np.round(monthly_spend, 2),
    'TotalOrders': total_orders,
    'SupportTickets': support_tickets,
    'DiscountUsage': np.round(discount_usage_pct, 2),
    'DaysSinceLastOrder': days_since_last_order,
    'Churn': churn_binary,
    'CLV': np.round(clv, 2)
})

X = df[['TenureMonths', 'MonthlySpend', 'TotalOrders', 'SupportTickets', 'DiscountUsage', 'DaysSinceLastOrder']]
y_churn = df['Churn']
y_clv = df['CLV']

# 2. Train Churn Classifier
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X, y_churn, test_size=0.2, random_state=42)
churn_model = RandomForestClassifier(n_estimators=100, random_state=42)
churn_model.fit(X_train_c, y_train_c)
joblib.dump(churn_model, 'churn_model.pkl')

# 3. Train CLV Regressor
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X, y_clv, test_size=0.2, random_state=42)
clv_model = RandomForestRegressor(n_estimators=100, random_state=42)
clv_model.fit(X_train_r, y_train_r)
joblib.dump(clv_model, 'clv_model.pkl')

print("✅ Both Churn & CLV Machine Learning Models Trained and Saved Successfully!")