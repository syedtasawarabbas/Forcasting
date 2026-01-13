"""
Generate sample time-series data for testing the forecasting engine
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Set random seed for reproducibility
np.random.seed(42)

# Generate date range (1 year of daily data)
start_date = datetime(2023, 1, 1)
dates = pd.date_range(start=start_date, periods=365, freq='D')

# Generate synthetic sales data with trend, seasonality, and noise
trend = np.linspace(100, 200, 365)  # Upward trend
seasonality = 30 * np.sin(2 * np.pi * np.arange(365) / 7)  # Weekly seasonality
noise = np.random.normal(0, 10, 365)  # Random noise

sales = trend + seasonality + noise

# Ensure no negative values
sales = np.maximum(sales, 0)

# Create DataFrame
df = pd.DataFrame({
    'date': dates,
    'sales': sales.round(2)
})

# Add some missing values (5% of data)
missing_indices = np.random.choice(df.index, size=int(0.05 * len(df)), replace=False)
df.loc[missing_indices, 'sales'] = np.nan

# Save to CSV
df.to_csv('sample_sales_data.csv', index=False)

print(f"[OK] Generated sample dataset with {len(df)} rows")
print(f"[INFO] Date range: {df['date'].min()} to {df['date'].max()}")
print(f"[INFO] Sales range: {df['sales'].min():.2f} to {df['sales'].max():.2f}")
print(f"[INFO] Missing values: {df['sales'].isna().sum()}")
print(f"[SAVED] File: sample_sales_data.csv")
