# -*- coding: utf-8 -*-
"""
Comprehensive Data Analysis Script for Japan Market Data (Jan-Jul 2023)
Author: Noyb Fundamental
Date: 30/06/2025
Description: Loads, analyzes, and exports key statistics and visualizations for Japan.
"""

# =============================================================================
# 1. SETUP & DATA LOADING
# =============================================================================
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import statsmodels.api as sm

# Load data (ensure the CSV is in your working directory or provide full path)
data_path = 'extended_global_market_data_v3.csv'  # Update path if needed
df = pd.read_csv(data_path, parse_dates=['Date'])
df.set_index('Date', inplace=True)

# Filter for Japan data only
df_Japan = df[df['Country'] == 'Japan'].drop('Country', axis=1)

# =============================================================================
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# =============================================================================
# Generate summary statistics
summary_stats = df_Japan.describe()

# Save summary stats to CSV (in the same folder as the script)
output_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else os.getcwd()
summary_stats.to_csv(os.path.join(output_dir, 'Japan_summary_statistics.csv'), index=True)
print(f"Summary statistics saved to: {os.path.join(output_dir, 'Japan_summary_statistics.csv')}")

# =============================================================================
# 3. TIME-SERIES VISUALIZATIONS
# =============================================================================
# Plot key metrics
plt.figure(figsize=(14, 10))
plt.suptitle('Japan Economic Indicators (Jan-Jul 2023)', y=1.02)

# Stock Index (Nikkei 225 Proxy)
plt.subplot(3, 1, 1)
df_Japan['Stock Index'].plot(color='blue')
plt.title('Stock Index (Nikkei 225 Proxy)')
plt.grid(True)

# Inflation Rate
plt.subplot(3, 1, 2)
df_Japan['Inflation Rate'].plot(color='red')
plt.title('Inflation Rate (%)')
plt.grid(True)

# Unemployment Rate
plt.subplot(3, 1, 3)
df_Japan['Unemployment Rate'].plot(color='green')
plt.title('Unemployment Rate (%)')
plt.grid(True)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, 'japan_key_metrics_trends.png'), bbox_inches='tight')
plt.show()

# =============================================================================
# 4. CORRELATION ANALYSIS
# =============================================================================
# Correlation heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(df_Japan.corr(), annot=True, cmap='coolwarm', fmt=".2f", center=0)
plt.title('Japan: Correlation Matrix of Economic Indicators')
plt.savefig(os.path.join(output_dir, 'japan_correlation_heatmap.png'), bbox_inches='tight')
plt.show()

# =============================================================================
# 5. TIME-SERIES DECOMPOSITION (Stock Index)
# =============================================================================
# Decompose into trend, seasonality, and residuals
decomposition = seasonal_decompose(df_Japan['Stock Index'], model='additive', period=30)
decomposition.plot()
plt.suptitle('Japan Stock Index Decomposition (Additive Model)')
plt.savefig(os.path.join(output_dir, 'japan_stock_index_decomposition.png'), bbox_inches='tight')
plt.show()

# =============================================================================
# 6. AUTOCORRELATION ANALYSIS (ARIMA Prep)
# =============================================================================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
plot_acf(df_Japan['Stock Index'], lags=30, ax=ax1)
plot_pacf(df_Japan['Stock Index'], lags=15, ax=ax2)
plt.suptitle('Japan: Autocorrelation (ACF) and Partial Autocorrelation (PACF)')
plt.savefig(os.path.join(output_dir, 'japan_acf_pacf_plots.png'), bbox_inches='tight')
plt.show()

# =============================================================================
# 7. FORECASTING (ARIMA Example)
# =============================================================================
# Fit ARIMA model
model = sm.tsa.ARIMA(df_Japan['Stock Index'], order=(1, 1, 1))
results = model.fit()

# Forecast next 30 days
forecast = results.get_forecast(steps=30)
conf_int = forecast.conf_int()

# Plot forecast
plt.figure(figsize=(12, 6))
plt.plot(df_Japan['Stock Index'], label='Historical Data')
plt.plot(forecast.predicted_mean, label='30-Day Forecast', color='red')
plt.fill_between(conf_int.index, conf_int.iloc[:, 0], conf_int.iloc[:, 1], color='pink', alpha=0.3)
plt.title('Japan Stock Index Forecast (ARIMA Model)')
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(output_dir, 'japan_stock_index_forecast.png'), bbox_inches='tight')
plt.show()

# =============================================================================
# 8. EXPORT FINAL RESULTS
# =============================================================================
# Save processed data with all calculations
df_Japan.to_csv(os.path.join(output_dir, 'Japan_processed_data.csv'), index=True)
print(f"All analysis completed. Results saved to: {output_dir}")