import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt
from uuid import uuid4

# Load the Excel file
file_path = r'E:\US Research\QQQ Party.xlsx'
df = pd.read_excel(file_path, index_col='Date', parse_dates=True)

# List of target columns to backfill
targets = ['YQQQ', 'SQQQ', 'QYLD', 'TQQQ']

# Dictionary to store regression models
models = {}

# Debug: Print initial missing values count for each target
print("Initial missing values:")
for target in targets:
    missing_count = df[target].isna().sum()
    print(f"  {target}: {missing_count}")

# Fit linear regression models for each target using QQQ as predictor
for target in targets:
    # Filter rows with non-missing values for regression
    data_complete = df.dropna(subset=['QQQ', target])
    print(f"Non-missing data points for {target} regression: {len(data_complete)}")
    
    # Prepare data for regression
    X_train = data_complete['QQQ']
    y_train = data_complete[target]
    X_train = sm.add_constant(X_train)  # Add intercept term
    
    # Fit linear regression model
    model = sm.OLS(y_train, X_train).fit()
    models[target] = model
    
    # Debug: Print regression summary
    print(f"\nRegression summary for {target}:")
    print(model.summary())
    
    # Backfill missing values for the target
    missing_data = df[df[target].isna() & df['QQQ'].notna()]
    if not missing_data.empty:
        X_missing = sm.add_constant(missing_data['QQQ'], has_constant='add')
        predicted_values = model.predict(X_missing)
        df.loc[missing_data.index, target] = predicted_values
        print(f"Backfilled {len(predicted_values)} missing {target} values")
    else:
        print(f"No missing {target} values found with corresponding QQQ.")

# Verify no remaining missing values
print("\nRemaining missing values after backfilling:")
for target in targets:
    remaining_missing = df[target].isna().sum()
    print(f"  {target}: {remaining_missing}")

# Verify predictions for May 27, 2025
date_of_interest = '2025-05-27'
if date_of_interest in df.index:
    X_predict = pd.DataFrame({'QQQ': [df.loc[date_of_interest, 'QQQ']]},
                             index=[pd.to_datetime(date_of_interest)])
    X_predict = sm.add_constant(X_predict, has_constant='add')
    print(f"\nValues for {date_of_interest}:")
    for target in targets:
        predicted_value = models[target].predict(X_predict)[0]
        actual_value = df.loc[date_of_interest, target]
        print(f"  {target} - Predicted: {predicted_value:.2f}, Actual: {actual_value:.2f}")
else:
    print(f"Date {date_of_interest} not found in dataset.")

# Export the DataFrame with backfilled values to Excel
output_file = f'QQQ_Party_backfilled_{uuid4()}.xlsx'
df.to_excel(output_file, index=True)
print(f"\nBackfilled data exported to {output_file}")

# Plot regression lines and data points for each target
plt.figure(figsize=(12, 8))
colors = {'YQQQ': 'blue', 'SQQQ': 'orange', 'QYLD': 'green', 'TQQQ': 'purple'}
X_range = np.linspace(df['QQQ'].min(), df['QQQ'].max(), 100)
X_range = sm.add_constant(X_range)

for target in targets:
    # Scatter historical data
    data_complete = df.dropna(subset=['QQQ', target], how='any')
    plt.scatter(data_complete['QQQ'], data_complete[target], 
                label=f'{target} Historical', color=colors[target], alpha=0.5)
    
    # Scatter backfilled data
    missing_data = df[df[target].isna() & df['QQQ'].notna()]
    if not missing_data.empty:
        plt.scatter(missing_data['QQQ'], df.loc[missing_data.index, target], 
                    label=f'{target} Backfilled', color=colors[target], alpha=0.5, marker='x')
    
    # Plot regression line
    y_pred = models[target].predict(X_range)
    plt.plot(X_range[:, 1], y_pred, color=colors[target], linestyle='--', 
             label=f'{target} Regression Line')
    
    # Plot predicted and actual values for May 27, 2025
    if date_of_interest in df.index:
        X_predict = pd.DataFrame({'QQQ': [df.loc[date_of_interest, 'QQQ']]},
                                 index=[pd.to_datetime(date_of_interest)])
        X_predict = sm.add_constant(X_predict, has_constant='add')
        predicted_value = models[target].predict(X_predict)[0]
        plt.scatter([df.loc[date_of_interest, 'QQQ']], [predicted_value], 
                    color=colors[target], marker='*', s=150, 
                    label=f'{target} Predicted ({date_of_interest})')

plt.xlabel('QQQ Price')
plt.ylabel('Target Prices')
plt.title('Linear Regression: QQQ vs YQQQ, SQQQ, QYLD, TQQQ with Backfilled Values')
plt.legend()
plt.grid(True)
plt.savefig('regression_backfill_plot.png')
plt.close()
print("Regression plot saved as regression_backfill_plot.png")