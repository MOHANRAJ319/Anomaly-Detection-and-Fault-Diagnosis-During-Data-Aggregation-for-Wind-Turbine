import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Set random seed for reproducibility
np.random.seed(42)

# Create time series data points with actual timestamps
n_points = 20000
start_date = datetime(2024, 11, 1)
timestamps = [start_date + timedelta(minutes=10*i) for i in range(n_points)]

# Generate baseline normal power values with daily patterns
power = np.zeros(n_points)
time_of_day = np.array([t.hour + t.minute/60 for t in timestamps])
daily_pattern = 50 * np.sin(2 * np.pi * time_of_day / 24) + 150  # Daily cycle
power = daily_pattern + np.random.normal(0, 20, n_points)

# Add wind speed and temperature features
# Modified wind speed and temperature generation with abnormal patterns
wind_speed = 15 + 5 * np.sin(2 * np.pi * time_of_day / 24) + np.random.normal(0, 2, n_points)
temperature = 20 + 10 * np.sin(2 * np.pi * time_of_day / 24) + np.random.normal(0, 2, n_points)

# Add abnormal wind patterns
abnormal_wind_indices = [2000, 5000, 8000, 12000, 16000]
for idx in abnormal_wind_indices:
    # Sudden wind gusts
    wind_speed[idx:idx+200] += np.random.normal(25, 5, 200)
    # Turbulent periods
    wind_speed[idx+200:idx+400] += np.sin(np.linspace(0, 10*np.pi, 200)) * 15
    # Dead calm periods
    wind_speed[idx+400:idx+600] = np.random.normal(2, 1, 200)

# Add abnormal temperature patterns
abnormal_temp_indices = [1500, 4500, 7500, 11000, 14000]
for idx in abnormal_temp_indices:
    # Heat waves
    temperature[idx:idx+300] += np.random.normal(15, 3, 300)
    # Rapid temperature drops
    temperature[idx+300:idx+500] -= np.linspace(0, 20, 200)
    # Freezing conditions
    temperature[idx+500:idx+700] = np.random.normal(-5, 2, 200)

# Ensure physical constraints
wind_speed = np.clip(wind_speed, 0, 50)  # Wind speed between 0 and 50 m/s
temperature = np.clip(temperature, -20, 45)  # Temperature between -20°C and 45°C

# Add some high-intensity normal operations (high wind conditions)
high_normal_indices = [1000, 7000, 13000]
for idx in high_normal_indices:
    power[idx:idx+300] += np.random.normal(200, 30, 300)
    wind_speed[idx:idx+300] += np.random.normal(10, 2, 300)

# Create distinct failure patterns
failure_indices = [3000, 9000, 15000]
for idx in failure_indices:
    # Sudden component failure
    power[idx:idx+500] += np.random.normal(500, 150, 500)
    # Gradual performance degradation
    decline = np.linspace(500, 200, 500)
    power[idx+500:idx+1000] += decline + np.random.normal(0, 30, 500)
    # Associated temperature increase during failures
    temperature[idx:idx+1000] += np.random.normal(15, 5, 1000)

# Create class labels (0 for normal, 1 for failure)
labels = np.zeros(n_points)
for idx in failure_indices:
    labels[idx:idx+1000] = 1

# Create DataFrame with all features
df = pd.DataFrame({
    'timestamp': timestamps,
    'power': power,
    'wind_speed': wind_speed,
    'temperature': temperature,
    'Class': labels
})

# Save to CSV
df.to_csv('D:\\reactjs\\anamoly detection\\class.csv', index=False)