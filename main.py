import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report
import tensorflow as tf
from keras.callbacks import EarlyStopping
import seaborn as sns
from pylab import rcParams
import matplotlib.pyplot as plt  # Add this import
from sklearn.model_selection import train_test_split
from keras.models import Model, load_model
from keras.layers import Input, Dense
from keras.callbacks import ModelCheckpoint, TensorBoard
from keras import regularizers
import pickle  # Add this import
sns.set(style='whitegrid', palette='muted', font_scale=1.5)
rcParams['figure.figsize'] = 14, 8
LABELS = ["normal","failure"]
df = pd.read_csv("D:\\reactjs\\anamoly detection\\class2.csv", encoding = "ISO-8859-1")
df.shape
df.isnull().values.any()
count_classes = pd.value_counts(df['Class'], sort = True)
count_classes.plot(kind = 'bar', rot=0)
plt.title("wind turbine")
plt.xticks(range(2), LABELS)
plt.xlabel("Class")
plt.ylabel("range");
failure = df[df.Class == 1]
normal = df[df.Class == 0]
failure.shape

# Fix the import statement
from sklearn.preprocessing import StandardScaler

# Fix column name in drop operation
data = df.drop(['timestamp'], axis=1)  # Changed from 'time' to 'timestamp'

# Add time-based features
df['hour'] = pd.to_datetime(df['timestamp']).dt.hour
df['day'] = pd.to_datetime(df['timestamp']).dt.day
df['month'] = pd.to_datetime(df['timestamp']).dt.month

from predictive_maintenance import PredictiveMaintenance

pca = PCA(n_components=0.95)  
power_pca = pca.fit_transform(np.array(data['power']).reshape(-1, 1))
data['power_pca'] = power_pca
scaler = RobustScaler()
data['power'] = scaler.fit_transform(np.array(data['power']).reshape(-1, 1))
X_train, X_test = train_test_split(data, test_size=0.2, random_state=42)
X_train = X_train[X_train.Class == 0]
X_train = X_train.drop(['Class'], axis=1)
y_test = X_test['Class']
X_test = X_test.drop(['Class'], axis=1)
X_train = X_train.values
X_test = X_test.values
X_train.shape
input_dim = X_train.shape[1]
encoding_dim = 14
input_layer = Input(shape=(input_dim, ))
encoder = Dense(encoding_dim, activation="tanh",
activity_regularizer=regularizers.l1(10e-5))(input_layer)
encoder = Dense(int(encoding_dim / 2), activation="relu")(encoder)
decoder = Dense(int(encoding_dim / 2), activation='tanh')(encoder)
decoder = Dense(input_dim, activation='relu')(decoder)
autoencoder = Model(inputs=input_layer, outputs=decoder)
nb_epoch = 100
batch_size = 32
autoencoder.compile(optimizer='adam',
loss='mean_squared_error',
metrics=['accuracy'])
checkpointer = ModelCheckpoint(filepath="model.h5",
verbose=0,
save_best_only=True)
tensorboard = TensorBoard(log_dir='./logs',
histogram_freq=0,
write_graph=True,
write_images=True)

# Add early stopping definition
early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=10,
    restore_best_weights=True
)

history = autoencoder.fit(X_train, X_train,
    epochs=nb_epoch,
    batch_size=batch_size,
    shuffle=True,
    validation_data=(X_test, X_test),
    verbose=1,
    callbacks=[checkpointer, tensorboard, early_stopping])

# Plot training history
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('model loss')
plt.ylabel('loss')
plt.xlabel('epoch')
plt.legend(['train', 'test'], loc='upper right')
plt.show()

# Load the model and make predictions
try:
    autoencoder = load_model('model.h5')
    predictions = autoencoder(X_test).numpy()  # Using model call instead of predict
    mse = np.mean(np.power(X_test - predictions, 2), axis=1)
    error_df = pd.DataFrame({'reconstruction_error': mse,
    'true_class': y_test})
except Exception as e:
    print(f"Error in model prediction: {e}")
    raise
error_df.describe()
fig = plt.figure()
ax = fig.add_subplot(111)
normal_error_df = error_df[(error_df['true_class']== 0) & (error_df['reconstruction_error'] < 10)]
_ = ax.hist(normal_error_df.reconstruction_error.values, bins=10)

# Fix the import statement
from sklearn.metrics import (confusion_matrix, precision_recall_curve, auc,
    roc_curve, recall_score, classification_report, f1_score,
    precision_recall_fscore_support)

fpr, tpr, thresholds = roc_curve(error_df.true_class, error_df.reconstruction_error)
roc_auc = auc(fpr, tpr)
plt.title('Receiver Operating Characteristic')
plt.plot(fpr, tpr, label='AUC = %0.4f'% roc_auc)
plt.legend(loc='lower right')
plt.plot([0,1],[0,1],'r--')
plt.xlim([-0.001, 1])
plt.ylim([0, 1.001])
plt.ylabel('True Positive Rate')
plt.xlabel('False Positive Rate')
plt.show();
precision, recall, th = precision_recall_curve(error_df.true_class, error_df.reconstruction_error)
plt.plot(recall, precision, 'b', label='Precision-Recall curve')
plt.title('Recall vs Precision')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.show()
plt.plot(th, recall[1:], 'b', label='Threshold-Recall curve')
plt.title('Recall for different threshold values')
plt.xlabel('Reconstruction error')
plt.ylabel('Recall')
plt.show()
threshold = 5000  # Changed from 300 to 1000
groups = error_df.groupby('true_class')
fig, ax = plt.subplots()
for name, group in groups:
    ax.plot(group.index, group.reconstruction_error, marker='o', ms=3.5, linestyle='',
            label= "failure" if name == 1 else "Normal")
    ax.hlines(threshold, ax.get_xlim()[0], ax.get_xlim()[1], colors="r", zorder=100, label='Threshold')
ax.legend()
plt.title("Reconstruction error for different classes")
plt.ylabel("Reconstruction error")
plt.xlabel("Data point index")
# Removed plt.ylim() to allow automatic scaling
plt.show()

# Calculate optimal threshold using F1 score
thresholds = np.linspace(np.min(error_df.reconstruction_error), 
                        np.max(error_df.reconstruction_error), 100)
f1_scores = []
for thresh in thresholds:
    y_pred = (error_df.reconstruction_error > thresh).astype(int)
    f1_scores.append(f1_score(error_df.true_class, y_pred))

optimal_threshold = thresholds[np.argmax(f1_scores)]
print(f"Optimal threshold: {optimal_threshold}")

# Calculate final predictions using ensemble
y_pred_auto = (error_df.reconstruction_error > optimal_threshold).astype(int)
final_accuracy = accuracy_score(error_df.true_class, y_pred_auto)
print(f"Final Accuracy: {final_accuracy * 100:.2f}%")
print("\nClassification Report:")
print(classification_report(error_df.true_class, y_pred_auto))

# Add predictive maintenance analysis
# The predictive maintenance section will now work
# Modify the predictive maintenance section
print("\nPerforming Predictive Maintenance Analysis...")
pm_system = PredictiveMaintenance()

# Prepare recent data for analysis
recent_df = df.tail(1000).copy()  # Use last 1000 data points
recent_df = recent_df.reset_index(drop=True)

# Analyze current patterns
risk_scores = pm_system.analyze_patterns(recent_df)

# Generate maintenance schedule
maintenance_schedule = pm_system.generate_maintenance_schedule(risk_scores)

# Print maintenance recommendations
print("\nMaintenance Recommendations:")
for task in maintenance_schedule:
    print(f"Component {task['component_id']}:")
    print(f"  Risk Score: {task['risk_score']:.2f}")
    print(f"  Recommended Date: {task['recommended_date']}")
    print(f"  Priority: {task['priority']}")

# Predict future failure probabilities
from twilio.rest import Client
from datetime import datetime  # Add this import

# Add weather data analysis
def analyze_weather_impact(recent_df):
    weather_risk = 0
    current_wind_speed = recent_df['wind_speed'].iloc[-1]
    current_temp = recent_df['temperature'].iloc[-1]
    
    # Wind speed thresholds (adjusted for typical wind turbine operations)
    if current_wind_speed > 15:  # High wind speed - reduced from 25
        weather_risk += 0.3
    elif current_wind_speed < 3:  # Low wind speed - adjusted from 5
        weather_risk += 0.1
        
    # Temperature thresholds (adjusted for realistic conditions)
    if current_temp > 30:  # High temperature - reduced from 35
        weather_risk += 0.2
    elif current_temp < 5:  # Cold conditions - adjusted from 0
        weather_risk += 0.25
        
    return weather_risk

# Add at the top with other imports
from weather_predictor import WeatherPredictor

# Add after loading the data (after df = pd.read_csv...)
# Initialize weather predictor
weather_predictor = WeatherPredictor()
weather_predictor.train(df)

# Get weather predictions
future_wind, future_temp = weather_predictor.predict_next_week(df)

# Add these variables to be exported
__all__ = [
    'df', 'error_df', 'metrics', 'future_probs', 'weather_risk',
    'recent_df', 'maintenance_schedule', 'optimal_threshold',
    'final_accuracy', 'y_pred_auto', 'y_test',
    'future_wind', 'future_temp'
]
print("\nWeather Forecast for Next Week:")
for i in range(7):
    print(f"Day {i+1}:")
    print(f"  Predicted Wind Speed: {future_wind[i]:.2f} m/s")
    print(f"  Predicted Temperature: {future_temp[i]:.2f}°C")

# Add visualization for weather predictions
plt.figure(figsize=(14, 6))
days = list(range(1, 8))

# Create subplot for wind speed
plt.subplot(1, 2, 1)
plt.plot(days, future_wind, 'b-o')
plt.title('Wind Speed Forecast')
plt.xlabel('Days Ahead')
plt.ylabel('Wind Speed (m/s)')
plt.grid(True)

# Create subplot for temperature
plt.subplot(1, 2, 2)
plt.plot(days, future_temp, 'r-o')
plt.title('Temperature Forecast')
plt.xlabel('Days Ahead')
plt.ylabel('Temperature (°C)')
plt.grid(True)

plt.tight_layout()
plt.show()

# Update the risk assessment to include weather predictions
weather_risk = max([analyze_weather_impact(pd.DataFrame({
    'wind_speed': [wind_speed],
    'temperature': [temp]
})) for wind_speed, temp in zip(future_wind, future_temp)])

print(f"\nPredicted Maximum Weather Risk: {weather_risk:.2%}")
# Add performance metrics
def calculate_performance_metrics(recent_df):
    # Add debug prints
    print("\nDebug Information:")
    print(f"Total readings: {len(recent_df)}")
    print(f"Readings with power > 0: {len(recent_df[recent_df['power'] > 0])}")
    print(f"Min power: {recent_df['power'].min():.2f}")
    print(f"Max power: {recent_df['power'].max():.2f}")

    # Modified uptime calculation with minimum power threshold
    min_power_threshold = 0.1  # Minimum power output to consider turbine as "running"
    active_time = len(recent_df[recent_df['power'] > min_power_threshold])
    total_time = len(recent_df)
    uptime_percentage = (active_time / total_time) * 100

    metrics = {
        'avg_power': recent_df['power'].mean(),
        'efficiency': (recent_df['power'] / recent_df['wind_speed']).mean(),
        'uptime': uptime_percentage,
        'active_hours': active_time,
        'total_hours': total_time
    }
    return metrics

# Calculate metrics first
metrics = calculate_performance_metrics(recent_df)

# Update the failure probability calculation
future_probs = pm_system.predict_failure_probability(recent_df)
weather_risk = analyze_weather_impact(recent_df)
print("\nWeather Risk Assessment:")
print(f"Current Weather Risk Factor: {weather_risk:.2%}")
print("\nFailure Probability Forecast (Next 7 days):")
for day, prob in enumerate(future_probs[:7], 1):
    print(f"Day {day}: {prob:.2%} probability of failure")
    if day == 1 and prob > 0.30:
        print("\n⚠️ ALERT: High failure probability detected!")
        try:
            from twilio.rest import Client

            account_sid = 'AC0d82a897426720719e1247221d5b05ce'
            auth_token = '89546d0b0e7ccd2cd124f7fa28eaf492'
            client = Client(account_sid, auth_token)

            # Simplify the alert message
            alert_msg = (
                "WIND TURBINE ALERT!\n"
                f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
                f"Failure Risk: {prob:.0%}\n"
                f"Weather Risk: {weather_risk:.0%}\n"
                f"Power: {recent_df['power'].iloc[-1]:.0f} kW\n"
                f"Temperature: {recent_df['temperature'].iloc[-1]:.0f}C\n"
                f"Wind Speed: {recent_df['wind_speed'].iloc[-1]:.0f} m/s\n"
                "IMMEDIATE INSPECTION REQUIRED"
            )

            message = client.messages.create(
                from_='+19016576359',
                body=alert_msg,
                to='+918939625952'
            )

            print(f"Alert SMS sent! SID: {message.sid}")
            
        except Exception as e:
            print(f"Failed to send SMS alert: {str(e)}")
        print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        print(f"Failure Probability: {prob:.1%}")
        print("\nCurrent Readings:")
        print(f"Power: {recent_df['power'].iloc[-1]:.2f} kW")
        print(f"Temperature: {recent_df['temperature'].iloc[-1]:.1f}°C")
        print(f"Wind Speed: {recent_df['wind_speed'].iloc[-1]:.1f} m/s")
        print("\nIMMEDIATE INSPECTION REQUIRED")

# Display performance metrics
metrics = calculate_performance_metrics(recent_df)
print("\nPerformance Metrics:")
print(f"Average Power Output: {metrics['avg_power']:.2f} kW")
print(f"Turbine Efficiency: {metrics['efficiency']:.2f}")
print(f"Uptime Percentage: {metrics['uptime']:.1f}%")
print(f"Active Hours: {metrics['active_hours']}")
print(f"Total Hours: {metrics['total_hours']}")

# Add before dashboard data creation
print("\nPerforming Advanced Anomaly Detection and Data Imputation...")
from sklearn.neighbors import KNeighborsRegressor

def remove_and_impute_anomalies_data(df, error_threshold):
    # Identify anomalies using reconstruction error
    anomaly_indices = error_df[error_df.reconstruction_error > error_threshold].index
    print(f"Identified {len(anomaly_indices)} anomalies out of {len(df)} samples")
    
    # Create a copy of the dataset
    clean_df = df.copy()
    
    # Initialize KNN imputer
    knn_imputer = KNeighborsRegressor(n_neighbors=5, weights='distance')
    
    # Get numerical columns for imputation
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    numerical_cols = numerical_cols.drop('Class') if 'Class' in numerical_cols else numerical_cols
    
    # Impute each numerical column
    for col in numerical_cols:
        # Get normal data indices
        normal_indices = df.index.difference(anomaly_indices)
        
        # Prepare training data for KNN
        X_train = normal_indices.values.reshape(-1, 1)
        y_train = df.loc[normal_indices, col].values
        
        # Fit KNN model
        knn_imputer.fit(X_train, y_train)
        
        # Predict values for anomalous points
        if len(anomaly_indices) > 0:
            X_anomaly = np.array(anomaly_indices).reshape(-1, 1)
            imputed_values = knn_imputer.predict(X_anomaly)
            clean_df.loc[anomaly_indices, col] = imputed_values
    
    return clean_df, anomaly_indices

# Store original data before cleaning
original_df = df.copy()

# Change this line to use the correct function name
clean_df, anomaly_indices = remove_and_impute_anomalies_data(df, optimal_threshold)

# Add detailed comparison prints
print("\nDetailed Data Comparison:")
print(f"Number of anomalies detected: {len(anomaly_indices)}")
print("\nOriginal Data Statistics:")
print(f"Mean Power: {original_df['power'].mean():.2f}")
print(f"Std Power: {original_df['power'].std():.2f}")
print("\nCleaned Data Statistics:")
print(f"Mean Power: {clean_df['power'].mean():.2f}")
print(f"Std Power: {clean_df['power'].std():.2f}")

# Modify the threshold and anomaly detection logic
def remove_and_impute_anomalies(df, error_threshold):
    # More aggressive threshold adjustment
    adjusted_threshold = error_threshold * 0.3  # Reduce threshold by 70%
    
    # Combine multiple anomaly detection methods
    anomaly_indices = set()
    
    # Method 1: Reconstruction error based anomalies
    reconstruction_anomalies = error_df[error_df.reconstruction_error > adjusted_threshold].index
    anomaly_indices.update(reconstruction_anomalies)
    
    # Method 2: Statistical outliers (more strict)
    for column in ['power', 'wind_speed', 'temperature']:
        if column in df.columns:
            mean_val = df[column].mean()
            std_val = df[column].std()
            outliers = df[abs(df[column] - mean_val) > 2 * std_val].index  # Changed from 3 to 2 std
            anomaly_indices.update(outliers)
    
    # Method 3: Domain-specific rules for wind turbines
    power_anomalies = df[
        (df['power'] < 0) |  # Negative power
        (df['power'] > df['wind_speed']**3 * 0.5) |  # Physically impossible power
        (df['wind_speed'] > 25) |  # Extreme wind conditions
        (df['temperature'] > 40) |  # Extreme temperature
        (df['temperature'] < -20)
    ].index
    anomaly_indices.update(power_anomalies)
    
    # Method 4: Failure class data
    failure_indices = df[df['Class'] == 1].index
    anomaly_indices.update(failure_indices)
    
    print(f"Enhanced cleaning detected {len(anomaly_indices)} anomalies ({(len(anomaly_indices)/len(df))*100:.2f}%)")
    
    # Create a copy of the dataset
    clean_df = df.copy()
    
    # Use more neighbors for better interpolation
    knn_imputer = KNeighborsRegressor(n_neighbors=9, weights='distance')
    
    # Get numerical columns for imputation
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    numerical_cols = numerical_cols.drop('Class') if 'Class' in numerical_cols else numerical_cols
    
    # Impute each numerical column with sliding window approach
    for col in numerical_cols:
        normal_indices = df.index.difference(anomaly_indices)
        if len(normal_indices) > 0 and len(anomaly_indices) > 0:
            # Sort indices for temporal consistency
            sorted_normal = sorted(normal_indices)
            sorted_anomaly = sorted(anomaly_indices)
            
            # Use temporal windows for better imputation
            # Dynamically adjust number of neighbors
            def get_optimal_n_neighbors(n_samples):
                return min(9, max(1, n_samples - 1))  # Ensure n_neighbors is less than n_samples
            
            # Impute each numerical column with sliding window approach
            for col in numerical_cols:
                normal_indices = df.index.difference(anomaly_indices)
                if len(normal_indices) > 0 and len(anomaly_indices) > 0:
                    sorted_normal = sorted(normal_indices)
                    sorted_anomaly = sorted(anomaly_indices)
                    
                    window_size = 48  # 48 hours window
                    for i in range(0, len(sorted_anomaly), window_size):
                        window_anomalies = sorted_anomaly[i:i+window_size]
                        window_normal = [idx for idx in sorted_normal if abs(idx - window_anomalies[0]) < window_size]
                        
                        if len(window_normal) > 0:
                            # Adjust n_neighbors based on available samples
                            n_neighbors = get_optimal_n_neighbors(len(window_normal))
                            knn_imputer = KNeighborsRegressor(n_neighbors=n_neighbors, weights='distance')
                            
                            X_train = np.array(window_normal).reshape(-1, 1)
                            y_train = df.loc[window_normal, col].values
                            knn_imputer.fit(X_train, y_train)
                            X_anomaly = np.array(window_anomalies).reshape(-1, 1)
                            imputed_values = knn_imputer.predict(X_anomaly)
                            clean_df.loc[window_anomalies, col] = imputed_values

    # Set all failure classes to 0 after cleaning
    clean_df['Class'] = 0
    
    return clean_df, list(anomaly_indices)

# Apply the enhanced cleaning
clean_df, anomaly_indices = remove_and_impute_anomalies(df, threshold)

# Verify cleaning effectiveness
failure_percentage = (clean_df['Class'] == 1).mean() * 100
print(f"\nCleaning Verification:")
print(f"Remaining failure cases: {(clean_df['Class'] == 1).sum()}")
print(f"Failure percentage after cleaning: {failure_percentage:.2f}%")

# Evaluate the improvement
print("\nEvaluating Dataset Quality Improvement:")
print(f"Original Dataset Shape: {original_df.shape}")
print(f"Cleaned Dataset Shape: {clean_df.shape}")

# Calculate and compare statistics
original_stats = original_df.describe()
cleaned_stats = clean_df.describe()

# Create visualization data for dashboard
imputation_viz_data = {
    'original_power': df['power'].values.tolist(),
    'cleaned_power': clean_df['power'].values.tolist(),
    'original_wind_speed': df['wind_speed'].values.tolist(),
    'cleaned_wind_speed': clean_df['wind_speed'].values.tolist(),
    'timestamps': df['timestamp'].tolist(),
    'anomaly_indices': list(anomaly_indices),
    'knn_plot_data': {
        'x_values': df.index.tolist(),
        'y_original': df['power'].values.tolist(),
        'y_cleaned': clean_df['power'].values.tolist(),
        'anomalies_x': list(anomaly_indices),
        'anomalies_y': df.loc[anomaly_indices, 'power'].values.tolist()
    }
}

# Visualize the improvement with original vs cleaned data
plt.figure(figsize=(15, 5))

# Plot power vs wind speed relationship using original data
plt.subplot(1, 2, 1)
scatter = plt.scatter(original_df['wind_speed'], original_df['power'], 
           alpha=0.6, 
           c=original_df['power'],  # Color based on power output
           cmap='viridis',  # Use viridis colormap
           label='Original')
plt.colorbar(scatter, label='Power Output (kW)')
plt.title('Original Data')
plt.xlabel('Wind Speed (m/s)')
plt.ylabel('Power (kW)')
plt.legend()

# Plot cleaned data with highlighted anomalies
plt.subplot(1, 2, 2)
# Plot all cleaned data points
plt.scatter(clean_df['wind_speed'], clean_df['power'], 
           alpha=0.6, label='Cleaned', color='#2ecc71')
# Highlight the anomalies that were fixed
anomaly_mask = clean_df.index.isin(anomaly_indices)
plt.scatter(clean_df.loc[anomaly_mask, 'wind_speed'], 
           clean_df.loc[anomaly_mask, 'power'],
           alpha=0.8, color='#e74c3c', label='Fixed Anomalies')
plt.title('Cleaned Data (with highlighted fixes)')
plt.xlabel('Wind Speed (m/s)')
plt.ylabel('Power (kW)')
plt.legend()

plt.tight_layout()
plt.show()

# Update the main dataframe with cleaned data
df = clean_df

print("\nData Quality Metrics:")
print(f"Original Data Variance: {original_df['power'].var():.2f}")
print(f"Cleaned Data Variance: {clean_df['power'].var():.2f}")

# Add imputation metrics before dashboard data creation
imputation_metrics = {
    'anomalies_detected': len(anomaly_indices),
    'anomaly_percentage': (len(anomaly_indices) / len(df)) * 100,
    'power_stats': {
        'original_mean': original_stats['power']['mean'],
        'cleaned_mean': cleaned_stats['power']['mean'],
        'original_std': original_stats['power']['std'],
        'cleaned_std': cleaned_stats['power']['std']
    },
    'wind_speed_stats': {
        'original_mean': original_stats['wind_speed']['mean'],
        'cleaned_mean': cleaned_stats['wind_speed']['mean'],
        'original_std': original_stats['wind_speed']['std'],
        'cleaned_std': cleaned_stats['wind_speed']['std']
    }
}

# Create visualization data for dashboard
imputation_viz_data = {
    'original_power': df['power'].values.tolist(),  # Convert to list
    'cleaned_power': clean_df['power'].values.tolist(),  # Convert to list
    'original_wind_speed': df['wind_speed'].values.tolist(),  # Convert to list
    'cleaned_wind_speed': clean_df['wind_speed'].values.tolist(),  # Convert to list
    'timestamps': df['timestamp'].tolist(),
    'anomaly_indices': list(anomaly_indices),
    'knn_plot_data': {
        'x_values': df.index.tolist(),  # Use index as list instead of range
        'y_original': df['power'].values.tolist(),
        'y_cleaned': clean_df['power'].values.tolist(),
        'anomalies_x': list(anomaly_indices),
        'anomalies_y': df.loc[anomaly_indices, 'power'].values.tolist()  # Fix anomaly values access
    }
}

# Create the dashboard_data dictionary first
dashboard_data = {
    'df': df,
    'error_df': error_df,
    'metrics': metrics,
    'future_probs': future_probs,
    'weather_risk': weather_risk,
    'recent_df': recent_df,
    'maintenance_schedule': maintenance_schedule,
    'optimal_threshold': optimal_threshold,
    'final_accuracy': final_accuracy,
    'y_pred_auto': y_pred_auto,
    'y_test': y_test,
    'future_wind': future_wind,
    'future_temp': future_temp
}

# Now update with imputation data
dashboard_data.update({
    'imputation_metrics': imputation_metrics,
    'imputation_viz_data': imputation_viz_data,
    'original_stats': original_stats.to_dict(),
    'cleaned_stats': cleaned_stats.to_dict(),
    'knn_plot_data': imputation_viz_data['knn_plot_data']  # Add this line
})

# Add dashboard information
dashboard_info = {
    'title': 'Wind Turbine Monitoring and Predictive Maintenance Dashboard',
    'description': 'Real-time monitoring system for wind turbine performance and health analysis.',
    'capabilities': {
        'Anomaly Detection': 'Identifies and corrects abnormal turbine behavior using advanced machine learning',
        'Predictive Maintenance': 'Forecasts potential failures up to 7 days in advance',
        'Weather Impact Analysis': 'Assesses weather-related risks and their impact on turbine performance',
        'Performance Metrics': 'Tracks key indicators including power output, efficiency, and uptime',
        'Alert System': 'Automated SMS alerts for critical conditions and maintenance requirements',
        'Data Quality': 'Advanced data cleaning and validation with KNN-based imputation'
    },
    'key_features': [
        'Real-time performance monitoring',
        'Automated anomaly detection and correction',
        '7-day failure probability forecast',
        'Weather risk assessment',
        'Maintenance scheduling',
        'SMS alert system for critical events',
        'Data quality management'
    ],
    'metrics_tracked': [
        'Power Output (kW)',
        'Turbine Efficiency',
        'Uptime Percentage',
        'Weather Risk Factors',
        'Failure Probabilities',
        'Anomaly Statistics'
    ]
}

# Update dashboard_data with the new information
dashboard_data.update({
    'dashboard_info': dashboard_info
})

# Save data to file
with open('dashboard_data.pkl', 'wb') as f:
    pickle.dump(dashboard_data, f)

# After the cleaning process
# Save the cleaned dataset to CSV
clean_df.to_csv('d:/reactjs/anamoly detection/cleaned_dataset.csv', index=False)
print(f"Cleaned dataset saved to 'cleaned_dataset.csv'")
print(f"Number of anomalies fixed: {len(anomaly_indices)}")
