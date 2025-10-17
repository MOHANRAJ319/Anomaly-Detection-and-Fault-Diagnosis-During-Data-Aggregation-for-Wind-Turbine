import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from datetime import datetime, timedelta
import joblib
from sklearn.preprocessing import StandardScaler

class PredictiveMaintenance:
    def __init__(self):
        self.failure_patterns = {
            'high_vibration': {'threshold': 0.8, 'weight': 0.3},
            'power_fluctuation': {'threshold': 0.7, 'weight': 0.3},
            'temperature_anomaly': {'threshold': 0.75, 'weight': 0.2},
            'speed_irregularity': {'threshold': 0.65, 'weight': 0.2}
        }
        self.components = {
            1: "Main Rotor System",
            2: "Gearbox",
            3: "Generator",
            4: "Cooling System",
            5: "Brake System",
            6: "Yaw System",
            7: "Control System",
            8: "Tower Structure",
            9: "Power Electronics",
            10: "Hydraulic System"
        }
        self.forecast_model = RandomForestRegressor(n_estimators=100)

    def check_power_fluctuation(self, power_value):
        try:
            # Check for abnormal power fluctuations
            if abs(power_value) > self.failure_patterns['power_fluctuation']['threshold']:
                return 1.0
            return power_value / self.failure_patterns['power_fluctuation']['threshold']
        except:
            return 0.0

    def check_temperature(self, temp_value):
        try:
            # Check for temperature anomalies
            if abs(temp_value) > self.failure_patterns['temperature_anomaly']['threshold']:
                return 1.0
            return temp_value / self.failure_patterns['temperature_anomaly']['threshold']
        except:
            return 0.0

    def prepare_features(self, data):
        try:
            # Prepare features using all relevant columns
            features = data[['power', 'wind_speed', 'temperature', 'Class']].copy()
            
            # Calculate rolling statistics for all numerical features
            for col in ['power', 'wind_speed', 'temperature']:
                features[f'{col}_mean'] = features[col].rolling(window=24).mean()
                features[f'{col}_std'] = features[col].rolling(window=24).std()
                features[f'{col}_max'] = features[col].rolling(window=24).max()
            
            # Add time-based features
            features['hour'] = pd.to_datetime(data['timestamp']).dt.hour
            features['day'] = pd.to_datetime(data['timestamp']).dt.day
            
            # Fill missing values from rolling calculations
            features = features.bfill()
            return features
        except:
            return pd.DataFrame()

    def analyze_patterns(self, data):
        # Prepare features first to get rolling statistics
        features = self.prepare_features(data)
        
        risk_scores = []
        # Use timestamp to analyze patterns over time
        for index, row in features.iterrows():
            score = self.calculate_risk_score(row)
            risk_scores.append(score)
        return np.array(risk_scores)

    def calculate_risk_score(self, measurements):
        total_score = 0
        weights = {
            'power_fluctuation': 0.3,
            'temperature_anomaly': 0.3,
            'wind_speed_anomaly': 0.4
        }
        
        try:
            # Check power fluctuations with historical context
            power_score = self.check_power_fluctuation(measurements['power'])
            if 'power_mean' in measurements:
                power_score = max(power_score, 
                    abs(measurements['power'] - measurements['power_mean']) / measurements['power_std'])
            
            # Check temperature anomalies
            temp_score = self.check_temperature(measurements['temperature'])
            if 'temperature_mean' in measurements:
                temp_score = max(temp_score, 
                    abs(measurements['temperature'] - measurements['temperature_mean']) / measurements['temperature_std'])
            
            # Check wind speed anomalies
            wind_score = abs(measurements['wind_speed'] - measurements.get('wind_speed_mean', 0))
            if 'wind_speed_std' in measurements:
                wind_score /= measurements['wind_speed_std']
            else:
                wind_score /= 10  # Fallback normalization
            
            # Calculate weighted score
            total_score = (power_score * weights['power_fluctuation'] +
                          temp_score * weights['temperature_anomaly'] +
                          wind_score * weights['wind_speed_anomaly'])
            
        except Exception as e:
            print(f"Error calculating risk score: {e}")
            return 0.5  # Return moderate risk on error
            
        return min(1.0, total_score)  # Normalize score between 0 and 1

    def predict_failure_probability(self, df):
        # Get the last 1000 data points for prediction
        recent_data = df.tail(1000)
        
        # Calculate baseline metrics
        power_mean = recent_data['power'].mean()
        power_std = recent_data['power'].std()
        temp_mean = recent_data['temperature'].mean()
        wind_mean = recent_data['wind_speed'].mean()
        
        # Calculate current deviations
        power_deviation = abs(recent_data['power'].iloc[-1] - power_mean) / (power_std + 1e-10)
        temp_deviation = abs(recent_data['temperature'].iloc[-1] - temp_mean)
        wind_deviation = abs(recent_data['wind_speed'].iloc[-1] - wind_mean)
        
        # Calculate probabilities for next 7 days
        probabilities = []
        
        for i in range(7):
            # Base probability from current conditions
            base_prob = (power_deviation * 0.4 + 
                        temp_deviation * 0.3 + 
                        wind_deviation * 0.3) / 10
            
            # Add time factor (increasing probability with days)
            time_factor = i * 0.05
            
            # Add historical failure impact
            recent_failures = recent_data['Class'].sum() / len(recent_data)
            failure_factor = recent_failures * 0.3
            
            # Calculate final probability
            final_prob = min(0.95, base_prob + time_factor + failure_factor)
            
            # Ensure minimum probability is not zero
            final_prob = max(0.01, final_prob)
            
            probabilities.append(final_prob)
        
        return probabilities

    def _determine_priority(self, risk_score):
        if risk_score >= 0.8:
            return "High"
        elif risk_score >= 0.5:
            return "Medium"
        else:
            return "Low"

    def _calculate_maintenance_date(self, risk_score):
        # Calculate days until maintenance based on risk score
        if risk_score >= 0.8:
            days_until_maintenance = 1  # Immediate maintenance needed
        elif risk_score >= 0.5:
            days_until_maintenance = 7  # Within a week
        else:
            days_until_maintenance = 30  # Regular maintenance schedule

        # Calculate the recommended date
        recommended_date = datetime.now() + timedelta(days=days_until_maintenance)
        return recommended_date.strftime("%Y-%m-%d")

    def generate_maintenance_schedule(self, risk_scores):
        maintenance_tasks = []
        for i, risk in enumerate(risk_scores, start=1):
            if i > len(self.components):
                break
            task = {
                'component_id': f"{self.components[i]} (Component {i:02d})",
                'risk_score': risk,
                'recommended_date': self._calculate_maintenance_date(risk),
                'priority': self._determine_priority(risk)
            }
            maintenance_tasks.append(task)
        
        return sorted(maintenance_tasks, key=lambda x: x['risk_score'], reverse=True)

    def save_model(self, path="D:\\reactjs\\anamoly detection\\maintenance_model.joblib"):
        joblib.dump(self.forecast_model, path)

    def load_model(self, path="D:\\reactjs\\anamoly detection\\maintenance_model.joblib"):
        self.forecast_model = joblib.load(path)