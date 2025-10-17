import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from datetime import datetime, timedelta

class WeatherPredictor:
    def __init__(self):
        self.wind_model = RandomForestRegressor(n_estimators=100)
        self.temp_model = RandomForestRegressor(n_estimators=100)
        
    def prepare_features(self, df):
        if not isinstance(df, pd.DataFrame):
            df = pd.DataFrame(df)
            
        df['hour'] = pd.to_datetime(df['timestamp']).dt.hour
        df['day'] = pd.to_datetime(df['timestamp']).dt.day
        df['month'] = pd.to_datetime(df['timestamp']).dt.month
        return df[['hour', 'day', 'month']]
        
    def train(self, historical_data):
        X = self.prepare_features(historical_data)
        self.wind_model.fit(X, historical_data['wind_speed'])
        self.temp_model.fit(X, historical_data['temperature'])
        
    def predict_next_week(self, current_data):
        future_dates = []
        current_date = datetime.now()
        for i in range(7):
            future_date = current_date + timedelta(days=i)
            future_dates.append({
                'hour': future_date.hour,
                'day': future_date.day,
                'month': future_date.month
            })
        X_future = pd.DataFrame(future_dates)
        
        wind_predictions = self.wind_model.predict(X_future)
        temp_predictions = self.temp_model.predict(X_future)
        
        return wind_predictions, temp_predictions