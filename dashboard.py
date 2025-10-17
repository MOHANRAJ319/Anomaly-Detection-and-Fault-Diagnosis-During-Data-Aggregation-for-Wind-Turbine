import dash
from dash import dcc, html
from dash.dependencies import Input, Output
import plotly.graph_objs as go
import plotly.express as px
import pickle
import numpy as np  # Add this import

# Load data from pickle file
with open('dashboard_data.pkl', 'rb') as f:
    data = pickle.load(f)

# Initialize Dash app with suppress_callback_exceptions=True
app = dash.Dash(__name__, suppress_callback_exceptions=True)

# Extract all required variables
df = data['df']
error_df = data['error_df']
metrics = data['metrics']
future_probs = data['future_probs']
weather_risk = data['weather_risk']
recent_df = data['recent_df']
maintenance_schedule = data['maintenance_schedule']
optimal_threshold = data['optimal_threshold']
final_accuracy = data['final_accuracy']
y_pred_auto = data['y_pred_auto']
y_test = data['y_test']
future_wind = data['future_wind']
future_temp = data['future_temp']

# Define KNN analysis div before the layout
knn_analysis_div = html.Div([
    html.H3("KNN Imputation Analysis"),
    html.Div([
        html.Div([
            html.H4("Imputation Metrics"),
            html.P(f"🎯 Anomalies Detected: {data['imputation_metrics']['anomalies_detected']}"),
            html.P(f"📊 Anomaly Percentage: {data['imputation_metrics']['anomaly_percentage']:.2f}%"),
            html.P(f"📈 Power Mean Improvement: {data['imputation_metrics']['power_stats']['cleaned_mean'] - data['imputation_metrics']['power_stats']['original_mean']:.2f} kW"),
            html.P(f"⬆️ Wind Speed Mean Improvement: {data['imputation_metrics']['wind_speed_stats']['cleaned_mean'] - data['imputation_metrics']['wind_speed_stats']['original_mean']:.2f} m/s"),
        ], className='metric-card'),
    ], style={'display': 'flex', 'justifyContent': 'space-around', 'flexWrap': 'wrap'}),
    dcc.Graph(id='knn-imputation-plot')
], className='graph-container')

# Update the CSS styling section
app.index_string = '''
<!DOCTYPE html>
<html>
    <head>
        <title>Wind Turbine Monitoring Dashboard</title>
        <style>
            .metric-card {
                padding: 25px;
                margin: 15px;
                border-radius: 15px;
                box-shadow: 0 6px 12px rgba(0, 0, 0, 0.1);
                background-color: white;
                flex: 1;
                transition: transform 0.2s;
            }
            .metric-card:hover {
                transform: translateY(-5px);
            }
            .metric-card h4 {
                color: #2c3e50;
                margin-top: 0;
                margin-bottom: 15px;
                font-size: 1.2em;
            }
            .metric-card p {
                color: #34495e;
                margin: 8px 0;
                font-size: 1.1em;
            }
            body {
                background-color: #f8f9fa;
                margin: 0;
                padding: 30px;
                font-family: 'Segoe UI', Arial, sans-serif;
            }
            .dashboard-title {
                color: #2c3e50;
                margin-bottom: 30px;
                font-size: 2.5em;
                font-weight: 600;
            }
            .graph-container {
                background: white;
                padding: 20px;
                border-radius: 15px;
                margin-bottom: 25px;
                box-shadow: 0 4px 8px rgba(0, 0, 0, 0.05);
            }
            .graph-container h3 {
                color: #2c3e50;
                margin-top: 0;
                margin-bottom: 20px;
                font-size: 1.4em;
            }
            table {
                width: 100%;
                border-collapse: collapse;
                margin: 20px 0;
                background: white;
                border-radius: 10px;
                overflow: hidden;
                box-shadow: 0 4px 8px rgba(0, 0, 0, 0.05);
            }
            th, td {
                padding: 15px;
                text-align: left;
                border-bottom: 1px solid #eef2f7;
            }
            th {
                background-color: #f8f9fa;
                color: #2c3e50;
                font-weight: 600;
            }
            tr:hover {
                background-color: #f8f9fa;
            }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
'''

# Update the layout structure
app.layout = html.Div([
    html.H1("Wind Turbine Monitoring Dashboard", className='dashboard-title', style={'textAlign': 'center'}),
    
    # Key Metrics Cards with improved styling
    html.Div([
        html.Div([
            html.H4("Current Performance"),
            html.P(f"📊 Average Power: {metrics['avg_power']:.2f} kW"),
            html.P(f"⚡ Efficiency: {metrics['efficiency']:.2f}"),
            html.P(f"⏱️ Uptime: {metrics['uptime']:.1f}%"),
        ], className='metric-card'),
        
        html.Div([
            html.H4("Risk Assessment"),
            html.P(f"🌤️ Weather Risk: {weather_risk:.2%}"),
            html.P(f"📈 Model Accuracy: {final_accuracy:.2%}"),
            html.P(f"🎯 Optimal Threshold: {optimal_threshold:.2f}"),
        ], className='metric-card'),
    ], style={'display': 'flex', 'justifyContent': 'space-around', 'flexWrap': 'wrap'}),
    
    # Wrap each graph in a container
    html.Div([
        html.Div([
            html.H3("Power Generation Timeline"),
            dcc.Graph(id='power-timeline')
        ], className='graph-container'),
        
        html.Div([
            html.H3("Reconstruction Error Distribution"),
            dcc.Graph(id='reconstruction-error')
        ], className='graph-container'),
        
        html.Div([
            html.H3("Anomaly Detection Results"),
            dcc.Graph(id='anomaly-detection')
        ], className='graph-container'),
        
        html.Div([
            html.H3("7-Day Failure Probability Forecast"),
            dcc.Graph(id='failure-forecast')
        ], className='graph-container'),
    ]),
    
    # Weather section with improved layout
    html.Div([
        html.Div([
            html.H3("Current Weather Conditions"),
            html.Div([
                html.Div([
                    html.H4("Weather Metrics"),
                    html.P(f"🌬️ Wind Speed: {recent_df['wind_speed'].iloc[-1]:.1f} m/s"),
                    html.P(f"🌡️ Temperature: {recent_df['temperature'].iloc[-1]:.1f}°C"),
                ], className='metric-card'),
            ]),
            dcc.Graph(id='weather-impact')
        ], className='graph-container'),
        
        html.Div([
            html.H3("Weather Forecast"),
            dcc.Graph(id='weather-forecast')
        ], className='graph-container'),
    ]),
    
    # Maintenance section
    html.Div([
        html.H3("Maintenance Schedule"),
        html.Div(id='maintenance-table')
    ], className='graph-container'),
    
    # Add KNN analysis section here, after the metrics cards
    knn_analysis_div,
])

# Callbacks for each graph
@app.callback(
    Output('power-timeline', 'figure'),
    Input('power-timeline', 'id')
)
def update_power_timeline(id):
    try:
        # Ensure DataFrame is properly formatted
        if df is not None and not df.empty:
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=df['timestamp'],
                    y=df['power'],
                    mode='lines',
                    name='Power Output'
                )
            )
            
            fig.update_layout(
                title='Power Generation Over Time',
                xaxis_title='Time',
                yaxis_title='Power (kW)',
                template='plotly_white',
                height=400
            )
            return fig
        else:
            return go.Figure().add_annotation(
                text="No data available",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False
            )
    except Exception as e:
        return go.Figure().add_annotation(
            text=f"Error loading power data: {str(e)}",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False
        )

@app.callback(
    Output('reconstruction-error', 'figure'),
    Input('reconstruction-error', 'id')
)
def update_reconstruction_error(id):
    fig = px.histogram(error_df, x='reconstruction_error', color='true_class',
                      title='Reconstruction Error Distribution',
                      labels={'true_class': 'Class'})
    return fig

@app.callback(
    Output('anomaly-detection', 'figure'),
    Input('anomaly-detection', 'id')
)
def update_anomaly_detection(id):
    fig = px.scatter(error_df, x=error_df.index, y='reconstruction_error',
                    color='true_class', title='Anomaly Detection Results')
    fig.add_hline(y=optimal_threshold, line_dash="dash", line_color="red",
                  annotation_text="Threshold")
    return fig

@app.callback(
    Output('failure-forecast', 'figure'),
    Input('failure-forecast', 'id')
)
def update_failure_forecast(id):
    try:
        days = list(range(1, 8))
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=days,
                y=future_probs[:7],
                mode='lines+markers',
                name='Failure Probability',
                line=dict(color='red', width=2),
                marker=dict(size=8)
            )
        )
        
        fig.update_layout(
            title='7-Day Failure Probability Forecast',
            xaxis_title='Days Ahead',
            yaxis_title='Failure Probability',
            template='plotly_white',
            height=400,
            yaxis=dict(tickformat='.2%')
        )
        
        return fig
    except Exception as e:
        return go.Figure().add_annotation(
            text=f"Error loading forecast data: {str(e)}",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False
        )

@app.callback(
    Output('weather-impact', 'figure'),
    Input('weather-impact', 'id')
)
def update_weather_impact(id):
    try:
        if recent_df is None or recent_df.empty:
            raise ValueError("No weather data available")

        # Create scatter plot with weather data
        fig = go.Figure()
        
        # Add scatter plot for temperature vs wind speed
        fig.add_trace(
            go.Scatter(
                x=recent_df['wind_speed'].values,  # Explicitly convert to values
                y=recent_df['temperature'].values,  # Explicitly convert to values
                mode='markers',
                marker=dict(
                    size=10,  # Fixed size for better visibility
                    color=recent_df['power'].values,  # Color based on power output
                    colorscale='Viridis',  # Changed colorscale
                    showscale=True,
                    colorbar=dict(title="Power Output (kW)"),
                ),
                text=recent_df['power'].round(2),
                hovertemplate=(
                    'Wind Speed: %{x:.1f} m/s<br>' +
                    'Temperature: %{y:.1f}°C<br>' +
                    'Power: %{text} kW<extra></extra>'
                )
            )
        )
        
        # Update layout with better formatting
        fig.update_layout(
            title={
                'text': 'Weather Impact on Power Generation',
                'y':0.95,
                'x':0.5,
                'xanchor': 'center',
                'yanchor': 'top'
            },
            xaxis_title='Wind Speed (m/s)',
            yaxis_title='Temperature (°C)',
            showlegend=False,
            height=500,
            margin=dict(l=50, r=50, t=50, b=50),
            plot_bgcolor='white',
            paper_bgcolor='white',
        )
        
        # Add grid lines
        fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='LightGray')
        fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='LightGray')
        
        return fig
    except Exception as e:
        # Return an error message if something goes wrong
        return go.Figure().add_annotation(
            text=f"Error loading weather data: {str(e)}",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False
        )

@app.callback(
    Output('maintenance-table', 'children'),
    Input('maintenance-table', 'id')
)
def update_maintenance_table(id):
    return html.Table([
        html.Thead(
            html.Tr([
                html.Th("Component"),
                html.Th("Risk Score"),
                html.Th("Recommended Date"),
                html.Th("Priority")
            ])
        ),
        html.Tbody([
            html.Tr([
                html.Td(task['component_id']),
                html.Td(f"{task['risk_score']:.2f}"),
                html.Td(task['recommended_date']),
                html.Td(task['priority'])
            ]) for task in maintenance_schedule
        ])
    ])

# Add some CSS styling
app.index_string = '''
<!DOCTYPE html>
<html>
    <head>
        <title>Wind Turbine Monitoring Dashboard</title>
        <style>
            .metric-card {
                padding: 20px;
                margin: 10px;
                border-radius: 10px;
                box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
                background-color: white;
                flex: 1;
            }
            body {
                background-color: #f5f5f5;
                margin: 0;
                padding: 20px;
            }
            table {
                width: 100%;
                border-collapse: collapse;
                margin: 20px 0;
            }
            th, td {
                padding: 12px;
                text-align: left;
                border-bottom: 1px solid #ddd;
            }
            th {
                background-color: #f8f9fa;
            }
            .dashboard-section {
                background: white;
                padding: 25px;
                border-radius: 15px;
                margin-bottom: 30px;
                box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
            }
            .graph-container {
                background: #f8f9fa;
                padding: 20px;
                border-radius: 10px;
                margin-top: 20px;
            }
        </style>
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
'''

# Move this callback before if __name__ == '__main__':
@app.callback(
    Output('weather-forecast', 'figure'),
    Input('weather-forecast', 'id')
)
def update_weather_forecast(id):
    try:
        print("Future Wind Data:", future_wind)  # Debug print
        print("Future Temp Data:", future_temp)  # Debug print
        
        if future_wind is None or future_temp is None or len(future_wind) == 0 or len(future_temp) == 0:
            raise ValueError("Weather prediction data is empty or not available")
            
        days = list(range(1, 8))
        
        # Convert data to lists if they're numpy arrays
        future_wind_list = future_wind.tolist() if hasattr(future_wind, 'tolist') else future_wind
        future_temp_list = future_temp.tolist() if hasattr(future_temp, 'tolist') else future_temp
        
        fig = go.Figure()
        
        # Add wind speed prediction
        fig.add_trace(
            go.Scatter(
                x=days,
                y=future_wind_list[:7],  # Ensure we only take first 7 days
                mode='lines+markers',
                name='Wind Speed (m/s)',
                line=dict(color='#2196F3', width=3),
                marker=dict(size=10)
            )
        )
        
        # Add temperature prediction
        fig.add_trace(
            go.Scatter(
                x=days,
                y=future_temp_list[:7],  # Ensure we only take first 7 days
                mode='lines+markers',
                name='Temperature (°C)',
                line=dict(color='#F44336', width=3),
                marker=dict(size=10),
                yaxis='y2'
            )
        )
        
        fig.update_layout(
            title={
                'text': '7-Day Weather Forecast',
                'y': 0.95,
                'x': 0.5,
                'xanchor': 'center',
                'yanchor': 'top'
            },
            xaxis_title='Days Ahead',
            yaxis_title='Wind Speed (m/s)',
            yaxis2=dict(
                title='Temperature (°C)',
                overlaying='y',
                side='right',
                showgrid=False
            ),
            template='plotly_white',
            height=400,
            showlegend=True,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            ),
            plot_bgcolor='white',
            paper_bgcolor='white'
        )
        
        return fig
    except Exception as e:
        print(f"Weather forecast error: {str(e)}")  # Debug print
        return go.Figure().add_annotation(
            text=f"Error loading forecast data: {str(e)}",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False
        )

# Update the KNN analysis section with comparison plot
# After loading the data and before the app initialization, add this line
anomaly_indices = data['imputation_viz_data']['anomaly_indices']

@app.callback(
    Output('knn-imputation-plot', 'figure'),
    Input('knn-imputation-plot', 'id')
)
def update_knn_plot(id):
    try:
        fig = go.Figure()
        
        # Plot original data
        fig.add_trace(go.Scatter(
            x=df['timestamp'],
            y=data['imputation_viz_data']['original_power'],
            mode='lines',
            name='Original Power Output',
            line=dict(color='#3498db', width=1)
        ))
        
        # Plot cleaned data
        fig.add_trace(go.Scatter(
            x=df['timestamp'],
            y=data['imputation_viz_data']['cleaned_power'],
            mode='lines',
            name='Cleaned Power Output',
            line=dict(color='#2ecc71', width=1)
        ))
        
        # Highlight anomalies
        anomaly_timestamps = df.loc[anomaly_indices, 'timestamp']
        anomaly_powers = [data['imputation_viz_data']['original_power'][i] for i in anomaly_indices]
        
        fig.add_trace(go.Scatter(
            x=anomaly_timestamps,
            y=anomaly_powers,
            mode='markers',
            name='Detected Anomalies',
            marker=dict(color='#e74c3c', size=8, symbol='x')
        ))
        
        fig.update_layout(
            title='Power Output: Original vs Cleaned Data',
            xaxis_title='Time',
            yaxis_title='Power (kW)',
            template='plotly_white',
            height=500,
            showlegend=True,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            ),
            plot_bgcolor='white',
            paper_bgcolor='white'
        )
        
        # Add grid lines
        fig.update_xaxes(showgrid=True, gridwidth=1, gridcolor='LightGray')
        fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor='LightGray')
        
        return fig
    except Exception as e:
        print(f"Error in KNN plot: {str(e)}")
        return go.Figure().add_annotation(
            text=f"Error loading power data: {str(e)}",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False
        )

def run_dashboard():
    app.run(debug=True, use_reloader=False, port=8050)

if __name__ == '__main__':
    run_dashboard()
