# Streamlit Real-Time Monitoring with LSTM and RL Integration

import streamlit as st
import tensorflow as tf
import numpy as np
import plotly.graph_objects as go
import time
from stable_baselines3 import DQN
import pandas as pd
from io import BytesIO

# Load models
try:
    lstm_model = tf.keras.models.load_model('predictive_maintenance_lstm.h5')
except Exception as e:
    st.error(f"❌ Failed to load LSTM model: {e}")
    lstm_model = None

rl_model = DQN.load("rl_maintenance_agent")

st.title("🔍 Real-Time Predictive Maintenance with LSTM & RL")

# Initialize anomaly counters and RL action count
for key in ['temp_anomalies', 'pressure_anomalies', 'flow_anomalies']:
    if key not in st.session_state:
        st.session_state[key] = 0

if 'rl_action_count' not in st.session_state:
    st.session_state['rl_action_count'] = 0  # Counter for RL actions

if 'failure_notification_shown' not in st.session_state:
    st.session_state['failure_notification_shown'] = False  # Flag for failure notification

# Initialize anomaly positions
for key in ['temp_anomaly_points', 'pressure_anomaly_points', 'flow_anomaly_points']:
    if key not in st.session_state:
        st.session_state[key] = []

# Display total anomalies
st.markdown(f"### 🔢 Total Anomalies Detected")
for key, name in zip(['temp_anomalies', 'pressure_anomalies', 'flow_anomalies'], ['🔥 Temperature', '⚠️ Pressure', '💧 Flow Rate']):
    st.markdown(f"- {name}: {st.session_state[key]}")

TEMP_LIMIT, PRESSURE_LIMIT, FLOW_LIMIT = 70, 150, 60
sequence_length = 30
WINDOW_SIZE = 100

# Initialize session state
for key in ['running', 'time_steps', 'temp_series', 'pressure_series', 'flow_series']:
    if key not in st.session_state:
        st.session_state[key] = [] if 'series' in key or 'time_steps' in key else False

if st.button('Start Monitoring'):
    st.session_state.running = True
if st.button('Stop Monitoring'):
    st.session_state.running = False
    records = []
    for key, name, series, anomaly_points in [
        ('temp_anomaly_points', 'Temperature', st.session_state.temp_series, st.session_state.temp_anomaly_points),
        ('pressure_anomaly_points', 'Pressure', st.session_state.pressure_series, st.session_state.pressure_anomaly_points),
        ('flow_anomaly_points', 'Flow Rate', st.session_state.flow_series, st.session_state.flow_anomaly_points)
    ]:
        for t, value in anomaly_points:
            records.append({'Time Step': t, 'Parameter': name, 'Value': value})
    df = pd.DataFrame(records)
    output = BytesIO()
    with pd.ExcelWriter(output, engine='xlsxwriter') as writer:
        df.to_excel(writer, index=False, sheet_name='Anomalies')
    output.seek(0)
    st.download_button("📥 Download Anomaly Report", data=output, file_name="anomaly_report.xlsx", mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
if st.button('Reset Data'):
    for key in ['time_steps', 'temp_series', 'pressure_series', 'flow_series', 
                'temp_anomalies', 'pressure_anomalies', 'flow_anomalies', 
                'temp_anomaly_points', 'pressure_anomaly_points', 'flow_anomaly_points']:
        st.session_state[key] = [] if 'series' in key or 'time_steps' in key or 'points' in key else 0
    st.session_state['rl_action_count'] = 0
    st.session_state['failure_notification_shown'] = False  # Reset the failure notification flag

col1, col2, col3 = st.columns(3)
with col1:
    temp_alert = st.empty()
    temp_chart = st.empty()
with col2:
    pressure_alert = st.empty()
    pressure_chart = st.empty()
with col3:
    flow_alert = st.empty()
    flow_chart = st.empty()

if st.session_state.running:
    recent_data = []
    for t in range(1, 501):
        temp = 50 + np.random.normal(0, 5)
        pressure = 100 + np.random.normal(0, 10)
        flow = 30 + np.random.normal(0, 3)

        state = np.array([temp, pressure, flow], dtype=np.float32).reshape(1, -1)
        action, _ = rl_model.predict(state)
        if action == 1:
            temp -= 5
        elif action == 2:
            pressure -= 10
        elif action == 3:
            flow -= 3

        recent_data.append([temp, pressure, flow])
        if len(recent_data) > sequence_length:
            recent_data.pop(0)

        st.session_state.time_steps.append(t)
        st.session_state.temp_series.append(temp)
        st.session_state.pressure_series.append(pressure)
        st.session_state.flow_series.append(flow)

        if len(recent_data) == sequence_length:
            sample = np.array(recent_data).reshape((1, sequence_length, 3))
            prediction = lstm_model.predict(sample)[0][0]
            if prediction > 0.5:
                st.error(f"⚠️ High Degradation Risk Detected at step {t} ({prediction:.2f})")

        for value, limit, key, alert, label, color, anomaly_points in [
            (temp, TEMP_LIMIT, 'temp_anomalies', temp_alert, '🔥 High Temperature', 'red', 'temp_anomaly_points'),
            (pressure, PRESSURE_LIMIT, 'pressure_anomalies', pressure_alert, '⚠️ High Pressure', 'blue', 'pressure_anomaly_points'),
            (flow, FLOW_LIMIT, 'flow_anomalies', flow_alert, '💧 High Flow Rate', 'green', 'flow_anomaly_points')
        ]:
            if value > limit:
                st.session_state[key] += 1
                st.session_state[anomaly_points].append((t, value))
                alert.warning(f"{label} at step {t}: {value:.2f} (Total: {st.session_state[key]})")
            else:
                alert.empty()

        for series, chart, name, color, anomaly_points in [
            (st.session_state.temp_series, temp_chart, "Temperature", 'red', 'temp_anomaly_points'),
            (st.session_state.pressure_series, pressure_chart, "Pressure", 'blue', 'pressure_anomaly_points'),
            (st.session_state.flow_series, flow_chart, "Flow Rate", 'green', 'flow_anomaly_points')
        ]:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=st.session_state.time_steps[-WINDOW_SIZE:], y=series[-WINDOW_SIZE:], mode='lines', name=name, line=dict(color=color)))
            if st.session_state[anomaly_points]:
                times, values = zip(*st.session_state[anomaly_points])
                fig.add_trace(go.Scatter(x=times, y=values, mode='markers', name=f"{name} Anomalies", marker=dict(color='black', size=8)))
            fig.update_layout(title=f"{name} Over Time", xaxis_title="Time Steps", yaxis_title=name)
            chart.plotly_chart(fig, use_container_width=True)
            if name == "Temperature" and action == 1:
                st.info(f"🤖 RL Action: Decreased Temperature to mitigate anomaly.")
                st.session_state['rl_action_count'] += 1
            elif name == "Pressure" and action == 2:
                st.info(f"🤖 RL Action: Decreased Pressure to mitigate anomaly.")
                st.session_state['rl_action_count'] += 1
            elif name == "Flow Rate" and action == 3:
                st.info(f"🤖 RL Action: Decreased Flow Rate to mitigate anomaly.")
                st.session_state['rl_action_count'] += 1

        # Check if RL action count exceeds the threshold and display "System Failure" only once
        if st.session_state['rl_action_count'] > 5 and not st.session_state['failure_notification_shown']:
            st.error("❌ System Failure: RL actions occurred more than 5 times!")
            st.session_state['failure_notification_shown'] = True  # Set the flag to stop showing the notification

        time.sleep(0.5)
else:
    st.info("🛑 Monitoring stopped. Press 'Start Monitoring' to begin.")

