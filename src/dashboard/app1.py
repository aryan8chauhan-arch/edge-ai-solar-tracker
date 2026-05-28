import streamlit as st
import pandas as pd
import plotly.express as px
from supabase import create_client, Client
import time

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================
st.set_page_config(
    page_title="Edge AI Solar Tracker",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for a dark, sleek "Mission Control" look
st.markdown("""
    <style>
    .main { background-color: #0E1117; }
    h1 { color: #A3E635; }
    h2, h3 { color: #F8FAFC; }
    .stMetric { background-color: #1E293B; padding: 15px; border-radius: 10px; border: 1px solid #334155; }
    </style>
    """, unsafe_allow_html=True)

# ==========================================
# 2. SUPABASE CONNECTION
# ==========================================
@st.cache_resource
def init_connection():
    url = st.secrets["SUPABASE_URL"]
    key = st.secrets["SUPABASE_KEY"]
    return create_client(url, key)

supabase: Client = init_connection()

# ==========================================
# 3. DATA FETCHING FUNCTION
# ==========================================
def fetch_data():
    try:
        # Fetch the 50 most recent logs, ordered by newest first
        response = supabase.table("solar_metrics").select("*").order("created_at", desc=True).limit(50).execute()
        df = pd.DataFrame(response.data)
        
        # Convert created_at to standard datetime object for graphing
        if not df.empty:
            df['created_at'] = pd.to_datetime(df['created_at'])
            
        return df
    except Exception as e:
        st.error(f"Failed to fetch data from Supabase: {e}")
        return pd.DataFrame()

# ==========================================
# 4. DASHBOARD UI
# ==========================================
st.title("☀️ Edge AI Solar Tracker - Live Telemetry")
st.markdown("Autonomous Sun-Tracking via Computer Vision and Edge Inference")

# --- Auto-Refresh Toggle ---
col1, col2 = st.columns([1, 5])
with col1:
    auto_refresh = st.toggle("Live Auto-Refresh", value=False)
with col2:
    if auto_refresh:
        st.caption("Dashboard will refresh every 5 seconds...")
        time.sleep(5)
        st.rerun()

# Fetch latest data
df = fetch_data()

if df.empty:
    st.warning("No data found in the 'solar_metrics' table. Start your Raspberry Pi tracker!")
else:
    # Get the absolute latest row for our top metrics
    latest = df.iloc[0]
    
    # Calculate deltas (differences) if we have at least 2 rows
    prev = df.iloc[1] if len(df) > 1 else latest

    # --- TOP METRICS ROW ---
    st.markdown("### System Vitals")
    
    # Changed from 5 columns to 6 columns
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    
    m1.metric("Power Generated", f"{latest['power']:.1f} mW", f"{latest['power'] - prev['power']:.1f} mW")
    m2.metric("Battery Voltage", f"{latest['voltage']:.2f} V", f"{latest['voltage'] - prev['voltage']:.2f} V")
    m3.metric("Pan Motor Duty", f"{latest['pan_duty']:.2f}", f"{latest['pan_duty'] - prev['pan_duty']:.2f}")
    m4.metric("AI Error X", f"{latest['x_error']:.0f} px", f"{latest['x_error'] - prev['x_error']:.0f} px", delta_color="inverse")
    
    # Kept Pi Temp and added CPU Usage right next to it with inverted delta colors (lower is better)
    m5.metric("Pi Temp", f"{latest['pi_temp']} °C", f"{latest['pi_temp'] - prev['pi_temp']:.1f} °C", delta_color="inverse")
    m6.metric("CPU Usage", f"{latest['cpu_usage']} %", f"{latest['cpu_usage'] - prev['cpu_usage']:.1f} %", delta_color="inverse")

    st.markdown("---")

    # --- MAIN CONTENT ROW (Image + Charts) ---
    col_img, col_charts = st.columns([1.5, 2])
    
    # Left Column: Live AI Feed
    with col_img:
        st.markdown("### Live AI Vision Feed")
        if pd.notna(latest['image_url']):
            # Display the image directly from the Supabase public URL
            st.image(latest['image_url'], use_container_width=True, caption=f"Last captured: {latest['created_at'].strftime('%H:%M:%S')}")
        else:
            st.info("No image URL provided in the latest log.")
            
        # Removed the text-based CPU usage from here!

    # Right Column: Historical Graphs
    with col_charts:
        st.markdown("### Telemetry Trends")
        
        # Power Chart
        fig_power = px.area(df, x='created_at', y='power', title='Power Generation (mW)', 
                            color_discrete_sequence=['#A3E635'], template='plotly_dark')
        fig_power.update_layout(margin=dict(l=0, r=0, t=30, b=0), height=250)
        st.plotly_chart(fig_power, use_container_width=True)
        
        # Tracking Error Chart
        fig_error = px.line(df, x='created_at', y=['x_error', 'y_error'], title='AI Tracking Error (Pixels)',
                            color_discrete_sequence=['#ef4444', '#3b82f6'], template='plotly_dark')
        fig_error.update_layout(margin=dict(l=0, r=0, t=30, b=0), height=250)
        st.plotly_chart(fig_error, use_container_width=True)