
import streamlit as st
import pandas as pd
import joblib
import requests
import os
from dotenv import load_dotenv

# ------------------- Configuration -------------------
st.set_page_config(
    page_title="Smart Crop Recommendation",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded"
)

load_dotenv()  # Load environment variables

API_KEY = os.getenv("WeatherAPI")  # OpenWeatherMap API Key

# ------------------- CSS Styling -------------------
st.markdown("""
<style>
    .main-header {background: linear-gradient(90deg, #2E8B57, #3CB371); padding: 2rem; border-radius: 10px; text-align: center; margin-bottom: 2rem; color: white;}
    .metric-card {background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); padding: 1.5rem; border-radius: 15px; color: white; text-align: center; margin: 0.5rem 0;}
    .weather-card {background: linear-gradient(135deg, #74b9ff 0%, #0984e3 100%); padding: 1.5rem; border-radius: 15px; color: white; margin: 1rem 0;}
    .recommendation-card {background: linear-gradient(135deg, #00b894 0%, #00a085 100%); padding: 2rem; border-radius: 15px; color: white; text-align: center; margin: 1rem 0; box-shadow: 0 8px 32px rgba(0, 184, 148, 0.3);}
    .prediction-card {background: linear-gradient(135deg, #fdcb6e 0%, #e17055 100%); padding: 1.5rem; border-radius: 15px; color: white; margin: 0.5rem 0;}
    .section-header {color: #2d3436; border-bottom: 3px solid #00b894; padding-bottom: 0.5rem; margin-bottom: 1.5rem;}
    .footer {text-align: center; padding: 2rem; background: linear-gradient(90deg, #2d3436, #636e72); color: white; border-radius: 10px; margin-top: 2rem;}
</style>
""", unsafe_allow_html=True)

# ------------------- Load Resources -------------------
@st.cache_data
def load_soil_data():
    return pd.read_csv("NPK_values.csv")

@st.cache_resource
def load_model():
    return joblib.load("crop_recommendation.pkl")

@st.cache_resource
def load_scaler():
    return joblib.load("scaler.pkl")

@st.cache_resource
def load_label_encoder():
    return joblib.load("label_encoder.pkl")

df = load_soil_data()
model = load_model()
scaler = load_scaler()
le = load_label_encoder()

# ------------------- Header -------------------
st.markdown("""
<div class="main-header">
    <h1>🌱 Smart Crop Recommendation System</h1>
    <h3>Powered by AI & Real-time Weather Data</h3>
    <p>Get intelligent crop recommendations for Telangana with location-based insights</p>
</div>
""", unsafe_allow_html=True)

# ------------------- Sidebar -------------------
with st.sidebar:
    st.markdown("### Choose Your Mode")
    mode = st.radio(
        "Input Mode", 
        ["Lite Mode (District-based)", "Full Mode (Manual NPK)"]
    )
    st.markdown("---")
    st.markdown("### About This App")
    st.markdown("""
    -  Soil nutrients (N, P, K)
    -  Real-time weather data
    -  Location-based insights
    -  Soil pH levels
    """)
    st.markdown("---")
    st.markdown("### Model Info")
    st.markdown("""
    - Algorithm: Random Forest Classifier
    - Training Data: Kaggle Crop Dataset
    - Features: 7 input parameters
    - Accuracy: 99%+
    """)

# ------------------- Soil Input -------------------
st.markdown('<h2 class="section-header">🌱 Soil Nutrient Data</h2>', unsafe_allow_html=True)

N = P = K = 0

if mode == "Lite Mode (District-based)":
    districts = df["district"].tolist()
    selected_district = st.selectbox("Select Your District", districts)
    row = df[df["district"] == selected_district].iloc[0]
    N, P, K = row["N"], row["P"], row["K"]

    st.markdown(f"""
    <div class="metric-card">
        <h4>📍 Average Soil Nutrients for {selected_district}</h4>
        <div style="display: flex; justify-content: space-around; margin-top: 1rem;">
            <div><h3> {N}</h3><p>Nitrogen (N)</p></div>
            <div><h3> {P}</h3><p>Phosphorus (P)</p></div>
            <div><h3> {K}</h3><p>Potassium (K)</p></div>
        </div>
    </div>
    """, unsafe_allow_html=True)
else:
    st.markdown("###  Manual Soil Nutrient Entry")
    col1, col2, col3 = st.columns(3)
    with col1:
        N = st.number_input(" Nitrogen (N)", 0, 200, 70)
    with col2:
        P = st.number_input(" Phosphorus (P)", 0, 200, 35)
    with col3:
        K = st.number_input(" Potassium (K)", 0, 200, 40)

# ------------------- Location & Weather -------------------
st.markdown('<h2 class="section-header">📍 Location & Weather Data</h2>', unsafe_allow_html=True)

# Determine lat/lon
lat = lon = None
city_name = "Hyderabad"

if mode == "Lite Mode (District-based)":
    place = selected_district
else:
    location_mode = st.radio("Select Location Mode", ["Use My Current Location", "Enter Another Place"])
    if location_mode == "Use My Current Location":
        try:
            ip_info = requests.get("https://ipinfo.io/json").json()
            loc = ip_info["loc"].split(",")
            lat, lon = float(loc[0]), float(loc[1])
            city_name = ip_info.get("city", "Hyderabad")
        except:
            lat, lon = 17.3850, 78.4867
            city_name = "Hyderabad"
    else:
        place = st.text_input("Enter city or district name", "Hyderabad")
        if place:
            place = place

if API_KEY:
    try:
        geo_url = f"http://api.openweathermap.org/geo/1.0/direct?q={place},IN&limit=1&appid={API_KEY}"
        geo_data = requests.get(geo_url).json()
        if geo_data:
            lat, lon = geo_data[0]['lat'], geo_data[0]['lon']
            city_name = geo_data[0].get("name", place)
        # Weather API
        weather_url = f"https://api.openweathermap.org/data/2.5/weather?lat={lat}&lon={lon}&appid={API_KEY}&units=metric"
        weather_data = requests.get(weather_url).json()
        temperature = weather_data['main']['temp']
        humidity = weather_data['main']['humidity']
        rainfall = weather_data.get('rain', {}).get('1h', 0)
        wind_speed = weather_data['wind']['speed']
        weather_desc = weather_data['weather'][0]['description'].title()
    except:
        temperature, humidity, rainfall, wind_speed, weather_desc = 25, 65, 0, 2, "Clear"
else:
    st.warning(" Weather API key missing. Using default values.")
    temperature, humidity, rainfall, wind_speed, weather_desc = 25, 65, 0, 2, "Clear"

# Display weather
st.markdown(f"""
<div class="weather-card"> 
<h4>🌤️ Current Weather Conditions</h4>
<div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 1rem; margin-top: 1rem;">
    <div style="text-align: center;"><h3>🌡️ {temperature}°C</h3><p>Temperature</p></div>
    <div style="text-align: center;"><h3>💧 {humidity}%</h3><p>Humidity</p></div>
    <div style="text-align: center;"><h3>🌧️ {rainfall}mm</h3><p>Rainfall</p></div>
    <div style="text-align: center;"><h3>🌬️ {wind_speed} m/s</h3><p>Wind Speed</p></div>
</div>
<p style="text-align: center; margin-top: 1rem; font-style: italic;">📍 {city_name} | {weather_desc}</p>
</div>
""", unsafe_allow_html=True)

# ------------------- Soil pH -------------------
st.markdown("### 🧪 Soil pH Level")
ph = st.slider("Soil pH", 4.0, 9.0, 6.5, 0.1)
if ph < 6.0:
    st.warning("Acidic soil - consider adding lime")
elif ph > 7.5:
    st.warning(" Alkaline soil - consider adding sulfur")
else:
    st.success("Optimal pH range for most crops")

# ------------------- Prediction -------------------
st.markdown('<h2 class="section-header">🤖 AI Crop Recommendation</h2>', unsafe_allow_html=True)
if st.button("Get AI Crop Recommendations"):
    with st.spinner("Analyzing your data..."):
        input_data = pd.DataFrame([[N, P, K, temperature, humidity, ph, rainfall]],
                                  columns=["N","P","K","temperature","humidity","ph","rainfall"])
        scaled_data = scaler.transform(input_data)
        pred_idx = model.predict(scaled_data)[0]
        prediction = le.inverse_transform([pred_idx])[0]
        proba = model.predict_proba(scaled_data)
        top3_idx = proba[0].argsort()[-3:][::-1]
        top3_labels = le.inverse_transform(top3_idx)
        top3_probs = proba[0][top3_idx]

        # Top recommendation
        st.markdown(f"""
        <div class="recommendation-card">
            <h2> Top Recommendation</h2>
            <h1 style="margin:1rem 0; font-size:2.5rem;">{prediction}</h1>
            <p>Best suited for your soil and weather conditions</p>
            <p><strong>Confidence:</strong> {top3_probs[0]*100:.1f}%</p>
        </div>
        """, unsafe_allow_html=True)

        # Top 3 alternatives
        st.markdown("###  Alternative Recommendations")
        cols = st.columns(3)
        for i, (crop, prob) in enumerate(zip(top3_labels, top3_probs)):
            with cols[i]:
                st.markdown(f"""
                <div class="prediction-card">
                    <h4>#{i+1} {crop}</h4>
                    <h3>{prob*100:.1f}%</h3>
                </div>
                """, unsafe_allow_html=True)
                st.progress(prob)

# ------------------- Footer -------------------
st.markdown("""
<div class="footer">
<h4>🌱 Smart Crop Recommendation System</h4>
<p>Powered by Machine Learning & Real-time Weather Data</p>
<p>Trained on Kaggle Dataset | Weather via OpenWeatherMap | Location via ipinfo.io</p>
<p style="font-size:0.9rem; opacity:0.8;">Made with ❤️ for sustainable agriculture in Telangana</p>
</div>
""", unsafe_allow_html=True)
