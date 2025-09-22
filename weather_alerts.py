import streamlit as st
import requests
import pandas as pd
from datetime import datetime

# ----------------------------
# CONFIG
# ----------------------------
API_KEY = "311d2ad0f1721a93023f6751b263aba8"
BASE_URL = "https://api.openweathermap.org/data/2.5/forecast"

st.set_page_config(page_title="Weather-based Crop Advisory (5-Day Forecast)", layout="centered")

st.title("🌾 Weather-based Crop Advisory (5-Day Forecast)")
st.markdown("Enter your city to get **5-day weather forecast with crop advisories.**")

city = st.text_input("📍 Enter your location (city):", "")

# ----------------------------
# HELPER FUNCTIONS
# ----------------------------

def fetch_weather(city):
    """Fetch 5-day / 3-hour forecast from OpenWeather API"""
    url = f"{BASE_URL}?q={city}&appid={API_KEY}&units=metric"
    response = requests.get(url)
    if response.status_code == 200:
        return response.json()
    else:
        return None

def generate_advisory(temp, humidity, rain):
    """Generate simple crop advisory rules"""
    if rain > 10:
        return "🌧️ Heavy rain expected → avoid fertilizer application."
    elif rain > 2:
        return "☔ Moderate rain → ensure proper drainage."
    elif temp > 35:
        return "🔥 High temperature → consider irrigation."
    elif temp < 15:
        return "❄️ Low temperature → protect crops from cold stress."
    elif humidity > 85:
        return "🌫️ High humidity → risk of fungal disease, monitor crops."
    else:
        return "✅ Weather is normal for farming activities."

# ----------------------------
# MAIN
# ----------------------------
if st.button("Get Forecast & Advisory"):
    if city.strip() == "":
        st.warning("Please enter a city name.")
    else:
        data = fetch_weather(city)
        if data is None or "list" not in data:
            st.error("⚠️ Could not fetch forecast. Please check the city name.")
        else:
            forecast_list = data["list"]

            # Process into daily summary
            daily_data = {}
            for entry in forecast_list:
                date = datetime.fromtimestamp(entry["dt"]).date()
                temp = entry["main"]["temp"]
                humidity = entry["main"]["humidity"]
                rain = entry.get("rain", {}).get("3h", 0)

                if date not in daily_data:
                    daily_data[date] = {"temps": [], "humidity": [], "rain": 0}
                daily_data[date]["temps"].append(temp)
                daily_data[date]["humidity"].append(humidity)
                daily_data[date]["rain"] += rain

            rows = []
            for date, values in daily_data.items():
                max_temp = max(values["temps"])
                min_temp = min(values["temps"])
                avg_humidity = sum(values["humidity"]) / len(values["humidity"])
                total_rain = values["rain"]

                advisory = generate_advisory(max_temp, avg_humidity, total_rain)

                rows.append({
                    "Date": date,
                    "Max Temp (°C)": round(max_temp, 1),
                    "Min Temp (°C)": round(min_temp, 1),
                    "Avg Humidity (%)": round(avg_humidity, 1),
                    "Rain (mm)": round(total_rain, 1),
                    "Advisory": advisory
                })

            df = pd.DataFrame(rows)
            st.success(f"✅ 5-Day Forecast for **{city.title()}**")
            st.dataframe(df, use_container_width=True)
