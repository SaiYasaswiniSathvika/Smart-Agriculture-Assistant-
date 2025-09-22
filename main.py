import streamlit as st
import os
import pickle
import numpy as np
import time
import tensorflow as tf
from PIL import Image
import requests
import pandas as pd
from datetime import datetime

# ----------------------------
# CONFIG
# ----------------------------
API_KEY = "311d2ad0f1721a93023f6751b263aba8"  # Replace with your OpenWeather API key
BASE_URL = "https://api.openweathermap.org/data/2.5/forecast"

st.set_page_config(page_title="🌱 Smart Agriculture Assistant", layout="wide")

# ----------------------------
# MODEL LOADING HELPERS
# ----------------------------
@st.cache_resource
def load_pickle_model(file_path):
    if os.path.exists(file_path):
        with open(file_path, "rb") as f:
            return pickle.load(f)
    else:
        return None

@st.cache_resource
def load_tf_model(file_path="pest_disease_model.h5"):
    if os.path.exists(file_path):
        return tf.keras.models.load_model(file_path)
    else:
        return None

# ----------------------------
# LOAD MODELS
# ----------------------------
crop_model = load_pickle_model("crop_model.pkl")
fertilizer_model = load_pickle_model("fertilizer_model.pkl")
crop_label_encoder = load_pickle_model("crop_label_encoder.pkl")
fertilizer_label_encoder = load_pickle_model("fertilizer_label_encoder.pkl")
pest_disease_model = load_tf_model("pest_disease_model.h5")

# ----------------------------
# CLASS LABELS
# ----------------------------
pest_class_labels = [
    "Apple___Black_rot", "Apple___healthy", "Corn___Cercospora_leaf_spot",
    "Corn___Common_rust", "Corn___healthy", "Grape___Black_rot", "Grape___healthy",
    "Potato___Early_blight", "Potato___Late_blight", "Potato___healthy",
    "Tomato___Bacterial_spot", "Tomato___Early_blight", "Tomato___Late_blight",
    "Tomato___Leaf_Mold", "Tomato___healthy", "Tomato___Septoria_leaf_spot"
]

crop_dict = {
    1: 'rice', 2: 'maize', 3: 'chickpea', 4: 'kidneybeans', 5: 'pigeonpeas',
    6: 'mothbeans', 7: 'mungbean', 8: 'blackgram', 9: 'lentil', 10: 'pomegranate',
    11: 'banana', 12: 'mango', 13: 'grapes', 14: 'watermelon', 15: 'muskmelon',
    16: 'apple', 17: 'orange', 18: 'papaya', 19: 'coconut', 20: 'cotton',
    21: 'jute', 22: 'coffee'
}

fertilizer_dict = {
    1: '17-17-17', 2: '20-20-20', 3: '15-15-15', 4: 'urea', 5: 'DAP',
    6: 'NPK', 7: 'potash', 8: 'ammonium nitrate', 9: 'superphosphate'
}

# ----------------------------
# WEATHER HELPERS
# ----------------------------
def fetch_weather(city):
    url = f"{BASE_URL}?q={city}&appid={API_KEY}&units=metric"
    response = requests.get(url)
    if response.status_code == 200:
        return response.json()
    else:
        return None

def generate_advisory(temp, humidity, rain):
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
# FEEDBACK FUNCTION
# ----------------------------
def save_feedback(feedback_text):
    if feedback_text.strip():
        with open("feedbacks.txt", "a", encoding="utf-8") as f:
            f.write(f"{datetime.now()} - {feedback_text}\n")
        st.success("✅ Thank you! Your feedback has been recorded.")
    else:
        st.warning("⚠️ Please enter some feedback before submitting.")

# ----------------------------
# UI PAGES
# ----------------------------
def home_page():
    st.title("🌱 Smart Agriculture Assistant")
    st.markdown("---")
    st.subheader("Choose a service:")
    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("🦠 Pest & Disease Detection"):
            st.session_state.page = "pest_disease"
    with col2:
        if st.button("🌾 Crop & Fertilizer Recommendation"):
            st.session_state.page = "crop_fertilizer"
    with col3:
        if st.button("🌦️ Weather-based Advisory"):
            st.session_state.page = "weather"

    st.markdown("---")
    st.subheader("💬 Feedback")
    feedback = st.text_area("We’d love to hear your feedback!")
    if st.button("Submit Feedback"):
        save_feedback(feedback)

def pest_disease_page():
    st.title("🦠 Pest & Disease Detection")
    uploaded_file = st.file_uploader("Upload a leaf image...", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None and pest_disease_model is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_column_width=True)
        img = image.convert("RGB").resize((224, 224))
        img_array = np.array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        predictions = pest_disease_model.predict(img_array)
        class_idx = np.argmax(predictions, axis=1)[0]
        confidence = np.max(predictions)
        st.subheader("🔍 Prediction Result")
        st.write(f"**Detected:** {pest_class_labels[class_idx]}")
        st.write(f"**Confidence:** {confidence:.2f}")
    if st.button("🏠 Home"):
        st.session_state.page = "home"

def crop_fertilizer_page():
    st.title("🌾 Crop & Fertilizer Recommendation")
    option = st.radio("Choose Recommendation:", ["Crop", "Fertilizer"])
    
    nitrogen = st.number_input("Nitrogen (N)", min_value=0, max_value=100, value=50)
    phosphorus = st.number_input("Phosphorus (P)", min_value=0, max_value=100, value=50)
    potassium = st.number_input("Potassium (K)", min_value=0, max_value=100, value=50)
    temperature = st.number_input("Temperature (°C)", min_value=-10.0, max_value=50.0, value=25.0)
    humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=50.0)
    pH = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=7.0)
    rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=500.0, value=100.0)

    if option == "Fertilizer":
        soil_type = st.selectbox("Soil Type", ["Sandy", "Loamy", "Clayey", "Silty", "Peaty", "Saline"])
        soil_type_mapping = {"Sandy": 0, "Loamy": 1, "Clayey": 2, "Silty": 3, "Peaty": 4, "Saline": 5}
        soil_type_encoded = soil_type_mapping[soil_type]

    if st.button("Submit"):
        with st.spinner("Making predictions..."):
            time.sleep(2)
            if option == "Crop" and crop_model is not None:
                crop_input = np.array([[nitrogen, phosphorus, potassium, temperature, humidity, pH, rainfall]])
                crop_prediction = crop_model.predict(crop_input)
                crop_index = int(crop_prediction[0])
                crop_name = crop_dict.get(crop_index, "Unknown Crop")
                st.success(f"🌱 Recommended Crop: **{crop_name}**")
            elif option == "Fertilizer" and fertilizer_model is not None:
                fertilizer_input = np.array([[nitrogen, phosphorus, potassium, temperature, humidity, pH, rainfall, soil_type_encoded]])
                fert_prediction = fertilizer_model.predict(fertilizer_input)
                fert_index = int(fert_prediction[0])
                fert_name = fertilizer_dict.get(fert_index, "Unknown Fertilizer")
                st.success(f"🧪 Recommended Fertilizer: **{fert_name}**")
    if st.button("🏠 Home"):
        st.session_state.page = "home"

def weather_page():
    st.title("🌦️ Weather-based Crop Advisory (5-Day Forecast)")
    city = st.text_input("📍 Enter your location (city):", "")
    if st.button("Get Forecast & Advisory"):
        if city.strip() == "":
            st.warning("Please enter a city name.")
        else:
            data = fetch_weather(city)
            if data is None or "list" not in data:
                st.error("⚠️ Could not fetch forecast. Check city name.")
            else:
                forecast_list = data["list"]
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
                        "Advisory": advisory,
                    })
                df = pd.DataFrame(rows)
                st.success(f"✅ 5-Day Forecast for **{city.title()}**")
                st.dataframe(df, use_container_width=True)
    if st.button("🏠 Home"):
        st.session_state.page = "home"

# ----------------------------
# MAIN APP
# ----------------------------
def main():
    if "page" not in st.session_state:
        st.session_state.page = "home"
    if st.session_state.page == "home":
        home_page()
    elif st.session_state.page == "pest_disease":
        pest_disease_page()
    elif st.session_state.page == "crop_fertilizer":
        crop_fertilizer_page()
    elif st.session_state.page == "weather":
        weather_page()

if __name__ == "__main__":
    main()
