import streamlit as st
import pickle
import numpy as np
import os
import time

# Function to safely load models
def load_model(file_path):
    if os.path.exists(file_path):
        with open(file_path, 'rb') as f:
            return pickle.load(f)
    else:
        st.error(f"Error: Model file {file_path} not found!")
        return None

# Load trained models and label encoders
crop_model = load_model("crop_model.pkl")
fertilizer_model = load_model("fertilizer_model.pkl")
crop_label_encoder = load_model("crop_label_encoder.pkl")
fertilizer_label_encoder = load_model("fertilizer_label_encoder.pkl")

# Crop Dictionary mapping index to crop name
crop_dict = {
    1: 'rice', 
    2: 'maize', 
    3: 'chickpea', 
    4: 'kidneybeans',
    5: 'pigeonpeas',
    6: 'mothbeans', 
    7: 'mungbean', 
    8: 'blackgram', 
    9: 'lentil', 
    10: 'pomegranate',
    11: 'banana', 
    12: 'mango', 
    13: 'grapes', 
    14: 'watermelon', 
    15: 'muskmelon', 
    16: 'apple',
    17: 'orange', 
    18: 'papaya', 
    19: 'coconut', 
    20: 'cotton', 
    21: 'jute', 
    22: 'coffee'
}

# Fertilizer Dictionary mapping index to fertilizer name
fertilizer_dict = {
    1: '17-17-17', 
    2: '20-20-20', 
    3: '15-15-15', 
    4: 'urea', 
    5: 'DAP', 
    6: 'NPK', 
    7: 'potash', 
    8: 'ammonium nitrate', 
    9: 'superphosphate'
}

# Streamlit UI

# Function to create home button
def home_button():
    if st.button("🏠 Go to Home"):
        st.session_state.page = "home"

def home_page():
    st.title("🌱 Agricultural Assistance System")
    st.markdown("---")
    st.header("Welcome to the Agricultural Assistance System!")
    st.write("Select a recommendation type to get started:")

    # Home page with buttons for Crop and Fertilizer recommendation
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("Crop Recommendation"):
            st.session_state.page = "crop_recommendation"
    
    with col2:
        if st.button("Fertilizer Recommendation"):
            st.session_state.page = "fertilizer_recommendation"

def crop_recommendation_page():
    home_button()  # Display home button
    st.header("Crop Recommendation")
    # Add your crop recommendation input fields and logic here
    nitrogen = st.number_input("Nitrogen Level (N)", min_value=0, max_value=100, value=50)
    phosphorus = st.number_input("Phosphorus Level (P)", min_value=0, max_value=100, value=50)
    potassium = st.number_input("Potassium Level (K)", min_value=0, max_value=100, value=50)
    temperature = st.number_input("Temperature (°C)", min_value=-10.0, max_value=50.0, value=25.0)
    humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=50.0)
    pH = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=7.0)
    rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=500.0, value=100.0)

    if st.button("Submit"):
        with st.spinner('Making predictions...'):
            time.sleep(2)
            
            crop_input = np.array([[nitrogen, phosphorus, potassium, temperature, humidity, pH, rainfall]])
            crop_prediction = crop_model.predict(crop_input)
            crop_index = int(crop_prediction[0])
            crop_name = crop_dict.get(crop_index, "Unknown Crop")

            st.success(f"🌾 Recommended Crop: **{crop_name}**")
            st.markdown("### Input Parameters:")
            st.write(f"- **Nitrogen (N)**: {nitrogen}")
            st.write(f"- **Phosphorus (P)**: {phosphorus}")
            st.write(f"- **Potassium (K)**: {potassium}")
            st.write(f"- **Temperature**: {temperature}°C")
            st.write(f"- **Humidity**: {humidity}%")
            st.write(f"- **Soil pH**: {pH}")
            st.write(f"- **Rainfall**: {rainfall} mm")

def fertilizer_recommendation_page():
    home_button()  # Display home button
    st.header("Fertilizer Recommendation")
    nitrogen = st.number_input("Nitrogen Level (N)", min_value=0, max_value=100, value=50)
    phosphorus = st.number_input("Phosphorus Level (P)", min_value=0, max_value=100, value=50)
    potassium = st.number_input("Potassium Level (K)", min_value=0, max_value=100, value=50)
    temperature = st.number_input("Temperature (°C)", min_value=-10.0, max_value=50.0, value=25.0)
    humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=50.0)
    pH = st.number_input("Soil pH", min_value=0.0, max_value=14.0, value=7.0)
    rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=500.0, value=100.0)
    
    soil_type = st.selectbox("Soil Type", ["Sandy", "Loamy", "Clayey", "Silty", "Peaty", "Saline"])
    soil_type_mapping = {"Sandy": 0, "Loamy": 1, "Clayey": 2, "Silty": 3, "Peaty": 4, "Saline": 5}
    soil_type_encoded = soil_type_mapping[soil_type]

    if st.button("Submit"):
        with st.spinner('Making predictions...'):
            time.sleep(2)
            
            fertilizer_input = np.array([[nitrogen, phosphorus, potassium, temperature, humidity, pH, rainfall, soil_type_encoded]])
            fertilizer_prediction = fertilizer_model.predict(fertilizer_input)
            
            fertilizer_index = int(fertilizer_prediction[0])
            fertilizer_name = fertilizer_dict.get(fertilizer_index, "Unknown Fertilizer")
            
            st.success(f"🧪 Recommended Fertilizer: **{fertilizer_name}**")
            st.markdown("### Input Parameters:")
            st.write(f"- **Nitrogen (N)**: {nitrogen}")
            st.write(f"- **Phosphorus (P)**: {phosphorus}")
            st.write(f"- **Potassium (K)**: {potassium}")
            st.write(f"- **Temperature**: {temperature}°C")
            st.write(f"- **Humidity**: {humidity}%")
            st.write(f"- **Soil pH**: {pH}")
            st.write(f"- **Rainfall**: {rainfall} mm")
            st.write(f"- **Soil Type**: {soil_type}")

# Main function to run the app
def main():
    if 'page' not in st.session_state:
        st.session_state.page = "home"
    
    # Navigation between pages
    if st.session_state.page == "home":
        home_page()
    elif st.session_state.page == "crop_recommendation":
        crop_recommendation_page()
    elif st.session_state.page == "fertilizer_recommendation":
        fertilizer_recommendation_page()

# Run the app
if __name__ == "__main__":
    main()
