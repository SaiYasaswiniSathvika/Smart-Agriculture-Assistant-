import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load model
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("pest_disease_model.h5")
    return model

model = load_model()

# Define class labels (must match your dataset order!)
class_labels = [
    "Apple___Black_rot",
    "Apple___healthy",
    "Corn___Cercospora_leaf_spot",
    "Corn___Common_rust",
    "Corn___healthy",
    "Grape___Black_rot",
    "Grape___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___healthy",
    "Tomato___Septoria_leaf_spot"
]

# Streamlit UI
st.title("🌱 Pest & Disease Detection System")
st.write("Upload a leaf image and the model will detect the disease or confirm if it's healthy.")

uploaded_file = st.file_uploader("Upload a leaf image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Show image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_column_width=True)

    # Preprocess
    img = image.convert("RGB")  # ensures 3 channels
    img = img.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)


    # Prediction
    predictions = model.predict(img_array)
    class_idx = np.argmax(predictions, axis=1)[0]
    confidence = np.max(predictions)

    st.subheader("🔍 Prediction Result")
    st.write(f"**Detected:** {class_labels[class_idx]}")
    st.write(f"**Confidence:** {confidence:.2f}")
