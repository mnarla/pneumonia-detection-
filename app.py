import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Configure Streamlit page settings
st.set_page_config(
    page_title="Pneumonia Detection App",
    page_icon="🩺",
    layout="centered"
)

# App Title & Header
st.title("🩺 Pneumonia Detection AI")
st.markdown("### *Deep Learning Chest X-Ray Classifier*")
st.write("Upload a patient's chest X-ray image below to instantly detect signs of pneumonia using our trained Convolutional Neural Network (CNN).")
st.write("---")

# Cached model loader to prevent reloading the model on every app interaction
@st.cache_resource
def load_model():
    return tf.keras.models.load_model('cnn_model_pneumonia_detection.keras')

# Load the trained model
try:
    model = load_model()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# Preprocess the uploaded image to match model input requirements
def preprocess_image(image):
    # 1. Convert PIL image to RGB format to standardize color channels
    img = image.convert('RGB')
    
    # 2. Resize image to 64x64 pixels to match model input dimensions
    img = img.resize((64, 64))
    
    # 3. Convert image to a float32 NumPy array and normalize pixel values to [0, 1]
    img_array = np.array(img, dtype=np.float32) / 255.0
    
    # 4. Add a batch dimension to transform shape from (64, 64, 3) to (1, 64, 64, 3)
    img_array = np.expand_dims(img_array, axis=0)
    
    return img_array

# File uploader widget accepting standard image types
uploaded_file = st.file_uploader("Upload Chest X-ray Image", type=["png", "jpg", "jpeg"])

if uploaded_file is not None:
    # Open the uploaded image
    image = Image.open(uploaded_file)
    
    # Create two columns for a clean side-by-side layout
    col1, col2 = st.columns([1, 1], gap="medium")
    
    with col1:
        st.subheader("Uploaded X-Ray")
        st.image(image, use_container_width=True)
        
    with col2:
        st.subheader("Analysis & Diagnosis")
        with st.spinner("Analyzing image..."):
            # Preprocess the image for model compatibility
            processed_image = preprocess_image(image)
            
            # Generate classification prediction
            prediction = model.predict(processed_image)
            score = float(prediction[0][0])
            
            # Classification logic based on a 0.5 threshold
            if score > 0.5:
                st.error("⚠️ Pneumonia Detected")
                st.metric(label="Confidence", value=f"{score * 100:.2f}%")
                st.write("The model has identified visual features strongly associated with pneumonia. Please consult a medical professional.")
            else:
                st.success("✅ Normal (No Pneumonia)")
                st.metric(label="Confidence", value=f"{(1 - score) * 100:.2f}%")
                st.write("No distinct signs of pneumonia were detected in the lungs. The chest X-ray appears clear.")
