import os
# Fix for macOS mutex crash with TensorFlow
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
os.environ['OMP_NUM_THREADS'] = '1'
import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import os

# Set page config
st.set_page_config(page_title="Fish Classifier", layout="wide")

st.title("🐟 Multiclass Fish Image Classification")
st.markdown("""
Upload an image of a fish to classify it into one of the trained categories.
""")

# Sidebar for model selection
st.sidebar.header("Model Configuration")
models_dir = "models"
if not os.path.exists(models_dir):
    os.makedirs(models_dir)

available_models = [f for f in os.listdir(models_dir) if f.endswith('.h5')]

if not available_models:
    st.sidebar.warning("No trained models found in `models/`. Please train a model first.")
    selected_model_path = None
else:
    selected_model_name = st.sidebar.selectbox("Select Model", available_models)
    selected_model_path = os.path.join(models_dir, selected_model_name)

# Main content
uploaded_file = st.file_uploader("Choose a fish image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption='Uploaded Image', use_column_width=True)
    
    if st.button("Predict"):
        if selected_model_path:
            with st.spinner("Loading model and predicting..."):
                try:
                    # Load model
                    model = tf.keras.models.load_model(selected_model_path)
                    
                    # Preprocess image
                    # Note: This assumes the model expects 224x224 input. 
                    # Ideally, we should save/load config with the model.
                    target_size = (224, 224)
                    img = image.resize(target_size)
                    img_array = np.array(img)
                    img_array = img_array / 255.0  # Rescale
                    img_array = np.expand_dims(img_array, axis=0)
                    
                    # Predict
                    predictions = model.predict(img_array)
                    predicted_class_idx = np.argmax(predictions)
                    confidence = np.max(predictions)
                    
                    # We need class labels. 
                    # For now, we'll try to infer from the data directory if it exists, 
                    # or just show the index if not.
                    data_dir = "data"
                    if os.path.exists(data_dir):
                        class_labels = sorted([d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))])
                        if class_labels:
                            predicted_label = class_labels[predicted_class_idx]
                        else:
                            predicted_label = f"Class {predicted_class_idx}"
                    else:
                        predicted_label = f"Class {predicted_class_idx}"
                    
                    st.success(f"Prediction: **{predicted_label}**")
                    st.info(f"Confidence: **{confidence:.2f}**")
                    
                    # Show probabilities
                    if 'class_labels' in locals() and class_labels:
                        st.bar_chart(dict(zip(class_labels, predictions[0])))
                        
                except Exception as e:
                    st.error(f"Error during prediction: {e}")
        else:
            st.error("Please select a valid model to proceed.")
