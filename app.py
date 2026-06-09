import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf

# Load trained model
model = tf.keras.models.load_model("model/potato_model.h5")

# Class labels
classes = [
    "Early Blight",
    "Late Blight",
    "Healthy"
]

# Page configuration
st.set_page_config(
    page_title="Potato Leaf Disease Detection",
    page_icon="🌿",
    layout="centered"
)

# Title
st.title("🌿 Potato Leaf Disease Detection")
st.write("Upload a potato leaf image to detect disease.")

# File uploader
uploaded_file = st.file_uploader(
    "Choose a potato leaf image",
    type=["jpg", "jpeg", "png"]
)

# Image preprocessing function
def preprocess_image(image):

    # Resize according to MobileNetV2 input size
    image = image.resize((224, 224))

    # Convert image to numpy array
    image = np.array(image)

    # Normalize image
    image = image / 255.0

    # Expand dimensions
    image = np.expand_dims(image, axis=0)

    return image

# Prediction section
if uploaded_file is not None:

    # Open image
    image = Image.open(uploaded_file).convert("RGB")

    # Display uploaded image
    st.image(
        image,
        caption="Uploaded Image",
        width='stretch'
    )

    # Preprocess image
    processed_image = preprocess_image(image)

    # Predict
    prediction = model.predict(processed_image)

    # Get predicted class index
    predicted_index = np.argmax(prediction)

    # Get class name
    predicted_class = classes[predicted_index]

    # Confidence score
    confidence = np.max(prediction) * 100

    # Display prediction
    st.success(f"Prediction: {predicted_class}")

    st.write(f"Confidence: {confidence:.2f}%")

    # Show all class probabilities
    st.write("### Prediction Probabilities")

    st.write(f"Early Blight: {prediction[0][0] * 100:.2f}%")
    st.write(f"Late Blight: {prediction[0][1] * 100:.2f}%")
    st.write(f"Healthy: {prediction[0][2] * 100:.2f}%")

    # Disease information
    if predicted_class == "Early Blight":

        st.error("Disease Detected: Early Blight")

        st.write("### Cause")
        st.write("Fungal infection caused by Alternaria solani.")

        st.write("### Symptoms")
        st.write("- Brown circular spots")
        st.write("- Yellowing leaves")
        st.write("- Dry patches")

        st.write("### Solution")
        st.write("- Remove infected leaves")
        st.write("- Apply fungicide")
        st.write("- Avoid excess moisture")

    elif predicted_class == "Late Blight":

        st.error("Disease Detected: Late Blight")

        st.write("### Cause")
        st.write("Water mold infection caused by Phytophthora infestans.")

        st.write("### Symptoms")
        st.write("- Dark brown lesions")
        st.write("- Wet appearance")
        st.write("- Rapid spreading")

        st.write("### Solution")
        st.write("- Use fungicide")
        st.write("- Improve air circulation")
        st.write("- Avoid overwatering")

    else:

        st.success("Healthy Potato Leaf")

        st.write("### Status")
        st.write("The potato leaf appears healthy.")

        st.write("### Recommendation")
        st.write("- Continue proper watering")
        st.write("- Monitor leaf condition regularly")
        st.write("- Maintain good soil health")