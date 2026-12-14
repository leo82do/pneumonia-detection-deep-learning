import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# Load trained model
model = tf.keras.models.load_model("pneumonia_model.keras")

st.title("Pneumonia Detection using AI")

# 👇 Add this line here
st.info("This AI system analyzes Chest X-rays to assist in detecting Pneumonia.")

st.write("Upload a Chest X-ray image to check for Pneumonia.")

uploaded_file = st.file_uploader("Upload X-ray Image", type=["jpg","jpeg","png"])

if uploaded_file is not None:

    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded X-ray")

    img = img.resize((150,150))

    img_array = np.array(img)/255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)

    if prediction[0][0] > 0.5:
        confidence = round(prediction[0][0]*100,2)
        st.error(f"PNEUMONIA detected ({confidence}% confidence)")
        st.write("Precaution: Please consult a doctor.")
    else:
        confidence = round((1-prediction[0][0])*100,2)
        st.success(f"NORMAL ({confidence}% confidence)")
        st.write("Lungs appear healthy.")