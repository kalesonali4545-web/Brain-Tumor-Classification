import streamlit as st
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image

st.set_page_config(page_title="Brain Tumor Classifier", layout="centered")
st.title("🧠 Brain Tumor MRI Classification")
st.write("Upload a Brain MRI scan to detect the tumor type using EfficientNetB7.")

@st.cache_resource
def get_model():
    return load_model('../brain_tumor_classification_efnB7_test10091335.hdf5')

model = get_model()
classes = ['Glioma Tumor', 'Meningioma Tumor', 'No Tumor', 'Pituitary Tumor']

def is_valid_mri(pil_img):
    # Check if the image is grayscale (MRI scans have nearly identical R, G, B channels)
    arr = np.array(pil_img, dtype=np.float32)
    rg_diff = np.mean(np.abs(arr[:, :, 0] - arr[:, :, 1]))
    gb_diff = np.mean(np.abs(arr[:, :, 1] - arr[:, :, 2]))
    return (rg_diff < 12.0) and (gb_diff < 12.0)

uploaded_file = st.file_uploader("Choose an MRI Image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    img = Image.open(uploaded_file).convert("RGB")
    st.image(img, caption="Uploaded Image", width=300)

    if st.button("Predict Tumor Type"):
        if not is_valid_mri(img):
            st.error("⚠️ Invalid Image! Please upload a valid Brain MRI scan (grayscale medical image).")
        else:
            with st.spinner("Analyzing MRI scan..."):
                img_resized = img.resize((224, 224))
                img_array = np.expand_dims(np.array(img_resized) / 255.0, axis=0)
                preds = model.predict(img_array)
                result = classes[np.argmax(preds)]
                confidence = np.max(preds) * 100

            if confidence < 75.0:
                st.warning(f"⚠️ Low Confidence ({confidence:.2f}%). Please upload a clearer or valid Brain MRI scan.")
            else:
                st.success(f"*Prediction:* {result}")
                st.info(f"*Confidence:* {confidence:.2f}%")