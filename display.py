"""Web page: upload an MRI image, send it to the inference API, show the result."""

import base64
import os

import requests
import streamlit as st

# ---- Settings (change names here) ----
API_URL = os.getenv("API_URL", "http://localhost:8000")
PREDICT_ENDPOINT = f"{API_URL}/brain-tumor-detection"

st.title("Brain Tumor Detection")
st.write("Upload a brain MRI image. This result may not be final. Please take proper guidance")

uploaded = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg", "tif", "tiff"])

if uploaded:
    st.image(uploaded, caption="Your image", width=300)

    if st.button("Analyze"):
        with st.spinner("Analyzing..."):
            try:
                resp = requests.post(
                    PREDICT_ENDPOINT,
                    files={"file": (uploaded.name, uploaded.getvalue(), uploaded.type)},
                    timeout=60,
                )
                resp.raise_for_status()
                result = resp.json()
            except requests.exceptions.RequestException as e:
                st.error(f"Could not reach the inference API: {e}")
                st.stop()

        st.image(base64.b64decode(result["image_png_base64"]), caption="Result", width=300)

        if result["tumor_detected"]:
            st.error(f"Tumor detected (about {result['tumor_percent']}% of the image).")
        else:
            st.success("No tumor detected.")
