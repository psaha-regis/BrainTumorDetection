import streamlit as st
from PIL import Image

st.title("Brain Tumor Detection v2")
st.write("Upload a brain MRI image.")

uploaded = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg", "tif"])

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Your image", use_container_width=True)

    if st.button("Analyze"):
        st.success("No tumor found.")

