import streamlit as st
import requests
from PIL import Image
from io import BytesIO

# Page config
st.set_page_config(page_title="AI Image Classifier", layout="centered")

st.title("🖼 Personalized Image Classifier")
st.write("Upload an image or paste a URL to get predictions in real-time")

API_URL = "http://127.0.0.1:8000/predict-image"
# Fake a modern browser header to bypass server blockades
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"}

# ---------------------------
# FILE UPLOAD SECTION
# ---------------------------
st.subheader("📁 Upload Image")

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Predict Uploaded Image"):
        with st.spinner("Analyzing image..."):
            try:
                # Explicitly naming the file and content type helps FastAPI parse it cleanly
                files = {"file": ("uploaded_image.jpg", uploaded_file.getvalue(), "image/jpeg")}

                response = requests.post(API_URL, files=files)
                result = response.json()

                if "error" in result:
                    st.error(result["error"])
                else:
                    st.success(f"Prediction: {result['class']}")
                    st.info(f"Confidence: {result['confidence']:.2f}")

                    # Show probabilities
                    if "all_predictions" in result:
                        st.subheader("📊 All Class Probabilities")
                        for i, prob in enumerate(result["all_predictions"]):
                            st.write(f"Class {i}: {prob:.2f}")
                            st.progress(float(prob))

            except Exception as e:
                st.error(f"API connection failed: {e}")


# ---------------------------
# URL INPUT SECTION
# ---------------------------
st.subheader("🌐 Predict from Image URL")

image_url = st.text_input("Paste image URL here")

if image_url:
    try:
        # Pass headers here to trick the external server into letting you access the image
        response = requests.get(image_url, headers=HEADERS, timeout=10)

        if response.status_code != 200:
            st.error(f"Failed to fetch image from URL (Status Code: {response.status_code})")
        else:
            image = Image.open(BytesIO(response.content)).convert("RGB")
            st.image(image, caption="Image from URL", use_container_width=True)

            if st.button("Predict from URL"):
                with st.spinner("Analyzing image..."):
                    try:
                        # Constructing a proper file multipart structure
                        files = {"file": ("url_image.jpg", response.content, "image/jpeg")}

                        api_response = requests.post(API_URL, files=files)
                        result = api_response.json()

                        if "error" in result:
                            st.error(result["error"])
                        else:
                            st.success(f"Prediction: {result['class']}")
                            st.info(f"Confidence: {result['confidence']:.2f}")

                            if "all_predictions" in result:
                                st.subheader("📊 All Class Probabilities")
                                for i, prob in enumerate(result["all_predictions"]):
                                    st.write(f"Class {i}: {prob:.2f}")
                                    st.progress(float(prob))
                    except Exception as e:
                        st.error(f"API connection failed: {e}")

    except Exception as e:
        st.error(f"Invalid or blocked image URL: {e}")