from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
from PIL import Image
import numpy as np
import json
import io

app = FastAPI()

# Allow Streamlit connection
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model
model = tf.keras.models.load_model("model.h5")

# Load labels
with open("labels.json", "r") as f:
    class_names = json.load(f)

@app.get("/")
def home():
    return {"message": "Image Classifier API running"}

@app.post("/predict-image")
async def predict_image(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        # Preprocess (Ensure dimensions match model's expected input shape)
        image = image.resize((224, 224))
        img_array = np.array(image) / 255.0
        img_array = np.expand_dims(img_array, axis=0)

        # Predict
       # Predict
        prediction = model.predict(img_array)[0]

        predicted_class = int(np.argmax(prediction))
        confidence = float(np.max(prediction))

        # Check if confidence is too low (e.g., under 65%)
        if confidence < 0.65:
            class_label = "Unknown Image (Doesn't look like a flower)"
        else:
            if isinstance(class_names, dict):
                class_label = class_names.get(str(predicted_class), class_names.get(predicted_class, f"Class {predicted_class}"))
            else:
                class_label = class_names[predicted_class]

        return {
            "class": class_label,
            "confidence": confidence,
            "all_predictions": prediction.tolist()
        }
        # Safeguard: Handle both list and dictionary structures for labels.json
        if isinstance(class_names, dict):
            class_label = class_names.get(str(predicted_class), class_names.get(predicted_class, f"Class {predicted_class}"))
        else:
            class_label = class_names[predicted_class]

        return {
            "class": class_label,
            "confidence": confidence,
            "all_predictions": prediction.tolist()
        }

    except Exception as e:
        return {"error": str(e)}