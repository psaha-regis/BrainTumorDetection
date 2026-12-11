"""Inference API for brain tumor detection.

Loads the trained U-Net once, then predicts on each uploaded MRI image.
Run:  uvicorn main:app --host 0.0.0.0 --port 8000
"""

import base64
import os

import cv2
import numpy as np
import keras
from fastapi import FastAPI, File, HTTPException, UploadFile

# ---- Settings (change names here) ----
MODEL_PATH = os.getenv("MODEL_PATH", "unet_brain_mri.keras")
IMG_SIZE = 256          # same as training
THRESHOLD = 0.5         # pixel is tumor if score > 0.5
MIN_BOX = 5             # ignore boxes smaller than 5x5 pixels

app = FastAPI(title="Brain Tumor Inference API")

# compile=False: we only predict, so the custom metrics are not needed.
model = keras.models.load_model(MODEL_PATH, compile=False)


def predict_and_draw_bbox(img_bgr):
    """Same steps as the notebook: resize, normalize, predict, draw red boxes."""
    img = cv2.resize(img_bgr, (IMG_SIZE, IMG_SIZE))
    img_input = np.expand_dims(img / 255.0, axis=0)

    pred = model.predict(img_input, verbose=0)
    mask = (pred > THRESHOLD).astype(np.uint8)[0, :, :, 0]

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    boxes = 0
    clean = np.zeros_like(mask)
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w > MIN_BOX and h > MIN_BOX:
            cv2.rectangle(img_rgb, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.drawContours(clean, [cnt], -1, 1, thickness=-1)
            boxes += 1

    return img_rgb, clean, boxes


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/brain-tumor-detection")
async def brain_tumor_detection(file: UploadFile = File(...)):
    data = await file.read()
    img_bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Could not read the image.")

    img_rgb, mask, boxes = predict_and_draw_bbox(img_bgr)

    # Send the boxed image back as base64 PNG
    ok, png = cv2.imencode(".png", cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))

    return {
        "tumor_detected": boxes > 0,
        "tumor_percent": round(float(mask.mean() * 100), 2),
        "image_png_base64": base64.b64encode(png.tobytes()).decode(),
    }
