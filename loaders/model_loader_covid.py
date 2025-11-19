import os
import numpy as np
import cv2
import streamlit as st
from typing import Dict, Any

# --- Dependency Imports ---
try:
    from tensorflow.keras.models import load_model as keras_load_model

    KERAS_AVAILABLE = True
except ImportError:
    keras_load_model = None
    KERAS_AVAILABLE = False

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:
    torch = None
    TORCH_AVAILABLE = False

# --- Configuration ---
# IMPORTANT: Adjust this path and file name if necessary
MODEL_PATH = os.path.join("models", "vgg16_covid_final.h5")
TARGET_SIZE = (224, 224)

# FIX: Model returns 3 probabilities, so LABELS must have 3 elements.
# The order must match your model's training order (e.g., [Normal, Other_Pneumonia, COVID])
LABELS = ["Normal", "Non-COVID", "COVID-19"]


# --- Model Loading with Streamlit Caching ---
@st.cache_resource
def load_covid_model() -> Dict[str, Any]:
    """Loads and caches the COVID-19 model only once when the app starts."""
    st.info("Loading COVID-19 Model... (This will only happen once)")

    ext = MODEL_PATH.split(".")[-1].lower()

    # Keras/TensorFlow Model Loading (.h5, .keras)
    if ext in ("h5", "keras") and KERAS_AVAILABLE:
        try:
            model = keras_load_model(MODEL_PATH)
            return {"type": "keras", "model": model}
        except Exception as e:
            raise RuntimeError(f"Error loading Keras model from {MODEL_PATH}: {e}")

    # PyTorch Model Loading (.pt, .pth)
    elif ext in ("pt", "pth") and TORCH_AVAILABLE:
        try:
            model = torch.load(MODEL_PATH, map_location=torch.device('cpu'))

            if not isinstance(model, torch.nn.Module):
                raise TypeError("PyTorch object loaded but is not a Module.")

            model.eval()
            return {"type": "torch", "model": model}

        except Exception as e:
            raise RuntimeError(
                f"Error loading PyTorch model from {MODEL_PATH}: {e}. If this is a state_dict, the class definition must be present here.")

    else:
        raise RuntimeError(
            f"Cannot load COVID model from {MODEL_PATH}. Check file extension and ensure TensorFlow/PyTorch are installed."
        )


# --- Preprocessing Function ---
def preprocess(img_bgr: np.ndarray) -> np.ndarray:
    """Converts BGR image to RGB, resizes, and normalizes for model input."""
    # Convert BGR (from cv2.imdecode) to RGB
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, TARGET_SIZE)
    img = img.astype("float32") / 255.0
    return img


# --- Prediction Function ---
def predict_covid(img_bgr: np.ndarray, modality: str = None) -> Dict[str, Any]:
    """Preprocesses the image and runs inference on the cached model."""

    # 1. Get the cached model
    model_data = load_covid_model()
    model_type = model_data["type"]
    model = model_data["model"]

    # 2. Preprocess the image
    x = preprocess(img_bgr)

    # 3. Run Inference
    if model_type == "keras":
        # Add batch dimension (1, H, W, C) and get raw output
        prediction_output = model.predict(np.expand_dims(x, 0))

        # Flatten the output to a 1D array of probabilities (e.g., [0.9, 0.05, 0.05])
        pred = prediction_output.flatten()

    elif model_type == "torch":
        # PyTorch requires (B, C, H, W) format
        t = torch.tensor(np.transpose(x, (2, 0, 1))[None, ...], dtype=torch.float32)
        with torch.no_grad():
            prediction_output = model(t).cpu().numpy()

        # Take the prediction for the first item in the batch and flatten
        pred = prediction_output[0].flatten()

    else:
        raise RuntimeError("Model type not recognized after successful loading.")

    # 4. Robust Post-processing (The final check)

    # Check if the number of predicted classes matches the LABELS list length
    if len(pred) != len(LABELS):
        # This will now only fail if the model outputs something other than 3 (like 4 or 2)
        raise RuntimeError(
            f"Model output shape mismatch. Expected {len(LABELS)} classes, but model returned {len(pred)} probabilities."
        )

    # Find the index of the highest probability
    idx = int(pred.argmax())

    # Return the result
    return {"label": LABELS[idx], "confidence": float(pred[idx])}