import os
import tensorflow as tf
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image

MRI_MODEL_PATH = "models/densenet_mri_se_model.h5"
CT_MODEL_PATH  = "models/densenet_multiscale_se_model.h5"

mri_model = load_model(MRI_MODEL_PATH)
ct_model  = load_model(CT_MODEL_PATH)

# ------------- DEFINE CLASSES --------------------
mri_classes = ["No Tumor", "Tumor"]
ct_classes  = ["No Tumor", "Tumor"]

# -------------------------------------------------
# Detect MRI or CT based on brightness
# -------------------------------------------------
def detect_image_type_from_array(img_array):

    gray = np.mean(img_array)
    return "MRI" if gray < 100 else "CT"

# -------------------------------------------------
# MAIN: predict from uploaded image (array from Streamlit)
# -------------------------------------------------
def predict_brain_tumor(image_array):

    # Detect type automatically
    try:
        img_type = detect_image_type_from_array(image_array)
    except:
        img_type = "MRI"

    if img_type == "MRI":
        model = mri_model
        classes = mri_classes
        color_mode = "rgb"
    else:
        model = ct_model
        classes = ct_classes
        color_mode = "grayscale"

    # Preprocess
    img = Image.fromarray(image_array).resize((224, 224))

    if color_mode == "grayscale":
        img = img.convert("L")
        img = tf.image.grayscale_to_rgb(tf.expand_dims(tf.keras.utils.img_to_array(img), 0))
    else:
        img = tf.keras.utils.img_to_array(img)
        img = tf.expand_dims(img, 0)

    img = tf.cast(img, tf.float32) / 255.0

    preds = model.predict(img)
    idx = np.argmax(preds)

    return {
        "label": classes[idx],
        "confidence": float(np.max(preds)),
        "type": img_type
    }