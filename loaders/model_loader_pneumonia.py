# loaders/model_loader_pneumonia.py
import io
import os
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms

# Path to your model file (adjust name/capitalization)
MODEL_PATH = os.path.join("models", "best_densenet_pneumonia_new2.pth")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Build DenseNet121 architecture (must match training)
def build_densenet121(num_classes=2, pretrained=True):
    model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None)
    num_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Linear(num_features, 512),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(512, num_classes)
    )
    return model

# Load model (handles both state_dict and full-model saves)
def load_pneumonia_model(path=MODEL_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")

    ext = path.split(".")[-1].lower()
    if ext in ("pt", "pth", "bin"):
        # Try to load with torch
        # First try loading as full model
        try:
            model_obj = torch.load(path, map_location=device)
            # if it's a state_dict (dict of tensors), reconstruct model and load
            if isinstance(model_obj, dict):
                model = build_densenet121(num_classes=2, pretrained=False)
                model.load_state_dict(model_obj)
            else:
                # loaded a full model object
                model = model_obj
        except Exception as e_full:
            # fallback: assume state_dict with strict=False
            state = torch.load(path, map_location=device)
            model = build_densenet121(num_classes=2, pretrained=False)
            model.load_state_dict(state, strict=False)
    elif ext in ("h5", "keras"):
        # It's a Keras model — we shouldn't be here for pneumonia, but handle gracefully
        raise RuntimeError("Found Keras model file but this loader expects PyTorch (.pth/.pt).")
    else:
        raise RuntimeError(f"Unsupported model file extension: {ext}")

    model = model.to(device)
    model.eval()
    return model

# instantiate model once
pneumonia_model = load_pneumonia_model(MODEL_PATH)

# transforms same as training
val_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# robust image loader
def load_image_input(x):
    if isinstance(x, str):
        return Image.open(x).convert("RGB")
    if isinstance(x, Image.Image):
        return x.convert("RGB")
    if isinstance(x, np.ndarray):
        arr = x
        if arr.ndim == 3 and arr.shape[2] == 3:
            try:
                import cv2
                arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
            except Exception:
                pass
        return Image.fromarray(arr.astype("uint8")).convert("RGB")
    if isinstance(x, (bytes, bytearray)):
        return Image.open(io.BytesIO(x)).convert("RGB")
    if hasattr(x, "read"):
        data = x.read()
        if isinstance(data, (bytes, bytearray)):
            return Image.open(io.BytesIO(data)).convert("RGB")
    raise ValueError("Unsupported image input type: " + str(type(x)))

# predict function
def predict_pneumonia(image_input):
    pil_img = load_image_input(image_input)
    tensor = val_tf(pil_img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = pneumonia_model(tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy().squeeze().tolist()
        pred_idx = int(np.argmax(probs))
        labels = ["Normal", "Pneumonia"]   # ensure this matches training label order
        pred_label = labels[pred_idx]
        confidence = float(probs[pred_idx] * 100.0)
    return {"label": pred_label, "confidence": confidence, "probs": {"Normal": probs[0], "Pneumonia": probs[1]}}
