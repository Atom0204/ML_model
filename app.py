# app.py

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import JSONResponse
import torch
from PIL import Image
from torchvision import transforms
from model_def import build_model

# ------------------ CONFIG ------------------ #
DEVICE = torch.device("cpu")  # change to "cuda" if GPU available
MODEL_PATH = "best_model.pth"
IMAGE_SIZE = 224

# ------------------ LOAD CHECKPOINT ------------------ #
checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
num_classes = len(checkpoint["class_mapping"])
class_mapping = checkpoint["class_mapping"]

# Build model and load weights
model = build_model(num_classes, pretrained=False)
model.load_state_dict(checkpoint["model_state"])
model.to(DEVICE)
model.eval()

# ------------------ IMAGE TRANSFORM ------------------ #
transform = transforms.Compose([
    transforms.Resize(int(IMAGE_SIZE * 1.14)),
    transforms.CenterCrop(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# ------------------ FASTAPI APP ------------------ #
app = FastAPI(title="Food Classifier API")

@app.get("/")
def read_root():
    return {"message": "Food Classifier API is running!"}

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    try:
        # Load image
        image = Image.open(file.file).convert("RGB")
        x = transform(image).unsqueeze(0).to(DEVICE)

        # Predict
        with torch.no_grad():
            outputs = model(x)
            probs = torch.softmax(outputs, dim=1)
            conf, pred_idx = probs.max(1)
            pred_idx = pred_idx.item()
            conf = conf.item()

        pred_class = class_mapping[str(pred_idx)]

        return JSONResponse(content={
            "prediction": pred_class,
            "confidence": round(conf, 4)
        })

    except Exception as e:
        return JSONResponse(content={"error": str(e)}, status_code=500)
