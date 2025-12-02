from fastapi import FastAPI, File, UploadFile
import timm
import torch
from PIL import Image
import io
import urllib.request

from timm.data import resolve_data_config
from timm.data.transforms_factory import create_transform

app = FastAPI()

model = timm.create_model('efficientnet_b0', pretrained=True)
model.eval()


config = resolve_data_config({}, model=model)
transform = create_transform(**config)

# 4. Load ImageNet Labels (so we return "cat" instead of "class 281")
url, filename = ("https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt", "imagenet_classes.txt")
try:
    urllib.request.urlretrieve(url, filename)
    with open(filename, "r") as f:
        categories = [s.strip() for s in f.readlines()]
except:
    print("Could not download labels, returning raw indices.")
    categories = None

print("Model loaded successfully")

@app.get("/")
async def root():
    return {"message": "Hello World"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    image_data = await file.read()
    image = Image.open(io.BytesIO(image_data)).convert('RGB')
    
    input_tensor = transform(image).unsqueeze(0)
    
    with torch.no_grad():
        output = model(input_tensor)
        
        probabilities = torch.nn.functional.softmax(output[0], dim=0)
        confidence, cat_id = torch.topk(probabilities, 1)
        
    if categories:
        label = categories[cat_id[0]]
    else:
        label = str(cat_id[0].item())
        
    return {
        "label": label, 
        "confidence": float(confidence[0]),
        "class_id": int(cat_id[0])
    }
