from fastapi import FastAPI, File, UploadFile
from PIL import Image
import torch
import torchvision.transforms as transforms
import io

from model import get_model

app = FastAPI()

# Load Model
device = 'cuda' if torch.cuda.is_available() else 'cpu'

model = get_model(num_classes = 2) # will adjust if needed
model.load_state_dict(torch.load('model.pth', map_location = device))
model.eval()

# Transform 
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

# Class Name
class_names = ['class1', 'class2']

@app.get("/")
def home():
    return {'message': 'Image Classifier API is running'}

@app.post('/predict')
async def predict(file: UploadFile = File(...)):

    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')

    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        _, predicted = torch.max(outputs, 1)

    return {
        'predicted': class_names[predicted.item()]
    }