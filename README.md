# CNN Custom Image Classifier (PyTorch, FastAPI)

This project implements an end-to-end deep learning pipeline using PyTorch to classify custom images into different categories using a Convolutional Neural Network (CNN), along with a FastAPI-based deployment for real-time inference.

---

## Overview

This project covers:

- Custom dataset handling  
- Image preprocessing and augmentation  
- CNN model design  
- Training and evaluation  
- Modular code structure  
- Model deployment using FastAPI  

---

## Project Structure

customer_image_classifier/

data/
    train/
        class1/
        class2/
    val/
        class1/
        class2/

model.py        # Model architecture  
utils.py        # Training and evaluation utilities  
main.py         # Training pipeline  
app.py          # FastAPI deployment  
model.pth       # Saved trained model  
README.md

---

## Model Architecture

The model is a Convolutional Neural Network consisting of:

- Convolutional layers for feature extraction  
- Batch Normalization for stable training  
- ReLU activation for non-linearity  
- MaxPooling for dimensionality reduction  
- Dropout for regularization  
- Fully connected layers for classification  

---

## Data Pipeline

- Images are resized to 128x128  
- Converted to tensors  
- Normalized for stable training  
- Data augmentation applied (horizontal flip)  

---

## Training Details

- Loss Function: CrossEntropyLoss  
- Optimizer: Adam  
- Batch Size: 32  
- Epochs: 15  
- Device: CPU / GPU (if available)  

---

## Results

Using device: cpu  
Epoch 1, Loss: 3.1376, Val Acc: 50.00%  
Epoch 2, Loss: 0.7263, Val Acc: 55.71%  
Epoch 3, Loss: 0.6917, Val Acc: 55.71%  
Epoch 4, Loss: 0.6620, Val Acc: 56.43%  
Epoch 5, Loss: 0.6704, Val Acc: 55.71%  
Epoch 6, Loss: 0.6589, Val Acc: 57.14%  
Epoch 7, Loss: 0.6508, Val Acc: 55.00%  
Epoch 8, Loss: 0.6497, Val Acc: 58.57%  
Epoch 9, Loss: 0.6400, Val Acc: 55.00%  
Epoch 10, Loss: 0.6120, Val Acc: 53.57%  
Epoch 11, Loss: 0.6236, Val Acc: 55.71%  
Epoch 12, Loss: 0.6190, Val Acc: 54.29%  
Epoch 13, Loss: 0.6220, Val Acc: 59.29%  
Epoch 14, Loss: 0.6127, Val Acc: 57.86%  
Epoch 15, Loss: 0.5812, Val Acc: 57.14%  

Final Validation Accuracy: 60.0%

---

## Observations

- The model demonstrates consistent learning with decreasing loss  
- Validation accuracy stabilizes around 55–60%  
- Performance is primarily constrained by dataset size and quality  

---

## Model Deployment (FastAPI)

Run the API:

uvicorn app:app --reload --port 8001

Open in browser:

http://127.0.0.1:8001/docs

Endpoints:

GET / → Health check  
POST /predict → Upload image and receive predicted class  

---

## How to Run

1. Install dependencies  
   pip install torch torchvision fastapi uvicorn pillow  

2. Prepare dataset  

   data/train/class1/  
   data/train/class2/  
   data/val/class1/  
   data/val/class2/  

3. Train model  
   python3 main.py  

4. Run API  
   uvicorn app:app --reload --port 8001  

---

## Future Improvements

- Increase dataset size  
- Add more classes  
- Use transfer learning  
- Hyperparameter tuning  
- Deploy API to cloud  

---

## Author

Prashant Yadav
