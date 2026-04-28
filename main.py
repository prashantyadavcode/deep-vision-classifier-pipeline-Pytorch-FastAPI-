import torchvision.transforms as transforms
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
import torch
import torch.nn as nn

from model import get_model
from utils import train_one_epoch, evaluate


# Transforms
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

# Datasets
train_dataset = ImageFolder(root = 'data/train', transform = transform)
val_dataset = ImageFolder(root = 'data/val', transform = transform)

# DataLoaders
train_loader = DataLoader(train_dataset, batch_size = 32, shuffle = True)
val_loader = DataLoader(val_dataset, batch_size = 32)

# Device
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('Using device:', device)

# Model
model = get_model(len(train_dataset.classes)).to(device)

# Loss + Optimizer
loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr = 0.001)

# Training Loop
epochs = 15

for epoch in range(epochs):
    loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
    acc = evaluate(model, val_loader, device)

    print(f'Epoch {epoch+1}, Loss: {loss:.4f}, Val Acc: {acc:.2f}%')


# Validation
model.eval()
correct = 0
total = 0

with torch.no_grad():
    for images, labels in val_loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

print('Validation Accuracy:', 100 * correct / total)


# Saving Trained Model
torch.save(model.state_dict(), 'model.pth')


# Outputs 

# Using device: cpu
# Epoch 1, Loss: 3.1376, Val Acc: 50.00%
# Epoch 2, Loss: 0.7263, Val Acc: 55.71%
# Epoch 3, Loss: 0.6917, Val Acc: 55.71%
# Epoch 4, Loss: 0.6620, Val Acc: 56.43%
# Epoch 5, Loss: 0.6704, Val Acc: 55.71%
# Epoch 6, Loss: 0.6589, Val Acc: 57.14%
# Epoch 7, Loss: 0.6508, Val Acc: 55.00%
# Epoch 8, Loss: 0.6497, Val Acc: 58.57%
# Epoch 9, Loss: 0.6400, Val Acc: 55.00%
# Epoch 10, Loss: 0.6120, Val Acc: 53.57%
# Epoch 11, Loss: 0.6236, Val Acc: 55.71%
# Epoch 12, Loss: 0.6190, Val Acc: 54.29%
# Epoch 13, Loss: 0.6220, Val Acc: 59.29%
# Epoch 14, Loss: 0.6127, Val Acc: 57.86%
# Epoch 15, Loss: 0.5812, Val Acc: 57.14%
# Validation Accuracy: 60.0

# ** Due to less data, 
# just by increasing data accuracy will increase **