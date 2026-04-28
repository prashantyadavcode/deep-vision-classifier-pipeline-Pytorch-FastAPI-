import torch.nn as nn

def get_model(num_classes):
    model = nn.Sequential(
        nn.Conv2d(3, 16, 3),
        nn.BatchNorm2d(16),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Conv2d(16, 32, 3),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.MaxPool2d(2),

        nn.Flatten(),
        nn.Linear(32 * 30 * 30, 128),
        nn.ReLU(),
        nn.Dropout(0.5),

        nn.Linear(128, num_classes)
    )
    return model