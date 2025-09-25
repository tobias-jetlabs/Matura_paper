# -*- coding: utf-8 -*-
"""MLP CIFAR10"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
import numpy as np
import time as t
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# set seeds for reproducibility
torch.manual_seed(2)
torch.cuda.manual_seed_all(2)

start_time = t.time()

# device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"running on {'gpu (cuda)' if str(device) =='cuda' else 'cpu'}")

# -------------------------
# Fully Connected Network
# -------------------------
class MLP(nn.Module):
    def __init__(self, input_dim=3*32*32, hidden_dims=[2048, 1024, 512], num_classes=10, dropout=0.3):
        super(MLP, self).__init__()
        layers = []
        in_dim = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        x = x.view(x.size(0), -1)  # flatten
        return self.net(x)

# -------------------------
# Data preparation
# -------------------------
batch_size = 256
epochs = 300
learning_rate = 0.01
num_workers = 12
validation_ratio = 0.1
random_seed = 2

normalization_values = [[0.4914, 0.4822, 0.4465],
                        [0.2470, 0.2435, 0.2616]]

train_transforms = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
    transforms.ToTensor(),
    transforms.Normalize(mean=normalization_values[0], std=normalization_values[1])
])

test_transforms = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=normalization_values[0], std=normalization_values[1])
])

train_ds = datasets.CIFAR10('../data', train=True, download=True, transform=train_transforms)
test_ds = datasets.CIFAR10('../data', train=False, download=True, transform=test_transforms)

# train/val split
dataset_size = len(train_ds)
indices = list(range(dataset_size))
split = int(np.floor(validation_ratio * dataset_size))
np.random.seed(random_seed)
np.random.shuffle(indices)
train_indices, val_indices = indices[split:], indices[:split]

train_sampler = torch.utils.data.SubsetRandomSampler(train_indices)
valid_sampler = torch.utils.data.SubsetRandomSampler(val_indices)

train_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size,
                                           sampler=train_sampler, num_workers=num_workers, pin_memory=True)
validation_loader = torch.utils.data.DataLoader(train_ds, batch_size=batch_size,
                                                sampler=valid_sampler, num_workers=num_workers, pin_memory=True)
test_loader = torch.utils.data.DataLoader(test_ds, batch_size=batch_size,
                                          shuffle=False, num_workers=num_workers, pin_memory=True)

# -------------------------
# Model, Optimizer, Loss
# -------------------------
model = MLP().to(device)
optimizer = optim.SGD(model.parameters(), lr=learning_rate,
                      weight_decay=1e-5, momentum=0.9)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
criterion = nn.CrossEntropyLoss()

print(model)
print(f"Total parameters: {sum(p.numel() for p in model.parameters())}")

# -------------------------
# Training loop
# -------------------------
train_errors, train_acc, val_errors, val_acc = [], [], [], []
n_train = len(train_indices)
n_val = len(val_indices)
start_time = t.time()

for epoch in range(epochs):
    epoch_start = t.time()
    model.train()
    total_loss, correct = 0, 0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()

    train_errors.append(total_loss / n_train)
    train_acc.append(correct / n_train)

    # validation
    model.eval()
    val_loss, val_correct = 0, 0
    with torch.no_grad():
        for images, labels in validation_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            val_loss += loss.item() * images.size(0)
            val_correct += (outputs.argmax(1) == labels).sum().item()

    val_errors.append(val_loss / n_val)
    val_acc.append(val_correct / n_val)

    scheduler.step()

    epoch_time = t.time() - epoch_start

    print(f"Epoch {epoch+1}/{epochs} | "
          f"Train Acc: {train_acc[-1]:.4f} | Val Acc: {val_acc[-1]:.4f} | "
          f"Time: {epoch_time:.2f}s")
    

total_training_time = t.time() - start_time    
print(f"Total training Time: {total_training_time}")

# -------------------------
# Plot graphs
# -------------------------
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
ax[0].plot(train_errors, 'r', label="Train")
ax[0].plot(val_errors, 'g', label="Validation")
ax[0].set_title("Cross-Entropy Loss")
ax[0].legend()
ax[1].plot(train_acc, 'r', label="Train")
ax[1].plot(val_acc, 'g', label="Validation")
ax[1].set_title("Accuracy")
ax[1].legend()
plt.show()



# -------------------------
# Final Test Accuracy
# -------------------------
model.eval()
test_correct = 0
all_preds, all_labels = [], []
with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        preds = outputs.argmax(1)
        test_correct += (preds == labels).sum().item()
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

print(f"Test Accuracy: {test_correct / len(test_loader.dataset):.4f}")

# -------------------------
# Confusion Matrix
# -------------------------
cm = confusion_matrix(all_labels, all_preds)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=test_ds.classes)
disp.plot(cmap="Blues", xticks_rotation=45)
plt.show()
