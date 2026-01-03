import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import random

from model import DigitClassifier


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])



full_train_dataset = datasets.MNIST(
    root="./data",
    train=True,
    download=False,  
    transform=transform
)


SUBSET_SIZE = 2000
indices = random.sample(range(len(full_train_dataset)), SUBSET_SIZE)
train_dataset = Subset(full_train_dataset, indices)

train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True
)


model = DigitClassifier().to(device)
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)


EPOCHS = 7

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    avg_loss = running_loss / len(train_loader)
    print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {avg_loss:.4f}")


torch.save(model.state_dict(), "saved_model.pth")
print("Training complete. Model saved as saved_model.pth")
