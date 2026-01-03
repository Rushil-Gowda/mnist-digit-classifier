from torchvision import datasets, transforms

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

# Download training data
datasets.MNIST(
    root="./data",
    train=True,
    download=True,
    transform=transform
)

# Download test data
datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

print("MNIST dataset downloaded successfully.")

