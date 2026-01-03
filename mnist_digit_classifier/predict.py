import torch
from torchvision import transforms
from PIL import Image, ImageOps
import numpy as np

from model import DigitClassifier

# --------------------
# Device
# --------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --------------------
# Load trained model
# --------------------
model = DigitClassifier().to(device)
model.load_state_dict(torch.load("saved_model.pth", map_location=device))
model.eval()

def preprocess_image(image_path):
    """
    Preprocess input image to closely match MNIST format
    """
    # Open image
    image = Image.open(image_path).convert("L")

    # Invert (white digit on black)
    image = ImageOps.invert(image)

    # Convert to numpy
    img = np.array(image)

    # Threshold
    img = (img > 50).astype(np.uint8) * 255

    # Get bounding box of digit
    coords = np.column_stack(np.where(img > 0))
    if coords.size == 0:
        raise ValueError("No digit found in image")

    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    img = img[y0:y1, x0:x1]

    # Resize digit to fit in 20x20 box
    image = Image.fromarray(img)
    image.thumbnail((20, 20), Image.Resampling.LANCZOS)

    # Create 28x28 canvas
    canvas = Image.new("L", (28, 28), 0)
    x_offset = (28 - image.size[0]) // 2
    y_offset = (28 - image.size[1]) // 2
    canvas.paste(image, (x_offset, y_offset))

    # Final transform
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    return transform(canvas).unsqueeze(0)

def predict_digit(image_path):
    image = preprocess_image(image_path).to(device)

    with torch.no_grad():
        output = model(image)
        prediction = output.argmax(dim=1).item()

    return prediction

# --------------------
# Run prediction
# --------------------
if __name__ == "__main__":
    image_path = "digit.png"
    digit = predict_digit(image_path)
    print("Predicted digit:", digit)
