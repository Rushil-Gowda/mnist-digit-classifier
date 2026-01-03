MNIST Digit Classification Pipeline

This project implements a simple machine learning pipeline that takes an image
of a handwritten digit as input and outputs the predicted digit as text.

The model is trained using the MNIST dataset and the focus of the project is on
building a clear end-to-end inference pipeline rather than achieving high accuracy.

What the project does

- Trains a convolutional neural network (CNN) on a subset of the MNIST dataset
- Saves the trained model weights
- Uses the trained model to predict the digit from a given input image
- Outputs the predicted digit as plain text

Pipeline overview

1. An input image of a digit (PNG/JPG) is provided
2. The image is converted to grayscale and resized to 28x28
3. The image is preprocessed to match MNIST format
4. The trained model performs inference
5. The predicted digit (0–9) is printed as text

Dataset usage

- The MNIST dataset is used for training
- Only a small subset of the training data is used for faster training
- The dataset is downloaded locally during training and is not included in the repository

Files in this project

- model.py       : CNN model definition
- train.py       : Script used to train the model (reference)
- predict.py     : Inference pipeline (main deliverable)
- saved_model.pth: Trained model weights
- README.txt     : Project descr
