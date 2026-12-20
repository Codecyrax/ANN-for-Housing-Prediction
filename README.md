Sample : 

California Housing Neural Network
Overview

This project applies Artificial Neural Networks (ANNs) to the California Housing dataset using Python, TensorFlow and Keras. It explores regression, binary classification, neural network architecture design and optimization techniques.

Project Sections
Section A – Data Exploration and Preprocessing: Loads the Pickle dataset, creates training and validation sets, visualizes feature distributions and standardizes all eight input features using StandardScaler.
Section B – Architecture Comparison: Tests nine neural network architectures using 1–3 hidden layers and 32, 64 or 128 neurons. Compares training and validation loss.
Section C – Optimization Comparison: Evaluates SGD and Adam using different learning rates and SGD momentum values. Uses early stopping to monitor validation performance.
Section D – Regression: Builds a final neural network with 64 and 32 hidden neurons to predict housing values. Evaluates test loss and compares actual versus predicted values.
Section E – Binary Classification: Converts housing values into two classes using a threshold of 2. Trains a neural network with sigmoid activation and evaluates classification loss and accuracy.
Model Architecture

The main regression architecture consists of:

Input layer: 8 features
Hidden layer 1: 64 neurons (ReLU)
Hidden layer 2: 32 neurons (ReLU)
Output layer: 1 neuron (Linear)

The binary classification model uses the same hidden-layer structure with a Sigmoid output layer.

Technologies Used
Python
TensorFlow / Keras
NumPy
Pandas
Matplotlib
Scikit-learn
Pickle
How to Run
Clone this repository.
Install dependencies:
bash
pip install tensorflow numpy pandas matplotlib scikit-learn

Place california-housing-dataset.pkl in the project directory.
Run the Python script:
bash
python california_housing.py

Dataset

California Housing dataset, originally obtained from Kaggle and converted into Pickle format for loading and preprocessing.

Key Concepts

Artificial Neural Networks, regression, binary classification, feature standardization, hyperparameter experimentation, SGD, Adam and early stopping.
