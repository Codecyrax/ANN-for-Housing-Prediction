California Housing Price Prediction Using Neural Networks
Project Overview

This project uses Artificial Neural Networks (ANNs) with TensorFlow and Keras to predict California housing prices using the California Housing dataset.

The project explores neural network architecture design, optimization techniques, regression prediction, and binary classification. Different model configurations are tested and evaluated to understand how network architecture and optimization procedures affect model performance.

Project Objectives
Explore and preprocess the California Housing dataset.
Investigate feature distributions and normalize input variables.
Experiment with different neural network architectures.
Compare SGD and Adam optimization procedures.
Develop and evaluate a final regression model.
Convert the regression problem into a binary classification task.
Project Structure

The project is organized into five main sections.

Section A – Data Exploration and Preprocessing
Load the California Housing dataset from a Pickle file.
Split the training data into training and validation sets.
Visualize the distributions of the eight input features and target variable.
Normalize all eight input features using StandardScaler.
Section B – Neural Network Architecture Experiments

Different neural network architectures are tested by varying:

Hidden layers: 1, 2, and 3.
Neurons per hidden layer: 32, 64, and 128.
Activation function: ReLU.
Output activation: Linear.
Optimizer: Adam.
Loss function: Mean Squared Error (MSE).

A total of nine different architectures are evaluated using training and validation losses.

Section C – Optimization Procedure Comparison

Two optimization algorithms are investigated.

Stochastic Gradient Descent (SGD)

Learning rates: 0.001, 0.01, and 0.1.
Momentum values: 0.0, 0.5, and 0.9.
Total configurations: 9.

Adam Optimizer

Learning rates: 0.001, 0.01, and 0.1.
Total configurations: 3.

The results are recorded in Pandas DataFrames to compare training and validation performance.

Section D – Final Regression Model

A final neural network is developed using the following architecture:

Layer	Neurons	Activation
Input	8	-
Hidden Layer 1	64	ReLU
Hidden Layer 2	32	ReLU
Output	1	Linear

The model is trained for up to 100 epochs using the Adam optimizer and Mean Squared Error loss.

Evaluation includes:

Training and validation loss plots.
Final test loss.
Scatter plot comparing actual and predicted housing values.
A reference line representing perfect predictions.

Early stopping is used to help prevent unnecessary training and restore the best-performing model weights.

Section E – Binary Classification

The regression task is converted into a binary classification problem using a threshold of 2.

Class 0: Housing values below 2.
Class 1: Housing values greater than or equal to 2.

The classification model uses:

Two hidden layers with 64 and 32 neurons.
ReLU activation in hidden layers.
Sigmoid activation in the output layer.
Adam optimizer.
Binary Crossentropy loss.
Accuracy as an evaluation metric.

Performance is evaluated using:

Training and validation accuracy plots.
Training and validation loss plots.
Final test loss and accuracy.
Actual versus predicted binary classification scatter plot.
Technologies and Libraries

The project uses the following Python libraries:

Library	Purpose
Python	Programming language
TensorFlow / Keras	Neural network development and training
NumPy	Numerical operations
Pandas	Data handling and result tables
Matplotlib	Data visualization
Scikit-learn	Data splitting and feature normalization
Pickle	Dataset loading
Installation

Clone the repository:

bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git


Navigate into the project directory:

bash
cd YOUR-REPOSITORY


Install the required libraries:

bash
pip install tensorflow numpy pandas matplotlib scikit-learn

Dataset

The project uses the file:

california-housing-dataset.pkl

The dataset contains pre-prepared training and testing data, including eight input features and housing value targets.

Ensure the dataset file is located in the same directory as the Python script before running the project.

Note: The dataset file is required to execute the code and should be included in the repository if its distribution is permitted.

How to Run
Install the required Python libraries.
Download or clone the repository.
Place california-housing-dataset.pkl in the project directory.
Run the Python script:
bash
python california_housing.py

Review the generated graphs, architecture comparison tables, optimizer results, and model evaluation metrics.
Key Learning Outcomes

This project demonstrates:

Data preprocessing and feature standardization.
Neural network architecture experimentation.
Hyperparameter tuning.
Comparison of SGD and Adam optimizers.
Regression model development and evaluation.
Binary classification using neural networks.
Model validation and early stopping.
Data visualization and performance analysis.
Conclusion

This project demonstrates how Artificial Neural Networks can be applied to both regression and binary classification problems using the California Housing dataset.

By comparing different network architectures and optimization configurations, the project investigates how model design and training procedures influence predictive performance.

The final models are evaluated using validation and test data to assess their ability to generalize to unseen examples.

Project: California Housing Price Prediction Using Neural Networks
Language: Python
Framework: TensorFlow / Keras
Application: Regression and Binary Classification
