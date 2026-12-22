# California Housing Price Prediction with Neural Networks
## Project Overview

This project uses Artificial Neural Networks (ANNs) with TensorFlow and Keras to predict California housing prices using the California Housing dataset.

The project explores neural network architecture design, optimization techniques, regression prediction, and binary classification. Different model configurations are tested and evaluated to understand how network architecture and optimization procedures affect model performance.

## Project Objectives
Explore and preprocess the California Housing dataset.
Investigate feature distributions and normalize input variables.
Experiment with different neural network architectures.
Compare SGD and Adam optimization procedures.
Develop and evaluate a final regression model.
Convert the regression problem into a binary classification task.
Project Structure
The project is organized into five main sections.

## What the script does
The code in `California_price_prediction.py` is organised into five sections:

| Section | Task |
|---|---|
| **A** | Load the data, create a validation split, plot feature distributions, standardize all 8 features |
| **B** | Compare 9 architectures (1-3 hidden layers x 32/64/128 units) using Adam and early stopping |
| **C** | Compare SGD (learning rate x momentum grid) against Adam (learning rate grid) on a fixed 64-32-1 network |
| **D** | Train the final regression model, plot training/validation loss, evaluate on the test set, plot actual vs predicted |
| **E** | Convert the target to binary (`>= 2`, i.e. $200k+) and train a sigmoid classifier; plot accuracy, loss and test performance |

## Installation
Clone the repository:

```bash
git clone https://github.com/codecyrax/ANN-for-Housing-Prediction.git
```
Navigate into the project directory:

```bash
cd ANN-for-Housing-Prediction
```
Install the required libraries:

```bash
pip install tensorflow numpy pandas matplotlib scikit-learn
```

## Dataset
The project uses the file:

- california-housing-dataset.pkl

The California Housing dataset has 20,640 districts, 8 numeric features and one target:

| Feature | Description |
|---|---|
| `MedInc` | Median income in the block group |
| `HouseAge` | Median house age |
| `AveRooms` | Average rooms per household |
| `AveBedrms` | Average bedrooms per household |
| `Population` | Block group population |
| `AveOccup` | Average household occupancy |
| `Latitude` / `Longitude` | Location |
| `MedHouseVal` (target) | Median house value, in units of $100,000 |


Run the following command to download and extract `california_housing.csv`:
```bash
#!/bin/bash
curl -L -o ~/Downloads/california-housing-dataset.zip\
  https://www.kaggle.com/api/v1/datasets/download/shraddha4ever20/california-housing-dataset
  ```
### Expected data format

A predefined `california-housing-dataset.pkl` is added to this folder for testing.

But if you download the raw file from Kaggle, this script loads the downloaded `california-housing.csv` file and converts it to `.pkl`, which must be a pickled **dictionary** with these keys (NumPy arrays):

```
x_train, y_train, x_test, y_test
```
```python
import pandas as pd, pickle
from sklearn.model_selection import train_test_split

df = pd.read_csv('california-housing.csv')    # your kaggel CSV file name

target = 'MedHouseVal'                        # change to your target column name
X = df.drop(columns=target).values            # 8 feature columns
y = df[target].values

x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42      # 80% train / 20% test
)

with open('california-housing-dataset.pkl', 'wb') as f:
    pickle.dump({'x_train': x_train, 'y_train': y_train,
                 'x_test': x_test, 'y_test': y_test}, f)

print(x_train.shape, x_test.shape)            # expect (16512, 8) (4128, 8)
```

If your pickle is the raw DataFrame with all 20,640 rows, create the split file yourself using:

```python
import pandas as pd, pickle
from sklearn.model_selection import train_test_split

df = pd.read_pickle('california-housing-split.pkl')
X = df.drop(columns='MedHouseVal').values
y = df['MedHouseVal'].values
x_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

with open('california-housing-dataset.pkl', 'wb') as f:
    pickle.dump({'x_train': x_train, 'y_train': y_train,
                 'x_test': x_test, 'y_test': y_test}, f)
```


A further 20% of the training set is held out inside the script as the validation set. Features are standardized with a `StandardScaler` fitted on the training data only, so there is no leakage into validation or test.


## Getting started

### Requirements

- Python 3.9 - 3.13
- TensorFlow, scikit-learn, pandas, NumPy, Matplotlib

```bash
pip install tensorflow scikit-learn pandas numpy matplotlib
```

### Run

1. Put `California_price_prediction.py` and `california-housing-dataset.pkl` in the same folder.
2. Run:

```bash
California_price_prediction.py
```

Plot windows open at the end of the run (`plt.show()`). Sections B and C train many models, so expect a few minutes on CPU.

Random seeds are fixed (`42`) for NumPy and TensorFlow, so runs are largely reproducible. Small differences can still appear across machines and TensorFlow versions.

## Model details

- **Regression:** `Dense(64, relu) -> Dense(32, relu) -> Dense(1, linear)`, Adam, MSE loss
- **Classification:** `Dense(64, relu) -> Dense(32, relu) -> Dense(1, sigmoid)`, Adam, binary cross-entropy
- **Training:** batch size 32, up to 100 epochs, early stopping on validation loss (patience 12) with best weights restored

## Key Learning Outcomes

<img width="1109" height="748" alt="feature_histograms" src="https://github.com/user-attachments/assets/4bb7ccd7-08f5-4aa5-b26b-abb9d3dcee80" />
<img width="700" height="700" alt="actual_vs_predicted" src="https://github.com/user-attachments/assets/473ef888-8482-4231-9562-43fd8580d612" />
<img width="900" height="500" alt="classification_accuracy" src="https://github.com/user-attachments/assets/8fa24a76-6196-48f4-93e8-027e977d5fc2" />
<img width="900" height="500" alt="classification_loss" src="https://github.com/user-attachments/assets/eb6f866c-fd92-45a8-ab8e-3562463909ec" />
<img width="700" height="500" alt="classification_performance" src="https://github.com/user-attachments/assets/413390a2-6057-4e14-a68f-f8ad2881c3ef" />
<img width="900" height="500" alt="regression_loss" src="https://github.com/user-attachments/assets/417997ad-20e2-494e-80af-2c4af8609313" />

This project demonstrates:

Data preprocessing and feature standardization.
Neural network architecture experimentation.
Hyperparameter tuning.
Comparison of SGD and Adam optimizers.
Regression model development and evaluation.
Binary classification using neural networks.
Model validation and early stopping.
Data visualization and performance analysis.


## Project structure

```
.
├── California_price_prediction.py               # full pipeline (Sections A-E)
├── california-housing-dataset.pkl             # split data (dict) - see Dataset section
└── README.md
```

## Conclusion
This project demonstrates how Artificial Neural Networks can be applied to both regression and binary classification problems using the California Housing dataset.

By comparing different network architectures and optimization configurations, the project investigates how model design and training procedures influence predictive performance.

The final models are evaluated using validation and test data to assess their ability to generalize to unseen examples.

(c)Codecyrax
