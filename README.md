# California Housing Price Prediction with Neural Networks

A TensorFlow/Keras project that uses feed-forward neural networks on the California Housing dataset. It covers hyperparameter exploration (architecture, optimizer, learning rate, momentum), a final regression model, and a binary classification variant ("is the median house value at least $200k?").

## What the script does

The code in `housing_nn.py` is organised into five sections:

| Section | Task |
|---|---|
| **A** | Load the data, create a validation split, plot feature distributions, standardize all 8 features |
| **B** | Compare 9 architectures (1-3 hidden layers x 32/64/128 units) using Adam and early stopping |
| **C** | Compare SGD (learning rate x momentum grid) against Adam (learning rate grid) on a fixed 64-32-1 network |
| **D** | Train the final regression model, plot training/validation loss, evaluate on the test set, plot actual vs predicted |
| **E** | Convert the target to binary (`>= 2`, i.e. $200k+) and train a sigmoid classifier; plot accuracy, loss and test performance |

## Dataset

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

### Expected data format

The script loads `california-housing-dataset.pkl`, which must be a pickled **dictionary** with these keys (NumPy arrays):

```
x_train, y_train, x_test, y_test
```

If your pickle is the raw DataFrame with all 20,640 rows, create the split file once:

```python
import pandas as pd, pickle
from sklearn.model_selection import train_test_split

df = pd.read_pickle('california-housing-raw.pkl')   # the original DataFrame pickle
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

1. Put `housing_nn.py` and `california-housing-dataset.pkl` in the same folder.
2. Run:

```bash
python housing_nn.py
```

Plot windows open at the end of the run (`plt.show()`). Sections B and C train many models, so expect a few minutes on CPU.

Random seeds are fixed (`42`) for NumPy and TensorFlow, so runs are largely reproducible. Small differences can still appear across machines and TensorFlow versions.

## Results

Reference run with an 80/20 train/test split (`random_state=42`):

**Architecture search (Section B, Adam, max 10 epochs)**

| Hidden layers | Units | Val. loss (MSE) |
|---|---|---|
| 1 | 32 / 64 / 128 | 0.407 / 0.447 / 0.539 |
| 2 | 32 / 64 / 128 | 0.349 / 0.429 / 0.356 |
| 3 | 32 / 64 / 128 | 0.352 / **0.310** / 0.311 |

Best: 3 hidden layers x 64 units. Training was capped at 10 epochs, so this comparison is only approximate.

**Optimizer search (Section C, 64-32-1 network, max 50 epochs)**

| Optimizer | Best setting | Val. loss (MSE) |
|---|---|---|
| Adam | learning rate 0.001 | **0.288** |
| SGD | learning rate 0.01, momentum 0.5 | 0.302 |

Notes: SGD with learning rate 0.1 diverged to `NaN` for every momentum value, and SGD with learning rate 0.01 and momentum 0.9 was unstable. Adam performed best at the smallest learning rate.

**Final models (Sections D and E)**

| Task | Metric | Test result |
|---|---|---|
| Regression | MSE | **0.288** |
| Binary classification (value >= $200k) | Accuracy | **87.6%** |
| Binary classification | Binary cross-entropy | 0.290 |

The regression test loss is close to the best validation loss, which suggests the model generalizes well.

## Model details

- **Regression:** `Dense(64, relu) -> Dense(32, relu) -> Dense(1, linear)`, Adam, MSE loss
- **Classification:** `Dense(64, relu) -> Dense(32, relu) -> Dense(1, sigmoid)`, Adam, binary cross-entropy
- **Training:** batch size 32, up to 100 epochs, early stopping on validation loss (patience 12) with best weights restored

## Project structure

```
.
├── housing_nn.py                  # full pipeline (Sections A-E)
├── california-housing-dataset.pkl # split data (dict) - see Dataset section
└── README.md
```

## Possible improvements

- Add regularization (dropout, L2) and learning-rate scheduling
- Train for more epochs in Section B so architectures are compared at convergence
- Evaluate with additional metrics (MAE, R-squared for regression; precision, recall, confusion matrix for classification)
- Compare against a classical baseline such as linear regression or gradient boosting
