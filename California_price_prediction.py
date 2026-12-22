/*
 * Author: Zico (codecyrax)
 * Created: 2023 @ TUGraz
 */

import pickle
import tensorflow as tf
from tensorflow.keras.optimizers import SGD, Adam
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping

# Set random seeds for reproducibility
np.random.seed(42)
tf.keras.utils.set_random_seed(42)


#SECTION A

# Load the dataset
with open('california-housing-dataset.pkl', 'rb') as file:
    data_dict = pickle.load(file)

x_train, y_train = data_dict['x_train'], data_dict['y_train']
x_test, y_test = data_dict['x_test'], data_dict['y_test']

# Construct a validation set
x_train, x_val, y_train, y_val = train_test_split(
    x_train, y_train, test_size=0.2, random_state=42
)

# Investigate feature distributions
feature_names = [
    'Median Income', 'House Age', 'Average Rooms',
    'Average Bedrooms', 'Population', 'Average Occupancy',
    'Latitude', 'Longitude'
]

plt.figure(1, figsize=(15, 10))

for i in range(8):
    plt.subplot(3, 3, i + 1)
    plt.hist(x_train[:, i], bins=30, edgecolor='black')
    plt.title('Distribution of ' + feature_names[i])
    plt.xlabel(feature_names[i])
    plt.ylabel('Frequency')

plt.subplot(3, 3, 9)
plt.hist(y_train, bins=30, edgecolor='black')
plt.title('Distribution of Housing Values')
plt.xlabel('Housing Value')
plt.ylabel('Frequency')

plt.tight_layout()
#plt.show()

# Normalize the data (all 8 features)
scaler = StandardScaler()

x_train = scaler.fit_transform(x_train)
x_val = scaler.transform(x_val)
x_test = scaler.transform(x_test)

print("All 8 features have been normalized.")


#SECTION B

# List to store results
results_list = []

# Loop through different architectures
for hidden_layers in [1, 2, 3]:
    for hidden_units in [32, 64, 128]:

        # Reset random seed for fair comparison
        tf.keras.utils.set_random_seed(42)

        # Build the model
        model = Sequential()
        model.add(Dense(hidden_units, input_dim=8, activation='relu'))

        for _ in range(hidden_layers - 1):
            model.add(Dense(hidden_units, activation='relu'))

        model.add(Dense(1, activation='linear'))

        # Compile the model
        model.compile(optimizer='adam', loss='mean_squared_error')

        # Early stopping
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True
        )

        # Train the model
        history = model.fit(
            x_train, y_train,
            epochs=10,
            batch_size=32,
            validation_data=(x_val, y_val),
            callbacks=[early_stopping],
            verbose=0
        )

        # Get the best training and validation loss
        best_epoch = np.argmin(history.history['val_loss'])

        training_loss = history.history['loss'][best_epoch]
        validation_loss = history.history['val_loss'][best_epoch]

        # Append results to the list
        results_list.append({
            'Hidden Layers': hidden_layers,
            'Hidden Units': hidden_units,
            'Best Epoch': best_epoch + 1,
            'Training Loss': training_loss,
            'Validation Loss': validation_loss
        })

# Create a DataFrame from the results list
results_df = pd.DataFrame(results_list)

# Print the results table
print("\nArchitecture Comparison Results:")
print(results_df)

# Identify the best architecture
best_architecture = results_df.loc[results_df['Validation Loss'].idxmin()]
print("\nBest Architecture:")
print(best_architecture)


#SECTION C

# Define your neural network architecture
def create_model():
    model = Sequential()
    model.add(Dense(64, input_dim=8, activation='relu'))
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='linear'))
    return model

# Lists to store results
results_sgd = []
results_adam = []

# Hyperparameters to test
learning_rates = [0.001, 0.01, 0.1]
momentum_values = [0.0, 0.5, 0.9]

# Test SGD optimizer
for lr in learning_rates:
    for momentum in momentum_values:

        tf.keras.utils.set_random_seed(42)

        model_sgd = create_model()

        model_sgd.compile(
            optimizer=SGD(learning_rate=lr, momentum=momentum),
            loss='mean_squared_error'
        )

        # Early stopping
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=8,
            restore_best_weights=True
        )

        history_sgd = model_sgd.fit(
            x_train, y_train,
            epochs=50,
            batch_size=32,
            validation_data=(x_val, y_val),
            callbacks=[early_stopping],
            verbose=0
        )

        # Get the best training and validation loss
        best_epoch = np.argmin(history_sgd.history['val_loss'])

        results_sgd.append({
            'Learning Rate': lr,
            'Momentum': momentum,
            'Best Epoch': best_epoch + 1,
            'Training Loss': history_sgd.history['loss'][best_epoch],
            'Validation Loss': history_sgd.history['val_loss'][best_epoch]
        })


# Test Adam optimizer
for lr in learning_rates:

    tf.keras.utils.set_random_seed(42)

    model_adam = create_model()

    model_adam.compile(
        optimizer=Adam(learning_rate=lr),
        loss='mean_squared_error'
    )

    # Early stopping
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=8,
        restore_best_weights=True
    )

    history_adam = model_adam.fit(
        x_train, y_train,
        epochs=50,
        batch_size=32,
        validation_data=(x_val, y_val),
        callbacks=[early_stopping],
        verbose=0
    )

    # Get the best training and validation loss
    best_epoch = np.argmin(history_adam.history['val_loss'])

    results_adam.append({
        'Learning Rate': lr,
        'Best Epoch': best_epoch + 1,
        'Training Loss': history_adam.history['loss'][best_epoch],
        'Validation Loss': history_adam.history['val_loss'][best_epoch]
    })


# Create tables
results_sgd_df = pd.DataFrame(results_sgd)
results_adam_df = pd.DataFrame(results_adam)

# Print tables
print("\nSGD Optimization Results:")
print(results_sgd_df)

print("\nAdam Optimization Results:")
print(results_adam_df)

# Identify best optimizer configurations
print("\nBest SGD Configuration:")
print(results_sgd_df.loc[results_sgd_df['Validation Loss'].idxmin()])

print("\nBest Adam Configuration:")
print(results_adam_df.loc[results_adam_df['Validation Loss'].idxmin()])


#SECTION D

# Define your final model architecture
final_model = create_model()

final_model.compile(
    optimizer='adam',
    loss='mean_squared_error'
)

# Early stopping
early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=12,
    restore_best_weights=True
)

# Train the model
history = final_model.fit(
    x_train, y_train,
    epochs=100,
    batch_size=32,
    validation_data=(x_val, y_val),
    callbacks=[early_stopping]
)

# Plot training and validation set errors
plt.figure(2, figsize=(9, 5))

plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')

plt.xlabel('Epoch')
plt.ylabel('Mean Squared Error')
plt.title('Training and Validation Loss')
plt.legend()
plt.grid(True)
#plt.show()

# Evaluate on the test set
test_loss = final_model.evaluate(x_test, y_test)
print(f'Final Test Loss: {test_loss}')

# Scatter plot comparing predictions with ground truth on the test set
predictions = final_model.predict(x_test).flatten()

plt.figure(3, figsize=(7, 7))
plt.scatter(y_test, predictions, alpha=0.5)

# Add perfect prediction reference line
min_value = min(np.min(y_test), np.min(predictions))
max_value = max(np.max(y_test), np.max(predictions))

plt.plot(
    [min_value, max_value],
    [min_value, max_value],
    'r--',
    label='Perfect Prediction'
)

plt.xlabel('True Values')
plt.ylabel('Predictions')
plt.title('Actual vs Predicted Housing Values')
plt.axis('equal')
plt.legend()
plt.grid(True)
#plt.show()


#SECTION E

# Convert regression task to binary classification
y_train_binary = (y_train >= 2).astype(int)
y_val_binary = (y_val >= 2).astype(int)
y_test_binary = (y_test >= 2).astype(int)

# Redefine the model for binary classification
binary_model = Sequential()
binary_model.add(Dense(64, input_dim=8, activation='relu'))
binary_model.add(Dense(32, activation='relu'))
binary_model.add(Dense(1, activation='sigmoid'))  # Sigmoid for binary classification

binary_model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Early stopping
early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=12,
    restore_best_weights=True
)

# Train the binary classification model
history_binary = binary_model.fit(
    x_train, y_train_binary,
    epochs=100,
    batch_size=32,
    validation_data=(x_val, y_val_binary),
    callbacks=[early_stopping]
)

# Plot training and validation set accuracy
plt.figure(4, figsize=(9, 5))

plt.plot(history_binary.history['accuracy'], label='Training Accuracy')
plt.plot(history_binary.history['val_accuracy'], label='Validation Accuracy')

plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Binary Classification Accuracy')
plt.legend()
plt.grid(True)
#plt.show()

# Plot training and validation set loss
plt.figure(5, figsize=(9, 5))

plt.plot(history_binary.history['loss'], label='Training Loss')
plt.plot(history_binary.history['val_loss'], label='Validation Loss')

plt.xlabel('Epoch')
plt.ylabel('Binary Crossentropy Loss')
plt.title('Binary Classification Loss')
plt.legend()
plt.grid(True)
#plt.show()

# Evaluate on the test set
test_loss_binary, test_acc_binary = binary_model.evaluate(
    x_test, y_test_binary
)

print(f'Final Test Loss (Binary): {test_loss_binary}')
print(f'Final Test Accuracy: {test_acc_binary}')

# Scatter plot comparing binary predictions with ground truth on the test set
binary_predictions = (binary_model.predict(x_test).flatten() >= 0.5).astype(int)

plt.figure(6, figsize=(7, 5))

plt.scatter(y_test_binary, binary_predictions, alpha=0.5)

plt.xlabel('True Binary Values')
plt.ylabel('Predicted Binary Values')
plt.title('Binary Classification Performance')
plt.xticks([0, 1])
plt.yticks([0, 1])
plt.grid(True)

plt.show()
