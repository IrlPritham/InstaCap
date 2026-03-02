import pandas as pd
import numpy as np
import os
import pickle
import string
import random
import csv
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

dataset_dir = "dataset"
data_file = os.path.join(dataset_dir, "data.csv")

def generate_dummy_data():
    os.makedirs(dataset_dir, exist_ok=True)
    print("Generating synthetic data for all 26 letters for verification...")
    with open(data_file, mode='w', newline='') as f:
        writer = csv.writer(f)
        for letter in string.ascii_uppercase:
            for _ in range(50):
                row = [random.random() for _ in range(42)] + [letter]
                writer.writerow(row)

def build_model(input_dim, num_classes):
    model = Sequential([
        Dense(256, activation='relu', input_shape=(input_dim,)),
        Dropout(0.3),
        Dense(128, activation='relu'),
        Dropout(0.3),
        Dense(64, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])
    model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
    return model

def train():
    if not os.path.exists(data_file) or os.path.getsize(data_file) == 0:
        generate_dummy_data()

    df = pd.read_csv(data_file, header=None)
    if df.empty:
        generate_dummy_data()
        df = pd.read_csv(data_file, header=None)
        
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1].values

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)
    with open("label_encoder.pkl", "wb") as f:
        pickle.dump(encoder, f)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    with open("scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y_encoded, test_size=0.2, random_state=42)
    num_classes = len(np.unique(y_encoded))

    model = build_model(42, num_classes)
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

    print("Training the deep neural network...")
    history = model.fit(
        X_train, y_train, 
        epochs=100, 
        batch_size=32, 
        validation_data=(X_test, y_test), 
        callbacks=[early_stop],
        verbose=1
    )

    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"Final Validation Accuracy: {acc*100:.2f}%")
    
    if acc < 0.80:
        print("Accuracy below 80%. Attempting to improve architecture and retrain...")
        model = Sequential([
            Dense(512, activation='relu', input_shape=(42,)),
            Dropout(0.2),
            Dense(256, activation='relu'),
            Dropout(0.2),
            Dense(128, activation='relu'),
            Dense(64, activation='relu'),
            Dense(num_classes, activation='softmax')
        ])
        model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
        model.fit(X_train, y_train, epochs=150, batch_size=32, validation_data=(X_test, y_test), callbacks=[early_stop], verbose=1)
        loss, acc = model.evaluate(X_test, y_test, verbose=0)
        print(f"Improved Final Validation Accuracy: {acc*100:.2f}%")

    model.save("sign_model.h5")
    print("Model saved to sign_model.h5")

if __name__ == "__main__":
    train()
