# model_training.py
import os
import logging

# Mute TensorFlow logs and warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
import tensorflow as tf
tf.get_logger().setLevel('ERROR')
logging.getLogger('tensorflow').setLevel(logging.ERROR)

import numpy as np
from tensorflow.keras import layers, models
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

def generate_seismic_data(samples_per_class=600, length=60):
    """Generates synthetic seismological time-series signals."""
    X = []
    y = []
    t = np.linspace(0, 5, length)
    
    for _ in range(samples_per_class):
        # Class 0: Ambient Seismic Noise (Low chaotic vibrations)
        noise = np.random.normal(0, 0.15, length)
        X.append(noise)
        y.append(0)
        
        # Class 1: Volcanic Tremor (Harmonic, periodic wave)
        noise = np.random.normal(0, 0.08, length)
        tremor = 0.5 * np.sin(4.0 * t) + noise
        X.append(tremor)
        y.append(1)
        
        # Class 2: Tectonic Shockwave (Sudden spike followed by exponential decay)
        noise = np.random.normal(0, 0.08, length)
        # Spike occurs at 1.25 seconds
        shock_envelope = np.where(t >= 1.25, 1.5 * np.exp(-1.5 * (t - 1.25)), 0)
        shockwave = shock_envelope * np.sin(12.0 * t) + noise
        X.append(shockwave)
        y.append(2)
        
    X = np.array(X)
    y = np.array(y)
    
    # Reshape to (samples, timesteps, features)
    X = np.expand_dims(X, axis=-1)
    return X, y

def compile_gru(length=60):
    """Compiles a Gated Recurrent Unit (GRU) sequential network."""
    model = models.Sequential([
        layers.Input(shape=(length, 1)),
        
        # GRU layer processes sequential context steps
        layers.GRU(32, return_sequences=False),
        layers.Dropout(0.2),
        
        # Fully connected head
        layers.Dense(16, activation='relu'),
        layers.Dense(3, activation='softmax') # 3 Geological Classes
    ])
    
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

def main():
    length = 60
    X, y = generate_seismic_data(samples_per_class=800, length=length)
    
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    y_train_cat = to_categorical(y_train, 3)
    y_val_cat = to_categorical(y_val, 3)
    
    model = compile_gru(length)
    model.summary()
    
    print("\nTraining Seismological GRU model...")
    model.fit(
        X_train, y_train_cat,
        epochs=15,
        batch_size=32,
        validation_data=(X_val, y_val_cat),
        verbose=1
    )
    
    model_name = "seismic_gru_model.h5"
    model.save(model_name)
    print(f"\nModel training finished. Saved model artifact as '{model_name}'.")

if __name__ == '__main__':
    main()