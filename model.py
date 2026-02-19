"""
LSTM model for cryptocurrency price prediction.
Designed to run efficiently on CPU.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from typing import Tuple, Optional


class CryptoPricePredictor:
    """LSTM-based model for predicting cryptocurrency prices."""
    
    def __init__(
        self,
        sequence_length: int = 60,
        n_features: int = 5,
        prediction_horizon: int = 1,
        predict_direction: bool = False,
        lstm_units: Optional[list] = None,
        dropout_rate: float = 0.2
    ):
        """
        Initialize the model.
        
        Args:
            sequence_length: Number of historical candles to use as input
            n_features: Number of features per time step
            prediction_horizon: Number of future candles to predict
            predict_direction: If True, predict direction (binary) instead of price
            lstm_units: List of LSTM units per layer
            dropout_rate: Dropout rate for regularization
        """
        self.sequence_length = sequence_length
        self.n_features = n_features
        self.prediction_horizon = prediction_horizon
        self.predict_direction = predict_direction
        self.lstm_units = lstm_units if lstm_units is not None else [64, 32]
        self.dropout_rate = dropout_rate
        self.model = None
        self.history = None
    
    def build_model(self) -> keras.Model:
        """Build the LSTM model architecture."""
        model = keras.Sequential()
        
        # First LSTM layer with return_sequences=True
        model.add(layers.LSTM(
            self.lstm_units[0],
            return_sequences=len(self.lstm_units) > 1,
            input_shape=(self.sequence_length, self.n_features)
        ))
        model.add(layers.Dropout(self.dropout_rate))
        
        # Additional LSTM layers (only the last one returns a single vector)
        remaining = self.lstm_units[1:]
        for i, units in enumerate(remaining):
            is_last = (i == len(remaining) - 1)
            model.add(layers.LSTM(
                units,
                return_sequences=not is_last
            ))
            model.add(layers.Dropout(self.dropout_rate))
        
        # Dense layers
        model.add(layers.Dense(32, activation='relu'))
        model.add(layers.Dropout(self.dropout_rate))
        
        # Output layer
        if self.predict_direction:
            # Binary classification: up (1) or down (0)
            model.add(layers.Dense(self.prediction_horizon, activation='sigmoid'))
            model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=0.001),
                loss='binary_crossentropy',
                metrics=['accuracy']
            )
        else:
            # Regression: predict price values
            model.add(layers.Dense(self.prediction_horizon * self.n_features))
            model.add(layers.Reshape((self.prediction_horizon, self.n_features)))
            model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=0.001),
                loss='mse',
                metrics=['mae']
            )
        
        self.model = model
        return model
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 50,
        batch_size: int = 32,
        verbose: int = 1
    ) -> keras.callbacks.History:
        """
        Train the model.
        
        Args:
            X_train: Training input sequences
            y_train: Training targets
            X_val: Validation input sequences (optional)
            y_val: Validation targets (optional)
            epochs: Number of training epochs
            batch_size: Batch size
            verbose: Verbosity level
            
        Returns:
            Training history
        """
        if self.model is None:
            self.build_model()
        
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss' if X_val is not None else 'loss',
                patience=10,
                restore_best_weights=True,
                verbose=verbose
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss' if X_val is not None else 'loss',
                factor=0.5,
                patience=5,
                min_lr=1e-6,
                verbose=verbose
            )
        ]
        
        validation_data = (X_val, y_val) if X_val is not None else None
        
        self.history = self.model.fit(
            X_train,
            y_train,
            validation_data=validation_data,
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=verbose
        )
        
        return self.history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions.
        
        Args:
            X: Input sequences
            
        Returns:
            Predictions
        """
        if self.model is None:
            raise ValueError("Model must be built and trained before prediction")
        
        return self.model.predict(X, verbose=0)
    
    def predict_next_n(self, last_sequence: np.ndarray) -> np.ndarray:
        """
        Predict the next N candles given the last sequence.
        
        Args:
            last_sequence: Last sequence of historical data (sequence_length, n_features)
            
        Returns:
            Predictions for next N candles
        """
        if last_sequence.shape[0] != self.sequence_length:
            raise ValueError(
                f"Input sequence length ({last_sequence.shape[0]}) "
                f"must match model sequence length ({self.sequence_length})"
            )
        
        X = last_sequence.reshape(1, self.sequence_length, self.n_features)
        predictions = self.predict(X)
        
        return predictions[0]
    
    def save(self, filepath: str):
        """Save the model to disk."""
        if self.model is None:
            raise ValueError("No model to save")
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load(self, filepath: str):
        """Load a model from disk."""
        self.model = keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")
    
    def summary(self):
        """Print model summary."""
        if self.model is None:
            self.build_model()
        self.model.summary()


if __name__ == "__main__":
    # Test model creation
    model = CryptoPricePredictor(
        sequence_length=60,
        n_features=5,
        prediction_horizon=3,
        predict_direction=False
    )
    model.summary()
