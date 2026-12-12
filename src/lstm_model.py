"""
LSTM-based sequence model for temporal pattern recognition (Advanced Feature).
"""
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from sklearn.model_selection import train_test_split
import pickle


class LSTMPerformanceModel:
    """LSTM model for sequence-based performance prediction."""
    
    def __init__(self, sport: str, sequence_length: int = 30, num_features: int = 6):
        """
        Initialize LSTM model.
        
        Args:
            sport: 'long_jump' or 'high_jump'
            sequence_length: Number of frames in sequence
            num_features: Number of features per frame
        """
        self.sport = sport
        self.sequence_length = sequence_length
        self.num_features = num_features
        self.model = None
        self._build_model()
    
    def _build_model(self):
        """Build LSTM architecture."""
        self.model = Sequential([
            LSTM(64, input_shape=(self.sequence_length, self.num_features), 
                 return_sequences=True),
            Dropout(0.2),
            
            LSTM(32, return_sequences=False),
            Dropout(0.2),
            
            Dense(16, activation='relu'),
            Dense(1)  # Regression output
        ])
        
        self.model.compile(
            optimizer='adam',
            loss='mse',
            metrics=['mae']
        )
    
    def train(self, X: np.ndarray, y: np.ndarray, 
              epochs: int = 50, batch_size: int = 16):
        """
        Train LSTM model.
        
        Args:
            X: Sequence data (n_samples, sequence_length, num_features)
            y: Target labels (n_samples,)
            epochs: Training epochs
            batch_size: Batch size
        """
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        early_stop = keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        )
        
        history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=[early_stop],
            verbose=1
        )
        
        return history
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions on sequence data."""
        return self.model.predict(X)
    
    def save_weights(self, path: str):
        """Save model weights."""
        self.model.save_weights(path)
    
    def load_weights(self, path: str):
        """Load model weights."""
        self.model.load_weights(path)


if __name__ == "__main__":
    print("LSTM model module loaded. Use in pipeline for temporal analysis.")
