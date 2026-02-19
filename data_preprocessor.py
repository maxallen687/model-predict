"""
Data preprocessing module for cryptocurrency price prediction.
Handles feature engineering, scaling, and sequence creation for time series models.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from typing import Tuple, Optional


class DataPreprocessor:
    """Preprocesses OHLCV data for ML models."""
    
    OHLCV_COLS = ['open', 'high', 'low', 'close', 'volume']
    INDICATOR_COLS = [
        'price_change', 'high_low_ratio', 'close_open_ratio',
        'sma_7', 'sma_14', 'sma_30',
        'rsi',
        'macd', 'macd_signal', 'macd_hist',
        'bb_middle', 'bb_upper', 'bb_lower', 'bb_width',
        'volume_sma', 'volume_ratio'
    ]
    
    def __init__(self, scaler_type: str = "minmax", feature_cols: Optional[list] = None):
        """
        Initialize preprocessor.
        
        Args:
            scaler_type: 'minmax' or 'standard'
            feature_cols: List of columns to use as features. If None, determined by add_indicators.
        """
        self.scaler_type = scaler_type
        self.scaler = MinMaxScaler() if scaler_type == "minmax" else StandardScaler()
        self._user_feature_cols = feature_cols
        self.feature_cols = feature_cols or list(self.OHLCV_COLS)
        self.close_col_index = None
        self.is_fitted = False
    
    def add_technical_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add technical indicators as features.
        
        Args:
            df: DataFrame with OHLCV data
            
        Returns:
            DataFrame with additional technical indicators
        """
        df = df.copy()
        
        # Price change features
        df['price_change'] = df['close'].pct_change()
        df['high_low_ratio'] = df['high'] / df['low']
        df['close_open_ratio'] = df['close'] / df['open']
        
        # Moving averages
        df['sma_7'] = df['close'].rolling(window=7).mean()
        df['sma_14'] = df['close'].rolling(window=14).mean()
        df['sma_30'] = df['close'].rolling(window=30).mean()
        
        # RSI (Relative Strength Index)
        df['rsi'] = self._calculate_rsi(df['close'], period=14)
        
        # MACD
        ema_12 = df['close'].ewm(span=12, adjust=False).mean()
        ema_26 = df['close'].ewm(span=26, adjust=False).mean()
        df['macd'] = ema_12 - ema_26
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']
        
        # Bollinger Bands
        df['bb_middle'] = df['close'].rolling(window=20).mean()
        bb_std = df['close'].rolling(window=20).std()
        df['bb_upper'] = df['bb_middle'] + (bb_std * 2)
        df['bb_lower'] = df['bb_middle'] - (bb_std * 2)
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
        
        # Volume features
        df['volume_sma'] = df['volume'].rolling(window=20).mean()
        df['volume_ratio'] = df['volume'] / df['volume_sma']
        
        # Drop rows with NaN values (from rolling calculations)
        df = df.dropna()
        
        return df
    
    @staticmethod
    def _calculate_rsi(prices: pd.Series, period: int = 14) -> pd.Series:
        """Calculate Relative Strength Index."""
        delta = prices.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / loss
        rsi = 100 - (100 / (1 + rs))
        return rsi
    
    def prepare_features(self, df: pd.DataFrame, add_indicators: bool = True) -> pd.DataFrame:
        """
        Prepare features for model training.
        
        Args:
            df: DataFrame with OHLCV data
            add_indicators: Whether to add technical indicators
            
        Returns:
            DataFrame with prepared features
        """
        if add_indicators:
            df = self.add_technical_indicators(df)
        
        if self._user_feature_cols is not None:
            available_cols = [col for col in self._user_feature_cols if col in df.columns]
        elif add_indicators:
            available_cols = [col for col in self.OHLCV_COLS + self.INDICATOR_COLS if col in df.columns]
        else:
            available_cols = [col for col in self.OHLCV_COLS if col in df.columns]
        
        if not available_cols:
            available_cols = list(self.OHLCV_COLS)
        
        self.feature_cols = available_cols
        self.close_col_index = available_cols.index('close') if 'close' in available_cols else None
        
        return df[available_cols]
    
    def scale_data(self, data: np.ndarray, fit: bool = False) -> np.ndarray:
        """
        Scale data using the configured scaler.
        
        Args:
            data: Data to scale (2D array)
            fit: Whether to fit the scaler (use True for training data)
            
        Returns:
            Scaled data
        """
        if fit:
            scaled_data = self.scaler.fit_transform(data)
            self.is_fitted = True
        else:
            if not self.is_fitted:
                raise ValueError("Scaler must be fitted before transforming test data")
            scaled_data = self.scaler.transform(data)
        
        return scaled_data
    
    def create_sequences(
        self, 
        data: np.ndarray, 
        sequence_length: int, 
        prediction_horizon: int = 1,
        predict_direction: bool = False
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create sequences for time series prediction.
        
        Args:
            data: Scaled feature data (2D array: samples x features)
            sequence_length: Number of time steps to use as input
            prediction_horizon: Number of future candles to predict
            predict_direction: If True, predict direction (up/down) instead of price
            
        Returns:
            Tuple of (X, y) arrays
            X: Input sequences (samples, sequence_length, features)
            y: Target values (samples, prediction_horizon) or (samples, prediction_horizon, features)
        """
        if predict_direction and self.close_col_index is None:
            raise ValueError("'close' column is required for direction prediction but not found in features")
        
        close_idx = self.close_col_index
        X, y = [], []
        
        for i in range(len(data) - sequence_length - prediction_horizon + 1):
            X.append(data[i:i + sequence_length])
            
            if predict_direction:
                current_price = data[i + sequence_length - 1, close_idx]
                future_prices = data[i + sequence_length:i + sequence_length + prediction_horizon, close_idx]
                directions = (future_prices > current_price).astype(int)
                y.append(directions)
            else:
                y.append(data[i + sequence_length:i + sequence_length + prediction_horizon])
        
        return np.array(X), np.array(y)
    
    def inverse_scale(self, data: np.ndarray) -> np.ndarray:
        """
        Inverse transform scaled data back to original scale.
        
        Args:
            data: Scaled data
            
        Returns:
            Data in original scale
        """
        if not self.is_fitted:
            raise ValueError("Scaler must be fitted before inverse transform")
        return self.scaler.inverse_transform(data)


if __name__ == "__main__":
    # Test preprocessing
    from data_fetcher import CryptoDataFetcher
    
    fetcher = CryptoDataFetcher(symbol="BTCUSDT", interval="1h")
    df = fetcher.fetch_recent_data(days=7)
    
    preprocessor = DataPreprocessor()
    df_features = preprocessor.prepare_features(df, add_indicators=True)
    
    print(f"Original shape: {df.shape}")
    print(f"Features shape: {df_features.shape}")
    print(f"Feature columns: {list(df_features.columns)}")
    print(df_features.head())
