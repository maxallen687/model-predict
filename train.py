"""
Training script for cryptocurrency price prediction model.
"""

import numpy as np
import pandas as pd
import argparse
import os
from sklearn.model_selection import train_test_split
from data_fetcher import CryptoDataFetcher
from data_preprocessor import DataPreprocessor
from model import CryptoPricePredictor
import matplotlib.pyplot as plt


def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray, predict_direction: bool = False):
    """Calculate evaluation metrics."""
    if predict_direction:
        # Classification metrics
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
        
        y_pred_binary = (y_pred > 0.5).astype(int)
        y_true_binary = y_true.astype(int)
        
        accuracy = accuracy_score(y_true_binary.flatten(), y_pred_binary.flatten())
        precision = precision_score(y_true_binary.flatten(), y_pred_binary.flatten(), zero_division=0)
        recall = recall_score(y_true_binary.flatten(), y_pred_binary.flatten(), zero_division=0)
        f1 = f1_score(y_true_binary.flatten(), y_pred_binary.flatten(), zero_division=0)
        
        print(f"\n=== Classification Metrics ===")
        print(f"Accuracy: {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")
        
        cm = confusion_matrix(y_true_binary.flatten(), y_pred_binary.flatten())
        print(f"\nConfusion Matrix:")
        print(cm)
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
    else:
        # Regression metrics
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        
        mse = mean_squared_error(y_true.flatten(), y_pred.flatten())
        mae = mean_absolute_error(y_true.flatten(), y_pred.flatten())
        rmse = np.sqrt(mse)
        r2 = r2_score(y_true.flatten(), y_pred.flatten())
        
        # Mean Absolute Percentage Error
        mape = np.mean(np.abs((y_true.flatten() - y_pred.flatten()) / (y_true.flatten() + 1e-8))) * 100
        
        print(f"\n=== Regression Metrics ===")
        print(f"RMSE: {rmse:.6f}")
        print(f"MAE: {mae:.6f}")
        print(f"MSE: {mse:.6f}")
        print(f"R² Score: {r2:.4f}")
        print(f"MAPE: {mape:.2f}%")
        
        return {
            'rmse': rmse,
            'mae': mae,
            'mse': mse,
            'r2': r2,
            'mape': mape
        }


def plot_training_history(history, save_path: str = None):
    """Plot training history."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    # Loss
    axes[0].plot(history.history['loss'], label='Training Loss')
    if 'val_loss' in history.history:
        axes[0].plot(history.history['val_loss'], label='Validation Loss')
    axes[0].set_title('Model Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    # Metric (accuracy for classification, mae for regression)
    metric_name = 'accuracy' if 'accuracy' in history.history else 'mae'
    axes[1].plot(history.history[metric_name], label=f'Training {metric_name.upper()}')
    if f'val_{metric_name}' in history.history:
        axes[1].plot(history.history[f'val_{metric_name}'], label=f'Validation {metric_name.upper()}')
    axes[1].set_title(f'Model {metric_name.upper()}')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel(metric_name.upper())
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path)
        print(f"Training history plot saved to {save_path}")
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description='Train cryptocurrency price prediction model')
    parser.add_argument('--symbol', type=str, default='BTCUSDT', help='Trading pair symbol')
    parser.add_argument('--interval', type=str, default='1h', help='Candle interval')
    parser.add_argument('--days', type=int, default=90, help='Number of days of historical data')
    parser.add_argument('--sequence-length', type=int, default=60, help='Input sequence length')
    parser.add_argument('--prediction-horizon', type=int, default=3, help='Number of candles to predict')
    parser.add_argument('--predict-direction', action='store_true', help='Predict direction instead of price')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--test-size', type=float, default=0.2, help='Test set size ratio')
    parser.add_argument('--val-size', type=float, default=0.2, help='Validation set size ratio')
    parser.add_argument('--model-dir', type=str, default='models', help='Directory to save model')
    parser.add_argument('--add-indicators', action='store_true', default=True, help='Add technical indicators')
    parser.add_argument('--no-indicators', dest='add_indicators', action='store_false', help='Do not add technical indicators')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Cryptocurrency Price Prediction Model Training")
    print("=" * 60)
    print(f"Symbol: {args.symbol}")
    print(f"Interval: {args.interval}")
    print(f"Days of data: {args.days}")
    print(f"Sequence length: {args.sequence_length}")
    print(f"Prediction horizon: {args.prediction_horizon}")
    print(f"Predict direction: {args.predict_direction}")
    print("=" * 60)
    
    # Fetch data
    print("\n[1/5] Fetching historical data...")
    fetcher = CryptoDataFetcher(symbol=args.symbol, interval=args.interval)
    df = fetcher.fetch_recent_data(days=args.days)
    print(f"Fetched {len(df)} candles")
    
    # Preprocess data
    print("\n[2/5] Preprocessing data...")
    preprocessor = DataPreprocessor()
    df_features = preprocessor.prepare_features(df, add_indicators=args.add_indicators)
    print(f"Features shape: {df_features.shape}")
    print(f"Feature columns: {list(df_features.columns)}")
    
    # Scale data
    print("\n[3/5] Scaling data...")
    scaled_data = preprocessor.scale_data(df_features.values, fit=True)
    
    # Create sequences
    print("\n[4/5] Creating sequences...")
    X, y = preprocessor.create_sequences(
        scaled_data,
        sequence_length=args.sequence_length,
        prediction_horizon=args.prediction_horizon,
        predict_direction=args.predict_direction
    )
    print(f"X shape: {X.shape}, y shape: {y.shape}")
    
    # Split data (don't shuffle -- time series must stay in order)
    holdout_ratio = args.test_size + args.val_size
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=holdout_ratio, shuffle=False
    )
    test_fraction_of_holdout = args.test_size / holdout_ratio
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=test_fraction_of_holdout, shuffle=False
    )
    
    print(f"\nData splits:")
    print(f"  Training: {X_train.shape[0]} samples")
    print(f"  Validation: {X_val.shape[0]} samples")
    print(f"  Test: {X_test.shape[0]} samples")
    
    # Build and train model
    print("\n[5/5] Building and training model...")
    model = CryptoPricePredictor(
        sequence_length=args.sequence_length,
        n_features=X_train.shape[2],
        prediction_horizon=args.prediction_horizon,
        predict_direction=args.predict_direction
    )
    model.build_model()
    
    history = model.train(
        X_train, y_train,
        X_val=X_val, y_val=y_val,
        epochs=args.epochs,
        batch_size=args.batch_size,
        verbose=1
    )
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    y_pred = model.predict(X_test)
    
    # Inverse transform if predicting prices
    if not args.predict_direction:
        # Reshape for inverse transform
        y_test_reshaped = y_test.reshape(-1, df_features.shape[1])
        y_pred_reshaped = y_pred.reshape(-1, df_features.shape[1])
        
        y_test_original = preprocessor.inverse_scale(y_test_reshaped)
        y_pred_original = preprocessor.inverse_scale(y_pred_reshaped)
        
        # Reshape back
        y_test_original = y_test_original.reshape(y_test.shape)
        y_pred_original = y_pred_original.reshape(y_pred.shape)
        
        metrics = calculate_metrics(y_test_original, y_pred_original, args.predict_direction)
    else:
        metrics = calculate_metrics(y_test, y_pred, args.predict_direction)
    
    # Save model
    os.makedirs(args.model_dir, exist_ok=True)
    model_filename = f"{args.symbol}_{args.interval}_{'direction' if args.predict_direction else 'price'}_model.h5"
    model_path = os.path.join(args.model_dir, model_filename)
    model.save(model_path)
    
    # Save preprocessor (for later use in prediction)
    import pickle
    preprocessor_path = os.path.join(args.model_dir, model_filename.replace('.h5', '_preprocessor.pkl'))
    with open(preprocessor_path, 'wb') as f:
        pickle.dump(preprocessor, f)
    
    # Plot training history
    plot_path = os.path.join(args.model_dir, model_filename.replace('.h5', '_history.png'))
    plot_training_history(history, save_path=plot_path)
    
    print(f"\nModel saved to: {model_path}")
    print(f"Preprocessor saved to: {preprocessor_path}")
    print("\nTraining completed!")


if __name__ == "__main__":
    main()
