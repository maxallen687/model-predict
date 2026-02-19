"""
Prediction script for cryptocurrency price prediction model.
"""

import numpy as np
import pandas as pd
import argparse
import os
import pickle
from data_fetcher import CryptoDataFetcher
from model import CryptoPricePredictor


def main():
    parser = argparse.ArgumentParser(description='Predict next N candles for cryptocurrency')
    parser.add_argument('--symbol', type=str, default='BTCUSDT', help='Trading pair symbol')
    parser.add_argument('--interval', type=str, default='1h', help='Candle interval')
    parser.add_argument('--model-path', type=str, required=True, help='Path to saved model')
    parser.add_argument('--preprocessor-path', type=str, required=True, help='Path to saved preprocessor')
    parser.add_argument('--sequence-length', type=int, default=60, help='Input sequence length')
    parser.add_argument('--prediction-horizon', type=int, default=3, help='Number of candles to predict')
    parser.add_argument('--predict-direction', action='store_true', help='Predict direction instead of price')
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("Cryptocurrency Price Prediction")
    print("=" * 60)
    print(f"Symbol: {args.symbol}")
    print(f"Interval: {args.interval}")
    print(f"Prediction horizon: {args.prediction_horizon}")
    print("=" * 60)
    
    # Load preprocessor
    print("\n[1/4] Loading preprocessor...")
    with open(args.preprocessor_path, 'rb') as f:
        preprocessor = pickle.load(f)
    
    # Load model
    print("\n[2/4] Loading model...")
    model = CryptoPricePredictor(
        sequence_length=args.sequence_length,
        n_features=len(preprocessor.feature_cols),
        prediction_horizon=args.prediction_horizon,
        predict_direction=args.predict_direction
    )
    model.load(args.model_path)
    
    # Fetch recent data
    print("\n[3/4] Fetching recent data...")
    fetcher = CryptoDataFetcher(symbol=args.symbol, interval=args.interval)
    # Fetch enough data to create a sequence
    days_needed = max(7, (args.sequence_length * fetcher._interval_to_minutes(args.interval)) / (24 * 60))
    df = fetcher.fetch_recent_data(days=int(days_needed) + 1)
    
    # Prepare features
    df_features = preprocessor.prepare_features(df, add_indicators=True)
    
    # Get the last sequence
    scaled_data = preprocessor.scale_data(df_features.values, fit=False)
    last_sequence = scaled_data[-args.sequence_length:]
    
    print(f"Using last {args.sequence_length} candles from:")
    print(df.tail(args.sequence_length)[['open', 'high', 'low', 'close', 'volume']])
    
    # Make prediction
    print("\n[4/4] Making prediction...")
    predictions_scaled = model.predict_next_n(last_sequence)
    
    # Inverse transform if predicting prices
    if not args.predict_direction:
        predictions_original = preprocessor.inverse_scale(
            predictions_scaled.reshape(-1, len(preprocessor.feature_cols))
        )
        
        # Create DataFrame with predictions
        pred_df = pd.DataFrame(
            predictions_original,
            columns=preprocessor.feature_cols
        )
        
        print(f"\n{'='*60}")
        print(f"Predictions for next {args.prediction_horizon} candles:")
        print(f"{'='*60}")
        ohlcv_display = [c for c in ['open', 'high', 'low', 'close', 'volume'] if c in pred_df.columns]
        print(pred_df[ohlcv_display].to_string(index=True))
        
        if 'close' not in pred_df.columns:
            print("\nWarning: 'close' not in predicted features, skipping price analysis.")
            return
        
        # Show price change
        current_close = df['close'].iloc[-1]
        predicted_closes = pred_df['close'].values
        
        print(f"\n{'='*60}")
        print("Price Analysis:")
        print(f"{'='*60}")
        print(f"Current Close Price: ${current_close:.2f}")
        for i, pred_close in enumerate(predicted_closes, 1):
            change = pred_close - current_close
            change_pct = (change / current_close) * 100
            print(f"Candle {i} Predicted Close: ${pred_close:.2f} ({change:+.2f}, {change_pct:+.2f}%)")
            current_close = pred_close  # Update for next comparison
    else:
        # Direction prediction
        predictions_binary = (predictions_scaled > 0.5).astype(int)
        
        print(f"\n{'='*60}")
        print(f"Direction Predictions for next {args.prediction_horizon} candles:")
        print(f"{'='*60}")
        for i, direction in enumerate(predictions_binary, 1):
            direction_str = "UP" if direction == 1 else "DOWN"
            confidence = predictions_scaled[i-1] if direction == 1 else 1 - predictions_scaled[i-1]
            print(f"Candle {i}: {direction_str} (confidence: {confidence:.2%})")
    
    print(f"\n{'='*60}")
    print("Prediction completed!")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
