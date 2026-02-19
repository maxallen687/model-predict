"""
Main script for cryptocurrency price prediction.
Provides a simple interface to train and predict.
"""

import argparse
import sys
import os


def main():
    parser = argparse.ArgumentParser(
        description='Cryptocurrency Price Prediction - Main Interface',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train a model to predict next 3 candles
  python main.py train --symbol BTCUSDT --interval 1h --prediction-horizon 3
  
  # Train a model to predict direction
  python main.py train --symbol ETHUSDT --predict-direction
  
  # Make predictions
  python main.py predict --model-path models/BTCUSDT_1h_price_model.h5 \\
                          --preprocessor-path models/BTCUSDT_1h_price_model_preprocessor.pkl
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to execute')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train a new model')
    train_parser.add_argument('--symbol', type=str, default='BTCUSDT', help='Trading pair symbol')
    train_parser.add_argument('--interval', type=str, default='1h', help='Candle interval')
    train_parser.add_argument('--days', type=int, default=90, help='Number of days of historical data')
    train_parser.add_argument('--sequence-length', type=int, default=60, help='Input sequence length')
    train_parser.add_argument('--prediction-horizon', type=int, default=3, help='Number of candles to predict')
    train_parser.add_argument('--predict-direction', action='store_true', help='Predict direction instead of price')
    train_parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    train_parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    train_parser.add_argument('--model-dir', type=str, default='models', help='Directory to save model')
    train_parser.add_argument('--add-indicators', action='store_true', default=True, help='Add technical indicators')
    train_parser.add_argument('--no-indicators', dest='add_indicators', action='store_false', help='Do not add technical indicators')
    
    # Predict command
    predict_parser = subparsers.add_parser('predict', help='Make predictions with a trained model')
    predict_parser.add_argument('--symbol', type=str, default='BTCUSDT', help='Trading pair symbol')
    predict_parser.add_argument('--interval', type=str, default='1h', help='Candle interval')
    predict_parser.add_argument('--model-path', type=str, required=True, help='Path to saved model')
    predict_parser.add_argument('--preprocessor-path', type=str, required=True, help='Path to saved preprocessor')
    predict_parser.add_argument('--sequence-length', type=int, default=60, help='Input sequence length')
    predict_parser.add_argument('--prediction-horizon', type=int, default=3, help='Number of candles to predict')
    predict_parser.add_argument('--predict-direction', action='store_true', help='Predict direction instead of price')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    if args.command == 'train':
        # Import and run training
        from train import main as train_main
        # Convert Namespace to list of arguments
        train_args = [
            '--symbol', args.symbol,
            '--interval', args.interval,
            '--days', str(args.days),
            '--sequence-length', str(args.sequence_length),
            '--prediction-horizon', str(args.prediction_horizon),
            '--epochs', str(args.epochs),
            '--batch-size', str(args.batch_size),
            '--model-dir', args.model_dir
        ]
        if args.predict_direction:
            train_args.append('--predict-direction')
        if not args.add_indicators:
            train_args.append('--no-indicators')
        
        sys.argv = ['train.py'] + train_args
        train_main()
    
    elif args.command == 'predict':
        # Import and run prediction
        from predict import main as predict_main
        # Convert Namespace to list of arguments
        predict_args = [
            '--symbol', args.symbol,
            '--interval', args.interval,
            '--model-path', args.model_path,
            '--preprocessor-path', args.preprocessor_path,
            '--sequence-length', str(args.sequence_length),
            '--prediction-horizon', str(args.prediction_horizon)
        ]
        if args.predict_direction:
            predict_args.append('--predict-direction')
        
        sys.argv = ['predict.py'] + predict_args
        predict_main()


if __name__ == "__main__":
    main()
