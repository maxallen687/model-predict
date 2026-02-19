# Cryptocurrency Price Prediction Model

A machine learning model for predicting the next N candles (price or direction) for cryptocurrency trading pairs using historical OHLCV data.

## Features

- **LSTM-based architecture** optimized for CPU execution
- **Price prediction**: Predicts actual OHLCV values for future candles
- **Direction prediction**: Predicts whether price will go up or down
- **Technical indicators**: Includes RSI, MACD, Bollinger Bands, and more
- **Free data source**: Uses Binance public API (no authentication required)
- **Flexible configuration**: Customizable sequence length, prediction horizon, and model parameters

## Requirements

- Python 3.8+
- TensorFlow 2.13+ (CPU version)
- See `requirements.txt` for full list of dependencies

## Installation

1. Clone or download this repository
2. Install dependencies:

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Train a Model

Train a model to predict the next 3 candles for BTC/USDT:

```bash
python train.py --symbol BTCUSDT --interval 1h --prediction-horizon 3 --days 90
```

Or use the main interface:

```bash
python main.py train --symbol BTCUSDT --interval 1h --prediction-horizon 3
```

**Parameters:**
- `--symbol`: Trading pair (e.g., BTCUSDT, ETHUSDT)
- `--interval`: Candle interval (1m, 5m, 15m, 30m, 1h, 4h, 1d, etc.)
- `--prediction-horizon`: Number of future candles to predict
- `--days`: Number of days of historical data to fetch
- `--sequence-length`: Number of historical candles used as input (default: 60)
- `--predict-direction`: Predict direction (up/down) instead of price
- `--epochs`: Number of training epochs (default: 50)
- `--batch-size`: Batch size for training (default: 32)

### 2. Make Predictions

After training, use the saved model to make predictions:

```bash
python predict.py \
    --model-path models/BTCUSDT_1h_price_model.h5 \
    --preprocessor-path models/BTCUSDT_1h_price_model_preprocessor.pkl \
    --prediction-horizon 3
```

Or use the main interface:

```bash
python main.py predict \
    --model-path models/BTCUSDT_1h_price_model.h5 \
    --preprocessor-path models/BTCUSDT_1h_price_model_preprocessor.pkl
```

## Usage Examples

### Example 1: Predict Price for Next 5 Candles

```bash
python train.py \
    --symbol ETHUSDT \
    --interval 4h \
    --prediction-horizon 5 \
    --days 120 \
    --sequence-length 100 \
    --epochs 100
```

### Example 2: Predict Direction (Up/Down)

```bash
python train.py \
    --symbol BTCUSDT \
    --interval 1h \
    --prediction-horizon 1 \
    --predict-direction \
    --days 90
```

### Example 3: Quick Training with Defaults

```bash
python train.py --symbol BTCUSDT
```

## Model Architecture

The model uses a stacked LSTM architecture:

- **Input**: Sequence of historical OHLCV data (default: 60 candles)
- **LSTM Layers**: 2 layers with 64 and 32 units respectively
- **Dropout**: 0.2 dropout rate for regularization
- **Output**: 
  - For price prediction: Next N candles with OHLCV values
  - For direction prediction: Binary classification (up/down) for next N candles

## Technical Indicators

When enabled (default), the model includes:

- **Price features**: Price change, high/low ratio, close/open ratio
- **Moving averages**: SMA 7, 14, 30
- **RSI**: Relative Strength Index (14-period)
- **MACD**: Moving Average Convergence Divergence
- **Bollinger Bands**: Upper, lower, middle bands and width
- **Volume features**: Volume ratio compared to moving average

## Data Source

The model uses Binance public API for historical OHLCV data:
- **No authentication required**
- **Free to use**
- **Rate limit**: 1200 requests per minute
- **Supports**: All Binance trading pairs and intervals

## Model Outputs

After training, the following files are saved in the `models/` directory:

- `{SYMBOL}_{INTERVAL}_{TYPE}_model.h5`: Trained model
- `{SYMBOL}_{INTERVAL}_{TYPE}_model_preprocessor.pkl`: Preprocessor for data scaling
- `{SYMBOL}_{INTERVAL}_{TYPE}_model_history.png`: Training history plots

## Evaluation Metrics

### For Price Prediction:
- **RMSE**: Root Mean Squared Error
- **MAE**: Mean Absolute Error
- **R² Score**: Coefficient of determination
- **MAPE**: Mean Absolute Percentage Error

### For Direction Prediction:
- **Accuracy**: Overall prediction accuracy
- **Precision**: Precision score
- **Recall**: Recall score
- **F1 Score**: F1 score
- **Confusion Matrix**: Detailed classification results

## Project Structure

```
.
├── data_fetcher.py      # Fetch OHLCV data from Binance
├── data_preprocessor.py # Feature engineering and data preprocessing
├── model.py             # LSTM model architecture
├── train.py             # Training script
├── predict.py           # Prediction script
├── main.py              # Main interface
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## Limitations

- **CPU-only**: Model is optimized for CPU execution (no GPU acceleration)
- **Historical data only**: Predictions are based on historical patterns
- **No real-time updates**: Requires manual data fetching
- **Market volatility**: Cryptocurrency markets are highly volatile and unpredictable

## Tips for Better Results

1. **More data**: Use more historical data (90+ days) for better training
2. **Tune hyperparameters**: Experiment with sequence length, LSTM units, and learning rate
3. **Feature selection**: Try training with/without technical indicators
4. **Different intervals**: Experiment with different candle intervals (1h, 4h, 1d)
5. **Multiple models**: Train separate models for different trading pairs

## Troubleshooting

### Connection Errors
If you encounter connection errors when fetching data:
- Check your internet connection
- Binance API might be temporarily unavailable
- Try again after a few minutes

### Memory Issues
If you run out of memory:
- Reduce `--days` parameter
- Reduce `--sequence-length`
- Reduce `--batch-size`

### Poor Predictions
If predictions are inaccurate:
- Train with more data (`--days 180` or more)
- Increase `--sequence-length` (try 100 or 120)
- Train for more epochs (`--epochs 100`)
- Try different trading pairs or intervals

## License

This project is provided as-is for educational and research purposes.

## Disclaimer

This model is for educational purposes only. Cryptocurrency trading involves substantial risk. Past performance does not guarantee future results. Always do your own research and never invest more than you can afford to lose.
