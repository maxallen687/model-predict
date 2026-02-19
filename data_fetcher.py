"""
Data fetching module for cryptocurrency OHLCV data.
Uses Binance public API (free, no authentication required).
"""

import requests
import pandas as pd
from typing import Optional
import time


class CryptoDataFetcher:
    """Fetches historical OHLCV data from Binance public API."""
    
    BASE_URL = "https://api.binance.com/api/v3/klines"
    
    def __init__(self, symbol: str = "BTCUSDT", interval: str = "1h"):
        """
        Initialize data fetcher.
        
        Args:
            symbol: Trading pair symbol (e.g., 'BTCUSDT', 'ETHUSDT')
            interval: Kline interval (1m, 3m, 5m, 15m, 30m, 1h, 2h, 4h, 6h, 8h, 12h, 1d, 3d, 1w, 1M)
        """
        self.symbol = symbol
        self.interval = interval
    
    def fetch_historical_data(
        self, 
        limit: int = 1000,
        start_time: Optional[int] = None,
        end_time: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Fetch historical OHLCV data from Binance.
        
        Args:
            limit: Number of candles to fetch (max 1000 per request)
            start_time: Start timestamp in milliseconds (optional)
            end_time: End timestamp in milliseconds (optional)
            
        Returns:
            DataFrame with columns: timestamp, open, high, low, close, volume
        """
        params = {
            "symbol": self.symbol,
            "interval": self.interval,
            "limit": min(limit, 1000)
        }
        
        if start_time:
            params["startTime"] = start_time
        if end_time:
            params["endTime"] = end_time
        
        all_data = []
        current_limit = limit
        
        while current_limit > 0:
            params["limit"] = min(current_limit, 1000)
            
            try:
                response = requests.get(self.BASE_URL, params=params, timeout=10)
                response.raise_for_status()
                data = response.json()
                
                if not data:
                    break
                
                all_data.extend(data)
                
                # If we got less than requested, we've reached the end
                if len(data) < params["limit"]:
                    break
                
                # For pagination, update start_time to the last candle's open time
                if current_limit > len(data):
                    params["startTime"] = data[-1][0] + 1
                    current_limit -= len(data)
                else:
                    break
                
                # Rate limiting: Binance allows 1200 requests per minute
                time.sleep(0.1)
                
            except requests.exceptions.RequestException as e:
                print(f"Error fetching data: {e}")
                raise
        
        if not all_data:
            raise ValueError(f"No data retrieved for {self.symbol}")
        
        # Convert to DataFrame
        df = pd.DataFrame(all_data, columns=[
            'timestamp', 'open', 'high', 'low', 'close', 'volume',
            'close_time', 'quote_volume', 'trades', 'taker_buy_base',
            'taker_buy_quote', 'ignore'
        ])
        
        # Convert to appropriate types
        df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
        numeric_cols = ['open', 'high', 'low', 'close', 'volume']
        df[numeric_cols] = df[numeric_cols].astype(float)
        
        # Select and rename columns
        df = df[['timestamp', 'open', 'high', 'low', 'close', 'volume']].copy()
        df.set_index('timestamp', inplace=True)
        
        return df
    
    def fetch_recent_data(self, days: int = 30) -> pd.DataFrame:
        """
        Fetch recent data for the last N days.
        
        Args:
            days: Number of days to fetch
            
        Returns:
            DataFrame with OHLCV data
        """
        # Calculate timestamps
        end_time = int(time.time() * 1000)
        start_time = end_time - (days * 24 * 60 * 60 * 1000)
        
        # Estimate number of candles needed
        interval_minutes = self._interval_to_minutes(self.interval)
        estimated_candles = (days * 24 * 60) // interval_minutes
        
        return self.fetch_historical_data(
            limit=estimated_candles,
            start_time=start_time,
            end_time=end_time
        )
    
    @staticmethod
    def _interval_to_minutes(interval: str) -> int:
        """Convert interval string to minutes."""
        multipliers = {
            'm': 1,
            'h': 60,
            'd': 1440,
            'w': 10080,
            'M': 43200
        }
        
        if interval[-1] in multipliers:
            return int(interval[:-1]) * multipliers[interval[-1]]
        return 60  # default to 1 hour


if __name__ == "__main__":
    # Test data fetching
    fetcher = CryptoDataFetcher(symbol="BTCUSDT", interval="1h")
    df = fetcher.fetch_recent_data(days=30)
    print(f"Fetched {len(df)} candles")
    print(df.head())
    print(df.tail())
