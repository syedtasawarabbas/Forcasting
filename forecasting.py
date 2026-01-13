"""
Forecasting Engine Module
Implements 14+ forecasting models across classical, statistical, ML, and advanced categories.
"""

import pandas as pd
import numpy as np
from typing import Optional, Tuple, Dict, List
from abc import ABC, abstractmethod
import warnings
warnings.filterwarnings('ignore')

# Classical and Statistical Models
from statsmodels.tsa.holtwinters import SimpleExpSmoothing, ExponentialSmoothing
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

# Machine Learning Models
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

# Advanced Models
try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False


class ForecastModel(ABC):
    """Base class for all forecasting models."""
    
    def __init__(self, name: str):
        self.name = name
        self.model = None
        self.is_fitted = False
        
    @abstractmethod
    def fit(self, train_data: pd.DataFrame, datetime_col: str, target_col: str):
        """Fit the model to training data."""
        pass
    
    @abstractmethod
    def predict(self, steps: int) -> np.ndarray:
        """Generate predictions for future steps."""
        pass
    
    def get_name(self) -> str:
        """Get model name."""
        return self.name


# ==================== CLASSICAL MODELS ====================

class NaiveForecast(ForecastModel):
    """Naive forecast - propagates last observed value."""
    
    def __init__(self):
        super().__init__("Naive Forecast")
        
    def fit(self, train_data: pd.DataFrame, datetime_col: str, target_col: str):
        self.last_value = train_data[target_col].iloc[-1]
        self.is_fitted = True
        
    def predict(self, steps: int) -> np.ndarray:
        return np.full(steps, self.last_value)


class MovingAverage(ForecastModel):
    """Simple moving average forecast."""
    
    def __init__(self, window: int = 7):
        super().__init__(f"Moving Average (window={window})")
        self.window = window
        
    def fit(self, train_data: pd.DataFrame, datetime_col: str, target_col: str):
        self.last_values = train_data[target_col].iloc[-self.window:].values
        self.avg_value = np.mean(self.last_values)
        self.is_fitted = True
        
    def predict(self, steps: int) -> np.ndarray:
        return np.full(steps, self.avg_value)


class SimpleExponentialSmoothingModel(ForecastModel):
    """Simple exponential smoothing."""
    
    def __init__(self):
        super().__init__("Simple Exponential Smoothing")
        
    def fit(self, train_data: pd.DataFrame, datetime_col: str, target_col: str):
        try:
            self.model = SimpleExpSmoothing(train_data[target_col]).fit()
            self.is_fitted = True
        except Exception as e:
            raise ValueError(f"Error fitting Simple Exponential Smoothing: {str(e)}")
        
    def predict(self, steps: int) -> np.ndarray:
        return self.model.forecast(steps)


class HoltLinear(ForecastModel):
    """Holt's linear trend model."""
    
    def __init__(self):
        super().__init__("Holt Linear Trend")
        
    def fit(self, train_data: pd.DataFrame, datetime_col: str, target_col: str):
        try:
            self.model = ExponentialSmoothing(
                train_data[target_col],
                trend='add',
                seasonal=None
            ).fit()
            self.is_fitted = True
        except Exception as e:
            raise ValueError(f"Error fitting Holt Linear: {str(e)}")
        
    def predict(self, steps: int) -> np.ndarray:
        return self.model.forecast(steps)


class HoltWintersAdditive(ForecastModel):
    """Holt-Winters with additive seasonality."""
    
    def __init__(self, seasonal_periods: int = 7):
        super().__init__(f"Holt-Winters Additive (period={seasonal_periods})")
        self.seasonal_periods = seasonal_periods
        
    def fit(self, train_data: pd.DataFrame, datetime_col: str, target_col: str):
        try:
            if len(train_data) < 2 * self.seasonal_periods:
                raise ValueError(f"Need at least {2 * self.seasonal_periods} data points")
            
            self.model = ExponentialSmoothing(
                train_data[target_col],
                trend='add',
                seasonal='add',
                seasonal_periods=self.seasonal_periods
            ).fit()
            self.is_fitted = True
        except Exception as e:
            raise ValueError(f"Error fitting Holt-Winters Additive: {str(e)}")
        
    def predict(self, steps: int) -> np.ndarray:
        return self.model.forecast(steps)


class HoltWintersMultiplicative(ForecastModel):
    """Holt-Winters with multiplicative seasonality."""
    
    def __init__(self, seasonal_periods: int = 7):
        super().__init__(f"Holt-Winters Multiplicative (period={seasonal_periods})")
        self.seasonal_periods = seasonal_periods
        
    def fit(self, train_data: pd.DataFrame, datetime_col: str, target_col: str):
        try:
            if len(train_data) < 2 * self.seasonal_periods:
                raise ValueError(f"Need at least {2 * self.seasonal_periods} data points")
            
            # Check for non-positive values
            if (train_data[target_col] <= 0).any():
                raise ValueError("Multiplicative model requires all positive values")
            
            self.model = ExponentialSmoothing(
                train_data[target_col],
                trend='add',
                seasonal='mul',
                seasonal_periods=self.seasonal_periods
            ).fit()
            self.is_fitted = True
        except Exception as e:
            raise ValueError(f"Error fitting Holt-Winters Multiplicative: {str(e)}")
        
    def predict(self, steps: int) -> np.ndarray:
        return self.model.forecast(steps)


# ==================== STATISTICAL MODELS ====================

class ARIMAModel(ForecastModel):
    """ARIMA model with auto parameter selection."""
    
    def __init__(self, order: Tuple[int, int, int] = (1, 1, 1)):
        super().__init__(f"ARIMA{order}")
        self.order = order
        
    def fit(self, train_data: pd.DataFrame, datetime_col: str, target_col: str):
        try:
            self.model = ARIMA(train_data[target_col], order=self.order).fit()
            self.is_fitted = True
        except Exception as e:
            raise ValueError(f"Error fitting ARIMA: {str(e)}")
        
    def predict(self, steps: int) -> np.ndarray:
        return self.model.forecast(steps)


class SARIMAModel(ForecastModel):
    """Seasonal ARIMA model."""
    
    def __init__(self, order: Tuple[int, int, int] = (1, 1, 1), seasonal_order: Tuple[int, int, int, int] = (1, 1, 1, 7)):
        super().__init__(f"SARIMA{order}x{seasonal_order}")
        self.order = order
        self.seasonal_order = seasonal_order
        
    def fit(self, train_data: pd.DataFrame, datetime_col: str, target_col: str):
        try:
            self.model = SARIMAX(
                train_data[target_col],
                order=self.order,
                seasonal_order=self.seasonal_order
            ).fit(disp=False)
            self.is_fitted = True
        except Exception as e:
            raise ValueError(f"Error fitting SARIMA: {str(e)}")
        
    def predict(self, steps: int) -> np.ndarray:
        return self.model.forecast(steps)


# ==================== MACHINE LEARNING MODELS ====================

class LinearRegressionModel(ForecastModel):
    """Linear regression with time index."""
    
    def __init__(self):
        super().__init__("Linear Regression")
        
    def fit(self, train_data: pd.DataFrame, datetime_col: str, target_col: str):
        try:
            X = np.arange(len(train_data)).reshape(-1, 1)
            y = train_data[target_col].values
            
            self.model = LinearRegression()
            self.model.fit(X, y)
            self.last_index = len(train_data) - 1
            self.is_fitted = True
        except Exception as e:
            raise ValueError(f"Error fitting Linear Regression: {str(e)}")
        
    def predict(self, steps: int) -> np.ndarray:
        X_future = np.arange(self.last_index + 1, self.last_index + 1 + steps).reshape(-1, 1)
        return self.model.predict(X_future)


class RidgeRegressionModel(ForecastModel):
    """Ridge regression with L2 regularization."""
    
    def __init__(self, alpha: float = 1.0):
        super().__init__(f"Ridge Regression (alpha={alpha})")
        self.alpha = alpha
        
    def fit(self, train_data: pd.DataFrame, datetime_col: str, target_col: str):
        try:
            X = np.arange(len(train_data)).reshape(-1, 1)
            y = train_data[target_col].values
            
            self.model = Ridge(alpha=self.alpha)
            self.model.fit(X, y)
            self.last_index = len(train_data) - 1
            self.is_fitted = True
        except Exception as e:
            raise ValueError(f"Error fitting Ridge Regression: {str(e)}")
        
    def predict(self, steps: int) -> np.ndarray:
        X_future = np.arange(self.last_index + 1, self.last_index + 1 + steps).reshape(-1, 1)
        return self.model.predict(X_future)


class LassoRegressionModel(ForecastModel):
    """Lasso regression with L1 regularization."""
    
    def __init__(self, alpha: float = 1.0):
        super().__init__(f"Lasso Regression (alpha={alpha})")
        self.alpha = alpha
        
    def fit(self, train_data: pd.DataFrame, datetime_col: str, target_col: str):
        try:
            X = np.arange(len(train_data)).reshape(-1, 1)
            y = train_data[target_col].values
            
            self.model = Lasso(alpha=self.alpha)
            self.model.fit(X, y)
            self.last_index = len(train_data) - 1
            self.is_fitted = True
        except Exception as e:
            raise ValueError(f"Error fitting Lasso Regression: {str(e)}")
        
    def predict(self, steps: int) -> np.ndarray:
        X_future = np.arange(self.last_index + 1, self.last_index + 1 + steps).reshape(-1, 1)
        return self.model.predict(X_future)


class RandomForestModel(ForecastModel):
    """Random Forest ensemble model."""
    
    def __init__(self, n_estimators: int = 100):
        super().__init__(f"Random Forest (trees={n_estimators})")
        self.n_estimators = n_estimators
        
    def fit(self, train_data: pd.DataFrame, datetime_col: str, target_col: str):
        try:
            X = np.arange(len(train_data)).reshape(-1, 1)
            y = train_data[target_col].values
            
            self.model = RandomForestRegressor(n_estimators=self.n_estimators, random_state=42)
            self.model.fit(X, y)
            self.last_index = len(train_data) - 1
            self.is_fitted = True
        except Exception as e:
            raise ValueError(f"Error fitting Random Forest: {str(e)}")
        
    def predict(self, steps: int) -> np.ndarray:
        X_future = np.arange(self.last_index + 1, self.last_index + 1 + steps).reshape(-1, 1)
        return self.model.predict(X_future)


class XGBoostModel(ForecastModel):
    """XGBoost gradient boosting model."""
    
    def __init__(self, n_estimators: int = 100):
        super().__init__(f"XGBoost (trees={n_estimators})")
        self.n_estimators = n_estimators
        
    def fit(self, train_data: pd.DataFrame, datetime_col: str, target_col: str):
        try:
            X = np.arange(len(train_data)).reshape(-1, 1)
            y = train_data[target_col].values
            
            self.model = XGBRegressor(n_estimators=self.n_estimators, random_state=42, verbosity=0)
            self.model.fit(X, y)
            self.last_index = len(train_data) - 1
            self.is_fitted = True
        except Exception as e:
            raise ValueError(f"Error fitting XGBoost: {str(e)}")
        
    def predict(self, steps: int) -> np.ndarray:
        X_future = np.arange(self.last_index + 1, self.last_index + 1 + steps).reshape(-1, 1)
        return self.model.predict(X_future)


# ==================== ADVANCED MODELS ====================

class ProphetModel(ForecastModel):
    """Facebook Prophet model."""
    
    def __init__(self):
        super().__init__("Facebook Prophet")
        if not PROPHET_AVAILABLE:
            raise ImportError("Prophet is not installed. Install with: pip install prophet")
        
    def fit(self, train_data: pd.DataFrame, datetime_col: str, target_col: str):
        try:
            # Prophet requires specific column names
            df_prophet = pd.DataFrame({
                'ds': pd.to_datetime(train_data[datetime_col]),
                'y': train_data[target_col].values
            })
            
            self.model = Prophet(daily_seasonality=True, weekly_seasonality=True, yearly_seasonality=True)
            self.model.fit(df_prophet)
            self.last_date = df_prophet['ds'].iloc[-1]
            self.freq = pd.infer_freq(df_prophet['ds'])
            if self.freq is None:
                self.freq = 'D'  # Default to daily
            self.is_fitted = True
        except Exception as e:
            raise ValueError(f"Error fitting Prophet: {str(e)}")
        
    def predict(self, steps: int) -> np.ndarray:
        future = self.model.make_future_dataframe(periods=steps, freq=self.freq)
        forecast = self.model.predict(future)
        return forecast['yhat'].iloc[-steps:].values


# ==================== HELPER FUNCTIONS ====================

def train_test_split_timeseries(df: pd.DataFrame, test_size: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split time series data into train and test sets.
    
    Args:
        df: Input dataframe
        test_size: Proportion of data for testing (0.0 to 1.0)
        
    Returns:
        Tuple of (train_df, test_df)
    """
    split_idx = int(len(df) * (1 - test_size))
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    
    return train_df, test_df


def get_available_models(data_length: int, seasonal_period: int = 7) -> Dict[str, List[ForecastModel]]:
    """
    Get all available models categorized by type.
    
    Args:
        data_length: Length of training data
        seasonal_period: Seasonal period for seasonal models
        
    Returns:
        Dictionary of model categories and instances
    """
    models = {
        'Classical': [
            NaiveForecast(),
            MovingAverage(window=min(7, data_length // 2)),
            SimpleExponentialSmoothingModel(),
            HoltLinear(),
        ],
        'Statistical': [
            ARIMAModel(order=(1, 1, 1)),
        ],
        'Machine Learning': [
            LinearRegressionModel(),
            RidgeRegressionModel(alpha=1.0),
            LassoRegressionModel(alpha=0.1),
            RandomForestModel(n_estimators=100),
            XGBoostModel(n_estimators=100),
        ]
    }
    
    # Add seasonal models if enough data
    if data_length >= 2 * seasonal_period:
        models['Classical'].extend([
            HoltWintersAdditive(seasonal_periods=seasonal_period),
            HoltWintersMultiplicative(seasonal_periods=seasonal_period),
        ])
        models['Statistical'].append(
            SARIMAModel(order=(1, 1, 1), seasonal_order=(1, 1, 1, seasonal_period))
        )
    
    # Add Prophet if available
    if PROPHET_AVAILABLE:
        models['Advanced'] = [ProphetModel()]
    
    return models


def train_all_models(train_data: pd.DataFrame, datetime_col: str, target_col: str, 
                     selected_models: List[ForecastModel]) -> Dict[str, Dict]:
    """
    Train multiple models and return results.
    
    Args:
        train_data: Training dataframe
        datetime_col: Name of datetime column
        target_col: Name of target column
        selected_models: List of model instances to train
        
    Returns:
        Dictionary with model results
    """
    results = {}
    
    for model in selected_models:
        try:
            model.fit(train_data, datetime_col, target_col)
            results[model.get_name()] = {
                'model': model,
                'status': 'success',
                'error': None
            }
        except Exception as e:
            results[model.get_name()] = {
                'model': model,
                'status': 'failed',
                'error': str(e)
            }
    
    return results


def generate_forecasts(trained_models: Dict[str, Dict], steps: int, 
                       last_date: pd.Timestamp, freq: str = 'D') -> pd.DataFrame:
    """
    Generate forecasts from all trained models.
    
    Args:
        trained_models: Dictionary of trained model results
        steps: Number of steps to forecast
        last_date: Last date in training data
        freq: Frequency for date generation
        
    Returns:
        Dataframe with forecasts from all models
    """
    # Generate future dates
    future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=steps, freq=freq)
    
    forecast_df = pd.DataFrame({'date': future_dates})
    
    for model_name, result in trained_models.items():
        if result['status'] == 'success':
            try:
                predictions = result['model'].predict(steps)
                forecast_df[model_name] = predictions
            except Exception as e:
                forecast_df[model_name] = np.nan
    
    return forecast_df
