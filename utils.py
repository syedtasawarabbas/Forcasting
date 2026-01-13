"""
Utility Functions for ETL & Forecasting Data Product
Provides helper functions for validation, formatting, and logging.
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, Union, List


def validate_dataframe(df: pd.DataFrame) -> tuple[bool, str]:
    """
    Validate if dataframe is suitable for forecasting.
    
    Args:
        df: Input dataframe
        
    Returns:
        Tuple of (is_valid, message)
    """
    if df is None or df.empty:
        return False, "Dataframe is empty"
    
    if len(df) < 10:
        return False, "Dataframe must have at least 10 rows for forecasting"
    
    if len(df.columns) < 2:
        return False, "Dataframe must have at least 2 columns (date and target)"
    
    return True, "Dataframe is valid"


def infer_frequency(datetime_series: pd.Series) -> str:
    """
    Infer the frequency of a datetime series.
    
    Args:
        datetime_series: Series with datetime values
        
    Returns:
        Frequency string ('D', 'W', 'M', 'Y', 'H', 'Unknown')
    """
    try:
        # Sort and remove duplicates
        sorted_series = datetime_series.sort_values().drop_duplicates()
        
        if len(sorted_series) < 2:
            return "Unknown"
        
        # Calculate differences
        diffs = sorted_series.diff().dropna()
        median_diff = diffs.median()
        
        # Determine frequency based on median difference
        if median_diff <= pd.Timedelta(hours=1):
            return "H"  # Hourly
        elif median_diff <= pd.Timedelta(days=1):
            return "D"  # Daily
        elif median_diff <= pd.Timedelta(days=7):
            return "W"  # Weekly
        elif median_diff <= pd.Timedelta(days=31):
            return "M"  # Monthly
        elif median_diff <= pd.Timedelta(days=366):
            return "Y"  # Yearly
        else:
            return "Unknown"
            
    except Exception as e:
        return "Unknown"


def format_number(num: Union[int, float], decimals: int = 2) -> str:
    """
    Format number with thousands separator and decimal places.
    
    Args:
        num: Number to format
        decimals: Number of decimal places
        
    Returns:
        Formatted string
    """
    try:
        if pd.isna(num) or np.isinf(num):
            return "N/A"
        
        if isinstance(num, int) or num == int(num):
            return f"{int(num):,}"
        else:
            return f"{num:,.{decimals}f}"
    except:
        return str(num)


def generate_date_range(start: Union[str, datetime], periods: int, freq: str = 'D') -> pd.DatetimeIndex:
    """
    Generate a date range for future forecasting.
    
    Args:
        start: Start date
        periods: Number of periods
        freq: Frequency ('D', 'W', 'M', 'Y', 'H')
        
    Returns:
        DatetimeIndex with future dates
    """
    try:
        return pd.date_range(start=start, periods=periods, freq=freq)
    except Exception as e:
        raise ValueError(f"Error generating date range: {str(e)}")


def safe_division(a: float, b: float, default: float = 0.0) -> float:
    """
    Perform division with zero-check.
    
    Args:
        a: Numerator
        b: Denominator
        default: Default value if division by zero
        
    Returns:
        Result of division or default
    """
    try:
        if b == 0 or pd.isna(b):
            return default
        result = a / b
        if np.isinf(result) or np.isnan(result):
            return default
        return result
    except:
        return default


def log_transformation(message: str, level: str = "INFO") -> str:
    """
    Create a formatted log message with timestamp.
    
    Args:
        message: Log message
        level: Log level (INFO, WARNING, ERROR)
        
    Returns:
        Formatted log string
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return f"[{timestamp}] [{level}] {message}"


def detect_numeric_columns(df: pd.DataFrame) -> List[str]:
    """
    Detect all numeric columns in a dataframe.
    
    Args:
        df: Input dataframe
        
    Returns:
        List of numeric column names
    """
    return df.select_dtypes(include=[np.number]).columns.tolist()


def detect_datetime_columns(df: pd.DataFrame) -> List[str]:
    """
    Detect all datetime columns in a dataframe.
    
    Args:
        df: Input dataframe
        
    Returns:
        List of datetime column names
    """
    datetime_cols = []
    
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            datetime_cols.append(col)
        else:
            # Try to parse as datetime
            try:
                pd.to_datetime(df[col], errors='raise')
                datetime_cols.append(col)
            except:
                pass
    
    return datetime_cols


def calculate_percentage_change(old_value: float, new_value: float) -> float:
    """
    Calculate percentage change between two values.
    
    Args:
        old_value: Original value
        new_value: New value
        
    Returns:
        Percentage change
    """
    if old_value == 0:
        return 0.0
    return ((new_value - old_value) / abs(old_value)) * 100


def truncate_string(text: str, max_length: int = 50) -> str:
    """
    Truncate string to maximum length with ellipsis.
    
    Args:
        text: Input text
        max_length: Maximum length
        
    Returns:
        Truncated string
    """
    if len(text) <= max_length:
        return text
    return text[:max_length-3] + "..."
