"""
ETL Pipeline Module for Forecasting Data Product
Handles data loading, cleaning, transformation, and feature engineering.
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, List, Tuple, Union
from scipy import stats
from statsmodels.tsa.seasonal import seasonal_decompose
import io


def load_data(file) -> Tuple[Optional[pd.DataFrame], str]:
    """
    Load data from CSV or Excel file with automatic encoding detection.
    
    Args:
        file: Uploaded file object (Streamlit UploadedFile)
        
    Returns:
        Tuple of (dataframe, message)
    """
    try:
        file_name = file.name.lower()
        
        if file_name.endswith('.csv'):
            # Try different encodings
            encodings = ['utf-8', 'latin-1', 'iso-8859-1', 'cp1252']
            
            for encoding in encodings:
                try:
                    file.seek(0)
                    df = pd.read_csv(file, encoding=encoding)
                    return df, f"✅ Successfully loaded CSV file with {encoding} encoding"
                except UnicodeDecodeError:
                    continue
            
            return None, "❌ Failed to load CSV file with any encoding"
            
        elif file_name.endswith(('.xlsx', '.xls')):
            file.seek(0)
            df = pd.read_excel(file)
            return df, "✅ Successfully loaded Excel file"
        
        else:
            return None, "❌ Unsupported file format. Please upload CSV or Excel file"
            
    except Exception as e:
        return None, f"❌ Error loading file: {str(e)}"


def extract_metadata(df: pd.DataFrame) -> Dict:
    """
    Extract comprehensive metadata from dataframe.
    
    Args:
        df: Input dataframe
        
    Returns:
        Dictionary with metadata
    """
    metadata = {
        'rows': len(df),
        'columns': len(df.columns),
        'column_names': df.columns.tolist(),
        'dtypes': df.dtypes.astype(str).to_dict(),
        'missing_values': df.isnull().sum().to_dict(),
        'missing_percentage': (df.isnull().sum() / len(df) * 100).round(2).to_dict(),
        'memory_usage': f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB"
    }
    
    # Numeric columns statistics
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 0:
        metadata['numeric_summary'] = df[numeric_cols].describe().to_dict()
    
    return metadata


def detect_datetime_column(df: pd.DataFrame) -> Optional[str]:
    """
    Auto-detect the primary datetime column in dataframe.
    
    Args:
        df: Input dataframe
        
    Returns:
        Name of datetime column or None
    """
    # Check for already datetime columns
    datetime_cols = df.select_dtypes(include=['datetime64']).columns
    if len(datetime_cols) > 0:
        return datetime_cols[0]
    
    # Common datetime column names
    common_names = ['date', 'datetime', 'time', 'timestamp', 'ds', 'Date', 'DateTime', 'Time']
    
    for name in common_names:
        if name in df.columns:
            try:
                pd.to_datetime(df[name], errors='raise')
                return name
            except:
                pass
    
    # Try to parse each column
    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                # Sample first 100 rows
                sample = df[col].head(100).dropna()
                if len(sample) > 0:
                    pd.to_datetime(sample, errors='raise')
                    return col
            except:
                pass
    
    return None


def detect_target_column(df: pd.DataFrame, exclude_cols: List[str] = None) -> Optional[str]:
    """
    Identify the most likely target variable for forecasting.
    
    Args:
        df: Input dataframe
        exclude_cols: Columns to exclude from consideration
        
    Returns:
        Name of target column or None
    """
    if exclude_cols is None:
        exclude_cols = []
    
    # Get numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Remove excluded columns
    numeric_cols = [col for col in numeric_cols if col not in exclude_cols]
    
    if len(numeric_cols) == 0:
        return None
    
    # Common target names
    common_targets = ['value', 'sales', 'revenue', 'price', 'amount', 'quantity', 'y', 'target']
    
    for target in common_targets:
        for col in numeric_cols:
            if target in col.lower():
                return col
    
    # Return first numeric column
    return numeric_cols[0]


def handle_missing_values(df: pd.DataFrame, column: str, method: str = 'interpolate') -> Tuple[pd.DataFrame, str]:
    """
    Handle missing values in a specific column.
    
    Args:
        df: Input dataframe
        column: Column name
        method: Method to handle missing values ('drop', 'ffill', 'bfill', 'interpolate', 'mean', 'median')
        
    Returns:
        Tuple of (transformed dataframe, log message)
    """
    df_copy = df.copy()
    missing_count = df_copy[column].isnull().sum()
    
    if missing_count == 0:
        return df_copy, f"ℹ️ No missing values in column '{column}'"
    
    try:
        if method == 'drop':
            df_copy = df_copy.dropna(subset=[column])
            message = f"✅ Dropped {missing_count} rows with missing values in '{column}'"
            
        elif method == 'ffill':
            df_copy[column] = df_copy[column].fillna(method='ffill')
            message = f"✅ Forward filled {missing_count} missing values in '{column}'"
            
        elif method == 'bfill':
            df_copy[column] = df_copy[column].fillna(method='bfill')
            message = f"✅ Backward filled {missing_count} missing values in '{column}'"
            
        elif method == 'interpolate':
            df_copy[column] = df_copy[column].interpolate(method='linear')
            message = f"✅ Interpolated {missing_count} missing values in '{column}'"
            
        elif method == 'mean':
            mean_val = df_copy[column].mean()
            df_copy[column] = df_copy[column].fillna(mean_val)
            message = f"✅ Filled {missing_count} missing values with mean ({mean_val:.2f}) in '{column}'"
            
        elif method == 'median':
            median_val = df_copy[column].median()
            df_copy[column] = df_copy[column].fillna(median_val)
            message = f"✅ Filled {missing_count} missing values with median ({median_val:.2f}) in '{column}'"
        
        else:
            return df_copy, f"❌ Unknown method: {method}"
        
        return df_copy, message
        
    except Exception as e:
        return df, f"❌ Error handling missing values: {str(e)}"


def detect_outliers(df: pd.DataFrame, column: str, method: str = 'iqr', threshold: float = 1.5) -> Tuple[pd.Series, str]:
    """
    Detect outliers in a numeric column.
    
    Args:
        df: Input dataframe
        column: Column name
        method: Detection method ('iqr' or 'zscore')
        threshold: Threshold for outlier detection (1.5 for IQR, 3 for Z-score)
        
    Returns:
        Tuple of (boolean series indicating outliers, log message)
    """
    try:
        if method == 'iqr':
            Q1 = df[column].quantile(0.25)
            Q3 = df[column].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
            
            outliers = (df[column] < lower_bound) | (df[column] > upper_bound)
            outlier_count = outliers.sum()
            
            message = f"📊 Detected {outlier_count} outliers using IQR method (bounds: {lower_bound:.2f} to {upper_bound:.2f})"
            
        elif method == 'zscore':
            z_scores = np.abs(stats.zscore(df[column].dropna()))
            outliers = pd.Series(False, index=df.index)
            outliers.loc[df[column].notna()] = z_scores > threshold
            outlier_count = outliers.sum()
            
            message = f"📊 Detected {outlier_count} outliers using Z-score method (threshold: {threshold})"
        
        else:
            outliers = pd.Series(False, index=df.index)
            message = f"❌ Unknown method: {method}"
        
        return outliers, message
        
    except Exception as e:
        return pd.Series(False, index=df.index), f"❌ Error detecting outliers: {str(e)}"


def resample_data(df: pd.DataFrame, datetime_col: str, target_col: str, freq: str = 'D', agg_func: str = 'mean') -> Tuple[pd.DataFrame, str]:
    """
    Resample time series data to a different frequency.
    
    Args:
        df: Input dataframe
        datetime_col: Name of datetime column
        target_col: Name of target column
        freq: Target frequency ('D', 'W', 'M', 'Y', 'H')
        agg_func: Aggregation function ('mean', 'sum', 'min', 'max', 'median')
        
    Returns:
        Tuple of (resampled dataframe, log message)
    """
    try:
        df_copy = df.copy()
        
        # Ensure datetime column is datetime type
        df_copy[datetime_col] = pd.to_datetime(df_copy[datetime_col])
        
        # Set datetime as index
        df_copy = df_copy.set_index(datetime_col)
        
        # Resample
        if agg_func == 'mean':
            df_resampled = df_copy[[target_col]].resample(freq).mean()
        elif agg_func == 'sum':
            df_resampled = df_copy[[target_col]].resample(freq).sum()
        elif agg_func == 'min':
            df_resampled = df_copy[[target_col]].resample(freq).min()
        elif agg_func == 'max':
            df_resampled = df_copy[[target_col]].resample(freq).max()
        elif agg_func == 'median':
            df_resampled = df_copy[[target_col]].resample(freq).median()
        else:
            return df, f"❌ Unknown aggregation function: {agg_func}"
        
        # Reset index
        df_resampled = df_resampled.reset_index()
        
        freq_map = {'D': 'Daily', 'W': 'Weekly', 'M': 'Monthly', 'Y': 'Yearly', 'H': 'Hourly'}
        freq_name = freq_map.get(freq, freq)
        
        message = f"✅ Resampled data to {freq_name} frequency using {agg_func} aggregation ({len(df_resampled)} rows)"
        
        return df_resampled, message
        
    except Exception as e:
        return df, f"❌ Error resampling data: {str(e)}"


def create_lag_features(df: pd.DataFrame, column: str, lags: List[int]) -> Tuple[pd.DataFrame, str]:
    """
    Create lag features for time series forecasting.
    
    Args:
        df: Input dataframe
        column: Column to create lags for
        lags: List of lag periods (e.g., [1, 7, 30])
        
    Returns:
        Tuple of (dataframe with lag features, log message)
    """
    try:
        df_copy = df.copy()
        
        for lag in lags:
            df_copy[f'{column}_lag_{lag}'] = df_copy[column].shift(lag)
        
        message = f"✅ Created {len(lags)} lag features: {lags}"
        
        return df_copy, message
        
    except Exception as e:
        return df, f"❌ Error creating lag features: {str(e)}"


def create_rolling_features(df: pd.DataFrame, column: str, windows: List[int]) -> Tuple[pd.DataFrame, str]:
    """
    Create rolling window features (mean, std).
    
    Args:
        df: Input dataframe
        column: Column to create rolling features for
        windows: List of window sizes (e.g., [7, 14, 30])
        
    Returns:
        Tuple of (dataframe with rolling features, log message)
    """
    try:
        df_copy = df.copy()
        
        for window in windows:
            df_copy[f'{column}_rolling_mean_{window}'] = df_copy[column].rolling(window=window).mean()
            df_copy[f'{column}_rolling_std_{window}'] = df_copy[column].rolling(window=window).std()
        
        message = f"✅ Created rolling features for windows: {windows}"
        
        return df_copy, message
        
    except Exception as e:
        return df, f"❌ Error creating rolling features: {str(e)}"


def decompose_series(df: pd.DataFrame, datetime_col: str, target_col: str, model: str = 'additive', period: int = None) -> Tuple[Optional[pd.DataFrame], str]:
    """
    Decompose time series into trend, seasonality, and residual components.
    
    Args:
        df: Input dataframe
        datetime_col: Name of datetime column
        target_col: Name of target column
        model: Decomposition model ('additive' or 'multiplicative')
        period: Seasonal period (auto-detected if None)
        
    Returns:
        Tuple of (dataframe with decomposition components, log message)
    """
    try:
        df_copy = df.copy()
        
        # Ensure datetime column is datetime type
        df_copy[datetime_col] = pd.to_datetime(df_copy[datetime_col])
        df_copy = df_copy.set_index(datetime_col)
        
        # Auto-detect period if not provided
        if period is None:
            freq = pd.infer_freq(df_copy.index)
            if freq and freq.startswith('D'):
                period = 7  # Weekly seasonality for daily data
            elif freq and freq.startswith('M'):
                period = 12  # Yearly seasonality for monthly data
            else:
                period = 7  # Default
        
        # Perform decomposition
        decomposition = seasonal_decompose(df_copy[target_col], model=model, period=period, extrapolate_trend='freq')
        
        # Create result dataframe
        result = pd.DataFrame({
            datetime_col: df_copy.index,
            target_col: df_copy[target_col].values,
            'trend': decomposition.trend,
            'seasonal': decomposition.seasonal,
            'residual': decomposition.resid
        })
        
        message = f"✅ Decomposed series using {model} model (period={period})"
        
        return result, message
        
    except Exception as e:
        return None, f"❌ Error decomposing series: {str(e)}"


def prepare_for_forecasting(df: pd.DataFrame, datetime_col: str, target_col: str) -> Tuple[pd.DataFrame, str]:
    """
    Prepare dataframe for forecasting by ensuring proper format.
    
    Args:
        df: Input dataframe
        datetime_col: Name of datetime column
        target_col: Name of target column
        
    Returns:
        Tuple of (prepared dataframe, log message)
    """
    try:
        df_copy = df.copy()
        
        # Convert datetime column
        df_copy[datetime_col] = pd.to_datetime(df_copy[datetime_col])
        
        # Sort by datetime
        df_copy = df_copy.sort_values(datetime_col)
        
        # Remove duplicates
        df_copy = df_copy.drop_duplicates(subset=[datetime_col])
        
        # Reset index
        df_copy = df_copy.reset_index(drop=True)
        
        # Select only necessary columns
        df_prepared = df_copy[[datetime_col, target_col]].copy()
        
        # Remove any remaining NaN values
        df_prepared = df_prepared.dropna()
        
        message = f"✅ Prepared {len(df_prepared)} rows for forecasting"
        
        return df_prepared, message
        
    except Exception as e:
        return df, f"❌ Error preparing data: {str(e)}"
