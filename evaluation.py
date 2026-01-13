"""
Model Evaluation Module
Provides metrics calculation, model comparison, and visualization functions.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots


# ==================== METRICS FUNCTIONS ====================

def calculate_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Mean Absolute Error.
    
    Args:
        y_true: Actual values
        y_pred: Predicted values
        
    Returns:
        MAE value
    """
    try:
        return np.mean(np.abs(y_true - y_pred))
    except:
        return np.nan


def calculate_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Root Mean Squared Error.
    
    Args:
        y_true: Actual values
        y_pred: Predicted values
        
    Returns:
        RMSE value
    """
    try:
        return np.sqrt(np.mean((y_true - y_pred) ** 2))
    except:
        return np.nan


def calculate_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Mean Absolute Percentage Error.
    
    Args:
        y_true: Actual values
        y_pred: Predicted values
        
    Returns:
        MAPE value (as percentage)
    """
    try:
        # Avoid division by zero
        mask = y_true != 0
        if not mask.any():
            return np.nan
        
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
        return mape
    except:
        return np.nan


def calculate_r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate R-squared score.
    
    Args:
        y_true: Actual values
        y_pred: Predicted values
        
    Returns:
        R² value
    """
    try:
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        
        if ss_tot == 0:
            return np.nan
        
        return 1 - (ss_res / ss_tot)
    except:
        return np.nan


def calculate_all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculate all evaluation metrics.
    
    Args:
        y_true: Actual values
        y_pred: Predicted values
        
    Returns:
        Dictionary with all metrics
    """
    return {
        'MAE': calculate_mae(y_true, y_pred),
        'RMSE': calculate_rmse(y_true, y_pred),
        'MAPE': calculate_mape(y_true, y_pred),
        'R²': calculate_r2_score(y_true, y_pred)
    }


# ==================== COMPARISON FUNCTIONS ====================

def evaluate_models(test_data: pd.DataFrame, forecast_data: pd.DataFrame, 
                   target_col: str, model_names: List[str]) -> pd.DataFrame:
    """
    Evaluate multiple models on test data.
    
    Args:
        test_data: Test dataframe with actual values
        forecast_data: Forecast dataframe with predictions
        target_col: Name of target column
        model_names: List of model names to evaluate
        
    Returns:
        Dataframe with evaluation metrics for each model
    """
    results = []
    
    y_true = test_data[target_col].values
    
    for model_name in model_names:
        if model_name in forecast_data.columns:
            y_pred = forecast_data[model_name].values[:len(y_true)]
            
            # Remove NaN values
            mask = ~(np.isnan(y_true) | np.isnan(y_pred))
            if mask.sum() > 0:
                metrics = calculate_all_metrics(y_true[mask], y_pred[mask])
                metrics['Model'] = model_name
                results.append(metrics)
    
    if len(results) == 0:
        return pd.DataFrame()
    
    df_results = pd.DataFrame(results)
    df_results = df_results[['Model', 'MAE', 'RMSE', 'MAPE', 'R²']]
    
    return df_results


def rank_models(comparison_df: pd.DataFrame, metric: str = 'RMSE') -> pd.DataFrame:
    """
    Rank models by performance metric.
    
    Args:
        comparison_df: Dataframe with model comparison
        metric: Metric to rank by ('MAE', 'RMSE', 'MAPE', 'R²')
        
    Returns:
        Ranked dataframe
    """
    if metric in ['MAE', 'RMSE', 'MAPE']:
        # Lower is better
        ranked = comparison_df.sort_values(metric, ascending=True)
    else:
        # Higher is better (R²)
        ranked = comparison_df.sort_values(metric, ascending=False)
    
    ranked = ranked.reset_index(drop=True)
    ranked.insert(0, 'Rank', range(1, len(ranked) + 1))
    
    return ranked


def get_best_model(comparison_df: pd.DataFrame, metric: str = 'RMSE') -> str:
    """
    Get the name of the best performing model.
    
    Args:
        comparison_df: Dataframe with model comparison
        metric: Metric to evaluate ('MAE', 'RMSE', 'MAPE', 'R²')
        
    Returns:
        Name of best model
    """
    if len(comparison_df) == 0:
        return "No models available"
    
    if metric in ['MAE', 'RMSE', 'MAPE']:
        best_idx = comparison_df[metric].idxmin()
    else:
        best_idx = comparison_df[metric].idxmax()
    
    return comparison_df.loc[best_idx, 'Model']


def explain_model_performance(model_name: str, metrics: Dict[str, float]) -> str:
    """
    Generate simple explanation of model performance.
    
    Args:
        model_name: Name of the model
        metrics: Dictionary of metrics
        
    Returns:
        Explanation text
    """
    mae = metrics.get('MAE', 0)
    rmse = metrics.get('RMSE', 0)
    mape = metrics.get('MAPE', 0)
    r2 = metrics.get('R²', 0)
    
    explanation = f"**{model_name}** Performance:\n\n"
    
    # MAPE interpretation
    if mape < 10:
        explanation += "✅ **Excellent accuracy** (MAPE < 10%)\n"
    elif mape < 20:
        explanation += "✓ **Good accuracy** (MAPE < 20%)\n"
    elif mape < 50:
        explanation += "⚠️ **Moderate accuracy** (MAPE < 50%)\n"
    else:
        explanation += "❌ **Poor accuracy** (MAPE > 50%)\n"
    
    # R² interpretation
    if r2 > 0.9:
        explanation += "✅ **Strong fit** (R² > 0.9)\n"
    elif r2 > 0.7:
        explanation += "✓ **Good fit** (R² > 0.7)\n"
    elif r2 > 0.5:
        explanation += "⚠️ **Moderate fit** (R² > 0.5)\n"
    else:
        explanation += "❌ **Weak fit** (R² < 0.5)\n"
    
    explanation += f"\n**Metrics:** MAE={mae:.2f}, RMSE={rmse:.2f}, MAPE={mape:.2f}%, R²={r2:.3f}"
    
    return explanation


# ==================== VISUALIZATION FUNCTIONS ====================

def plot_actual_vs_predicted(actual_data: pd.DataFrame, forecast_data: pd.DataFrame,
                            datetime_col: str, target_col: str, model_name: str) -> go.Figure:
    """
    Plot actual vs predicted values for a single model.
    
    Args:
        actual_data: Dataframe with actual values
        forecast_data: Dataframe with predictions
        datetime_col: Name of datetime column
        target_col: Name of target column
        model_name: Name of model to plot
        
    Returns:
        Plotly figure
    """
    fig = go.Figure()
    
    # Plot actual values
    fig.add_trace(go.Scatter(
        x=actual_data[datetime_col],
        y=actual_data[target_col],
        mode='lines+markers',
        name='Actual',
        line=dict(color='#3B82F6', width=2),
        marker=dict(size=6)
    ))
    
    # Plot predictions
    if model_name in forecast_data.columns:
        fig.add_trace(go.Scatter(
            x=forecast_data['date'],
            y=forecast_data[model_name],
            mode='lines+markers',
            name=f'{model_name} Forecast',
            line=dict(color='#10B981', width=2, dash='dash'),
            marker=dict(size=6)
        ))
    
    fig.update_layout(
        title=f'Actual vs Predicted - {model_name}',
        xaxis_title='Date',
        yaxis_title=target_col,
        template='plotly_dark',
        hovermode='x unified',
        height=500,
        font=dict(family='Inter, sans-serif')
    )
    
    return fig


def plot_all_forecasts(actual_data: pd.DataFrame, forecast_data: pd.DataFrame,
                       datetime_col: str, target_col: str, model_names: List[str]) -> go.Figure:
    """
    Plot all model forecasts together.
    
    Args:
        actual_data: Dataframe with actual values
        forecast_data: Dataframe with predictions
        datetime_col: Name of datetime column
        target_col: Name of target column
        model_names: List of model names
        
    Returns:
        Plotly figure
    """
    fig = go.Figure()
    
    # Plot actual values
    fig.add_trace(go.Scatter(
        x=actual_data[datetime_col],
        y=actual_data[target_col],
        mode='lines',
        name='Actual (Historical)',
        line=dict(color='#3B82F6', width=3),
        opacity=0.8
    ))
    
    # Color palette for models
    colors = ['#10B981', '#F59E0B', '#EF4444', '#8B5CF6', '#EC4899', 
              '#14B8A6', '#F97316', '#06B6D4', '#84CC16', '#A855F7']
    
    # Plot each model's forecast
    for idx, model_name in enumerate(model_names):
        if model_name in forecast_data.columns:
            color = colors[idx % len(colors)]
            fig.add_trace(go.Scatter(
                x=forecast_data['date'],
                y=forecast_data[model_name],
                mode='lines',
                name=model_name,
                line=dict(color=color, width=2, dash='dash'),
                opacity=0.7
            ))
    
    fig.update_layout(
        title='All Model Forecasts Comparison',
        xaxis_title='Date',
        yaxis_title=target_col,
        template='plotly_dark',
        hovermode='x unified',
        height=600,
        font=dict(family='Inter, sans-serif'),
        legend=dict(
            orientation='v',
            yanchor='top',
            y=1,
            xanchor='left',
            x=1.02
        )
    )
    
    return fig


def plot_model_comparison(comparison_df: pd.DataFrame, metric: str = 'RMSE') -> go.Figure:
    """
    Plot model comparison bar chart.
    
    Args:
        comparison_df: Dataframe with model metrics
        metric: Metric to plot
        
    Returns:
        Plotly figure
    """
    # Sort by metric
    if metric in ['MAE', 'RMSE', 'MAPE']:
        df_sorted = comparison_df.sort_values(metric, ascending=True)
    else:
        df_sorted = comparison_df.sort_values(metric, ascending=False)
    
    # Color gradient
    colors = px.colors.sequential.Viridis
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        x=df_sorted[metric],
        y=df_sorted['Model'],
        orientation='h',
        marker=dict(
            color=df_sorted[metric],
            colorscale='Viridis',
            showscale=True
        ),
        text=df_sorted[metric].round(2),
        textposition='auto'
    ))
    
    fig.update_layout(
        title=f'Model Comparison by {metric}',
        xaxis_title=metric,
        yaxis_title='Model',
        template='plotly_dark',
        height=max(400, len(df_sorted) * 40),
        font=dict(family='Inter, sans-serif')
    )
    
    return fig


def plot_error_metrics(comparison_df: pd.DataFrame) -> go.Figure:
    """
    Plot multiple error metrics comparison.
    
    Args:
        comparison_df: Dataframe with model metrics
        
    Returns:
        Plotly figure with subplots
    """
    metrics = ['MAE', 'RMSE', 'MAPE', 'R²']
    
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=metrics,
        specs=[[{'type': 'bar'}, {'type': 'bar'}],
               [{'type': 'bar'}, {'type': 'bar'}]]
    )
    
    for idx, metric in enumerate(metrics):
        row = idx // 2 + 1
        col = idx % 2 + 1
        
        # Sort data
        if metric in ['MAE', 'RMSE', 'MAPE']:
            df_sorted = comparison_df.sort_values(metric, ascending=True)
        else:
            df_sorted = comparison_df.sort_values(metric, ascending=False)
        
        fig.add_trace(
            go.Bar(
                x=df_sorted['Model'],
                y=df_sorted[metric],
                name=metric,
                marker_color='#3B82F6',
                showlegend=False
            ),
            row=row, col=col
        )
    
    fig.update_layout(
        title_text='Comprehensive Model Metrics Comparison',
        template='plotly_dark',
        height=800,
        font=dict(family='Inter, sans-serif')
    )
    
    fig.update_xaxes(tickangle=45)
    
    return fig


def plot_forecast_with_confidence(forecast_data: pd.DataFrame, model_name: str,
                                  confidence_level: float = 0.95) -> go.Figure:
    """
    Plot forecast with confidence intervals (simplified version).
    
    Args:
        forecast_data: Dataframe with forecasts
        model_name: Name of model
        confidence_level: Confidence level (not used in simple version)
        
    Returns:
        Plotly figure
    """
    fig = go.Figure()
    
    if model_name in forecast_data.columns:
        predictions = forecast_data[model_name].values
        
        # Simple confidence interval (±10% for demonstration)
        upper_bound = predictions * 1.1
        lower_bound = predictions * 0.9
        
        # Plot confidence interval
        fig.add_trace(go.Scatter(
            x=forecast_data['date'],
            y=upper_bound,
            mode='lines',
            name='Upper Bound',
            line=dict(width=0),
            showlegend=False
        ))
        
        fig.add_trace(go.Scatter(
            x=forecast_data['date'],
            y=lower_bound,
            mode='lines',
            name='Lower Bound',
            line=dict(width=0),
            fillcolor='rgba(59, 130, 246, 0.2)',
            fill='tonexty',
            showlegend=True
        ))
        
        # Plot forecast
        fig.add_trace(go.Scatter(
            x=forecast_data['date'],
            y=predictions,
            mode='lines+markers',
            name=f'{model_name} Forecast',
            line=dict(color='#10B981', width=3),
            marker=dict(size=8)
        ))
    
    fig.update_layout(
        title=f'Forecast with Confidence Interval - {model_name}',
        xaxis_title='Date',
        yaxis_title='Forecast Value',
        template='plotly_dark',
        hovermode='x unified',
        height=500,
        font=dict(family='Inter, sans-serif')
    )
    
    return fig
