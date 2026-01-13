# 📈 ETL & Forecasting Data Product

A professional, production-grade **Decision-Support Forecasting Engine** that enables users to upload any time-series dataset, clean and transform it, apply multiple forecasting models, and compare results through an interactive, visually stunning web interface.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## ✨ Features

- **📤 Dataset-Agnostic System** - Works with any time-series data (CSV/Excel)
- **🤖 14+ Forecasting Models** - Classical, Statistical, ML, and Advanced models
- **🎨 Premium UI Design** - Glassmorphism, dark mode, and smooth animations
- **🔧 Complete ETL Pipeline** - Data cleaning, transformation, and feature engineering
- **📊 Interactive Visualizations** - Powered by Plotly for stunning charts
- **📈 Model Comparison** - Comprehensive metrics and rankings
- **💾 Export Results** - Download forecasts and metrics as CSV

## 🚀 Quick Start

### Installation

1. **Clone or download this project**

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Run the application:**
```bash
streamlit run app.py
```

4. **Open your browser** at `http://localhost:8501`

## 📊 Forecasting Models

### Classical Models (6)
- **Naive Forecast** - Last value propagation
- **Moving Average** - Simple moving average
- **Simple Exponential Smoothing** - Single exponential smoothing
- **Holt Linear** - Linear trend model
- **Holt-Winters Additive** - Additive seasonality
- **Holt-Winters Multiplicative** - Multiplicative seasonality

### Statistical Models (2)
- **ARIMA** - Auto Regressive Integrated Moving Average
- **SARIMA** - Seasonal ARIMA

### Machine Learning Models (5)
- **Linear Regression** - Time index based
- **Ridge Regression** - L2 regularization
- **Lasso Regression** - L1 regularization
- **Random Forest** - Ensemble trees
- **XGBoost** - Gradient boosting

### Advanced Models (1)
- **Facebook Prophet** - Advanced forecasting with seasonality detection

## 🎯 User Workflow

### Step 1: Upload Data
- Upload CSV or Excel file
- View dataset preview and metadata
- Auto-detect date and target columns
- Identify data frequency

### Step 2: Clean & Transform
- Handle missing values (interpolate, fill, drop)
- Detect and manage outliers
- Resample data to different frequencies
- Prepare data for forecasting

### Step 3: Feature Engineering
- Create lag features (1, 7, 30 days)
- Generate rolling window statistics
- Decompose time series (trend, seasonality, residual)

### Step 4: Model Selection
- Select from 14+ forecasting models
- Configure train-test split
- Set forecast horizon
- Train models with one click

### Step 5: Results Dashboard
- View all model forecasts
- Compare performance metrics (MAE, RMSE, MAPE, R²)
- Analyze individual models
- Download results as CSV

## 📁 Project Structure

```
New folder/
├── app.py                    # Main Streamlit application
├── etl.py                    # ETL pipeline module
├── forecasting.py            # Forecasting engine (14+ models)
├── evaluation.py             # Model evaluation & visualization
├── utils.py                  # Utility functions
├── requirements.txt          # Python dependencies
├── README.md                 # This file
└── .streamlit/
    └── config.toml          # Streamlit theme configuration
```

## 🎨 Design System

### Color Palette
- **Primary:** Deep Blue (#1E3A8A)
- **Secondary:** Vibrant Blue (#3B82F6)
- **Accent:** Emerald Green (#10B981)
- **Background:** Dark Slate (#0F172A)
- **Surface:** Slate (#1E293B)

### Design Features
- ✨ Glassmorphism effects
- 🌈 Smooth gradients
- 🎭 Micro-animations
- 🌙 Professional dark mode
- 📱 Responsive layout

## 📊 Evaluation Metrics

- **MAE** (Mean Absolute Error) - Average absolute difference
- **RMSE** (Root Mean Squared Error) - Square root of average squared differences
- **MAPE** (Mean Absolute Percentage Error) - Percentage-based accuracy
- **R²** (R-squared) - Proportion of variance explained

## 🔧 Technical Details

### Dependencies
- **streamlit** - Web application framework
- **pandas** - Data manipulation
- **numpy** - Numerical operations
- **scikit-learn** - Machine learning models
- **statsmodels** - Statistical models (ARIMA, SARIMA, Holt-Winters)
- **prophet** - Facebook's forecasting library
- **xgboost** - Gradient boosting
- **plotly** - Interactive visualizations

### System Requirements
- Python 3.8 or higher
- 4GB RAM minimum (8GB recommended for large datasets)
- Modern web browser (Chrome, Firefox, Edge)

## 🐛 Troubleshooting

### Prophet Installation Issues
If Prophet fails to install:
```bash
# Windows
conda install -c conda-forge prophet

# Linux/Mac
pip install pystan==2.19.1.1
pip install prophet
```

### Large Dataset Performance
For datasets >100k rows:
- Use resampling to reduce data size
- Select fewer models for faster training
- Increase system RAM if possible

### Visualization Not Showing
- Ensure Plotly is installed: `pip install plotly`
- Clear browser cache
- Try a different browser

## 📚 Usage Examples

### Example 1: Sales Forecasting
1. Upload daily sales data (CSV)
2. Clean missing values using interpolation
3. Create 7-day and 30-day lag features
4. Train ARIMA, Prophet, and XGBoost
5. Compare results and select best model

### Example 2: Stock Price Prediction
1. Upload historical stock prices
2. Handle outliers using IQR method
3. Decompose series to identify trends
4. Train multiple ML models
5. Forecast next 30 days

### Example 3: Energy Consumption
1. Upload hourly energy data
2. Resample to daily frequency
3. Create rolling averages
4. Train Holt-Winters and SARIMA
5. Analyze seasonal patterns

## 🎓 Academic Context

This project demonstrates:
- **Data Engineering** - ETL pipeline design
- **Time Series Analysis** - Decomposition, stationarity
- **Statistical Modeling** - ARIMA, SARIMA, exponential smoothing
- **Machine Learning** - Regression, ensemble methods
- **Software Engineering** - Modular design, clean code
- **UI/UX Design** - Professional interface design

## 🚀 Future Enhancements

- [ ] LSTM/Deep Learning models
- [ ] Ensemble methods (model stacking)
- [ ] Anomaly detection
- [ ] Multi-variate forecasting
- [ ] Database integration
- [ ] REST API endpoint
- [ ] User authentication
- [ ] Automated scheduling
- [ ] PDF report generation
- [ ] Model persistence (save/load)

## 📄 License

This project is licensed under the MIT License.

## 👨‍💻 Author

Built with ❤️ using Python and Streamlit

## 🙏 Acknowledgments

- **Streamlit** - Amazing web framework
- **Facebook Prophet** - Powerful forecasting library
- **Plotly** - Beautiful visualizations
- **scikit-learn** - Comprehensive ML library

---

**Note:** This is a professional data product designed for both academic and industry use. All components are production-ready with comprehensive error handling and documentation.
