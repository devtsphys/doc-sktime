# sktime Complete Reference Card

## Overview

sktime is a unified framework for machine learning with time series data. It provides tools for forecasting, time series classification, regression, clustering, and annotation.

## Installation

```bash
pip install sktime
pip install sktime[all_extras]  # All dependencies
```

-----

## Core Modules

### 1. Forecasting (`sktime.forecasting`)

Time series prediction and forecasting models.

### 2. Classification (`sktime.classification`)

Classify time series into categories.

### 3. Regression (`sktime.regression`)

Predict continuous values from time series.

### 4. Clustering (`sktime.clustering`)

Group similar time series together.

### 5. Transformation (`sktime.transformations`)

Feature extraction and preprocessing.

### 6. Performance (`sktime.performance_metrics`)

Evaluate model performance.

-----

## Quick Method Reference Table

|Category                 |Method/Class                          |Purpose                              |
|-------------------------|--------------------------------------|-------------------------------------|
|**Forecasting Models**   |                                      |                                     |
|                         |`NaiveForecaster`                     |Simple baseline forecasts            |
|                         |`ThetaForecaster`                     |Theta method forecasting             |
|                         |`AutoARIMA`                           |Automated ARIMA selection            |
|                         |`ARIMA`                               |ARIMA models                         |
|                         |`ExponentialSmoothing`                |ETS models                           |
|                         |`Prophet`                             |Facebook Prophet                     |
|                         |`BATS`, `TBATS`                       |Complex seasonality                  |
|                         |`AutoETS`                             |Automated ETS selection              |
|                         |`STLForecaster`                       |STL decomposition + forecasting      |
|                         |`PolynomialTrendForecaster`           |Polynomial trend fitting             |
|                         |`EnsembleForecaster`                  |Ensemble of forecasters              |
|                         |`TransformedTargetForecaster`         |Transform then forecast              |
|                         |`ForecastingPipeline`                 |Pipeline of transformers + forecaster|
|                         |`DirectTabularRegressionForecaster`   |Use sklearn regressors               |
|                         |`RecursiveTabularRegressionForecaster`|Recursive sklearn forecasting        |
|                         |`VAR`                                 |Vector autoregression                |
|**Classification Models**|                                      |                                     |
|                         |`TimeSeriesForestClassifier`          |Random forest for TS                 |
|                         |`KNeighborsTimeSeriesClassifier`      |k-NN with TS distances               |
|                         |`RocketClassifier`                    |ROCKET algorithm                     |
|                         |`Arsenal`                             |Arsenal ensemble                     |
|                         |`ShapeletTransformClassifier`         |Shapelet-based                       |
|                         |`BOSSEnsemble`                        |BOSS algorithm                       |
|                         |`HIVECOTEV2`                          |State-of-art ensemble                |
|                         |`ColumnEnsembleClassifier`            |Ensemble across dimensions           |
|**Regression Models**    |                                      |                                     |
|                         |`TimeSeriesForestRegressor`           |Random forest for TS regression      |
|                         |`KNeighborsTimeSeriesRegressor`       |k-NN regression                      |
|                         |`RocketRegressor`                     |ROCKET for regression                |
|**Clustering Models**    |                                      |                                     |
|                         |`TimeSeriesKMeans`                    |K-means with TS distances            |
|                         |`TimeSeriesKMedoids`                  |K-medoids clustering                 |
|                         |`TimeSeriesKernelKMeans`              |Kernel k-means                       |
|**Transformations**      |                                      |                                     |
|                         |`Detrender`                           |Remove trend                         |
|                         |`Deseasonalizer`                      |Remove seasonality                   |
|                         |`BoxCoxTransformer`                   |Box-Cox transformation               |
|                         |`LogTransformer`                      |Log transformation                   |
|                         |`Differencer`                         |Differencing                         |
|                         |`FeatureUnion`                        |Combine transformers                 |
|                         |`WindowSummarizer`                    |Sliding window features              |
|                         |`TSFreshFeatureExtractor`             |Extract tsfresh features             |
|                         |`Catch22`                             |22 canonical features                |
|                         |`PCATransformer`                      |PCA on time series                   |
|                         |`PaddingTransformer`                  |Pad series to equal length           |
|                         |`TruncationTransformer`               |Truncate series                      |
|                         |`Imputer`                             |Fill missing values                  |
|                         |`HampelFilter`                        |Outlier detection/removal            |
|**Performance Metrics**  |                                      |                                     |
|                         |`mean_absolute_percentage_error`      |MAPE                                 |
|                         |`mean_squared_error`                  |MSE                                  |
|                         |`mean_absolute_error`                 |MAE                                  |
|                         |`median_absolute_error`               |MedAE                                |
|                         |`mean_squared_percentage_error`       |MSPE                                 |
|                         |`geometric_mean_absolute_error`       |GMAE                                 |
|**Data Handling**        |                                      |                                     |
|                         |`load_airline`                        |Load example datasets                |
|                         |`make_forecasting_problem`            |Generate synthetic data              |
|                         |`temporal_train_test_split`           |Time-aware splitting                 |

-----

## Data Structures

### Pandas-Based Formats

sktime uses pandas data structures with specific conventions:

```python
import pandas as pd
import numpy as np
from sktime.datasets import load_airline

# 1. Univariate time series (pd.Series with DatetimeIndex)
y = pd.Series([1, 2, 3, 4, 5], 
              index=pd.date_range('2020-01', periods=5, freq='M'))

# 2. Multivariate time series (pd.DataFrame with DatetimeIndex)
X = pd.DataFrame({
    'var1': [1, 2, 3, 4, 5],
    'var2': [5, 4, 3, 2, 1]
}, index=pd.date_range('2020-01', periods=5, freq='M'))

# 3. Panel data (multiple time series)
# Hierarchical index: (instance, timepoint)
from sktime.utils._testing.hierarchical import _make_hierarchical

# 4. Load example data
y = load_airline()
```

-----

## Forecasting Examples

### Basic Forecasting Workflow

```python
from sktime.forecasting.naive import NaiveForecaster
from sktime.forecasting.model_selection import temporal_train_test_split
from sktime.performance_metrics.forecasting import mean_absolute_percentage_error
from sktime.datasets import load_airline

# Load data
y = load_airline()

# Split data
y_train, y_test = temporal_train_test_split(y, test_size=36)

# Create and fit forecaster
forecaster = NaiveForecaster(strategy="last", sp=12)
forecaster.fit(y_train)

# Make predictions
fh = np.arange(1, len(y_test) + 1)  # Forecast horizon
y_pred = forecaster.predict(fh)

# Evaluate
mape = mean_absolute_percentage_error(y_test, y_pred)
print(f"MAPE: {mape:.2%}")
```

### ARIMA Forecasting

```python
from sktime.forecasting.arima import ARIMA, AutoARIMA

# Manual ARIMA
forecaster = ARIMA(order=(1, 1, 1), seasonal_order=(0, 1, 1, 12))
forecaster.fit(y_train)
y_pred = forecaster.predict(fh)

# Auto ARIMA
auto_arima = AutoARIMA(sp=12, suppress_warnings=True, stepwise=True)
auto_arima.fit(y_train)
y_pred = auto_arima.predict(fh)
```

### Exponential Smoothing

```python
from sktime.forecasting.ets import AutoETS

forecaster = AutoETS(auto=True, sp=12, n_jobs=-1)
forecaster.fit(y_train)
y_pred = forecaster.predict(fh)
```

### Prophet Forecasting

```python
from sktime.forecasting.fbprophet import Prophet

forecaster = Prophet(
    seasonality_mode='multiplicative',
    n_changepoints=25,
    yearly_seasonality=True
)
forecaster.fit(y_train)
y_pred = forecaster.predict(fh)
```

### Ensemble Forecasting

```python
from sktime.forecasting.compose import EnsembleForecaster
from sktime.forecasting.naive import NaiveForecaster
from sktime.forecasting.theta import ThetaForecaster
from sktime.forecasting.exp_smoothing import ExponentialSmoothing

forecasters = [
    ("naive", NaiveForecaster(strategy="drift")),
    ("theta", ThetaForecaster(sp=12)),
    ("ets", ExponentialSmoothing(seasonal="add", sp=12))
]

ensemble = EnsembleForecaster(forecasters=forecasters)
ensemble.fit(y_train)
y_pred = ensemble.predict(fh)
```

### Pipeline with Transformations

```python
from sktime.forecasting.compose import TransformedTargetForecaster
from sktime.transformations.series.detrend import Detrender
from sktime.transformations.series.adapt import TabularToSeriesAdaptor
from sklearn.preprocessing import StandardScaler

# Detrend then forecast
forecaster = TransformedTargetForecaster([
    ("detrend", Detrender(forecaster=PolynomialTrendForecaster(degree=1))),
    ("forecast", NaiveForecaster())
])
forecaster.fit(y_train)
y_pred = forecaster.predict(fh)
```

### Reduction to Tabular Regression

```python
from sktime.forecasting.compose import make_reduction
from sklearn.ensemble import RandomForestRegressor

# Use any sklearn regressor for forecasting
forecaster = make_reduction(
    RandomForestRegressor(n_estimators=100),
    strategy="recursive",
    window_length=12
)
forecaster.fit(y_train)
y_pred = forecaster.predict(fh)
```

### Exogenous Variables

```python
# Create exogenous variables
X = pd.DataFrame({
    'trend': np.arange(len(y)),
    'month': y.index.month
}, index=y.index)

X_train, X_test = temporal_train_test_split(X, test_size=36)

# Fit with exogenous variables
forecaster = AutoARIMA(sp=12)
forecaster.fit(y_train, X=X_train)
y_pred = forecaster.predict(fh, X=X_test)
```

### Update Forecaster

```python
# Fit on initial data
forecaster.fit(y_train)

# Update with new data (faster than refitting)
forecaster.update(y_test[:12], update_params=True)

# Predict future
y_pred = forecaster.predict(fh=np.arange(1, 13))
```

-----

## Time Series Classification

### Basic Classification

```python
from sktime.classification.interval_based import TimeSeriesForestClassifier
from sktime.datasets import load_arrow_head
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load data
X, y = load_arrow_head(return_X_y=True)

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

# Classify
classifier = TimeSeriesForestClassifier(n_estimators=100)
classifier.fit(X_train, y_train)
y_pred = classifier.predict(X_test)

# Evaluate
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.2%}")
```

### ROCKET Classifier

```python
from sktime.classification.kernel_based import RocketClassifier

classifier = RocketClassifier(num_kernels=10000)
classifier.fit(X_train, y_train)
y_pred = classifier.predict(X_test)
```

### k-Nearest Neighbors with DTW

```python
from sktime.classification.distance_based import KNeighborsTimeSeriesClassifier

classifier = KNeighborsTimeSeriesClassifier(
    n_neighbors=5,
    distance="dtw",
    distance_params={"window": 0.2}
)
classifier.fit(X_train, y_train)
y_pred = classifier.predict(X_test)
```

### HIVE-COTE v2 (State-of-Art)

```python
from sktime.classification.hybrid import HIVECOTEV2

# Warning: computationally expensive
classifier = HIVECOTEV2()
classifier.fit(X_train, y_train)
y_pred = classifier.predict(X_test)
```

-----

## Time Series Regression

```python
from sktime.regression.interval_based import TimeSeriesForestRegressor
from sktime.datasets import load_covid_3month
from sklearn.metrics import mean_squared_error

# Load data
X, y = load_covid_3month(return_X_y=True)

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3)

# Regress
regressor = TimeSeriesForestRegressor(n_estimators=100)
regressor.fit(X_train, y_train)
y_pred = regressor.predict(X_test)

# Evaluate
mse = mean_squared_error(y_test, y_pred)
print(f"MSE: {mse:.4f}")
```

-----

## Time Series Clustering

```python
from sktime.clustering.k_means import TimeSeriesKMeans
from sktime.datasets import load_basic_motions

# Load data
X, y = load_basic_motions(return_X_y=True)

# Cluster
clusterer = TimeSeriesKMeans(
    n_clusters=4,
    metric="dtw",
    n_init=10,
    max_iter=100
)
clusterer.fit(X)
labels = clusterer.predict(X)

# Get cluster centers
centers = clusterer.cluster_centers_
```

-----

## Transformations

### Detrending

```python
from sktime.transformations.series.detrend import Detrender
from sktime.forecasting.trend import PolynomialTrendForecaster

detrender = Detrender(forecaster=PolynomialTrendForecaster(degree=1))
y_detrended = detrender.fit_transform(y)
```

### Deseasonalization

```python
from sktime.transformations.series.detrend import Deseasonalizer

deseasonalizer = Deseasonalizer(sp=12, model="multiplicative")
y_deseasonalized = deseasonalizer.fit_transform(y)
```

### Box-Cox Transformation

```python
from sktime.transformations.series.boxcox import BoxCoxTransformer

transformer = BoxCoxTransformer()
y_transformed = transformer.fit_transform(y)
y_original = transformer.inverse_transform(y_transformed)
```

### Differencing

```python
from sktime.transformations.series.difference import Differencer

# First difference
diff1 = Differencer(lags=1)
y_diff1 = diff1.fit_transform(y)

# Seasonal difference
diff_seasonal = Differencer(lags=12)
y_diff_seasonal = diff_seasonal.fit_transform(y)
```

### Feature Extraction

```python
from sktime.transformations.panel.catch22 import Catch22

# Extract 22 canonical time series features
catch22 = Catch22()
X_features = catch22.fit_transform(X)
```

### Window Summarizer

```python
from sktime.transformations.series.summarize import WindowSummarizer
import numpy as np

# Create lag features
summarizer = WindowSummarizer(
    lag_feature={
        "lag": [1, 2, 3],
        "mean": [[1, 7], [1, 14]],
        "std": [[1, 7]]
    },
    n_jobs=1
)
X_windowed = summarizer.fit_transform(y)
```

-----

## Model Selection & Validation

### Temporal Train-Test Split

```python
from sktime.forecasting.model_selection import temporal_train_test_split

# Simple split
y_train, y_test = temporal_train_test_split(y, test_size=0.2)

# With exogenous variables
y_train, y_test, X_train, X_test = temporal_train_test_split(
    y, X, test_size=36
)
```

### Cross-Validation

```python
from sktime.forecasting.model_selection import (
    SlidingWindowSplitter,
    ExpandingWindowSplitter,
    ForecastingGridSearchCV
)

# Sliding window CV
cv = SlidingWindowSplitter(
    fh=np.arange(1, 13),
    window_length=60,
    step_length=12
)

# Expanding window CV
cv = ExpandingWindowSplitter(
    fh=np.arange(1, 13),
    initial_window=60,
    step_length=12
)

# Use with cross-validation
from sktime.forecasting.model_selection import evaluate
results = evaluate(
    forecaster=NaiveForecaster(),
    y=y,
    cv=cv,
    scoring=mean_absolute_percentage_error
)
```

### Grid Search

```python
from sktime.forecasting.model_selection import ForecastingGridSearchCV
from sktime.forecasting.theta import ThetaForecaster

# Define parameter grid
param_grid = {
    "sp": [4, 12],
    "deseasonalize": [True, False]
}

# Grid search
gscv = ForecastingGridSearchCV(
    forecaster=ThetaForecaster(),
    cv=cv,
    param_grid=param_grid,
    scoring=mean_absolute_percentage_error
)

gscv.fit(y_train)
y_pred = gscv.predict(fh)

# Best parameters
print(gscv.best_params_)
print(gscv.best_score_)
```

-----

## Performance Metrics

### Forecasting Metrics

```python
from sktime.performance_metrics.forecasting import (
    mean_absolute_percentage_error,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    geometric_mean_absolute_error,
    mean_absolute_scaled_error
)

# MAPE
mape = mean_absolute_percentage_error(y_test, y_pred)

# MAE
mae = mean_absolute_error(y_test, y_pred)

# MSE
mse = mean_squared_error(y_test, y_pred)

# MASE (requires training data)
from sktime.performance_metrics.forecasting import mean_absolute_scaled_error
mase = mean_absolute_scaled_error(y_test, y_pred, y_train=y_train, sp=12)
```

### Classification Metrics

```python
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)
```

-----

## Advanced Techniques

### Hierarchical Reconciliation

```python
from sktime.forecasting.reconcile import ReconcilerForecaster
from sktime.transformations.hierarchical.aggregate import Aggregator

# Create hierarchy
agg = Aggregator()
y_hier = agg.fit_transform(y)

# Forecast with reconciliation
forecaster = ReconcilerForecaster(
    NaiveForecaster(),
    method="bu"  # bottom-up
)
forecaster.fit(y_hier)
y_pred = forecaster.predict(fh)
```

### Online Learning

```python
from sktime.forecasting.online_learning import OnlineEnsembleForecaster

forecaster = OnlineEnsembleForecaster([
    ("naive", NaiveForecaster()),
    ("theta", ThetaForecaster())
])

# Fit initially
forecaster.fit(y_train)

# Update incrementally
for new_data in streaming_data:
    forecaster.update(new_data)
    prediction = forecaster.predict(fh=1)
```

### Conformal Prediction

```python
from sktime.forecasting.conformal import ConformalIntervals

# Get prediction intervals
forecaster_with_intervals = ConformalIntervals(
    NaiveForecaster(),
    method="residual"
)
forecaster_with_intervals.fit(y_train)
y_pred_intervals = forecaster_with_intervals.predict_interval(fh, coverage=0.95)
```

### Time Series Annotation (Segmentation)

```python
from sktime.annotation.clasp import ClaSPSegmentation

# Segment time series
segmenter = ClaSPSegmentation(period_length=10, n_cps=5)
segments = segmenter.fit_predict(y)
```

-----

## Best Practices

### 1. Always Check Stationarity

```python
from statsmodels.tsa.stattools import adfuller

# ADF test
result = adfuller(y)
print(f'ADF Statistic: {result[0]:.4f}')
print(f'p-value: {result[1]:.4f}')

# If non-stationary, difference
if result[1] > 0.05:
    y_diff = Differencer(lags=1).fit_transform(y)
```

### 2. Handle Missing Values

```python
from sktime.transformations.series.impute import Imputer

imputer = Imputer(method="mean")
y_imputed = imputer.fit_transform(y)
```

### 3. Scale When Needed

```python
from sktime.transformations.series.adapt import TabularToSeriesAdaptor
from sklearn.preprocessing import StandardScaler

scaler = TabularToSeriesAdaptor(StandardScaler())
y_scaled = scaler.fit_transform(y)
```

### 4. Use Pipelines

```python
from sktime.forecasting.compose import TransformedTargetForecaster
from sktime.transformations.series.boxcox import LogTransformer

pipeline = TransformedTargetForecaster([
    ("log", LogTransformer()),
    ("deseasonalize", Deseasonalizer(sp=12)),
    ("forecast", AutoARIMA(sp=12))
])
pipeline.fit(y_train)
y_pred = pipeline.predict(fh)
```

### 5. Save and Load Models

```python
import pickle

# Save
with open('model.pkl', 'wb') as f:
    pickle.dump(forecaster, f)

# Load
with open('model.pkl', 'rb') as f:
    loaded_forecaster = pickle.load(f)
```

-----

## Common Patterns

### Pattern 1: Baseline Comparison

```python
models = {
    'Naive': NaiveForecaster(strategy="last"),
    'Seasonal Naive': NaiveForecaster(strategy="last", sp=12),
    'Drift': NaiveForecaster(strategy="drift"),
    'Mean': NaiveForecaster(strategy="mean")
}

results = {}
for name, model in models.items():
    model.fit(y_train)
    y_pred = model.predict(fh)
    results[name] = mean_absolute_percentage_error(y_test, y_pred)

# Print sorted results
for name, score in sorted(results.items(), key=lambda x: x[1]):
    print(f"{name}: {score:.2%}")
```

### Pattern 2: Feature Engineering for Classification

```python
from sktime.transformations.panel.compose import ColumnConcatenator

# Combine multiple feature extractors
feature_pipeline = ColumnConcatenator([
    ("catch22", Catch22()),
    ("summary", SummaryTransformer()),
])

X_features = feature_pipeline.fit_transform(X_train)

# Use with classifier
from sklearn.ensemble import RandomForestClassifier
clf = RandomForestClassifier()
clf.fit(X_features, y_train)
```

### Pattern 3: Multi-step Forecasting

```python
# Direct multi-step
fh = [1, 2, 3, 6, 12]  # Forecast specific horizons
y_pred = forecaster.predict(fh)

# Recursive (all steps up to h)
fh = np.arange(1, 13)  # Next 12 periods
y_pred = forecaster.predict(fh)
```

-----

## Troubleshooting

### Issue: Frequency Not Inferred

```python
# Explicitly set frequency
y.index.freq = 'M'  # Monthly
y = y.asfreq('M')
```

### Issue: Different Length Series

```python
from sktime.transformations.panel.padder import PaddingTransformer

padder = PaddingTransformer()
X_padded = padder.fit_transform(X)
```

### Issue: Memory Error with Large Datasets

```python
# Use sample or reduce features
X_sample = X.sample(frac=0.1)

# Or use approximate methods
from sktime.classification.kernel_based import Arsenal
clf = Arsenal(num_kernels=500)  # Reduce kernels
```

-----

## Quick Reference Commands

```python
# Load example datasets
from sktime.datasets import (
    load_airline,           # Univariate
    load_longley,          # Multivariate
    load_arrow_head,       # Classification
    load_shampoo_sales,    # Simple univariate
)

# Get forecaster info
forecaster.get_params()
forecaster.is_fitted

# Check supported capabilities
forecaster.get_tag("capability:exogenous")
forecaster.get_tag("capability:pred_int")

# Available strategies
# NaiveForecaster: "last", "mean", "drift", "seasonal_last"
```

-----

## Resources

- Documentation: https://www.sktime.net
- GitHub: https://github.com/sktime/sktime
- Paper: https://arxiv.org/abs/1909.07872
- Tutorials: https://www.sktime.net/en/stable/tutorials.html

-----

## Version Information

This reference is based on sktime 0.30+. Always check the official documentation for the latest features and updates.