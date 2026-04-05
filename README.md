# Automated Tabular Preprocessing

A configurable, fit/transform preprocessing pipeline for tabular datasets. Handles the full journey from raw CSV to model-ready arrays: cleaning, encoding, feature engineering, scaling, and class-balanced augmentation.

## Class Hierarchy

```
AbstractPreprocessor (ABC)
    |
    +-- TabularDataPreprocessor
            |
            +-- AugmentedDataPreprocessor
```

| Class | Purpose |
|-------|---------|
| `AbstractPreprocessor` | Base class with common cleaning methods (duplicates, missing values, column drops, value replacement) and the fit/transform state machine (`_is_fitting`, `_fitted`). |
| `TabularDataPreprocessor` | Full preprocessing pipeline: encoding, outlier handling, feature selection, binning, skew correction, correlation/variance filtering, and scaling. Exposes `_run_preprocessing_pipeline()` (fit + transform) and `transform(df)` (transform only). |
| `AugmentedDataPreprocessor` | Extends the pipeline with post-scaling data augmentation (SMOTE/SMOTENC, CTGAN, TVAE). Augmentation runs only during fitting, never during transform. |

## Quick Start

```python
import pandas as pd
from automated_tabular_preprocessing import TabularDataPreprocessor, AugmentedDataPreprocessor

train_df = pd.read_csv("data/X_fold1_train.csv")
test_df  = pd.read_csv("data/X_fold1_test.csv")

# ---- Fit on training data ----
preprocessor = AugmentedDataPreprocessor(
    df=train_df,
    target_column="label",
    features_to_skip_scaling=["age_group"],   # keep numeric but don't scale
    strategy="smote",
)
preprocessor._run_preprocessing_pipeline()

X_train = preprocessor.df.drop(columns=["label"]).values
y_train = preprocessor.df["label"].values

# ---- Transform test data (uses training-fitted statistics) ----
preprocessor.transform(test_df)

X_test = preprocessor.df.drop(columns=["label"]).values
y_test = preprocessor.df["label"].values
```

## Pipeline Steps

The pipeline runs these steps in order. Each opt-in step is controlled by a constructor flag.

| # | Step | Default | Constructor flag | What it does |
|---|------|---------|-----------------|-------------|
| 1 | Drop columns | always | `cols_to_drop=[]` | Remove user-specified columns |
| 2 | Drop duplicates | always | -- | Remove exact duplicate rows |
| 3 | Handle missing values | always | `missing_values_threshold=0.4` | Drop columns > threshold missing; impute remainder (median for numeric, mode for categorical) |
| 4 | Replace sentinel values | off | `value_to_replace=None` | Replace a specific value with the column mode |
| 5 | Winsorize | off | `winsorize=False`, `winsorize_limits=(0.01, 0.01)` | Cap extreme values at percentile bounds |
| 6 | Remove outliers (IQR) | off | `remove_outliers=False`, `iqr_multiplier=1.5` | Drop rows with values outside IQR bounds (training only) |
| 7 | Feature selection | off | `number_of_top_k_features=0`, `feature_selection_method='trees'` | Select top-k features by importance (ExtraTrees or f_classif) |
| 8 | Bin features | off | `bin_features=None`, `bin_strategy='quantile'`, `n_bins=5` | Discretise continuous features into bins |
| 9 | Encode categoricals | on | `encode_categorical=True`, `categorical_encoder='factorize'` | Encode object/category columns (factorize or one-hot) |
| 10 | Encode target | always | `model_type='classical'` | Label-encode target (classical) or one-hot (neural_network) |
| 11 | Remove correlated | off | `remove_highly_correlated=False` | Drop features with |correlation| > 0.8 |
| 12 | Remove low variance | off | `remove_low_variance=False` | Drop features with variance < 0.01 |
| 13 | Transform skewed | off | `transform_skewed=False`, `skewness_threshold=1.0` | Yeo-Johnson transform on features with |skewness| > threshold |
| 14 | Scale | always | `numerical_scaler='standard'` | StandardScaler, MinMaxScaler, or RobustScaler |
| 15 | Augment (AugmentedDataPreprocessor only) | on | `strategy='smote'` | SMOTE/SMOTENC, CTGAN, or TVAE oversampling (training only) |

## Fit / Transform Pattern

The preprocessor follows a scikit-learn-style fit/transform pattern to prevent data leakage:

```python
# Fit: learns statistics from training data and transforms it
preprocessor._run_preprocessing_pipeline()

# Transform: applies learned statistics to new data
preprocessor.transform(test_df)
```

**What gets stored during fit** (in `self._fitted`):

| Key | Used by | What it stores |
|-----|---------|---------------|
| `impute_values` | `_handle_missing_values` | Median/mean per numeric column, mode per categorical column |
| `replace_modes` | `_replace_value_with_mode` | Mode values per column for sentinel replacement |
| `winsorize_bounds` | `_winsorize_features` | `(lo, hi)` percentile bounds per column |
| `selected_features` | `_select_top_k_features` | List of column names to keep |
| `bin_edges` | `_bin_features` | Bin edge arrays per column |
| `cat_factorize` | `_encode_categorical_features` | Category-to-integer mappings per column |
| `onehot_columns` | `_encode_categorical_features` | Expected one-hot column names |
| `target_factorize` | `_encode_target_column` | Target label mapping |
| `correlated_to_drop` | `_remove_highly_correlated` | Column names to drop |
| `low_variance_to_drop` | `_remove_low_variance_features` | Column names to drop |
| `power_transformer` | `_transform_skewed_features` | Fitted `PowerTransformer` object |
| `power_transform_cols` | `_transform_skewed_features` | Column names that were transformed |
| `scaler` | `_scale_numerical_features` | Fitted scaler object |
| `scale_cols` | `_scale_numerical_features` | Column names that were scaled |

**Behaviour differences in transform mode:**

- Imputation uses training medians/modes, not test statistics
- Outlier removal is skipped (rows are never dropped from test data)
- Feature selection subsets to the columns selected during training
- Scaling uses the training-fitted scaler
- Augmentation is skipped

## Constructor Parameters

### AbstractPreprocessor (inherited by all)

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `df` | DataFrame | `None` | Input data |
| `target_column` | str | `None` | Name of the target/label column |
| `cols_to_drop` | list | `[]` | Columns to drop at the start |
| `value_to_replace` | any | `None` | Sentinel value to replace with column mode |
| `missing_values_threshold` | float | `0.4` | Columns with > this fraction missing are dropped |
| `random_state` | int | `42` | Seed for reproducibility |

### TabularDataPreprocessor (adds these)

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `features_to_skip_scaling` | list | `[]` | Columns to protect from scaling, outlier removal, winsorization, and feature selection drops |
| `features_to_skip_encoding` | list | `[]` | Columns to exclude from categorical encoding |
| `numerical_scaler` | str | `'standard'` | `'standard'`, `'minmax'`, or `'robust'` |
| `categorical_encoder` | str | `'factorize'` | `'factorize'` or `'onehot'` |
| `model_type` | str | `'classical'` | `'classical'` (label encoding) or `'neural_network'` (one-hot target) |
| `number_of_top_k_features` | int | `0` | Number of features to select (0 = skip) |
| `feature_selection_method` | str | `'trees'` | `'trees'` (ExtraTrees) or `'f_classif'` |
| `iqr_multiplier` | float | `1.5` | IQR multiplier for outlier bounds |
| `remove_outliers` | bool | `False` | Enable IQR outlier removal |
| `remove_highly_correlated` | bool | `False` | Enable correlation-based feature removal |
| `remove_low_variance` | bool | `False` | Enable variance-based feature removal |
| `encode_categorical` | bool | `True` | Enable categorical encoding |
| `winsorize` | bool | `False` | Enable percentile capping |
| `winsorize_limits` | tuple | `(0.01, 0.01)` | Lower and upper percentile fractions to cap |
| `transform_skewed` | bool | `False` | Enable Yeo-Johnson skew correction |
| `skewness_threshold` | float | `1.0` | |skewness| above this triggers transformation |
| `bin_features` | list/str | `None` | Column names to bin, or `'all'` |
| `bin_strategy` | str | `'quantile'` | `'quantile'` (equal-frequency) or `'uniform'` (equal-width) |
| `n_bins` | int | `5` | Number of bins |

### AugmentedDataPreprocessor (adds this)

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `strategy` | str | `'smote'` | `'smote'` (uses SMOTENC when categorical features detected), `'ctgan'`, or `'tvae'` |

## Protected Columns

Several column lists are treated as "protected" and excluded from numeric transforms (scaling, outlier removal, winsorization, correlation/variance filtering, skew correction):

- **`final_target_cols`** -- the target column(s), including one-hot variants
- **`encoded_categorical_cols`** -- columns produced by encoding or binning
- **`features_to_skip_scaling`** -- user-specified columns (e.g., sensitive attributes like `age_group`)

These columns pass through the pipeline untouched by numeric transforms but are still available in the output DataFrame.

## Dependencies

```
pandas, numpy, scikit-learn, imbalanced-learn, ctgan
```

Optional for Python < 3.11: `typing_extensions`
