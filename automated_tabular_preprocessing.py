import pandas                   as pd
import numpy                    as np
from abc                        import ABC, abstractmethod
from sklearn.preprocessing      import StandardScaler, MinMaxScaler, RobustScaler, PowerTransformer
from sklearn.ensemble           import ExtraTreesClassifier
from sklearn.feature_selection  import SelectKBest, f_classif
from collections                import Counter
from imblearn.over_sampling     import SMOTE, SMOTENC
from ctgan                      import CTGAN, TVAE

try:
    from typing import Self          # Python 3.11+
except ImportError:
    from typing_extensions import Self  # Python 3.10


class AbstractPreprocessor(ABC):
    def __init__(self,
                 df                       = None,
                 target_column            = None,
                 cols_to_drop             = None,
                 value_to_replace         = None,
                 missing_values_threshold = 0.4,
                 random_state             = 42,
                 **kwargs):

        self.df                       = df
        self.target_column            = target_column
        self.cols_to_drop             = cols_to_drop if cols_to_drop is not None else []
        self.value_to_replace         = value_to_replace
        self.missing_values_threshold = missing_values_threshold
        self.random_state             = random_state

        # Fit / transform state
        self._is_fitting = True
        self._fitted     = {}

    def _drop_duplicates(self):
        print("\n--- Dropping Duplicates ---")
        if self.df is None:
            print("DataFrame is None. Skipping drop_duplicates.")
            return self
        num_duplicates = self.df.duplicated().sum()
        self.df.drop_duplicates(inplace=True)
        print(f'Number of duplicates in the entire dataset: {num_duplicates}')
        return self

    def _handle_missing_values(self, drop_high_missing=True, numerical_imputer='median'):
        print(f"\n--- Handling Missing Values (Threshold = {self.missing_values_threshold:.0%}, Drop High Missing = {drop_high_missing}) ---")

        if self.df is None or len(self.df) == 0:
            print("DataFrame is None or empty. Skipping missing value handling.")
            return self

        missing_percentage = self.df.isnull().sum() / len(self.df)
        cols_with_missing  = missing_percentage[missing_percentage > 0].index.tolist()

        if not cols_with_missing:
            print("No missing values found.")
            return self

        print("Initial missing values found:\n" + str(self.df.isnull().sum()[self.df.isnull().sum() > 0]))

        # ── Determine which columns to drop vs impute ──
        cols_to_impute = []
        if drop_high_missing and self._is_fitting:
            high_missing_cols = [col for col in cols_with_missing if missing_percentage[col] > self.missing_values_threshold]
            if high_missing_cols:
                self.df.drop(columns=high_missing_cols, inplace=True)
                self._fitted['high_missing_dropped'] = high_missing_cols
                print(f"\nDropped columns (> {self.missing_values_threshold:.0%} missing): {high_missing_cols}")
            cols_to_impute = [col for col in cols_with_missing if col not in high_missing_cols]
        elif drop_high_missing and not self._is_fitting:
            for col in self._fitted.get('high_missing_dropped', []):
                if col in self.df.columns:
                    self.df.drop(columns=[col], inplace=True)
            cols_to_impute = [c for c in cols_with_missing if c in self.df.columns]
        else:
            cols_to_impute = cols_with_missing

        if not cols_to_impute:
            print("\nNo columns required imputation.")
            return self

        print(f"\nImputing columns: {cols_to_impute}")
        numeric_to_impute     = self.df[cols_to_impute].select_dtypes(include=np.number).columns
        categorical_to_impute = self.df[cols_to_impute].select_dtypes(include=['object', 'category']).columns

        if self._is_fitting:
            self._fitted.setdefault('impute_values', {})

        for col in numeric_to_impute:
            if self._is_fitting:
                value = self.df[col].median() if numerical_imputer == 'median' else self.df[col].mean()
                self._fitted['impute_values'][col] = value
            else:
                value = self._fitted.get('impute_values', {}).get(col)
                if value is None:
                    value = self.df[col].median() if numerical_imputer == 'median' else self.df[col].mean()
            self.df[col].fillna(value, inplace=True)
            print(f" - Numerical '{col}' imputed with {numerical_imputer}: {value:.2f}")

        for col in categorical_to_impute:
            if self._is_fitting:
                col_mode = self.df[col].mode()
                if col_mode.empty:
                    print(f" - Categorical '{col}': all values missing, dropping column.")
                    self.df.drop(columns=[col], inplace=True)
                    continue
                value = col_mode.iloc[0]
                self._fitted['impute_values'][col] = value
            else:
                value = self._fitted.get('impute_values', {}).get(col)
                if value is None:
                    col_mode = self.df[col].mode()
                    if col_mode.empty:
                        self.df.drop(columns=[col], inplace=True)
                        continue
                    value = col_mode.iloc[0]
            self.df[col].fillna(value, inplace=True)
            print(f" - Categorical '{col}' imputed with mode: '{value}'")

        return self

    def _drop_columns(self):
        print(f"\n--- Dropping User-Specified Columns: {self.cols_to_drop} ---")
        if self.df is None:
            print("DataFrame is None. Skipping drop columns.")
            return self
        if self.cols_to_drop:
            self.df.drop(columns=self.cols_to_drop, inplace=True, errors='ignore')
        else:
            print("No columns to drop.")
        print(f"New shape after dropping: {self.df.shape}")
        return self

    def _replace_value_with_mode(self):
        print(f"\n--- Searching and replacing value '{self.value_to_replace}' with column-specific mode ---")
        if self.df is None:
            print("DataFrame is None. Skipping value replacement.")
            return self
        modified_cols = []
        if self.value_to_replace is None:
            print("No value to replace specified. Skipping.")
            return self

        if self._is_fitting:
            self._fitted.setdefault('replace_modes', {})

        for column in self.df.columns:
            try:
                mask = self.df[column] == self.value_to_replace
                if not mask.any():
                    continue
            except (TypeError, ValueError):
                continue

            if self._is_fitting:
                valid_values = self.df[~mask][column]
                if valid_values.empty:
                    print(f" - Warning: No other values found in column '{column}' to determine the mode. Skipping.")
                    continue
                mode_value = valid_values.mode().iloc[0]
                self._fitted['replace_modes'][column] = mode_value
            else:
                mode_value = self._fitted.get('replace_modes', {}).get(column)
                if mode_value is None:
                    continue

            num_to_replace = mask.sum()
            print(f" - Column '{column}': Found {num_to_replace} instance(s) of '{self.value_to_replace}'. Replacing with mode '{mode_value}'.")
            self.df[column] = self.df[column].replace(self.value_to_replace, mode_value)
            modified_cols.append(column)

        if not modified_cols:
            print("No instances of the specified value were found in any applicable columns.")
        else:
            print(f"\nReplacement complete. Modified columns: {modified_cols}")
        return self

    def _check_class_balance(self, y, title=""):
        print(f"\n--- Class Balance Check ({title}) ---")

        if isinstance(y, pd.DataFrame):
            target_series = y[self.target_column]
        elif isinstance(y, pd.Series):
            target_series = y
        else:
            raise TypeError(f"Expected a pandas DataFrame or Series, but got {type(y)}")

        class_counts = Counter(target_series)
        print(f"Distribution for target '{self.target_column}':")
        for label, count in class_counts.items():
            percentage = (count / len(target_series)) * 100
            print(f"  Class {label}: {count} samples ({percentage:.2f}%)")

        return self

    @abstractmethod
    def _run_preprocessing_pipeline(self) -> Self:
        pass


class TabularDataPreprocessor(AbstractPreprocessor):
    def __init__(self,
                 number_of_top_k_features   = 0,
                 features_to_skip_scaling   = None,
                 features_to_skip_encoding  = None,
                 numerical_scaler           = 'standard',
                 categorical_encoder        = 'factorize',
                 model_type                 = 'classical',
                 feature_selection_method   = 'trees',
                 iqr_multiplier             = 1.5,
                 remove_highly_correlated   = False,
                 remove_low_variance        = False,
                 remove_outliers            = False,
                 encode_categorical         = True,
                 winsorize                  = False,
                 winsorize_limits           = (0.01, 0.01),
                 transform_skewed           = False,
                 skewness_threshold         = 1.0,
                 bin_features               = None,
                 bin_strategy               = 'quantile',
                 n_bins                     = 5,
                 **kwargs):

        super().__init__(**kwargs)
        self.number_of_top_k_features  = number_of_top_k_features
        self.top_k_features_columns    = None
        self.encoded_categorical_cols  = []
        self.features_to_skip_scaling  = features_to_skip_scaling or []
        self.features_to_skip_encoding = features_to_skip_encoding or []
        self.numerical_scaler          = numerical_scaler
        self.categorical_encoder       = categorical_encoder
        self.model_type                = model_type
        self.final_target_cols         = [self.target_column]
        self.feature_selection_method  = feature_selection_method
        self.iqr_multiplier            = iqr_multiplier
        self.remove_highly_correlated  = remove_highly_correlated
        self.remove_low_variance       = remove_low_variance
        self.remove_outliers           = remove_outliers
        self.encode_categorical        = encode_categorical
        self.winsorize                 = winsorize
        self.winsorize_limits          = winsorize_limits
        self.transform_skewed          = transform_skewed
        self.skewness_threshold        = skewness_threshold
        self.bin_features              = bin_features
        self.bin_strategy              = bin_strategy
        self.n_bins                    = n_bins

    def _protected_cols(self):
        return (set(self.final_target_cols)
                | set(self.encoded_categorical_cols)
                | set(self.features_to_skip_scaling))

    # ── encoding ─────────────────────────────────────────────────────

    def _encode_categorical_features(self):
        print("\n--- Encoding Categorical Features ---")

        cols_to_encode = self.df.select_dtypes(include=['object', 'category']).columns.tolist()

        if self.target_column in cols_to_encode:
            print(f"Excluding target column '{self.target_column}' from feature encoding step.")
            cols_to_encode.remove(self.target_column)

        for feature in self.features_to_skip_encoding:
            if feature in cols_to_encode:
                cols_to_encode.remove(feature)
                print(f"Excluding feature '{feature}' from feature encoding step.")

        if not cols_to_encode:
            print("No categorical columns found to encode.")
            return self

        print(f"Identified Categorical Columns: {cols_to_encode}")

        if self.categorical_encoder == 'factorize':
            print("Using 'factorize' encoding.")
            if self._is_fitting:
                self._fitted.setdefault('cat_factorize', {})
                for col in cols_to_encode:
                    self.df[col], uniques = pd.factorize(self.df[col])
                    self._fitted['cat_factorize'][col] = uniques
                    print(f" - Encoded '{col}'. Mapping: {list(zip(uniques, range(len(uniques))))}")
            else:
                for col in cols_to_encode:
                    uniques = self._fitted.get('cat_factorize', {}).get(col)
                    if uniques is None:
                        self.df[col], _ = pd.factorize(self.df[col])
                    else:
                        mapping = {v: i for i, v in enumerate(uniques)}
                        self.df[col] = self.df[col].map(mapping).fillna(-1).astype(int)
                    print(f" - Encoded '{col}' (transform mode).")
            self.encoded_categorical_cols.extend(cols_to_encode)

        elif self.categorical_encoder == 'onehot':
            print("Using 'one-hot' encoding.")
            original_cols = list(self.df.columns)
            self.df = pd.get_dummies(self.df, columns=cols_to_encode, drop_first=True, dtype=int)
            new_cols = sorted(set(self.df.columns) - set(original_cols))

            if self._is_fitting:
                self._fitted['onehot_columns'] = new_cols
            else:
                expected = self._fitted.get('onehot_columns', new_cols)
                for col in expected:
                    if col not in self.df.columns:
                        self.df[col] = 0
                extra = sorted(set(self.df.columns) - set(original_cols) - set(expected))
                if extra:
                    self.df.drop(columns=extra, inplace=True)
                new_cols = expected

            self.encoded_categorical_cols.extend(new_cols)
            print(f" - Created {len(new_cols)} new columns via one-hot encoding.")
            print(f" - New DataFrame shape: {self.df.shape}")

        else:
            raise ValueError("categorical_encoder must be 'factorize' or 'onehot'")

        return self

    def _encode_target_column(self):
        print("\n--- Encoding Target Column ---")

        if self.target_column not in self.df.columns:
            print(f"Target column '{self.target_column}' not in DataFrame. Skipping.")
            return self

        if self.df[self.target_column].dtype not in ['object', 'category']:
            print("Target column is already numeric. Skipping encoding.")
            return self

        if self.model_type == 'neural_network':
            print(f"Applying ONE-HOT ENCODING to target '{self.target_column}' for Neural Network.")
            original_cols = set(self.df.columns)
            self.df = pd.get_dummies(self.df, columns=[self.target_column], prefix=self.target_column, dtype=int)
            self.final_target_cols = sorted(set(self.df.columns) - original_cols)
            if self._is_fitting:
                self._fitted['target_onehot_cols'] = self.final_target_cols
            print(f" - Target column replaced by: {self.final_target_cols}")
        else:
            print(f"Applying LABEL ENCODING to target '{self.target_column}'.")
            if self._is_fitting:
                self.df[self.target_column], uniques = pd.factorize(self.df[self.target_column])
                self._fitted['target_factorize'] = uniques
                print(f" - Target mapping: {list(zip(uniques, range(len(uniques))))}")
            else:
                uniques = self._fitted.get('target_factorize')
                if uniques is not None:
                    mapping = {v: i for i, v in enumerate(uniques)}
                    self.df[self.target_column] = self.df[self.target_column].map(mapping)
                else:
                    self.df[self.target_column], _ = pd.factorize(self.df[self.target_column])
                print(f" - Target encoded (transform mode).")
            self.final_target_cols = [self.target_column]

        return self

    # ── outlier / extreme-value handling ─────────────────────────────

    def _remove_outliers_iqr(self):
        print(f"\n--- Removing Outliers using IQR (Multiplier: {self.iqr_multiplier}) ---")

        if not self._is_fitting:
            print("Skipping outlier removal in transform mode.")
            return self

        numerical_cols = self.df.select_dtypes(include=np.number).columns.tolist()
        if self.target_column in numerical_cols:
            numerical_cols.remove(self.target_column)
        excluded = set(self.encoded_categorical_cols) | set(self.features_to_skip_scaling)
        numerical_cols = [col for col in numerical_cols if col not in excluded]

        if not numerical_cols:
            print("No numerical columns to process for outliers. Skipping.")
            return self

        initial_rows    = len(self.df)
        outlier_indices = set()

        for col in numerical_cols:
            Q1  = self.df[col].quantile(0.25)
            Q3  = self.df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - (self.iqr_multiplier * IQR)
            upper_bound = Q3 + (self.iqr_multiplier * IQR)
            col_outlier_indices = self.df[(self.df[col] < lower_bound) | (self.df[col] > upper_bound)].index
            outlier_indices.update(col_outlier_indices)

        if outlier_indices:
            self.df.drop(index=list(outlier_indices), inplace=True)
            self.df.reset_index(drop=True, inplace=True)

        rows_removed = initial_rows - len(self.df)
        print(f"Removed {rows_removed} outlier rows. New shape: {self.df.shape}")
        return self

    def _winsorize_features(self):
        lower_pct, upper_pct = self.winsorize_limits
        print(f"\n--- Winsorizing Features (lower={lower_pct:.1%}, upper={upper_pct:.1%}) ---")

        numerical_cols = self.df.select_dtypes(include=np.number).columns.tolist()
        cols = [c for c in numerical_cols if c not in self._protected_cols()]

        if not cols:
            print("No numerical columns to winsorize. Skipping.")
            return self

        if self._is_fitting:
            self._fitted['winsorize_bounds'] = {}

        clipped = 0
        for col in cols:
            if self._is_fitting:
                lo = self.df[col].quantile(lower_pct)
                hi = self.df[col].quantile(1.0 - upper_pct)
                self._fitted['winsorize_bounds'][col] = (lo, hi)
            else:
                bounds = self._fitted.get('winsorize_bounds', {}).get(col)
                if bounds is None:
                    continue
                lo, hi = bounds

            before = ((self.df[col] < lo) | (self.df[col] > hi)).sum()
            self.df[col] = self.df[col].clip(lower=lo, upper=hi)
            clipped += before

        print(f"Winsorized {len(cols)} columns ({clipped} total values capped).")
        return self

    # ── feature selection ────────────────────────────────────────────

    def _select_top_k_features(self):
        if self.number_of_top_k_features <= 0:
            print("\n--- Skipping Feature Selection (k=0) ---")
            return self

        print("\n--- Performing Feature Selection ---")

        if self._is_fitting:
            temp_df = self.df.copy()
            for col in temp_df.select_dtypes(include=['object', 'category']).columns:
                temp_df[col], _ = pd.factorize(temp_df[col])

            feature_cols = [c for c in temp_df.columns
                           if c != self.target_column and c not in self.features_to_skip_scaling]
            X = temp_df[feature_cols]
            y = temp_df[self.target_column]

            k = min(self.number_of_top_k_features, X.shape[1])
            if k < self.number_of_top_k_features:
                print(f"  Warning: Requested {self.number_of_top_k_features} features but only {X.shape[1]} available. Using k={k}.")

            if self.feature_selection_method == 'trees':
                model = ExtraTreesClassifier(n_estimators=100, random_state=self.random_state)
                model.fit(X, y)
                importances = pd.Series(model.feature_importances_, index=X.columns)
                self.top_k_features_columns = importances.nlargest(k).index.tolist()
            elif self.feature_selection_method == 'f_classif':
                selector = SelectKBest(score_func=f_classif, k=k)
                selector.fit(X, y)
                self.top_k_features_columns = X.columns[selector.get_support()].tolist()
            else:
                raise ValueError("feature_selection_method must be 'trees' or 'f_classif'")

            keep_cols = list(self.top_k_features_columns) + [self.target_column]
            for col in self.features_to_skip_scaling:
                if col in self.df.columns and col not in keep_cols:
                    keep_cols.append(col)
            self._fitted['selected_features'] = keep_cols
        else:
            keep_cols = self._fitted.get('selected_features')
            if keep_cols is None:
                return self

        self.df = self.df[[c for c in keep_cols if c in self.df.columns]]
        print(f"Selected features: {[c for c in keep_cols if c != self.target_column]}")
        print(f"DataFrame shape after feature selection: {self.df.shape}")
        return self

    # ── binning ──────────────────────────────────────────────────────

    def _bin_features(self):
        print(f"\n--- Binning Features (strategy={self.bin_strategy}, n_bins={self.n_bins}) ---")

        if self.bin_features is None:
            print("No features specified for binning. Skipping.")
            return self

        if self.bin_features == 'all':
            numerical_cols = self.df.select_dtypes(include=np.number).columns.tolist()
            cols_to_bin = [c for c in numerical_cols if c not in self._protected_cols()]
        else:
            cols_to_bin = [c for c in self.bin_features if c in self.df.columns]

        if not cols_to_bin:
            print("No valid columns to bin. Skipping.")
            return self

        print(f"Binning {len(cols_to_bin)} columns: {cols_to_bin}")

        if self._is_fitting:
            self._fitted.setdefault('bin_edges', {})

        for col in cols_to_bin:
            try:
                if self._is_fitting:
                    if self.bin_strategy == 'quantile':
                        _, edges = pd.qcut(self.df[col], q=self.n_bins, retbins=True, duplicates='drop')
                    elif self.bin_strategy == 'uniform':
                        _, edges = pd.cut(self.df[col], bins=self.n_bins, retbins=True)
                    else:
                        raise ValueError(f"bin_strategy must be 'quantile' or 'uniform', got '{self.bin_strategy}'")
                    self._fitted['bin_edges'][col] = edges
                else:
                    edges = self._fitted.get('bin_edges', {}).get(col)
                    if edges is None:
                        continue

                binned = pd.cut(self.df[col], bins=edges, labels=False, include_lowest=True)
                self.df[col] = binned
                if col not in self.encoded_categorical_cols:
                    self.encoded_categorical_cols.append(col)
                n_valid = binned.dropna().nunique()
                print(f"  {col} -> {n_valid} bins")
            except Exception as e:
                print(f"  Warning: Could not bin '{col}': {e}. Skipping.")

        return self

    # ── correlation & variance filters ───────────────────────────────

    def _remove_highly_correlated(self, threshold=0.8):
        print("\n--- Removing Highly Correlated Features ---")

        if self._is_fitting:
            protected = self._protected_cols()
            cols_to_check = [col for col in self.df.select_dtypes(include=np.number).columns
                             if col not in protected]
            if len(cols_to_check) < 2:
                self._fitted['correlated_to_drop'] = []
                return self
            corr_matrix = self.df[cols_to_check].corr().abs()
            upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
            to_drop = [column for column in upper.columns if any(upper[column] > threshold)]
            self._fitted['correlated_to_drop'] = to_drop
        else:
            to_drop = self._fitted.get('correlated_to_drop', [])

        if to_drop:
            self.df.drop(columns=[c for c in to_drop if c in self.df.columns], inplace=True)
            print(f" - Dropped correlated columns: {to_drop}")
        return self

    def _remove_low_variance_features(self, threshold=0.01):
        print("\n--- Removing Low Variance Features ---")

        if self._is_fitting:
            protected = self._protected_cols()
            cols_to_check = [col for col in self.df.select_dtypes(include=np.number).columns
                             if col not in protected]
            low_var = [col for col in cols_to_check if self.df[col].var() < threshold]
            self._fitted['low_variance_to_drop'] = low_var
        else:
            low_var = self._fitted.get('low_variance_to_drop', [])

        if low_var:
            self.df.drop(columns=[c for c in low_var if c in self.df.columns], inplace=True)
            print(f" - Dropped low variance columns: {low_var}")
        return self

    # ── transforms & scaling ─────────────────────────────────────────

    def _transform_skewed_features(self):
        print(f"\n--- Transforming Skewed Features (threshold={self.skewness_threshold}) ---")

        numerical_cols = self.df.select_dtypes(include=np.number).columns.tolist()
        candidates = [c for c in numerical_cols if c not in self._protected_cols()]

        if not candidates:
            print("No numerical columns to check for skewness. Skipping.")
            return self

        if self._is_fitting:
            skewed_cols = []
            for col in candidates:
                skew_val = self.df[col].skew()
                if abs(skew_val) > self.skewness_threshold:
                    skewed_cols.append((col, skew_val))

            if not skewed_cols:
                print("No features exceed the skewness threshold. Skipping.")
                return self

            col_names = [c for c, _ in skewed_cols]
            print(f"Skewed features ({len(col_names)}):")
            for col, skew_val in skewed_cols:
                print(f"  {col}: skewness={skew_val:.3f}")

            cols_with_nan = [c for c in col_names if self.df[c].isnull().any()]
            if cols_with_nan:
                print(f"  Warning: Skipping columns with NaN: {cols_with_nan}")
                col_names = [c for c in col_names if c not in cols_with_nan]

            if not col_names:
                return self

            pt = PowerTransformer(method='yeo-johnson', standardize=False)
            self.df[col_names] = pt.fit_transform(self.df[col_names])
            self._fitted['power_transformer'] = pt
            self._fitted['power_transform_cols'] = col_names
            print("Yeo-Johnson transform applied.")
        else:
            pt = self._fitted.get('power_transformer')
            col_names = self._fitted.get('power_transform_cols', [])
            if pt is None or not col_names:
                return self
            present = [c for c in col_names if c in self.df.columns]
            if present:
                self.df[present] = pt.transform(self.df[present])
                print(f"Yeo-Johnson transform applied (transform mode) to {len(present)} columns.")

        return self

    def _scale_numerical_features(self):
        print(f"\n--- Scaling Numerical Features using {self.numerical_scaler.capitalize()}Scaler ---")

        all_numerical_cols = self.df.select_dtypes(include=np.number).columns.tolist()
        excluded = self._protected_cols()

        if self._is_fitting:
            features_to_scale = [col for col in all_numerical_cols if col not in excluded]

            if not features_to_scale:
                print("No truly numerical features to scale. Skipping.")
                return self

            print(f"Numerical features to scale: {features_to_scale}")

            if self.numerical_scaler   == 'standard': scaler_obj = StandardScaler()
            elif self.numerical_scaler == 'minmax':   scaler_obj = MinMaxScaler()
            elif self.numerical_scaler == 'robust':   scaler_obj = RobustScaler()
            else: raise ValueError("Scaler must be 'standard', 'minmax', or 'robust'")

            self.df[features_to_scale] = scaler_obj.fit_transform(self.df[features_to_scale])
            self._fitted['scaler'] = scaler_obj
            self._fitted['scale_cols'] = features_to_scale
            print("Scaling complete.")
        else:
            scaler_obj = self._fitted.get('scaler')
            scale_cols = self._fitted.get('scale_cols', [])
            if scaler_obj is None or not scale_cols:
                print("No fitted scaler found. Skipping.")
                return self
            present = [c for c in scale_cols if c in self.df.columns]
            if present:
                self.df[present] = scaler_obj.transform(self.df[present])
                print(f"Scaling applied (transform mode) to {len(present)} columns.")

        return self

    # ── pipeline ─────────────────────────────────────────────────────

    def _run_preprocessing_pipeline(self) -> Self:
        self._is_fitting = True
        self._fitted     = {}
        self.encoded_categorical_cols = []

        self._drop_columns()
        self._drop_duplicates()
        self._handle_missing_values()
        if self.value_to_replace is not None:
            self._replace_value_with_mode()
        if self.winsorize:
            self._winsorize_features()
        if self.remove_outliers:
            self._remove_outliers_iqr()
        self._select_top_k_features()
        if self.bin_features is not None:
            self._bin_features()
        if self.encode_categorical:
            self._encode_categorical_features()
        self._encode_target_column()
        if self.remove_highly_correlated:
            self._remove_highly_correlated()
        if self.remove_low_variance:
            self._remove_low_variance_features()
        if self.transform_skewed:
            self._transform_skewed_features()
        self._scale_numerical_features()
        return self

    def transform(self, df) -> Self:
        """Transform new data using the state fitted during _run_preprocessing_pipeline.

        Use this to preprocess test / validation data with training-fitted
        statistics (impute values, scaler, power transformer, bin edges, etc.).
        """
        if not self._fitted:
            raise RuntimeError(
                "No fitted state found. Call _run_preprocessing_pipeline() on training data first."
            )

        self.df = df.copy()
        self._is_fitting = False
        self.encoded_categorical_cols = []

        self._drop_columns()
        self._drop_duplicates()
        self._handle_missing_values()
        if self.value_to_replace is not None:
            self._replace_value_with_mode()
        if self.winsorize:
            self._winsorize_features()
        if self.remove_outliers:
            self._remove_outliers_iqr()
        self._select_top_k_features()
        if self.bin_features is not None:
            self._bin_features()
        if self.encode_categorical:
            self._encode_categorical_features()
        self._encode_target_column()
        if self.remove_highly_correlated:
            self._remove_highly_correlated()
        if self.remove_low_variance:
            self._remove_low_variance_features()
        if self.transform_skewed:
            self._transform_skewed_features()
        self._scale_numerical_features()

        self._is_fitting = True
        return self


class AugmentedDataPreprocessor(TabularDataPreprocessor):
    def __init__(self, *args, strategy='smote', **kwargs):
        super().__init__(*args, **kwargs)
        self.strategy = strategy
        print(f"Initialized Augmented preprocessor with strategy: {self.strategy.upper()}.")

    def _run_preprocessing_pipeline(self) -> Self:
        should_augment = self._is_fitting
        super()._run_preprocessing_pipeline()
        if should_augment:
            self._augment_data()
        return self

    def _augment_data(self):
        print(f"\n--- Augmenting Data using {self.strategy.upper()} ---")
        if self.target_column is None:
            print("No target_column specified. Cannot perform augmentation.")
            return self

        if self.target_column in self.df.columns:
            target_cols = [self.target_column]
        else:
            target_cols = [c for c in self.final_target_cols if c in self.df.columns]

        if not target_cols:
            print(f"Target column '{self.target_column}' not found in DataFrame. Skipping augmentation.")
            return self

        X = self.df.drop(columns=target_cols)

        if len(target_cols) == 1:
            y = self.df[target_cols[0]]
            label_col_name = target_cols[0]
        else:
            y = pd.Series(self.df[target_cols].values.argmax(axis=1), name=self.target_column)
            label_col_name = self.target_column

        print("Class distribution before augmentation:")
        print(y.value_counts())

        if self.strategy == 'smote':
            cat_indices = [i for i, col in enumerate(X.columns)
                          if col in self.features_to_skip_scaling or col in self.encoded_categorical_cols]

            if cat_indices:
                oversampler = SMOTENC(categorical_features=cat_indices, random_state=self.random_state)
            else:
                oversampler = SMOTE(random_state=self.random_state)

            X_res, y_res = oversampler.fit_resample(X, y)
            self.df = pd.concat([pd.DataFrame(X_res, columns=X.columns),
                                 pd.Series(y_res, name=label_col_name)], axis=1)

            if len(target_cols) > 1:
                onehot = pd.get_dummies(self.df[label_col_name], prefix=self.target_column, dtype=int)
                self.df = pd.concat([self.df.drop(columns=[label_col_name]), onehot], axis=1)
                self.final_target_cols = sorted(onehot.columns.tolist())

        elif self.strategy in ('ctgan', 'tvae'):
            synth = (CTGAN(epochs=300, random_state=self.random_state)
                     if self.strategy == 'ctgan'
                     else TVAE(epochs=300, random_state=self.random_state))
            synth.fit(self.df, discrete_columns=target_cols)
            n_samples = len(self.df)
            synthetic = synth.sample(n_samples)
            self.df = pd.concat([self.df, synthetic], ignore_index=True)
        else:
            print(f"Unknown augmentation strategy: {self.strategy}")
            return self

        print("Class distribution after augmentation:")
        if label_col_name in self.df.columns:
            print(self.df[label_col_name].value_counts())
        else:
            counts = pd.Series(self.df[self.final_target_cols].values.argmax(axis=1))
            print(counts.value_counts())
        return self
