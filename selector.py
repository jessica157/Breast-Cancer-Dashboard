from sklearn.base import BaseEstimator, TransformerMixin
import pandas as pd

class CorrelationSelector(BaseEstimator, TransformerMixin):
    def __init__(self, target_threshold=0.2, redundancy_threshold=0.9):
        self.target_threshold = target_threshold
        self.redundancy_threshold = redundancy_threshold

    def fit(self, X, y):
        y = pd.Series(list(y), index=X.index)
        target_corr = X.corrwith(y).abs()
        relevant = target_corr[target_corr > self.target_threshold].sort_values(ascending=False)
        feature_corr = X[relevant.index].corr().abs()
        selected = []
        for feat in relevant.index:
            if all(feature_corr.loc[feat, kept] <= self.redundancy_threshold for kept in selected):
                selected.append(feat)
        self.selected_features_ = selected
        return self

    def transform(self, X):
        return X[self.selected_features_]
