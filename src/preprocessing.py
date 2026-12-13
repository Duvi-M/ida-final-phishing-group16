"""Shared, unfitted classification preparation. Does not create folds or fit PCA."""
from pathlib import Path
import json
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
ROOT=Path(__file__).resolve().parents[1]

def schema():
    return [r for r in json.loads((ROOT/'results/attribute_dictionary.json').read_text()) if r['role']=='predictor']

def load_data(path=None):
    """Return X, y, groups, row_ids in original row order, with metadata excluded."""
    d=pd.read_csv(path or ROOT/'data/processed/phishing_audited.csv')
    features=[r['attribute'] for r in schema()]
    if not d.row_id.is_unique: raise ValueError('row_id must be unique')
    for r in schema():
        if not d[r['attribute']].isin(r['allowed_codes']).all():
            raise ValueError('Missing or invalid code: '+r['attribute'])
    if not d.Result.isin([-1,1]).all() or not d.is_phishing.eq((d.Result==-1).astype(int)).all():
        raise ValueError('Target mapping mismatch')
    return d[features].copy(),d.is_phishing.copy(),d.feature_group.copy(),d.row_id.copy()

def make_preprocessor(features=None):
    """One-hot all selected categorical features, with declared ARFF categories.

    Category lists come from the source schema, not class-conditional EDA.
    No drop: avoid arbitrary reference categories in penalised models. Dense output
    has only 68 columns for this dataset. Invalid codes raise rather than silently
    becoming an all-zero vector. No scaling is applied to these binary indicators.
    """
    definitions={r['attribute']:r for r in schema()}
    selected=list(definitions) if features is None else list(features)
    if not selected or len(selected)!=len(set(selected)) or set(selected)-definitions.keys():
        raise ValueError('Select unique original predictor names only')
    encoder=OneHotEncoder(categories=[definitions[c]['allowed_codes'] for c in selected],
                          handle_unknown='error',sparse_output=False,dtype=float)
    return ColumnTransformer([('categorical',encoder,selected)],remainder='drop',verbose_feature_names_out=False)

def make_pipeline(estimator,features=None):
    """Fit this whole pipeline inside each training fold / inner search."""
    return Pipeline([('preprocess',make_preprocessor(features)),('model',estimator)])

def assert_group_disjoint(groups,train_indices,test_indices):
    """Indices are positional offsets, not row_id values."""
    if set(groups.iloc[train_indices]) & set(groups.iloc[test_indices]):
        raise ValueError('Identical predictor group crosses partitions')
