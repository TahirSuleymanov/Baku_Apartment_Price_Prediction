"""
bina_features.py (v2) — preprocessing for the Baku apartment price model with coordinates.

Used both for training (01_model_development.ipynb) and for prediction (live test / web app).
Keeping all preprocessing in one module prevents training-serving skew. A saved model (joblib)
needs this module to be importable.

v2 adds to v1:
  * geographic features from the listing's coordinates (distance to the centre, rotated coordinates);
  * distance to the nearest metro area, with metro-area centres learned from the training data;
  * "comparable listings" features: the price level of the k nearest listings, computed
    out-of-fold for training rows (a row never sees its own price, nor the price of the same apartment).

Note on data values: categorical values are in Azerbaijani, e.g.
building_type: 'yeni tikili' (new building) / 'köhnə tikili' (old, mostly Soviet-era building);
location suffixes: 'm.' (metro station area), 'r.' (rayon = district), 'q.' (qəsəbə = settlement).
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin
from sklearn.model_selection import KFold
from sklearn.neighbors import BallTree

# Low-cardinality categoricals and their one-hot columns (base category: köhnə tikili, Bakı, city)
DUMMIES = {
    'building_type': {'yeni tikili': 'building_type_yeni_tikili'},
    'city': {'Sumqayıt': 'city_Sumqayıt', 'Xırdalan': 'city_Xırdalan'},
    'location_type': {'m.': 'location_type_m', 'q.': 'location_type_q', 'r.': 'location_type_r'},
}

# Key that identifies the same apartment (near duplicates): price and listing/seller attributes are excluded
DEDUP_KEY = ['building_type', 'area_m2', 'rooms', 'floor', 'floors', 'city', 'location',
             'has_mortgage', 'has_bill_of_sale', 'has_repair', 'has_internal_loan']

# Physical apartment key for group split / group CV: rows with the same key never end up on both sides
GROUP_KEY = ['building_type', 'area_m2', 'rooms', 'floor', 'floors', 'location']

# Listing attributes that are not used as model features (section 3.1)
PROMO_COLS = ['is_agency', 'is_vipped', 'is_featured']


BAKU_CENTER = (40.3714, 49.8372)      # Fountain Square (Fəvvarələr meydanı)
EARTH_KM = 6371.0


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    h = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(h))


def add_basic_features(df):
    """Stateless features: every row is computed from its own values only (no target, no statistics)."""
    df = df.copy()
    df['location'] = df['location'].fillna(df['city'])        # listing without a location → city name
    df['has_repair'] = df['has_repair'].fillna(-1)            # unknown renovation status → -1
    df['floor_ratio'] = (df['floor'] / df['floors']).round(3)
    df['is_first_floor'] = (df['floor'] == 1).astype(int)
    df['is_top_floor'] = (df['floor'] == df['floors']).astype(int)
    df['area_per_room'] = df['area_m2'] / df['rooms']
    suffix = df['location'].str.split().str[-1]
    df['location_type'] = suffix.where(suffix.isin(['m.', 'r.', 'q.']), 'city')
    # geography (v2)
    df['dist_center_km'] = haversine_km(df['latitude'], df['longitude'], *BAKU_CENTER)
    df['lat_plus_lon'] = df['latitude'] + df['longitude']      # rotated axes help axis-aligned tree splits
    df['lat_minus_lon'] = df['latitude'] - df['longitude']
    return df


def make_groups(df):
    """Physical apartment key for every row (concatenation of the GROUP_KEY columns).
    Numeric columns are cast to float so that 45 and 45.0 from different sources (CSV, API) give the same key."""
    key = df[GROUP_KEY].copy()
    for col in ['area_m2', 'rooms', 'floor', 'floors']:
        key[col] = pd.to_numeric(key[col]).astype(float)
    return key.astype(str).agg('|'.join, axis=1)


def _parent_key(X):
    """Upper level for hierarchical encoding: city + location type (e.g. 'Bakı|q.', 'Xırdalan|city')."""
    return X['city'].astype(str) + '|' + X['location_type'].astype(str)


def _fit_encoding(X, y, m, prior):
    """
    Smoothed mean log-price per location.
      prior='global'       : smooth = (n × location_mean + m × global_mean) / (n + m)
      prior='hierarchical' : the location mean is shrunk towards its UPPER LEVEL (city + location type)
                             instead of the global mean; the upper-level mean is shrunk towards the global mean.
    Returns: (location → value, upper level → value, global mean)
    """
    g = y.mean()
    if prior == 'hierarchical':
        ps = y.groupby(_parent_key(X)).agg(['mean', 'count'])
        parent_map = (ps['count'] * ps['mean'] + m * g) / (ps['count'] + m)
    else:
        parent_map = pd.Series(dtype=float)
    loc = X['location']
    s = y.groupby(loc).agg(['mean', 'count'])
    if prior == 'hierarchical':
        loc_parent = _parent_key(X).groupby(loc).first().map(parent_map).fillna(g)
        prior_vals = loc_parent.reindex(s.index)
    else:
        prior_vals = g
    loc_map = (s['count'] * s['mean'] + m * prior_vals) / (s['count'] + m)
    return loc_map, parent_map, g


def _apply_encoding(X, loc_map, parent_map, g):
    """Known location → its value; otherwise the upper level's value; otherwise the global mean."""
    te = X['location'].map(loc_map)
    if len(parent_map):
        te = te.fillna(_parent_key(X).map(parent_map))
    return te.fillna(g)


class BinaPreprocessor(BaseEstimator, TransformerMixin):
    """
    Features learned from training data (target-dependent or statistics) + encoding.

    fit(X, y)           → learns location statistics (target encoding, listing count) from the given data only
    fit_transform(X, y) → for training data the target encoding is computed OUT-OF-FOLD: the value of each
                          row comes from folds that do not contain its own price (a row never "sees" its answer)
    transform(X)        → for test data / new listings, the values learned in fit() are applied

    prior: 'hierarchical' (default) — rare or unknown locations are shrunk towards the mean of their city and
           location type instead of the global mean; 'global' — shrunk towards the global mean.

    Because it is used inside a Pipeline, during cross-validation it learns only from the training part of each
    fold — prices of the validation fold never leak into the encoding.
    """

    def __init__(self, m=20, n_splits=5, random_state=42, prior='hierarchical'):
        self.m = m
        self.n_splits = n_splits
        self.random_state = random_state
        self.prior = prior

    def fit(self, X, y):
        y = pd.Series(np.asarray(y, dtype=float), index=X.index)
        self.te_map_, self.parent_map_, self.global_mean_ = _fit_encoding(X, y, self.m, self.prior)
        self.count_map_ = X['location'].value_counts()
        self.num_cols_ = [c for c in X.columns if c not in list(DUMMIES) + ['location']]
        self.columns_ = self._encode(X, pd.Series(0.0, index=X.index)).columns.tolist()
        return self

    def fit_transform(self, X, y):
        self.fit(X, y)
        y = pd.Series(np.asarray(y, dtype=float), index=X.index)
        te = np.empty(len(X))
        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        for tr, va in kf.split(X):
            loc_map, parent_map, g = _fit_encoding(X.iloc[tr], y.iloc[tr], self.m, self.prior)
            te[va] = _apply_encoding(X.iloc[va], loc_map, parent_map, g).to_numpy()
        return self._encode(X, pd.Series(te, index=X.index))

    def transform(self, X):
        te = _apply_encoding(X, self.te_map_, self.parent_map_, self.global_mean_)
        return self._encode(X, te)

    def _encode(self, X, te):
        out = X[self.num_cols_].copy()
        out['location_price_te'] = te.to_numpy()
        out['location_count'] = X['location'].map(self.count_map_).fillna(0).to_numpy()
        for col, mapping in DUMMIES.items():
            for value, name in mapping.items():
                out[name] = (X[col] == value).astype(int).to_numpy()
        return out.astype(float)

    def get_feature_names_out(self, input_features=None):
        return np.array(self.columns_)



# ---------------------------------------------------------------- v2: coordinates and comparable listings
GEO_COLS = ['latitude', 'longitude']
NEIGHBOR_K = (10, 30)


def _metro_centres(X):
    """Centre of every metro area ('... m.' locations): median coordinates of its listings."""
    m = X[X['location'].str.endswith(' m.')]
    return m.groupby('location')[GEO_COLS].median()


def _fold_ids(X, n_splits, random_state):
    """Fold of every row, assigned by physical apartment key: all listings of the same apartment share a fold."""
    keys = make_groups(X)
    uniq = keys.unique()
    rng = np.random.RandomState(random_state)
    fold_of_key = pd.Series(rng.randint(0, n_splits, size=len(uniq)), index=uniq)
    return keys.map(fold_of_key).to_numpy()


class GeoPreprocessor(BinaPreprocessor):
    """
    v1 preprocessing (target encoding, one-hot) + v2 geographic features:

      dist_metro_km       distance to the nearest metro-area centre (centres learned in fit)
      nb_lppm_k10/_k30    median log price per m² of the 10 / 30 nearest training listings
      nb_lppm_same_k10    the same among listings of the same building type (new / old)
      nb_dist_k10         distance to the 10th nearest listing (density: city centre vs. outskirts)

    The neighbour features are the "comparable sales" idea of property appraisal. For training rows they are
    computed OUT-OF-FOLD with folds by physical apartment key, so a listing never sees its own price or the price
    of another listing of the same apartment. New rows use all training listings.
    """

    def __init__(self, m=20, n_splits=5, random_state=42, prior='hierarchical', k=NEIGHBOR_K):
        super().__init__(m=m, n_splits=n_splits, random_state=random_state, prior=prior)
        self.k = k

    # -- neighbour statistics
    def _trees(self, X, lppm):
        rad = np.radians(X[GEO_COLS].to_numpy(dtype=float))
        trees = {'all': (BallTree(rad, metric='haversine'), lppm)}
        for bt in X['building_type'].unique():
            m = (X['building_type'] == bt).to_numpy()
            trees[bt] = (BallTree(rad[m], metric='haversine'), lppm[m])
        return trees

    def _neighbour_feats(self, X, trees):
        rad = np.radians(X[GEO_COLS].to_numpy(dtype=float))
        out = {}
        tree, vals = trees['all']
        kmax = min(max(self.k), len(vals))
        dist, idx = tree.query(rad, k=kmax)
        for k in self.k:
            out[f'nb_lppm_k{k}'] = np.median(vals[idx[:, :min(k, kmax)]], axis=1)
        k0 = min(self.k)
        out[f'nb_dist_k{k0}'] = dist[:, min(k0, kmax) - 1] * EARTH_KM
        same = np.full(len(X), np.nan)
        for bt in X['building_type'].unique():
            m = (X['building_type'] == bt).to_numpy()
            if bt not in trees:
                continue
            t, v = trees[bt]
            kk = min(k0, len(v))
            _, ii = t.query(rad[m], k=kk)
            same[m] = np.median(v[ii], axis=1)
        out[f'nb_lppm_same_k{k0}'] = np.where(np.isnan(same), out[f'nb_lppm_k{k0}'], same)
        return pd.DataFrame(out, index=X.index)

    def _geo(self, X):
        c = self.metro_centres_
        d = haversine_km(X['latitude'].to_numpy()[:, None], X['longitude'].to_numpy()[:, None],
                         c['latitude'].to_numpy()[None, :], c['longitude'].to_numpy()[None, :])
        return pd.Series(d.min(axis=1), index=X.index, name='dist_metro_km')

    # -- sklearn API
    def fit(self, X, y):
        super().fit(X, y)
        y = np.asarray(y, dtype=float)
        self.metro_centres_ = _metro_centres(X)
        self.trees_ = self._trees(X, y - np.log(X['area_m2'].to_numpy(dtype=float)))
        self.columns_ = self.columns_ + ['dist_metro_km'] + list(self._neighbour_feats(X.head(1), self.trees_).columns)
        return self

    def fit_transform(self, X, y):
        base = super().fit_transform(X, y)                       # also calls self.fit(X, y)
        y = np.asarray(y, dtype=float)
        lppm = y - np.log(X['area_m2'].to_numpy(dtype=float))
        folds = _fold_ids(X, self.n_splits, self.random_state)
        parts = []
        for f in range(self.n_splits):
            tr, va = folds != f, folds == f
            if va.any():
                parts.append(self._neighbour_feats(X[va], self._trees(X[tr], lppm[tr])))
        nb = pd.concat(parts).reindex(X.index)
        return pd.concat([base, self._geo(X), nb], axis=1).astype(float)

    def transform(self, X):
        base = super().transform(X)
        return pd.concat([base, self._geo(X), self._neighbour_feats(X, self.trees_)], axis=1).astype(float)


# ---------------------------------------------------------------- Bias correction (section 14)
class SegmentShift(BaseEstimator, RegressorMixin):
    """
    Bias correction for a fitted log-price model (notebook section 14).

    Adds to the model's log prediction the median out-of-fold log error of its predicted-price segment,
    so that a segment where the model systematically under- or overestimates is shifted back.
    `shift` maps segment label → log shift. Exposes `named_steps` of the wrapped pipeline, so it can be
    used wherever the pipeline is used (e.g. predict_with_guardrails).
    """

    def __init__(self, model, bins, labels, shift):
        self.model = model
        self.bins = bins
        self.labels = labels
        self.shift = shift

    def predict(self, X):
        pred = self.model.predict(X)
        seg = pd.cut(np.expm1(pred), self.bins, labels=self.labels)
        return pred + pd.Series(seg).map(self.shift).astype(float).fillna(0).to_numpy()

    @property
    def named_steps(self):
        return self.model.named_steps


class WeightedEnsemble(BaseEstimator, RegressorMixin):
    """
    Weighted average of regressors on the log scale (the greedy ensemble of notebook section 7, as one model).

    estimators: list of (name, unfitted regressor); weights: one weight per estimator (sum = 1).
    Used as the last step of a Pipeline after a single preprocessor, so the preprocessing is learned once
    and shared by all models.
    """

    def __init__(self, estimators, weights):
        self.estimators = estimators
        self.weights = weights

    def fit(self, X, y):
        from sklearn.base import clone
        self.estimators_ = [clone(est).fit(X, y) for _, est in self.estimators]
        return self

    def predict(self, X):
        return sum(w * est.predict(X) for w, est in zip(self.weights, self.estimators_))


# ---------------------------------------------------------------- Prediction guardrails (section 11)
GUARDRAILS = {
    'cities': ['Bakı', 'Xırdalan', 'Sumqayıt'],   # model scope (section 2.2)
    'min_area': 8, 'max_area': 1000,              # area range of the training data (section 2.3)
    'max_rooms': 8,                               # more rooms are very rare in the training data
    'max_pred': 1_000_000,                        # luxury segment: few listings, larger errors (re-checked in v2)
    'max_dist_center_km': 60,                     # coordinates farther from Baku centre are outside the data
    'max_nb_dist_km': 3.0,                        # no training listing within 3 km of the 10th neighbour → sparse area
}
REQUIRED = ['building_type', 'area_m2', 'rooms', 'floor', 'floors', 'city', 'latitude', 'longitude',
            'has_mortgage', 'has_bill_of_sale', 'has_internal_loan']


def predict_with_guardrails(model, apartments, guardrails=GUARDRAILS):
    """
    Prediction + status for one or more apartments (conditional-deploy rules, see the acceptance section).

    status:
      'ok'             — the prediction is reliable and can be shown
      'low_confidence' — a prediction is returned, but it should be shown with a "low confidence" warning
      'out_of_scope'   — the model is not intended for this apartment, no prediction (pred_azn = NaN)
    reasons: why the status was assigned
    """
    df = pd.DataFrame([apartments]) if isinstance(apartments, dict) else pd.DataFrame(apartments).copy()
    df = df.reset_index(drop=True)
    for col in ['location', 'has_repair']:
        if col not in df:
            df[col] = np.nan
    g = guardrails
    reasons = [[] for _ in range(len(df))]
    hard = np.zeros(len(df), dtype=bool)

    def flag(mask, text, is_hard):
        for i in np.flatnonzero(np.asarray(mask)):
            reasons[i].append(text)
        if is_hard:
            hard[np.asarray(mask)] = True

    # 1. Scope checks (no prediction)
    missing = df.reindex(columns=REQUIRED).isnull().any(axis=1)
    flag(missing, 'required field is missing', True)
    flag(~df['city'].isin(g['cities']), 'city is outside the model scope', True)
    area = pd.to_numeric(df['area_m2'], errors='coerce')
    flag((area < g['min_area']) | (area > g['max_area']), f"area outside {g['min_area']}–{g['max_area']} m²", True)
    flag(pd.to_numeric(df['floor'], errors='coerce') > pd.to_numeric(df['floors'], errors='coerce'), 'floor is above the number of floors', True)
    lat, lon = pd.to_numeric(df.get('latitude'), errors='coerce'), pd.to_numeric(df.get('longitude'), errors='coerce')
    far = haversine_km(lat, lon, *BAKU_CENTER) > g['max_dist_center_km']
    flag(far.fillna(False), 'location (coordinates) outside the model area', True)

    pred = np.full(len(df), np.nan)
    ok_rows = ~hard
    if ok_rows.any():
        X = add_basic_features(df[ok_rows])
        pred[ok_rows] = np.expm1(model.predict(X))

        # 2. Confidence checks (prediction returned with a warning)
        pre = model.named_steps['pre']
        known = X['location'].isin(pre.te_map_.index).to_numpy()
        idx = np.flatnonzero(ok_rows)
        flag(np.isin(np.arange(len(df)), idx[~known]), 'location not seen in training data', False)
        flag(pd.to_numeric(df['rooms'], errors='coerce') > g['max_rooms'], f"more than {g['max_rooms']} rooms (rare)", False)
        flag(pred > g['max_pred'], f"prediction above {g['max_pred']:,} AZN (luxury segment)", False)
        if hasattr(pre, 'trees_'):
            nb = pre._neighbour_feats(X, pre.trees_)
            sparse = np.zeros(len(df), dtype=bool)
            sparse[idx] = (nb[f'nb_dist_k{min(pre.k)}'] > g['max_nb_dist_km']).to_numpy()
            flag(sparse, 'few comparable listings nearby', False)

    status = np.where(hard, 'out_of_scope', np.where([len(r) > 0 for r in reasons], 'low_confidence', 'ok'))
    return pd.DataFrame({'pred_azn': np.round(pred, -2), 'status': status,
                         'reasons': ['; '.join(r) for r in reasons]})
