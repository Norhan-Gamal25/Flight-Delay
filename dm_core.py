"""Helper functions shared by the notebook and Streamlit app."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


SEED = 42
DEFAULT_THR = {"sd": 3.0, "zscore": 3.0, "iqr": 1.5, "mahalanobis": None}


def outlier_scores(X, method="zscore"):
    """Return one anomaly score per row; higher scores are more abnormal."""
    X = X.astype(float).fillna(X.median())
    if method == "sd":
        scores = ((X - X.mean()) / X.std(ddof=0).replace(0, np.nan)).abs().max(axis=1)
    elif method == "zscore":
        transformed = np.sign(X) * np.log1p(X.abs())
        scores = (
            (transformed - transformed.mean())
            / transformed.std(ddof=0).replace(0, np.nan)
        ).abs().max(axis=1)
    elif method == "iqr":
        q1, q3 = X.quantile(0.25), X.quantile(0.75)
        iqr = (q3 - q1).replace(0, np.nan)
        scores = np.maximum((q1 - X) / iqr, (X - q3) / iqr).max(axis=1)
    elif method == "mahalanobis":
        centered = (X - X.mean()).values
        inverse_covariance = np.linalg.pinv(np.cov(X.values.T))
        scores = pd.Series(
            np.sqrt(
                np.einsum(
                    "ij,jk,ik->i", centered, inverse_covariance, centered
                )
            ),
            index=X.index,
        )
    else:
        raise ValueError(method)
    return scores.fillna(0)


def default_threshold(method, n_features=1):
    threshold = DEFAULT_THR[method]
    return (
        float(np.sqrt(chi2.ppf(0.999, n_features)))
        if threshold is None
        else threshold
    )


def eval_binary(y_true, y_pred, score=None):
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
    }
    if score is not None and len(np.unique(y_true)) == 2:
        metrics["AUC"] = roc_auc_score(y_true, score)
        metrics["AP"] = average_precision_score(y_true, score)
    metrics["cm"] = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return metrics


def split_cols(df, exclude=()):
    columns = [column for column in df.columns if column not in exclude]
    numeric = [column for column in columns if pd.api.types.is_numeric_dtype(df[column])]
    return numeric, [column for column in columns if column not in numeric]


def make_preprocessor(num, cat, scale="standard"):
    scaler = {
        "none": "passthrough",
        "standard": StandardScaler(),
        "minmax": MinMaxScaler(),
    }[scale]
    return ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [("imp", SimpleImputer(strategy="median")), ("sc", scaler)]
                ),
                num,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        (
                            "oh",
                            OneHotEncoder(
                                handle_unknown="ignore",
                                min_frequency=20,
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                cat,
            ),
        ]
    )


def clean_frame(df):
    """Normalize text columns and remove exact duplicate rows."""
    df = df.copy()
    for column in df.select_dtypes(include=["object", "category", "string"]).columns:
        df[column] = df[column].astype(object).where(
            df[column].isna(),
            df[column].astype(str).str.strip().str.lower(),
        )
    return df.drop_duplicates().reset_index(drop=True)


def get_classifier(name, n_estimators=100, max_depth=10, k=11, C=1.0):
    classifiers = {
        "Logistic Regression": LogisticRegression(
            C=C, max_iter=2000, class_weight="balanced"
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=SEED,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_leaf=5,
            class_weight="balanced",
            n_jobs=-1,
            random_state=SEED,
        ),
        "KNN": KNeighborsClassifier(n_neighbors=k),
    }
    return classifiers[name]


def run_classification(
    df, target, name, test_size=0.2, scale="standard", max_rows=40000, **params
):
    df = df.dropna(subset=[target]).reset_index(drop=True)
    if len(df) > max_rows:
        df = df.sample(max_rows, random_state=SEED)
    y = df[target].astype(int)
    class_counts = y.value_counts()
    if len(class_counts) < 2:
        raise ValueError("Classification requires at least two target classes.")
    numeric, categorical = split_cols(df.drop(columns=[target]))
    features = df[numeric + categorical].copy()
    features[categorical] = features[categorical].astype(object)
    n_test = (
        int(np.ceil(test_size * len(y)))
        if isinstance(test_size, (float, np.floating))
        else int(test_size)
    )
    n_train = len(y) - n_test
    n_classes = len(class_counts)
    if n_test < 1 or n_train < n_classes:
        raise ValueError(
            "The split needs at least one test row and one training row per class."
        )

    can_stratify = (
        class_counts.min() >= 2 and n_test >= n_classes and n_train >= n_classes
    )
    if can_stratify:
        X_train, X_test, y_train, y_test = train_test_split(
            features, y, test_size=test_size, stratify=y, random_state=SEED
        )
    else:
        rng = np.random.default_rng(SEED)
        y_values = y.to_numpy()
        test_candidates = []
        for label in class_counts.index:
            indices = np.flatnonzero(y_values == label)
            rng.shuffle(indices)
            test_candidates.extend(indices[1:])

        if n_test > len(test_candidates):
            raise ValueError(
                "Not enough rows remain for a test set while keeping every class "
                "in the training set."
            )
        test_candidates = np.asarray(test_candidates, dtype=int)
        rng.shuffle(test_candidates)
        test_indices = test_candidates[:n_test]
        train_mask = np.ones(len(y), dtype=bool)
        train_mask[test_indices] = False
        train_indices = np.flatnonzero(train_mask)
        X_train, X_test = features.iloc[train_indices], features.iloc[test_indices]
        y_train, y_test = y.iloc[train_indices], y.iloc[test_indices]

    pipeline = Pipeline(
        [
            ("prep", make_preprocessor(numeric, categorical, scale)),
            ("model", get_classifier(name, **params)),
        ]
    )
    pipeline.fit(X_train, y_train)
    probabilities = pipeline.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    result = eval_binary(y_test, predictions, probabilities)
    result["roc"] = (
        roc_curve(y_test, probabilities) if y_test.nunique() == 2 else None
    )
    result["pr"] = (
        precision_recall_curve(y_test, probabilities)
        if y_test.nunique() == 2
        else None
    )
    result["table"] = X_test.assign(
        actual=y_test.values,
        predicted=predictions,
        probability=probabilities.round(4),
    )
    return result


def run_robustness(
    df,
    target,
    name,
    scale="standard",
    n_splits=5,
    n_repeats=2,
    max_rows=40000,
    **params,
):
    """Return held-out metrics from repeated stratified cross-validation."""
    df = df.dropna(subset=[target]).reset_index(drop=True)
    if len(df) > max_rows:
        df = df.sample(max_rows, random_state=SEED)
    y = df[target].astype(int)
    class_counts = y.value_counts()
    if len(class_counts) != 2 or class_counts.min() < n_splits:
        raise ValueError(
            f"Robustness evaluation requires two classes with at least "
            f"{n_splits} rows each."
        )

    numeric, categorical = split_cols(df.drop(columns=[target]))
    features = df[numeric + categorical].copy()
    features[categorical] = features[categorical].astype(object)
    pipeline = Pipeline(
        [
            ("prep", make_preprocessor(numeric, categorical, scale)),
            ("model", get_classifier(name, **params)),
        ]
    )
    cv = RepeatedStratifiedKFold(
        n_splits=n_splits,
        n_repeats=n_repeats,
        random_state=SEED,
    )
    scores = cross_validate(
        pipeline,
        features,
        y,
        cv=cv,
        scoring={
            "Accuracy": "accuracy",
            "Precision": "precision",
            "Recall": "recall",
            "F1": "f1",
            "AUC": "roc_auc",
        },
        n_jobs=1,
        error_score="raise",
    )
    return pd.DataFrame(
        {
            metric: scores[f"test_{metric}"]
            for metric in ("Accuracy", "Precision", "Recall", "F1", "AUC")
        }
    )


def sse_of(values, labels):
    return float(
        sum(
            (
                (values[labels == cluster] - values[labels == cluster].mean(axis=0))
                ** 2
            ).sum()
            for cluster in np.unique(labels)
        )
    )


def run_clustering(df, method="K-means", k=3, features=None, max_rows=5000):
    numeric, _ = split_cols(df)
    features = features or numeric
    data = df[features].dropna()
    if len(data) > max_rows:
        data = data.sample(max_rows, random_state=SEED)
    scaled = StandardScaler().fit_transform(data)
    if method == "K-means":
        labels = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(
            scaled
        )
    else:
        labels = AgglomerativeClustering(
            n_clusters=k, linkage="ward"
        ).fit_predict(scaled)
    coordinates = PCA(n_components=2, random_state=SEED).fit_transform(scaled)
    return {
        "labels": labels,
        "sse": sse_of(scaled, labels),
        "silhouette": float(silhouette_score(scaled, labels)) if k > 1 else np.nan,
        "xy": coordinates,
        "index": data.index,
        "Z": scaled,
    }


def make_basket(df, cols, bins=3, top=12):
    parts = []
    for column in cols:
        values = df[column]
        if pd.api.types.is_numeric_dtype(values) and values.nunique() > 6:
            labels = ["low", "mid", "high"] if bins == 3 else [
                f"q{index + 1}" for index in range(bins)
            ]
            values = pd.qcut(values, bins, labels=labels, duplicates="drop").astype(str)
        else:
            values = values.astype(str)
            values = values.where(
                values.isin(values.value_counts().index[:top]), "other"
            )
        parts.append(pd.get_dummies(values, prefix=column, dtype=bool))
    return pd.concat(parts, axis=1)


def apriori(basket, min_support=0.05, max_len=3):
    matrix, columns = basket.values.astype(bool), list(basket.columns)
    current = {
        (index,): support
        for index, support in enumerate(matrix.mean(0))
        if support >= min_support
    }
    all_frequent = dict(current)
    length = 2
    while current and length <= max_len:
        previous = set(current)
        items = sorted({index for itemset in current for index in itemset})
        candidates = set()
        for itemset in current:
            for index in items:
                if index > itemset[-1]:
                    candidate = itemset + (index,)
                    if all(
                        tuple(item for item in candidate if item != removed) in previous
                        for removed in candidate
                    ):
                        candidates.add(candidate)
        current = {
            candidate: matrix[:, list(candidate)].all(1).mean()
            for candidate in candidates
        }
        current = {
            candidate: support
            for candidate, support in current.items()
            if support >= min_support
        }
        all_frequent.update(current)
        length += 1
    return pd.DataFrame(
        [
            {
                "itemsets": frozenset(columns[index] for index in itemset),
                "support": support,
            }
            for itemset, support in all_frequent.items()
        ]
    )


def association_rules_df(freq, min_confidence=0.3, min_lift=1.0):
    supports = dict(zip(freq["itemsets"], freq["support"]))
    rows = []
    for itemset, support in supports.items():
        for size in range(1, len(itemset)):
            for antecedent_values in combinations(itemset, size):
                antecedent = frozenset(antecedent_values)
                consequent = itemset - antecedent
                confidence = support / supports[antecedent]
                lift = confidence / supports[consequent]
                if confidence >= min_confidence and lift >= min_lift:
                    rows.append(
                        {
                            "antecedent": ", ".join(sorted(antecedent)),
                            "consequent": ", ".join(sorted(consequent)),
                            "support": support,
                            "confidence": confidence,
                            "lift": lift,
                        }
                    )
    columns = ["antecedent", "consequent", "support", "confidence", "lift"]
    return (
        pd.DataFrame(rows, columns=columns)
        .sort_values("lift", ascending=False)
        .reset_index(drop=True)
    )
