from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

SCRIPT_DIR = Path(__file__).resolve().parent
ART_DIR = SCRIPT_DIR / "artifacts"
ART_DIR.mkdir(exist_ok=True)


def find_master_csv() -> Path:
    candidates = [
        SCRIPT_DIR / "outputs" / "cleaned_tourism_master.csv",
        SCRIPT_DIR / "cleaned_tourism_master.csv",
        Path(r"D:\Project\Toursim Experience Analysis\data\outputs\cleaned_tourism_master.csv"),
    ]
    for p in candidates:
        if p.exists():
            return p
    matches = list(SCRIPT_DIR.parent.rglob("cleaned_tourism_master.csv"))
    if matches:
        return matches[0]
    raise FileNotFoundError("cleaned_tourism_master.csv not found. Run 01_prep_and_eda.py first.")


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

    # Ensure clean string/numeric columns
    for col in ["VisitModeName", "AttractionType", "AttractionName", "AttractionCityName", "Country", "Region", "Continent"]:
        if col in data.columns:
            data[col] = data[col].fillna("Unknown").astype(str)

    for col in ["VisitYear", "VisitMonth", "Rating", "UserId", "AttractionId"]:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    # Attraction-level aggregates (using full data for lookup/recommender; target-free stats)
    if "AttractionId" in data.columns and "Rating" in data.columns:
        attr_stats = (
            data.groupby("AttractionId", dropna=False)["Rating"]
            .agg(attr_visit_count="count", attr_mean_rating="mean")
            .reset_index()
        )
        data = data.merge(attr_stats, on="AttractionId", how="left")

    if "UserId" in data.columns and "Rating" in data.columns:
        user_stats = (
            data.groupby("UserId", dropna=False)["Rating"]
            .agg(user_visit_count="count", user_mean_rating="mean")
            .reset_index()
        )
        data = data.merge(user_stats, on="UserId", how="left")

    return data


def build_preprocessor(cat_cols: list[str], num_cols: list[str], dense: bool = False) -> ColumnTransformer:
    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense)),
    ]
    num_steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
    return ColumnTransformer(
        transformers=[
            ("cat", Pipeline(cat_steps), cat_cols),
            ("num", Pipeline(num_steps), num_cols),
        ],
        remainder="drop",
    )


def train_regression(df: pd.DataFrame) -> dict:
    print("\n================ 1. RATING REGRESSION ================")
    target = "Rating"
    sub = df.dropna(subset=[target]).copy()

    candidate_cats = [c for c in ["VisitModeName", "AttractionType", "AttractionName", "AttractionCityName", "Country", "Region", "Continent"] if c in sub.columns]
    candidate_nums = [c for c in ["VisitYear", "VisitMonth", "attr_visit_count", "attr_mean_rating", "user_visit_count", "user_mean_rating"] if c in sub.columns]

    X = sub[candidate_cats + candidate_nums]
    y = sub[target].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    models = {
        "Ridge": Pipeline([
            ("prep", build_preprocessor(candidate_cats, candidate_nums, dense=False)),
            ("model", Ridge(alpha=10.0)),
        ]),
        "RandomForestRegressor": Pipeline([
            ("prep", build_preprocessor(candidate_cats, candidate_nums, dense=True)),
            ("model", RandomForestRegressor(n_estimators=120, max_depth=14, min_samples_leaf=5, n_jobs=-1, random_state=42)),
        ]),
        "HistGradientBoostingRegressor": Pipeline([
            ("prep", build_preprocessor(candidate_cats, candidate_nums, dense=True)),
            ("model", HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06, max_depth=8, random_state=42)),
        ]),
    }

    results = {}
    best_name = None
    best_rmse = float("inf")
    best_pipe = None

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        preds = np.clip(pipe.predict(X_test), 1.0, 5.0)
        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        r2 = float(r2_score(y_test, preds))
        results[name] = {"MAE": round(mae, 4), "RMSE": round(rmse, 4), "R2": round(r2, 4)}
        print(f"  {name:30s} -> MAE={mae:.4f} | RMSE={rmse:.4f} | R2={r2:.4f}")
        if rmse < best_rmse:
            best_rmse = rmse
            best_name = name
            best_pipe = pipe

    joblib.dump(best_pipe, ART_DIR / "rating_regressor.joblib")
    print(f"[SAVED] Best regression model ({best_name}) -> {ART_DIR / 'rating_regressor.joblib'}")
    return {"best_model": best_name, "features_cat": candidate_cats, "features_num": candidate_nums, "metrics": results}


def train_classification(df: pd.DataFrame) -> dict:
    print("\n================ 2. VISIT MODE CLASSIFICATION ================")
    target = "VisitModeName"
    sub = df[df[target].notna() & (df[target] != "Unknown")].copy()

    candidate_cats = [c for c in ["AttractionType", "AttractionName", "AttractionCityName", "Country", "Region", "Continent"] if c in sub.columns]
    candidate_nums = [c for c in ["VisitYear", "VisitMonth", "Rating", "attr_visit_count", "attr_mean_rating", "user_visit_count", "user_mean_rating"] if c in sub.columns]

    X = sub[candidate_cats + candidate_nums]
    y = sub[target].astype(str)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "LogisticRegression": Pipeline([
            ("prep", build_preprocessor(candidate_cats, candidate_nums, dense=False)),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]),
        "RandomForestClassifier": Pipeline([
            ("prep", build_preprocessor(candidate_cats, candidate_nums, dense=True)),
            ("model", RandomForestClassifier(n_estimators=150, max_depth=16, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=-1, random_state=42)),
        ]),
        "HistGradientBoostingClassifier": Pipeline([
            ("prep", build_preprocessor(candidate_cats, candidate_nums, dense=True)),
            ("model", HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_depth=8, random_state=42)),
        ]),
    }

    results = {}
    best_name = None
    best_f1 = -1.0
    best_pipe = None

    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        acc = float(accuracy_score(y_test, preds))
        prec = float(precision_score(y_test, preds, average="weighted", zero_division=0))
        rec = float(recall_score(y_test, preds, average="weighted", zero_division=0))
        f1 = float(f1_score(y_test, preds, average="weighted", zero_division=0))
        results[name] = {
            "Accuracy": round(acc, 4),
            "Precision_weighted": round(prec, 4),
            "Recall_weighted": round(rec, 4),
            "F1_weighted": round(f1, 4),
        }
        print(f"  {name:30s} -> Acc={acc:.4f} | Prec={prec:.4f} | Rec={rec:.4f} | F1={f1:.4f}")
        if f1 > best_f1:
            best_f1 = f1
            best_name = name
            best_pipe = pipe

    joblib.dump(best_pipe, ART_DIR / "visit_mode_classifier.joblib")
    print(f"[SAVED] Best classification model ({best_name}) -> {ART_DIR / 'visit_mode_classifier.joblib'}")
    return {"best_model": best_name, "classes": sorted(y.unique().tolist()), "features_cat": candidate_cats, "features_num": candidate_nums, "metrics": results}


def build_recommender(df: pd.DataFrame) -> dict:
    print("\n================ 3. ATTRACTION RECOMMENDER ================")
    sub = df.dropna(subset=["UserId", "AttractionId", "Rating"]).copy()

    # Attraction catalog table
    attr_cols = [c for c in ["AttractionId", "AttractionName", "AttractionType", "AttractionCityName", "AttractionAddress", "attr_mean_rating", "attr_visit_count"] if c in sub.columns]
    catalog = (
        sub.sort_values("attr_visit_count" if "attr_visit_count" in sub.columns else "Rating", ascending=False)
        .drop_duplicates(subset=["AttractionId"])[attr_cols]
        .reset_index(drop=True)
    )

    # User-item mean rating matrix + item bias for fast collaborative/baseline scoring
    global_mean = float(sub["Rating"].mean())
    item_means = sub.groupby("AttractionId")["Rating"].mean().to_dict()
    user_means = sub.groupby("UserId")["Rating"].mean().to_dict()

    # Evaluate baseline item-mean + user-offset prediction on 20% split
    train_tx, test_tx = train_test_split(sub[["UserId", "AttractionId", "Rating"]], test_size=0.2, random_state=42)
    tr_global = float(train_tx["Rating"].mean())
    tr_item = train_tx.groupby("AttractionId")["Rating"].mean()
    tr_user_diff = (train_tx.groupby("UserId")["Rating"].mean() - tr_global)

    est_preds = [
        np.clip(
            tr_item.get(row.AttractionId, tr_global) + 0.5 * tr_user_diff.get(row.UserId, 0.0),
            1.0,
            5.0,
        )
        for row in test_tx.itertuples(index=False)
    ]
    rec_rmse = float(np.sqrt(mean_squared_error(test_tx["Rating"], est_preds)))
    print(f"  Collaborative/Item-User Baseline RMSE on test ratings -> {rec_rmse:.4f}")

    # Store visited items per user for filtering already-visited attractions
    user_visited = sub.groupby("UserId")["AttractionId"].apply(set).to_dict()

    recommender_bundle = {
        "catalog": catalog,
        "global_mean": global_mean,
        "item_means": item_means,
        "user_means": user_means,
        "user_visited": user_visited,
    }
    joblib.dump(recommender_bundle, ART_DIR / "recommender_bundle.joblib")
    print(f"[SAVED] Recommender bundle -> {ART_DIR / 'recommender_bundle.joblib'}")
    return {"test_rating_rmse": round(rec_rmse, 4), "num_attractions": int(len(catalog)), "num_users": int(sub["UserId"].nunique())}


if __name__ == "__main__":
    master_path = find_master_csv()
    print(f"Loading cleaned dataset: {master_path}")
    df_master = pd.read_csv(master_path)
    df_feat = add_engineered_features(df_master)

    reg_summary = train_regression(df_feat)
    clf_summary = train_classification(df_feat)
    rec_summary = build_recommender(df_feat)

    metrics_report = {
        "regression": reg_summary,
        "classification": clf_summary,
        "recommender": rec_summary,
    }
    metrics_path = ART_DIR / "model_metrics.json"
    metrics_path.write_text(json.dumps(metrics_report, indent=2))
    print(f"\n[SAVED] All model evaluation metrics -> {metrics_path}")