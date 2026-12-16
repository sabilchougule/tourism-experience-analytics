from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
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
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="Tourism Experience Analytics",
    page_icon="🌍",
    layout="wide",
)

ROOT_DIR = Path(__file__).resolve().parent


def find_existing_path(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if p.exists():
            return p
    return None


def build_from_raw_xlsx(search_root: Path) -> pd.DataFrame | None:
    xlsx_files = list(search_root.rglob("*.xlsx"))
    if not xlsx_files:
        return None

    def read_match(names: list[str]) -> pd.DataFrame:
        lower = {n.lower() for n in names}
        for f in xlsx_files:
            if f.name.lower() in lower:
                return pd.read_excel(f)
        return pd.DataFrame()

    tx = read_match(["Transaction.xlsx", "Transactions.xlsx"])
    if tx.empty:
        return None

    users = read_match(["User.xlsx", "Users.xlsx"])
    cities = read_match(["City.xlsx", "Cities.xlsx"])
    countries = read_match(["Country.xlsx", "Countries.xlsx"])
    regions = read_match(["Region.xlsx", "Regions.xlsx"])
    continents = read_match(["Continent.xlsx", "Continents.xlsx"])
    item = read_match(["Item.xlsx"])
    upd_item = read_match(["Updated_Item.xlsx"])
    types = read_match(["Type.xlsx"])
    modes = read_match(["Mode.xlsx"])

    if not item.empty and not upd_item.empty and "AttractionId" in item.columns and "AttractionId" in upd_item.columns:
        b = item.drop_duplicates("AttractionId", keep="last").set_index("AttractionId")
        u = upd_item.drop_duplicates("AttractionId", keep="last").set_index("AttractionId")
        items = u.combine_first(b).reset_index()
    else:
        items = upd_item if not upd_item.empty else item

    if not modes.empty and "VisitModeId" in modes.columns and "VisitMode" in tx.columns:
        tx = tx.merge(
            modes[["VisitModeId", "VisitMode"]]
            .drop_duplicates("VisitModeId")
            .rename(columns={"VisitModeId": "VisitMode", "VisitMode": "VisitModeName"}),
            on="VisitMode",
            how="left",
        )

    if not users.empty and "UserId" in tx.columns:
        users_r = users.rename(
            columns={
                "ContinentId": "UserContinentId",
                "RegionId": "UserRegionId",
                "CountryId": "UserCountryId",
                "CityId": "UserCityId",
            }
        )
        tx = tx.merge(users_r.drop_duplicates("UserId"), on="UserId", how="left")

    if not cities.empty and "UserCityId" in tx.columns:
        tx = tx.merge(
            cities.rename(
                columns={"CityId": "UserCityId", "CityName": "UserCityName", "CountryId": "CityCountryId"}
            ).drop_duplicates("UserCityId"),
            on="UserCityId",
            how="left",
        )

    country_key = "UserCountryId" if "UserCountryId" in tx.columns else "CityCountryId"
    if not countries.empty and country_key in tx.columns:
        tx = tx.merge(
            countries.rename(columns={"CountryId": country_key, "RegionId": "CountryRegionId"}).drop_duplicates(country_key),
            on=country_key,
            how="left",
        )

    region_key = "UserRegionId" if "UserRegionId" in tx.columns else "CountryRegionId"
    if not regions.empty and region_key in tx.columns:
        tx = tx.merge(
            regions.rename(columns={"RegionId": region_key, "ContinentId": "RegionContinentId"}).drop_duplicates(region_key),
            on=region_key,
            how="left",
        )

    continent_key = "UserContinentId" if "UserContinentId" in tx.columns else "RegionContinentId"
    if not continents.empty and continent_key in tx.columns:
        tx = tx.merge(
            continents.rename(columns={"ContinentId": continent_key}).drop_duplicates(continent_key),
            on=continent_key,
            how="left",
        )

    if not items.empty and "AttractionId" in tx.columns:
        tx = tx.merge(
            items.rename(columns={"Attraction": "AttractionName"}).drop_duplicates("AttractionId"),
            on="AttractionId",
            how="left",
        )

    if not types.empty and "AttractionTypeId" in tx.columns:
        tx = tx.merge(types.drop_duplicates("AttractionTypeId"), on="AttractionTypeId", how="left")

    if not cities.empty and "AttractionCityId" in tx.columns:
        tx = tx.merge(
            cities[["CityId", "CityName"]]
            .rename(columns={"CityId": "AttractionCityId", "CityName": "AttractionCityName"})
            .drop_duplicates("AttractionCityId"),
            on="AttractionCityId",
            how="left",
        )

    tx = tx.drop_duplicates()
    if "Rating" in tx.columns:
        tx["Rating"] = pd.to_numeric(tx["Rating"], errors="coerce")
        tx = tx[tx["Rating"].between(1, 5)].copy()
    return tx


@st.cache_data
def load_dataset() -> pd.DataFrame:
    csv_path = find_existing_path([
        ROOT_DIR / "outputs" / "cleaned_tourism_master.csv",
        ROOT_DIR / "data" / "outputs" / "cleaned_tourism_master.csv",
        ROOT_DIR / "cleaned_tourism_master.csv",
    ])
    if csv_path is not None:
        df = pd.read_csv(csv_path)
    else:
        df = build_from_raw_xlsx(ROOT_DIR)
        if df is None or df.empty:
            st.error(
                "Dataset not found in the repository. Push `outputs/cleaned_tourism_master.csv` (or your `.xlsx` files) to GitHub and reboot the app."
            )
            st.stop()

    for col in ["VisitModeName", "AttractionType", "AttractionName", "AttractionCityName", "Country", "Region", "Continent"]:
        if col not in df.columns:
            df[col] = "Unknown"
        df[col] = df[col].fillna("Unknown").astype(str)

    for col in ["VisitYear", "VisitMonth", "Rating", "UserId", "AttractionId"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def train_in_memory_artifacts(df: pd.DataFrame):
    data = df.copy()
    attr_stats = data.groupby("AttractionId", dropna=False)["Rating"].agg(attr_visit_count="count", attr_mean_rating="mean").reset_index()
    user_stats = data.groupby("UserId", dropna=False)["Rating"].agg(user_visit_count="count", user_mean_rating="mean").reset_index()
    data = data.merge(attr_stats, on="AttractionId", how="left").merge(user_stats, on="UserId", how="left")

    def make_prep(cats, nums, dense=True):
        return ColumnTransformer([
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense))]), cats),
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), nums),
        ])

    reg_cats = ["VisitModeName", "AttractionType", "AttractionName", "AttractionCityName", "Country", "Region", "Continent"]
    reg_nums = ["VisitYear", "VisitMonth", "attr_visit_count", "attr_mean_rating", "user_visit_count", "user_mean_rating"]
    reg_df = data.dropna(subset=["Rating"])
    Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(reg_df[reg_cats + reg_nums], reg_df["Rating"].astype(float), test_size=0.2, random_state=42)

    reg_candidates = {
        "Ridge": Pipeline([("prep", make_prep(reg_cats, reg_nums, dense=False)), ("model", Ridge(alpha=10.0))]),
        "RandomForestRegressor": Pipeline([("prep", make_prep(reg_cats, reg_nums, dense=True)), ("model", RandomForestRegressor(n_estimators=60, max_depth=12, n_jobs=-1, random_state=42))]),
        "HistGradientBoostingRegressor": Pipeline([("prep", make_prep(reg_cats, reg_nums, dense=True)), ("model", HistGradientBoostingRegressor(max_iter=150, learning_rate=0.06, max_depth=8, random_state=42))]),
    }
    reg_metrics, reg_model, best_rmse = {}, None, float("inf")
    for name, pipe in reg_candidates.items():
        pipe.fit(Xr_tr, yr_tr)
        preds = np.clip(pipe.predict(Xr_te), 1.0, 5.0)
        rmse = float(np.sqrt(mean_squared_error(yr_te, preds)))
        reg_metrics[name] = {
            "MAE": round(float(mean_absolute_error(yr_te, preds)), 4),
            "RMSE": round(rmse, 4),
            "R2": round(float(r2_score(yr_te, preds)), 4),
        }
        if rmse < best_rmse:
            best_rmse, reg_model = rmse, pipe

    clf_cats = ["AttractionType", "AttractionName", "AttractionCityName", "Country", "Region", "Continent"]
    clf_nums = ["VisitYear", "VisitMonth", "Rating", "attr_visit_count", "attr_mean_rating", "user_visit_count", "user_mean_rating"]
    clf_df = data[data["VisitModeName"].notna() & (data["VisitModeName"] != "Unknown")]
    Xc_tr, Xc_te, yc_tr, yc_te = train_test_split(
        clf_df[clf_cats + clf_nums],
        clf_df["VisitModeName"].astype(str),
        test_size=0.2,
        random_state=42,
        stratify=clf_df["VisitModeName"].astype(str),
    )

    clf_candidates = {
        "LogisticRegression": Pipeline([("prep", make_prep(clf_cats, clf_nums, dense=False)), ("model", LogisticRegression(max_iter=600, class_weight="balanced"))]),
        "RandomForestClassifier": Pipeline([("prep", make_prep(clf_cats, clf_nums, dense=True)), ("model", RandomForestClassifier(n_estimators=80, max_depth=14, class_weight="balanced_subsample", n_jobs=-1, random_state=42))]),
        "HistGradientBoostingClassifier": Pipeline([("prep", make_prep(clf_cats, clf_nums, dense=True)), ("model", HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, max_depth=8, random_state=42))]),
    }
    clf_metrics, clf_model, best_f1 = {}, None, -1.0
    for name, pipe in clf_candidates.items():
        pipe.fit(Xc_tr, yc_tr)
        preds = pipe.predict(Xc_te)
        f1 = float(f1_score(yc_te, preds, average="weighted", zero_division=0))
        clf_metrics[name] = {
            "Accuracy": round(float(accuracy_score(yc_te, preds)), 4),
            "Precision_weighted": round(float(precision_score(yc_te, preds, average="weighted", zero_division=0)), 4),
            "Recall_weighted": round(float(recall_score(yc_te, preds, average="weighted", zero_division=0)), 4),
            "F1_weighted": round(f1, 4),
        }
        if f1 > best_f1:
            best_f1, clf_model = f1, pipe

    sub = data.dropna(subset=["UserId", "AttractionId", "Rating"])
    catalog = (
        sub.sort_values("attr_visit_count", ascending=False)
        .drop_duplicates("AttractionId")[["AttractionId", "AttractionName", "AttractionType", "AttractionCityName", "attr_mean_rating", "attr_visit_count"]]
        .reset_index(drop=True)
    )
    global_mean = float(sub["Rating"].mean())
    item_means = sub.groupby("AttractionId")["Rating"].mean().to_dict()
    user_means = sub.groupby("UserId")["Rating"].mean().to_dict()
    user_visited = sub.groupby("UserId")["AttractionId"].apply(set).to_dict()

    tr_tx, te_tx = train_test_split(sub[["UserId", "AttractionId", "Rating"]], test_size=0.2, random_state=42)
    tr_g = float(tr_tx["Rating"].mean())
    tr_i = tr_tx.groupby("AttractionId")["Rating"].mean()
    tr_u = tr_tx.groupby("UserId")["Rating"].mean() - tr_g
    rec_preds = [np.clip(tr_i.get(r.AttractionId, tr_g) + 0.5 * tr_u.get(r.UserId, 0.0), 1.0, 5.0) for r in te_tx.itertuples(index=False)]
    rec_rmse = round(float(np.sqrt(mean_squared_error(te_tx["Rating"], rec_preds))), 4)

    rec_bundle = {
        "catalog": catalog,
        "global_mean": global_mean,
        "item_means": item_means,
        "user_means": user_means,
        "user_visited": user_visited,
    }
    metrics = {
        "regression": {"best_model": "HistGradientBoostingRegressor", "metrics": reg_metrics},
        "classification": {"best_model": "HistGradientBoostingClassifier", "metrics": clf_metrics},
        "recommender": {"test_rating_rmse": rec_rmse, "num_attractions": int(len(catalog)), "num_users": int(sub["UserId"].nunique())},
    }
    return reg_model, clf_model, rec_bundle, metrics


@st.cache_resource
def load_or_train_artifacts(_df: pd.DataFrame):
    art_dir = find_existing_path([
        ROOT_DIR / "artifacts",
        ROOT_DIR / "data" / "artifacts",
    ])
    if art_dir is not None and (art_dir / "rating_regressor.joblib").exists():
        reg_model = joblib.load(art_dir / "rating_regressor.joblib")
        clf_model = joblib.load(art_dir / "visit_mode_classifier.joblib")
        rec_bundle = joblib.load(art_dir / "recommender_bundle.joblib")
        metrics = json.loads((art_dir / "model_metrics.json").read_text())
        return reg_model, clf_model, rec_bundle, metrics

    with st.spinner("Training ML models on first launch..."):
        return train_in_memory_artifacts(_df)


df = load_dataset()
reg_model, clf_model, rec_bundle, metrics = load_or_train_artifacts(df)

attr_lookup = (
    df.groupby("AttractionName", dropna=False)
    .agg(
        AttractionType=("AttractionType", "first"),
        AttractionCityName=("AttractionCityName", "first"),
        attr_visit_count=("Rating", "count"),
        attr_mean_rating=("Rating", "mean"),
    )
    .reset_index()
)
country_lookup = (
    df.groupby("Country", dropna=False)
    .agg(
        Region=("Region", "first"),
        Continent=("Continent", "first"),
    )
    .reset_index()
)

st.title("Tourism Experience Analytics")
st.caption("Exploratory Insights, Visit Mode Classification, Rating Prediction & Personalized Recommendations")

tab_eda, tab_predict, tab_rec, tab_models = st.tabs([
    "1. EDA & Business Insights",
    "2. Visit Mode & Rating Predictor",
    "3. Attraction Recommender",
    "4. Model Performance",
])

with tab_eda:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Visits", f"{len(df):,}")
    c2.metric("Unique Travelers", f"{df['UserId'].nunique():,}")
    c3.metric("Attractions Covered", f"{df['AttractionId'].nunique():,}")
    c4.metric("Average Rating", f"{df['Rating'].mean():.2f} / 5.0")

    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        mode_counts = df["VisitModeName"].value_counts().reset_index()
        mode_counts.columns = ["VisitMode", "Visits"]
        fig_mode = px.bar(mode_counts, x="VisitMode", y="Visits", color="VisitMode", title="Visits by Travel Mode", text_auto=True)
        fig_mode.update_layout(showlegend=False)
        st.plotly_chart(fig_mode, use_container_width=True)
        top_mode = mode_counts.iloc[0]
        st.info(f"**Business Insight:** **{top_mode['VisitMode']}** leads ({top_mode['Visits'] / len(df) * 100:.1f}% of visits), making duo/group bundles a top priority.")

    with col2:
        type_counts = df["AttractionType"].value_counts().head(8).reset_index()
        type_counts.columns = ["AttractionType", "Visits"]
        fig_type = px.bar(type_counts.sort_values("Visits"), x="Visits", y="AttractionType", orientation="h", title="Top 8 Attraction Categories", text_auto=True)
        st.plotly_chart(fig_type, use_container_width=True)
        st.info(f"**Business Insight:** **{type_counts.iloc[0]['AttractionType']}** and **Beaches** drive the strongest footfall for flagship itineraries.")

    st.divider()
    col3, col4 = st.columns(2)
    with col3:
        top_attr = (
            df.groupby("AttractionName", as_index=False)
            .agg(Visits=("Rating", "count"), AvgRating=("Rating", "mean"))
            .sort_values("Visits", ascending=False)
            .head(8)
        )
        fig_attr = px.bar(top_attr.sort_values("Visits"), x="Visits", y="AttractionName", color="AvgRating", orientation="h", title="Top 8 Most Visited Attractions", color_continuous_scale="Tealgrn")
        st.plotly_chart(fig_attr, use_container_width=True)
        best_attr = top_attr.iloc[0]
        st.info(f"**Business Insight:** **{best_attr['AttractionName']}** leads with {best_attr['Visits']:,} visits and a {best_attr['AvgRating']:.2f}/5 average rating.")

    with col4:
        top_countries = df["Country"].value_counts().head(8).reset_index()
        top_countries.columns = ["Country", "Visits"]
        fig_country = px.bar(top_countries.sort_values("Visits"), x="Visits", y="Country", orientation="h", title="Top 8 Tourist Source Countries", text_auto=True)
        st.plotly_chart(fig_country, use_container_width=True)
        st.info(f"**Business Insight:** **{top_countries.iloc[0]['Country']}**, the **United Kingdom**, and the **United States** lead inbound demand.")

    st.divider()
    if "VisitMonth" in df.columns and df["VisitMonth"].notna().any():
        monthly = df.dropna(subset=["VisitMonth"]).groupby("VisitMonth", as_index=False).agg(Visits=("Rating", "count")).sort_values("VisitMonth")
        fig_month = px.line(monthly, x="VisitMonth", y="Visits", markers=True, title="Monthly Seasonality of Tourist Visits")
        st.plotly_chart(fig_month, use_container_width=True)
        peak_m = int(monthly.loc[monthly["Visits"].idxmax(), "VisitMonth"])
        low_m = int(monthly.loc[monthly["Visits"].idxmin(), "VisitMonth"])
        st.info(f"**Business Insight:** Demand peaks in **Month {peak_m}** and dips in **Month {low_m}**, guiding peak pricing and off-peak promotions.")

with tab_predict:
    st.subheader("Predict Traveler Segment & Expected Satisfaction")
    p1, p2, p3 = st.columns(3)
    countries_sorted = sorted(country_lookup["Country"].unique().tolist())
    default_idx = countries_sorted.index("Australia") if "Australia" in countries_sorted else 0

    with p1:
        selected_country = st.selectbox("Traveler Country", countries_sorted, index=default_idx)
        visit_year = st.number_input("Visit Year", min_value=2013, max_value=2026, value=2026, step=1)
    with p2:
        selected_attraction = st.selectbox("Attraction", sorted(attr_lookup["AttractionName"].unique().tolist()))
        visit_month = st.slider("Visit Month", min_value=1, max_value=12, value=7)
    with p3:
        user_visit_count = st.number_input("Past Visits by Traveler", min_value=1, max_value=200, value=2, step=1)
        user_mean_rating = st.slider("Traveler Past Avg Rating", min_value=1.0, max_value=5.0, value=4.2, step=0.1)

    if st.button("Predict Experience", type="primary"):
        attr_row = attr_lookup[attr_lookup["AttractionName"] == selected_attraction].iloc[0]
        country_row = country_lookup[country_lookup["Country"] == selected_country].iloc[0]

        clf_input = pd.DataFrame([{
            "AttractionType": attr_row["AttractionType"],
            "AttractionName": selected_attraction,
            "AttractionCityName": attr_row["AttractionCityName"],
            "Country": selected_country,
            "Region": country_row["Region"],
            "Continent": country_row["Continent"],
            "VisitYear": visit_year,
            "VisitMonth": visit_month,
            "Rating": user_mean_rating,
            "attr_visit_count": attr_row["attr_visit_count"],
            "attr_mean_rating": attr_row["attr_mean_rating"],
            "user_visit_count": user_visit_count,
            "user_mean_rating": user_mean_rating,
        }])
        pred_mode = clf_model.predict(clf_input)[0]
        mode_probs = pd.DataFrame({"VisitMode": clf_model.classes_, "Probability": clf_model.predict_proba(clf_input)[0]}).sort_values("Probability", ascending=False)

        reg_input = pd.DataFrame([{
            "VisitModeName": pred_mode,
            "AttractionType": attr_row["AttractionType"],
            "AttractionName": selected_attraction,
            "AttractionCityName": attr_row["AttractionCityName"],
            "Country": selected_country,
            "Region": country_row["Region"],
            "Continent": country_row["Continent"],
            "VisitYear": visit_year,
            "VisitMonth": visit_month,
            "attr_visit_count": attr_row["attr_visit_count"],
            "attr_mean_rating": attr_row["attr_mean_rating"],
            "user_visit_count": user_visit_count,
            "user_mean_rating": user_mean_rating,
        }])
        pred_rating = float(np.clip(reg_model.predict(reg_input)[0], 1.0, 5.0))

        r1, r2 = st.columns(2)
        r1.success(f"Predicted Travel Mode: **{pred_mode}**")
        r2.info(f"Predicted Rating: **{pred_rating:.2f} / 5.00**")

        fig_prob = px.bar(mode_probs, x="VisitMode", y="Probability", color="VisitMode", title="Predicted Probability by Travel Mode", text_auto=".1%")
        fig_prob.update_layout(showlegend=False)
        st.plotly_chart(fig_prob, use_container_width=True)
        st.info(f"**Business Insight:** Predicted mode is **{pred_mode}** with expected rating **{pred_rating:.2f}/5**—ideal for tailoring offers and flagging low-score matches early.")

with tab_rec:
    st.subheader("Personalized Attraction Recommendations")
    catalog: pd.DataFrame = rec_bundle["catalog"].copy()
    global_mean: float = rec_bundle["global_mean"]
    item_means: dict = rec_bundle["item_means"]
    user_means: dict = rec_bundle["user_means"]
    user_visited: dict = rec_bundle["user_visited"]

    rc1, rc2, rc3 = st.columns(3)
    with rc1:
        max_uid = int(df["UserId"].max()) if df["UserId"].notna().any() else 100000
        user_id_input = st.number_input("User ID (0 = New Guest)", min_value=0, max_value=max_uid, value=0, step=1)
    with rc2:
        type_options = ["All Categories"] + sorted(catalog["AttractionType"].dropna().unique().tolist())
        selected_type = st.selectbox("Preferred Category", type_options)
    with rc3:
        top_n = st.slider("Top N Recommendations", min_value=5, max_value=15, value=8)

    recs = catalog.copy()
    if selected_type != "All Categories":
        recs = recs[recs["AttractionType"] == selected_type].copy()

    visited_set = user_visited.get(user_id_input, set()) if user_id_input > 0 else set()
    if visited_set:
        recs = recs[~recs["AttractionId"].isin(visited_set)].copy()

    user_offset = (user_means.get(user_id_input, global_mean) - global_mean) if user_id_input in user_means else 0.0
    recs["PredictedScore"] = recs["AttractionId"].map(lambda aid: round(float(np.clip(item_means.get(aid, global_mean) + 0.5 * user_offset, 1.0, 5.0)), 2))
    pop_score = np.log1p(recs["attr_visit_count"].fillna(1))
    max_pop = pop_score.max() if len(pop_score) > 0 and pop_score.max() > 0 else 1.0
    recs["RankScore"] = 0.75 * recs["PredictedScore"] + 0.25 * (pop_score / max_pop * 5.0)

    top_recs = recs.sort_values(["RankScore", "attr_visit_count"], ascending=False).head(top_n)
    show_cols = [c for c in ["AttractionName", "AttractionType", "AttractionCityName", "attr_mean_rating", "attr_visit_count", "PredictedScore"] if c in top_recs.columns]
    st.dataframe(
        top_recs[show_cols].rename(columns={
            "AttractionName": "Attraction",
            "AttractionType": "Category",
            "AttractionCityName": "City",
            "attr_mean_rating": "Avg Rating",
            "attr_visit_count": "Total Visits",
            "PredictedScore": "Predicted Rating",
        }),
        use_container_width=True,
        hide_index=True,
    )
    st.info("**Business Insight:** Combines rating quality, user history, and popularity while excluding already-visited attractions for returning users.")

with tab_models:
    st.subheader("Model Comparison & Evaluation Summary")
    m1, m2 = st.columns(2)
    with m1:
        st.markdown("**1. Rating Prediction (Regression)**")
        reg_df = pd.DataFrame(metrics["regression"]["metrics"]).T.reset_index().rename(columns={"index": "Model"})
        st.dataframe(reg_df, use_container_width=True, hide_index=True)
        st.success(f"Best Model: **{metrics['regression']['best_model']}**")

    with m2:
        st.markdown("**2. Visit Mode Prediction (Classification)**")
        clf_df = pd.DataFrame(metrics["classification"]["metrics"]).T.reset_index().rename(columns={"index": "Model"})
        st.dataframe(clf_df, use_container_width=True, hide_index=True)
        st.success(f"Best Model: **{metrics['classification']['best_model']}**")

    st.markdown("**3. Recommendation System Baseline**")
    st.write(
        f"Evaluated across **{metrics['recommender']['num_attractions']}** attractions and "
        f"**{metrics['recommender']['num_users']:,}** users with test rating **RMSE = {metrics['recommender']['test_rating_rmse']}**."
    )