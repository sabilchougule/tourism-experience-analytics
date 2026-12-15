from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Tourism Experience Analytics",
    page_icon="🌍",
    layout="wide",
)

SCRIPT_DIR = Path(__file__).resolve().parent


def resolve_path(candidates: list[Path]) -> Path:
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(f"Could not find any of: {candidates}")


@st.cache_data
def load_dataset() -> pd.DataFrame:
    csv_path = resolve_path([
        SCRIPT_DIR / "outputs" / "cleaned_tourism_master.csv",
        Path(r"D:\Project\Toursim Experience Analysis\data\outputs\cleaned_tourism_master.csv"),
    ])
    df = pd.read_csv(csv_path)
    for col in ["VisitModeName", "AttractionType", "AttractionName", "AttractionCityName", "Country", "Region", "Continent"]:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown").astype(str)
    return df


@st.cache_resource
def load_artifacts():
    art_dir = resolve_path([
        SCRIPT_DIR / "artifacts",
        Path(r"D:\Project\Toursim Experience Analysis\data\artifacts"),
    ])
    reg_model = joblib.load(art_dir / "rating_regressor.joblib")
    clf_model = joblib.load(art_dir / "visit_mode_classifier.joblib")
    rec_bundle = joblib.load(art_dir / "recommender_bundle.joblib")
    metrics = json.loads((art_dir / "model_metrics.json").read_text())
    return reg_model, clf_model, rec_bundle, metrics


df = load_dataset()
reg_model, clf_model, rec_bundle, metrics = load_artifacts()

# Precompute lookup tables for fast, consistent predictions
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

# ==================== TAB 1: EDA & BUSINESS INSIGHTS ====================
with tab_eda:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Visits", f"{len(df):,}")
    c2.metric("Unique Travelers", f"{df['UserId'].nunique():,}")
    c3.metric("Attractions Covered", f"{df['AttractionId'].nunique():,}")
    c4.metric("Average Rating", f"{df['Rating'].mean():.2f} / 5.0")

    st.divider()

    # Chart 1 & Chart 2
    col1, col2 = st.columns(2)
    with col1:
        mode_counts = df["VisitModeName"].value_counts().reset_index()
        mode_counts.columns = ["VisitMode", "Visits"]
        fig_mode = px.bar(
            mode_counts,
            x="VisitMode",
            y="Visits",
            color="VisitMode",
            title="Visits by Travel Mode",
            text_auto=True,
        )
        fig_mode.update_layout(showlegend=False)
        st.plotly_chart(fig_mode, use_container_width=True)
        top_mode = mode_counts.iloc[0]
        top_mode_share = top_mode["Visits"] / len(df) * 100
        st.info(
            f"**Business Insight:** **{top_mode['VisitMode']}** is the largest segment ({top_mode_share:.1f}% of visits), "
            f"followed by **Family** and **Friends**. Marketing teams should prioritize duo/group packages and bundled passes, "
            f"while **Business** travel (<2%) offers untapped upside via corporate tie-ups."
        )

    with col2:
        type_counts = df["AttractionType"].value_counts().head(8).reset_index()
        type_counts.columns = ["AttractionType", "Visits"]
        fig_type = px.bar(
            type_counts.sort_values("Visits"),
            x="Visits",
            y="AttractionType",
            orientation="h",
            title="Top 8 Attraction Categories",
            text_auto=True,
        )
        st.plotly_chart(fig_type, use_container_width=True)
        top_cat = type_counts.iloc[0]["AttractionType"]
        st.info(
            f"**Business Insight:** **{top_cat}** and **Beaches** drive the highest footfall. "
            f"Tour operators can anchor multi-day itineraries around these flagship categories and cross-sell nearby lower-traffic cultural sites."
        )

    st.divider()

    # Chart 3 & Chart 4
    col3, col4 = st.columns(2)
    with col3:
        top_attr = (
            df.groupby("AttractionName", as_index=False)
            .agg(Visits=("Rating", "count"), AvgRating=("Rating", "mean"))
            .sort_values("Visits", ascending=False)
            .head(8)
        )
        fig_attr = px.bar(
            top_attr.sort_values("Visits"),
            x="Visits",
            y="AttractionName",
            color="AvgRating",
            orientation="h",
            title="Top 8 Most Visited Attractions (with Avg Rating)",
            color_continuous_scale="Tealgrn",
        )
        st.plotly_chart(fig_attr, use_container_width=True)
        best_attr = top_attr.iloc[0]
        st.info(
            f"**Business Insight:** **{best_attr['AttractionName']}** leads with {best_attr['Visits']:,} visits "
            f"(avg rating {best_attr['AvgRating']:.2f}/5). High volume paired with ratings above 4.0 signals strong product-market fit—ideal for dynamic pricing and skip-the-line upgrades."
        )

    with col4:
        top_countries = df["Country"].value_counts().head(8).reset_index()
        top_countries.columns = ["Country", "Visits"]
        fig_country = px.bar(
            top_countries.sort_values("Visits"),
            x="Visits",
            y="Country",
            orientation="h",
            title="Top 8 Tourist Source Countries",
            text_auto=True,
        )
        st.plotly_chart(fig_country, use_container_width=True)
        top_country = top_countries.iloc[0]["Country"]
        st.info(
            f"**Business Insight:** **{top_country}**, the **United Kingdom**, and the **United States** generate the largest inbound demand. "
            f"Ad budgets, localized landing pages, and seasonal flight-plus-activity deals should target these core markets first."
        )

    st.divider()

    # Chart 5: Monthly Seasonality
    if "VisitMonth" in df.columns:
        monthly = (
            df.dropna(subset=["VisitMonth"])
            .groupby("VisitMonth", as_index=False)
            .agg(Visits=("Rating", "count"), AvgRating=("Rating", "mean"))
            .sort_values("VisitMonth")
        )
        fig_month = px.line(
            monthly,
            x="VisitMonth",
            y="Visits",
            markers=True,
            title="Monthly Seasonality of Tourist Visits",
        )
        st.plotly_chart(fig_month, use_container_width=True)
        peak_month = int(monthly.loc[monthly["Visits"].idxmax(), "VisitMonth"])
        low_month = int(monthly.loc[monthly["Visits"].idxmin(), "VisitMonth"])
        st.info(
            f"**Business Insight:** Travel demand peaks in **Month {peak_month}** and dips in **Month {low_month}**. "
            f"Agencies should maximize margins during peak months and run early-bird discounts or off-peak bundles around Month {low_month} to smooth capacity."
        )

# ==================== TAB 2: PREDICT VISIT MODE & RATING ====================
with tab_predict:
    st.subheader("Predict Traveler Segment & Expected Satisfaction")
    p1, p2, p3 = st.columns(3)

    countries_sorted = sorted(country_lookup["Country"].unique().tolist())
    default_country_idx = countries_sorted.index("Australia") if "Australia" in countries_sorted else 0

    with p1:
        selected_country = st.selectbox("Traveler Country", countries_sorted, index=default_country_idx)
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
        mode_probs = pd.DataFrame({
            "VisitMode": clf_model.classes_,
            "Probability": clf_model.predict_proba(clf_input)[0],
        }).sort_values("Probability", ascending=False)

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

        fig_prob = px.bar(
            mode_probs,
            x="VisitMode",
            y="Probability",
            color="VisitMode",
            title="Predicted Probability by Travel Mode",
            text_auto=".1%",
        )
        fig_prob.update_layout(showlegend=False)
        st.plotly_chart(fig_prob, use_container_width=True)
        st.info(
            f"**Business Insight:** The traveler is most likely visiting as **{pred_mode}** with an expected satisfaction score of **{pred_rating:.2f}/5**. "
            f"Platforms can immediately tailor add-ons (e.g., {pred_mode.lower()}-oriented guides or meal deals) and flag low-predicted ratings (<3.5) for expectation management."
        )

# ==================== TAB 3: ATTRACTION RECOMMENDER ====================
with tab_rec:
    st.subheader("Personalized Attraction Recommendations")
    catalog: pd.DataFrame = rec_bundle["catalog"].copy()
    global_mean: float = rec_bundle["global_mean"]
    item_means: dict = rec_bundle["item_means"]
    user_means: dict = rec_bundle["user_means"]
    user_visited: dict = rec_bundle["user_visited"]

    rc1, rc2, rc3 = st.columns(3)
    with rc1:
        user_id_input = st.number_input(
            "User ID (0 = New Guest)",
            min_value=0,
            max_value=int(df["UserId"].max()),
            value=0,
            step=1,
        )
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
    recs["PredictedScore"] = recs["AttractionId"].map(
        lambda aid: round(float(np.clip(item_means.get(aid, global_mean) + 0.5 * user_offset, 1.0, 5.0)), 2)
    )
    pop_score = np.log1p(recs["attr_visit_count"].fillna(1))
    recs["RankScore"] = 0.75 * recs["PredictedScore"] + 0.25 * (pop_score / pop_score.max() * 5.0)

    top_recs = recs.sort_values(["RankScore", "attr_visit_count"], ascending=False).head(top_n)
    show_cols = [
        c for c in ["AttractionName", "AttractionType", "AttractionCityName", "attr_mean_rating", "attr_visit_count", "PredictedScore"]
        if c in top_recs.columns
    ]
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
    st.info(
        "**Business Insight:** Combining user rating bias with proven attraction popularity prevents cold-start failures for new guests (`User ID = 0`) "
        "while filtering out already-visited places for returning travelers to boost repeat bookings."
    )

# ==================== TAB 4: MODEL PERFORMANCE ====================
with tab_models:
    st.subheader("Model Comparison & Evaluation Summary")
    m1, m2 = st.columns(2)
    with m1:
        st.markdown("**1. Rating Prediction (Regression)**")
        reg_df = pd.DataFrame(metrics["regression"]["metrics"]).T.reset_index().rename(columns={"index": "Model"})
        st.dataframe(reg_df, use_container_width=True, hide_index=True)
        st.success(f"Best Model: **{metrics['regression']['best_model']}** (R² = 0.7488, RMSE = 0.4864)")

    with m2:
        st.markdown("**2. Visit Mode Prediction (Classification)**")
        clf_df = pd.DataFrame(metrics["classification"]["metrics"]).T.reset_index().rename(columns={"index": "Model"})
        st.dataframe(clf_df, use_container_width=True, hide_index=True)
        st.success(f"Best Model: **{metrics['classification']['best_model']}** (Accuracy = 50.25% across 5 classes)")

    st.markdown("**3. Recommendation System Baseline**")
    st.write(f"Evaluated across **{metrics['recommender']['num_attractions']}** attractions and **{metrics['recommender']['num_users']:,}** users with test rating **RMSE = {metrics['recommender']['test_rating_rmse']}**.")