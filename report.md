# Tourism Experience Analytics: Classification, Prediction, and Recommendation System

## 1. Project Overview
This project analyzes historical tourism visits, user demographics, and attraction metadata to improve travel platform personalization and decision-making[cite: 3]. It delivers three core machine learning capabilities alongside an interactive Streamlit application:
1. **Regression:** Predicting user satisfaction ratings (1–5 scale) for tourist attractions[cite: 3].
2. **Classification:** Predicting traveler visit mode (`Couples`, `Family`, `Friends`, `Solo`, `Business`)[cite: 3].
3. **Recommendation System:** Suggesting ranked, unvisited attractions tailored to user preferences and popularity[cite: 3].

---

## 2. Data Preparation & Cleaning
Ten relational Excel tables (`Transaction`, `User`, `City`, `Country`, `Region`, `Continent`, `Item`, `Updated_Item`, `Type`, and `Mode`) were audited, cleaned, and consolidated into a master dataset (`cleaned_tourism_master.csv`)[cite: 1, 2, 3]:
* **Attraction Catalog Reconciliation:** Merged `Item.xlsx` (30 rows) with `Updated_Item.xlsx` (1,698 rows) on `AttractionId`, prioritizing updated attraction attributes while preserving legacy entries[cite: 1, 2, 3].
* **Relational Joins:** Linked 52,930 visit transactions to user geography (`City` $\rightarrow$ `Country` $\rightarrow$ `Region` $\rightarrow$ `Continent`), attraction metadata (`AttractionType`, `AttractionCityName`), and `VisitModeName`[cite: 3].
* **Validation & Feature Engineering:** Standardized ID data types, validated `Rating` bounds (1.0–5.0) and `VisitMonth` (1–12), imputed minor missing city labels (8 records), and engineered user-level and attraction-level historical statistics (`attr_visit_count`, `attr_mean_rating`, `user_visit_count`, `user_mean_rating`)[cite: 3].

---

## 3. Exploratory Data Analysis & Key Insights
* **Dataset Scale:** 52,930 valid visits across 33,530 unique travelers with an overall average rating of **4.16 / 5.0**.
* **Dominant Travel Segments:** **Couples** represent the largest segment (21,620 visits; ~40.8%), followed by **Family** (15,217; ~28.7%), **Friends** (10,945; ~20.7%), **Solo** (4,525; ~8.5%), and **Business** (623; ~1.2%).
* **Top Attraction Categories:** **Nature & Wildlife Areas** (13,251 visits) and **Beaches** (10,917 visits) generate the highest footfall, followed by **Religious Sites** (6,711) and **Water Parks** (6,429).
* **Flagship Attractions:** *Sacred Monkey Forest Sanctuary* (13,198 visits), *Waterbom Bali* (6,429), and *Tegalalang Rice Terrace* (5,815) anchor platform demand.
* **Top Source Markets:** **Australia** (13,322 visits), the **United Kingdom** (6,722), and the **United States** (6,261) drive the largest share of inbound tourism.

---

## 4. Model Comparison & Evaluation

### A. Rating Prediction (Regression)
| Model | MAE | RMSE | $R^2$ |
| :--- | :---: | :---: | :---: |
| Ridge Regression | 0.2812 | 0.4963 | 0.7384 |
| Random Forest Regressor | 0.2593 | 0.4974 | 0.7373 |
| **HistGradientBoosting Regressor (Selected)** | **0.2595** | **0.4864** | **0.7488** |

### B. Visit Mode Prediction (Classification)
| Model | Accuracy | Precision (Weighted) | Recall (Weighted) | F1-Score (Weighted) |
| :--- | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.3285 | 0.4227 | 0.3285 | 0.3573 |
| Random Forest Classifier | 0.4067 | 0.4585 | 0.4067 | 0.4193 |
| **HistGradientBoosting Classifier (Selected)** | **0.5025** | **0.4999** | **0.5025** | **0.4572** |

### C. Personalized Attraction Recommender
* Combines item-level quality ratings, user rating bias, and popularity weighting while filtering out already-visited attractions for returning users.
* Achieved a held-out test rating **RMSE of 0.9114** across the attraction catalog and handles cold-start guest users cleanly.

---

## 5. Actionable Business Recommendations
1. **Segment-Specific Bundling:** Because **Couples** and **Family** travelers account for nearly 70% of visits, prioritize duo passes, family activity bundles, and tailored add-ons at checkout[cite: 3].
2. **Targeted Geographic Campaigns:** Focus paid acquisition and localized landing pages on top source markets (**Australia**, **UK**, **USA**), while offering off-peak promotional bundles during slower travel months[cite: 3].
3. **Proactive Experience Management:** Use predicted ratings below 3.5 to set accurate traveler expectations beforehand and prioritize service improvements at underperforming sites[cite: 3].
4. **Cross-Selling