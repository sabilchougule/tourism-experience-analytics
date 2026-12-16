# Tourism Experience Analytics: Classification, Prediction, and Recommendation System

**Live Streamlit App:** [https://tourismexperience.streamlit.app/](https://tourismexperience.streamlit.app/)

An end-to-end tourism analytics and machine learning application built in Python and Streamlit. It cleans and reconciles ten relational Excel tables, explores traveler and attraction patterns, trains models for rating regression, visit-mode classification, and attraction recommendations, and presents interactive insights and predictions in a clean web interface[cite: 1, 2, 3].

---

## Project Objectives
* **Rating Regression:** Predict the rating (1–5 scale) a traveler is likely to give an attraction based on demographics, visit timing, attraction features, and historical averages[cite: 3].
* **Visit Mode Classification:** Predict how a traveler is visiting (`Couples`, `Family`, `Friends`, `Solo`, or `Business`) using `HistGradientBoostingClassifier`[cite: 3].
* **Attraction Recommendations:** Suggest relevant, unvisited attractions tailored to user preferences, rating history, and attraction popularity, while supporting cold-start guest users[cite: 3].
* **Interactive Streamlit Dashboard:** Provide clear EDA charts with business insights, live prediction and recommendation tools, and model evaluation comparisons[cite: 3].

---

## Dataset & Data Preparation
The project works across ten Excel sheets from the tourism archives:
* `Transaction.xlsx` (52,930 visit records)[cite: 2]
* `User.xlsx` (33,530 traveler records)[cite: 2]
* `Item.xlsx` (30 attraction rows) and `Updated_Item.xlsx` (1,698 attraction rows)[cite: 1, 2]
* Lookup tables: `City.xlsx`, `Country.xlsx`, `Region.xlsx`, `Continent.xlsx`, `Type.xlsx`, and `Mode.xlsx`[cite: 2]

Key preparation steps in `01_prep_and_eda.py`:
* Reconciled `Item.xlsx` and `Updated_Item.xlsx` on `AttractionId` so updated catalog records take priority while preserving existing entries[cite: 1, 2, 3].
* Joined user geography, attraction categories, attraction city names, and visit mode labels into a cleaned master table (`52,930` rows × `25` columns)[cite: 3].
* Validated rating bounds (`1.0` to `5.0`) and visit months (`1` to `12`), and engineered attraction and user historical statistics[cite: 3].

---

## Key Highlights & Model Summary
* **Overall Satisfaction:** Average rating is **4.16 / 5.0** across **52,930** visits and **33,530** unique travelers.
* **Dominant Segments & Markets:** **Couples** (~40.8%), **Family** (~28.7%), and **Friends** (~20.7%) lead travel modes; **Nature & Wildlife Areas** and **Beaches** lead categories; **Australia**, the **United Kingdom**, and the **United States** lead inbound traffic.
* **Regression (`HistGradientBoostingRegressor`):** Achieved **MAE = 0.2595**, **RMSE = 0.4864**, and **$R^2 = 0.7488$**.
* **Classification (`HistGradientBoostingClassifier`):** Achieved **Accuracy = 0.5025**, **Precision = 0.4999**, **Recall = 0.5025**, and **Weighted F1 = 0.4572**.
* **Recommender:** Combines item average ratings, user rating bias, and log-scaled visit popularity with already-visited filtering, achieving a test rating **RMSE of 0.9114**.

---

## Run Locally
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python 01_prep_and_eda.py
python 02_models.py
streamlit run app.py
