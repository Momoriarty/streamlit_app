import os
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

st.set_page_config(
    page_title="Prediksi Rating Aplikasi Play Store",
    page_icon="📱",
    layout="wide"
)

# =============================================================
# LOAD DATA, PREPROCESSING & TRAINING (CACHED)
# =============================================================
@st.cache_resource
def load_and_train():
    csv_path = os.path.join(os.path.dirname(__file__), "googleplaystore.csv")
    df = pd.read_csv(csv_path)

    # 1. Data Cleaning (identik dengan UAS_ML_Arifin.ipynb)
    df_clean = df[df["Rating"] <= 5].copy()
    df_clean = df_clean.drop_duplicates().copy()
    df_clean = df_clean.dropna(subset=["Type", "Content Rating"]).copy()

    df_clean["Reviews"] = df_clean["Reviews"].astype(int)
    df_clean["Installs"] = df_clean["Installs"].str.replace("[+,]", "", regex=True).astype(int)
    df_clean["Price"] = df_clean["Price"].str.replace("$", "", regex=False).astype(float)

    def convert_size(val):
        if val == "Varies with device":
            return np.nan
        elif isinstance(val, str) and val.endswith("M"):
            return float(val[:-1])
        elif isinstance(val, str) and val.endswith("k"):
            return float(val[:-1]) / 1024.0
        return np.nan

    df_clean["Size_MB"] = df_clean["Size"].apply(convert_size)
    df_clean["Size_MB"] = df_clean["Size_MB"].fillna(
        df_clean.groupby("Category")["Size_MB"].transform("median")
    )
    df_clean["Size_MB"] = df_clean["Size_MB"].fillna(df_clean["Size_MB"].median())

    # 2. Feature Engineering & Transformation
    df_clean["Rating_Class"] = (df_clean["Rating"] >= 4.2).astype(int)
    df_clean["Reviews_Log"] = np.log1p(df_clean["Reviews"])
    df_clean["Installs_Log"] = np.log1p(df_clean["Installs"])
    df_clean["Type_Encoded"] = df_clean["Type"].map({"Free": 0, "Paid": 1})

    categories = sorted(df_clean["Category"].unique().tolist())
    content_ratings = sorted(df_clean["Content Rating"].unique().tolist())

    fitur_model = [
        "Category", "Content Rating", "Size_MB",
        "Reviews_Log", "Installs_Log", "Type_Encoded", "Price", "Rating_Class"
    ]
    df_prep = df_clean[fitur_model].copy()
    df_final = pd.get_dummies(
        df_prep, columns=["Category", "Content Rating"], drop_first=True, dtype=int
    )

    num_cols = ["Size_MB", "Reviews_Log", "Installs_Log", "Price"]
    scaler = StandardScaler()
    df_final[num_cols] = scaler.fit_transform(df_final[num_cols])

    X = df_final.drop("Rating_Class", axis=1)
    y = df_final["Rating_Class"]
    feature_columns = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=100, class_weight="balanced", random_state=42
        ),
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced", random_state=42
        ),
    }

    metrics_rows = []
    for name, mdl in models.items():
        mdl.fit(X_train, y_train)
        y_pred = mdl.predict(X_test)
        metrics_rows.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "Precision (Macro)": round(precision_score(y_test, y_pred, average="macro"), 4),
            "Recall (Macro)": round(recall_score(y_test, y_pred, average="macro"), 4),
            "F1-Score (Macro)": round(f1_score(y_test, y_pred, average="macro"), 4),
        })

    df_metrics = pd.DataFrame(metrics_rows).sort_values("F1-Score (Macro)", ascending=False)
    rf_fi = pd.Series(
        models["Random Forest"].feature_importances_, index=feature_columns
    ).sort_values(ascending=False).head(10)

    return models, scaler, num_cols, feature_columns, categories, content_ratings, df_metrics, rf_fi

with st.spinner("Memuat dataset & melatih model Machine Learning..."):
    models, scaler, num_cols, feature_columns, categories, content_ratings, df_metrics, rf_fi = load_and_train()

# =============================================================
# HEADER UI
# =============================================================
st.title("📱 Prediksi Kelas Rating Aplikasi Google Play Store")
st.caption(
    "UAS Pembelajaran Mesin — **Arifin (2455301030)** | 3 TI E | Politeknik Caltex Riau"
)
st.markdown(
    "Aplikasi ini memprediksi apakah suatu aplikasi Android berpotensi meraih "
    "**Rating Unggul (≥ 4,2)** atau **Rating Standar (< 4,2)** berdasarkan karakteristik teknisnya."
)

tab1, tab2 = st.tabs(["🔮 Simulasi Prediksi", "📊 Evaluasi Model & Feature Importance"])

# =============================================================
# TAB 1: SIMULASI PREDIKSI
# =============================================================
with tab1:
    st.subheader("Masukkan Karakteristik Aplikasi")

    col1, col2 = st.columns(2)
    with col1:
        selected_model = st.selectbox(
            "Pilih Algoritma Model",
            ["Random Forest", "Logistic Regression", "Decision Tree"],
            index=0
        )
        category = st.selectbox(
            "Kategori Aplikasi (Category)",
            categories,
            index=categories.index("GAME") if "GAME" in categories else 0
        )
        content_rating = st.selectbox(
            "Batasan Usia (Content Rating)",
            content_ratings,
            index=content_ratings.index("Everyone") if "Everyone" in content_ratings else 0
        )
        app_type = st.radio("Jenis Aplikasi (Type)", ["Free", "Paid"], horizontal=True)

    with col2:
        size_mb = st.number_input("Ukuran Aplikasi (MB)", min_value=0.1, max_value=500.0, value=25.0, step=1.0)
        reviews = st.number_input("Jumlah Ulasan (Reviews)", min_value=0, max_value=100_000_000, value=50000, step=1000)
        install_options = [100, 1_000, 10_000, 50_000, 100_000, 500_000, 1_000_000, 5_000_000, 10_000_000, 50_000_000, 100_000_000]
        installs = st.select_slider(
            "Estimasi Jumlah Unduhan (Installs)",
            options=install_options,
            value=1_000_000,
            format_func=lambda v: f"{v:,}+"
        )
        if app_type == "Paid":
            price = st.number_input("Harga Aplikasi (USD $)", min_value=0.99, max_value=400.0, value=2.99, step=0.5)
        else:
            price = 0.0
            st.info("Harga otomatis **$0.00** untuk aplikasi gratis (Free).")

    st.divider()

    if st.button("🚀 Prediksi Kelas Rating", type="primary", use_container_width=True):
        # Bangun 1 baris fitur sesuai feature_columns
        row_dict = {col: 0 for col in feature_columns}
        row_dict["Size_MB"] = float(size_mb)
        row_dict["Reviews_Log"] = float(np.log1p(reviews))
        row_dict["Installs_Log"] = float(np.log1p(installs))
        row_dict["Type_Encoded"] = 1 if app_type == "Paid" else 0
        row_dict["Price"] = float(price)

        cat_col = f"Category_{category}"
        if cat_col in row_dict:
            row_dict[cat_col] = 1
        cr_col = f"Content Rating_{content_rating}"
        if cr_col in row_dict:
            row_dict[cr_col] = 1

        input_df = pd.DataFrame([row_dict])[feature_columns]
        input_df[num_cols] = scaler.transform(input_df[num_cols])

        model = models[selected_model]
        pred = int(model.predict(input_df)[0])
        proba = model.predict_proba(input_df)[0]
        prob_standar = proba[0] * 100
        prob_unggul = proba[1] * 100

        st.subheader("Hasil Prediksi")
        if pred == 1:
            st.success(f"### ⭐ RATING UNGGUL (≥ 4,2) — Model: {selected_model}")
        else:
            st.warning(f"### 📉 RATING STANDAR (< 4,2) — Model: {selected_model}")

        m1, m2 = st.columns(2)
        m1.metric("Probabilitas Rating Unggul (1)", f"{prob_unggul:.1f}%")
        m2.metric("Probabilitas Rating Standar (0)", f"{prob_standar:.1f}%")

        prob_df = pd.DataFrame({
            "Kelas": ["Rating Unggul (≥ 4,2)", "Rating Standar (< 4,2)"],
            "Probabilitas (%)": [prob_unggul, prob_standar]
        }).set_index("Kelas")
        st.bar_chart(prob_df)

# =============================================================
# TAB 2: EVALUASI MODEL & FEATURE IMPORTANCE
# =============================================================
with tab2:
    st.subheader("Perbandingan Performa 3 Algoritma (Test Set: 1.779 Data)")
    st.dataframe(df_metrics, use_container_width=True, hide_index=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Dataset Bersih", "8.892 baris")
    c2.metric("Accuracy Tertinggi (RF)", "69,20%")
    c3.metric("F1-Score Macro Terbaik (LR)", "0,6593")

    st.subheader("Top 10 Fitur Paling Berpengaruh (Random Forest)")
    st.bar_chart(rf_fi)
    st.caption(
        "Tiga fitur numerik paling dominan adalah Reviews_Log (~0,41), Size_MB (~0,27), "
        "dan Installs_Log (~0,12)."
    )
