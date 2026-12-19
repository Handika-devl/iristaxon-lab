"""
IrisTaxon Lab â€” Interactive Scientific Dashboard for Comparative Iris Taxonomy.
Author: Handika (A11.2024.15755) â€” UDINUS Semarang (2026)
"""

from __future__ import annotations

import io
from typing import Dict

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src.data_loader import (
    ALL_FEATURES,
    FEATURE_LABELS,
    RAW_FEATURES,
    SPECIES_COLORS,
    SPECIES_ORDER,
    add_engineered_features,
    deduplicate_dataset,
    get_discrepancy_audit,
    get_overlap_specimens,
    is_in_overlap_zone,
    load_bezdek_iris,
    load_uci_iris,
    parse_uploaded_iris,
)
from src.modeling import (
    ALGO_NAMES,
    compute_validation_curves,
    fit_production_bundle,
    get_decision_tree_rules,
    get_label_encoder,
    run_scenario_1,
    run_scenario_2,
    run_scenario_3_tuning,
    run_scenario_4_evaluation,
)
from src.ui_components import (
    load_css,
    render_callout,
    render_hero_banner,
    render_kpi_card,
    render_section_header,
    render_sidebar_brand,
    render_sidebar_status,
    species_badge_html,
)
from src.visualizations import (
    generate_iris_svg,
    plot_3d_scatter,
    plot_confusion_matrix_plotly,
    plot_correlation_heatmap,
    plot_decision_boundaries_2d,
    plot_decision_tree_dark,
    plot_feature_importance,
    plot_gnb_density_curves,
    plot_latency_comparison,
    plot_overlap_zone_scatter,
    plot_prediction_probabilities,
    plot_roc_curves_plotly,
    plot_scenario_comparison,
    plot_user_specimen_scatter,
    plot_validation_curve,
    plot_violin_box,
)

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="IrisTaxon Lab | Handika",
    page_icon="ðŸª»",
    layout="wide",
    initial_sidebar_state="expanded",
)

load_css("assets/style.css")


# ---------------------------------------------------------------------------
# Cached Data & Modeling Pipelines
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_base_datasets():
    df_uci = load_uci_iris()
    df_bez = load_bezdek_iris()
    df_clean, df_bez_dups = deduplicate_dataset(df_bez)
    _, df_uci_dups = deduplicate_dataset(df_uci)
    df_clean_eng = add_engineered_features(df_clean)
    return df_uci, df_bez, df_clean, df_clean_eng, df_uci_dups, df_bez_dups


@st.cache_data(show_spinner=False)
def get_scenario_1_results():
    return run_scenario_1()


@st.cache_data(show_spinner=False)
def get_scenario_2_results(df_clean: pd.DataFrame):
    return run_scenario_2(df_clean)


@st.cache_resource(show_spinner=False)
def get_tuned_and_eval_results(df_clean: pd.DataFrame, use_engineered: bool = True):
    best_models, tuning_df = run_scenario_3_tuning(df_clean, use_engineered=use_engineered)
    val_curves = compute_validation_curves(df_clean, use_engineered=use_engineered)
    eval_res = run_scenario_4_evaluation(df_clean, best_models, use_engineered=use_engineered)
    return best_models, tuning_df, val_curves, eval_res


@st.cache_resource(show_spinner=False)
def get_production_bundle(df_clean: pd.DataFrame):
    best_models_all, _, _, _ = get_tuned_and_eval_results(df_clean, use_engineered=True)
    return fit_production_bundle(df_clean, best_models_all)


# Load default datasets
df_uci, df_bez, df_clean, df_clean_eng, df_uci_dups, df_bez_dups = get_base_datasets()

# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
render_sidebar_brand(len(df_clean))

PAGES = [
    "ðŸ  Beranda",
    "ðŸ” Audit Dataset & EDA",
    "ðŸ§ª Eksperimen Komparatif",
    "ðŸŒ³ Interpretabilitas & Trade-Off",
    "ðŸª» Live Classifier",
    "ðŸ“¦ Ekspor & Dokumentasi",
]

selected_page = st.sidebar.radio("Navigasi", PAGES, label_visibility="collapsed")

render_sidebar_status("bezdekIris.data", len(df_clean))


# ---------------------------------------------------------------------------
# PAGE 1: BERANDA (EXECUTIVE DASHBOARD)
# ---------------------------------------------------------------------------
if selected_page == "ðŸ  Beranda":
    render_hero_banner()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Total Sampel", "150 â†’ 149 Unik", "1 duplikat alami dihapus", "#10B981")
    with c2:
        render_kpi_card("Dimensi Fitur", "4 Asli + 3 Rekayasa", "Rasio & Luas Morfologi", "#8B5CF6")
    with c3:
        render_kpi_card("Model Dievaluasi", "4 Algoritma", "KNN â€¢ CART â€¢ GNB â€¢ RF", "#06B6D4")
    with c4:
        render_kpi_card("Target Tolok Ukur", "Acc â‰¥ 96.67%", "ROC-AUC (OvR) â‰¥ 0.99", "#F59E0B")

    render_section_header("ðŸ”¬", "Tiga Sorotan Masalah Utama Penelitian")
    h1, h2, h3 = st.columns(3)
    with h1:
        st.markdown(
            """
            <div class="glass-card">
              <div style="color:#10B981;font-weight:700;font-size:0.86rem;margin-bottom:0.4rem;">
                01. Separabilitas Asimetris
              </div>
              <p style="font-size:0.86rem;color:#D1D5DB;line-height:1.55;margin:0;">
                <code>Iris-setosa</code> terpisah secara linear sempurna, sedangkan <code>Iris-versicolor</code>
                dan <code>Iris-virginica</code> memiliki zona tumpang tindih pada panjang petal <strong>4.50â€“5.10 cm</strong>
                dan lebar petal <strong>1.40â€“1.80 cm</strong>.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with h2:
        st.markdown(
            """
            <div class="glass-card">
              <div style="color:#F59E0B;font-weight:700;font-size:0.86rem;margin-bottom:0.4rem;">
                02. Kolinearitas Ekstrem (r = 0.9629)
              </div>
              <p style="font-size:0.86rem;color:#D1D5DB;line-height:1.55;margin:0;">
                <code>petal_length</code> dan <code>petal_width</code> berkorelasi sangat tinggi (<strong>r â‰ˆ 0.9629</strong>).
                Kondisi ini menguji asumsi independensi bersyarat pada <em>Gaussian NaÃ¯ve Bayes</em> serta
                sensitivitas jarak pada <em>KNN</em>.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with h3:
        st.markdown(
            """
            <div class="glass-card">
              <div style="color:#8B5CF6;font-weight:700;font-size:0.86rem;margin-bottom:0.4rem;">
                03. Audit Diskrepansi Data UCI
              </div>
              <p style="font-size:0.86rem;color:#D1D5DB;line-height:1.55;margin:0;">
                File <code>iris.data</code> standar UCI memiliki galat pencatatan pada indeks <strong>34 &amp; 37</strong>
                (identik dengan indeks 9 â†’ 3 duplikat). <code>bezdekIris.data</code> mengoreksi galat ini sehingga
                hanya tersisa 1 duplikat alami (indeks 101 &amp; 142).
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_section_header("ðŸ§­", "Metodologi Penelitian â€” 6 Tahap CRISP-DM")
    st.markdown(
        """
        <div class="crisp-grid">
          <div class="crisp-step">
            <div class="crisp-num">TAHAP 01</div>
            <div class="crisp-title">Business Understanding</div>
            <div class="crisp-desc">Merumuskan tujuan komparasi akurasi, stabilitas, dan interpretabilitas taksonomi Iris.</div>
          </div>
          <div class="crisp-step">
            <div class="crisp-num">TAHAP 02</div>
            <div class="crisp-title">Data Understanding</div>
            <div class="crisp-desc">Audit diskrepansi iris.data vs bezdekIris.data, korelasi Pearson, dan peta overlap zone.</div>
          </div>
          <div class="crisp-step">
            <div class="crisp-num">TAHAP 03</div>
            <div class="crisp-title">Data Preparation</div>
            <div class="crisp-desc">Deduplikasi 150 â†’ 149 sampel, rekayasa 3 fitur morfologi, &amp; StandardScaler dalam Pipeline.</div>
          </div>
          <div class="crisp-step">
            <div class="crisp-num">TAHAP 04</div>
            <div class="crisp-title">Modeling</div>
            <div class="crisp-desc">Pelatihan KNN, Decision Tree, Gaussian NB, &amp; Random Forest via GridSearchCV.</div>
          </div>
          <div class="crisp-step">
            <div class="crisp-num">TAHAP 05</div>
            <div class="crisp-title">Evaluation</div>
            <div class="crisp-desc">10-Fold Stratified CV, Hold-Out 80:20, Confusion Matrix, ROC-AUC OvR, &amp; latensi ms.</div>
          </div>
          <div class="crisp-step">
            <div class="crisp-num">TAHAP 06</div>
            <div class="crisp-title">Deployment</div>
            <div class="crisp-desc">Live Classifier interaktif, prediksi batch CSV, dan ekspor artefak .joblib siap pakai.</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# PAGE 2: AUDIT DATASET & EDA MORFOMETRIK
# ---------------------------------------------------------------------------
elif selected_page == "ðŸ” Audit Dataset & EDA":
    render_section_header("ðŸ”", "Audit Dataset & Eksplorasi Morfometrik")

    with st.expander("ðŸ“¤ Uji File Dataset Kustom (Opsional: iris.data / bezdekIris.data)"):
        uploaded_file = st.file_uploader(
            "Upload file CSV/DATA tanpa atau dengan header (trailing blank lines dibersihkan otomatis):",
            type=["csv", "data", "txt"],
        )
        if uploaded_file is not None:
            try:
                custom_df = parse_uploaded_iris(uploaded_file.getvalue())
                custom_clean, custom_dups = deduplicate_dataset(custom_df)
                st.success(
                    f"File berhasil dimuat: {len(custom_df)} baris valid, "
                    f"{len(custom_clean)} sampel unik, {len(custom_df) - len(custom_clean)} baris duplikat."
                )
                st.dataframe(custom_df.head(10), width="stretch")
            except Exception as exc:
                st.error(f"Gagal mem-parsing file: {exc}")

    tab1, tab2, tab3 = st.tabs([
        "ðŸ“‹ Audit Diskrepansi & Duplikasi",
        "ðŸ“Š Eksplorasi 2D & 3D Interaktif",
        "ðŸŽ¯ Peta Zona Tumpang Tindih",
    ])

    with tab1:
        render_callout(
            "Perbandingan langsung antara <strong>UCI <code>iris.data</code></strong> dan versi terkoreksi "
            "<strong><code>bezdekIris.data</code></strong>. Galat pencatatan pada indeks 34 &amp; 37 di <code>iris.data</code> "
            "menyebabkan duplikasi semu terhadap indeks 9.",
            variant="info",
            title="Ringkasan Audit Integritas Data",
        )
        audit_df = get_discrepancy_audit(df_uci, df_bez)

        def _highlight_audit(row):
            if "Galat" in row["Status"]:
                return [
                    "",
                    "background-color: rgba(245, 158, 11, 0.18); color: #FDE68A;",
                    "background-color: rgba(239, 68, 68, 0.22); color: #FCA5A5;",
                    "background-color: rgba(16, 185, 129, 0.22); color: #6EE7B7;",
                    "",
                ]
            return [""] * len(row)

        st.dataframe(
            audit_df.style.apply(_highlight_audit, axis=1),
            width="stretch",
            hide_index=True,
        )

        col_d1, col_d2 = st.columns(2)
        with col_d1:
            st.markdown(f"**Duplikat pada `iris.data` ({df_uci.duplicated().sum()} baris duplikat / {len(df_uci_dups)} baris terlibat):**")
            st.dataframe(df_uci_dups, width="stretch", hide_index=True)
        with col_d2:
            st.markdown(f"**Duplikat pada `bezdekIris.data` ({df_bez.duplicated().sum()} baris duplikat / {len(df_bez_dups)} baris terlibat):**")
            st.dataframe(df_bez_dups, width="stretch", hide_index=True)

    with tab2:
        c_left, c_right = st.columns([1.25, 1])
        with c_left:
            st.plotly_chart(plot_3d_scatter(df_clean_eng), width="stretch")
        with c_right:
            corr_scope = st.radio(
                "Cakupan Korelasi:",
                ["4 Fitur Asli", "7 Fitur (Asli + Rekayasa)"],
                horizontal=True,
            )
            cols_corr = RAW_FEATURES if corr_scope == "4 Fitur Asli" else ALL_FEATURES
            st.plotly_chart(plot_correlation_heatmap(df_clean_eng, cols_corr), width="stretch")

        selected_feat = st.selectbox(
            "Pilih Fitur untuk Distribusi Violin & Box Plot:",
            ALL_FEATURES,
            format_func=lambda f: FEATURE_LABELS.get(f, f),
        )
        st.plotly_chart(plot_violin_box(df_clean_eng, selected_feat), width="stretch")

    with tab3:
        overlap_df = get_overlap_specimens(df_clean_eng)
        st.plotly_chart(plot_overlap_zone_scatter(df_clean_eng), width="stretch")
        st.markdown(
            f"**Ditemukan {len(overlap_df)} spesimen di Zona Tumpang Tindih** "
            "(`petal_length`: 4.50â€“5.10 cm, `petal_width`: 1.40â€“1.80 cm):"
        )
        st.dataframe(overlap_df, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 3: EKSPERIMEN KOMPARATIF (4 SKENARIO)
# ---------------------------------------------------------------------------
elif selected_page == "ðŸ§ª Eksperimen Komparatif":
    render_section_header("ðŸ§ª", "Eksperimen Komparatif â€” 4 Skenario Pengujian")

    t1, t2, t3, t4 = st.tabs([
        "1ï¸âƒ£ Dampak Dataset",
        "2ï¸âƒ£ Dampak Preprocessing",
        "3ï¸âƒ£ Tuning & Validation Curve",
        "4ï¸âƒ£ Leaderboard, CM & ROC-AUC",
    ])

    with t1:
        with st.spinner("Menjalankan Skenario 1 (10-Fold Stratified CV)..."):
            df_s1 = get_scenario_1_results()
        st.plotly_chart(
            plot_scenario_comparison(
                df_s1,
                x_col="Algoritma",
                group_col="Skenario",
                metric_col="CV Accuracy",
                title="Skenario 1: iris.data (150) vs bezdekIris (150) vs bezdekIris Clean (149)",
            ),
            width="stretch",
        )
        st.dataframe(
            df_s1.style.format(
                {
                    "CV Accuracy": "{:.2%}",
                    "CV Std Dev": "{:.4f}",
                    "Hold-Out Acc": "{:.2%}",
                    "Macro F1-Score": "{:.2%}",
                    "ROC-AUC (OvR)": "{:.4f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    with t2:
        with st.spinner("Menjalankan Skenario 2 (Preprocessing & Feature Engineering)..."):
            df_s2 = get_scenario_2_results(df_clean)
        st.plotly_chart(
            plot_scenario_comparison(
                df_s2,
                x_col="Algoritma",
                group_col="Konfigurasi",
                metric_col="CV Accuracy",
                title="Skenario 2: Raw vs StandardScaler vs +3 Fitur Rekayasa",
            ),
            width="stretch",
        )
        st.dataframe(
            df_s2.style.format(
                {
                    "CV Accuracy": "{:.2%}",
                    "CV Std Dev": "{:.4f}",
                    "Hold-Out Acc": "{:.2%}",
                    "Macro F1-Score": "{:.2%}",
                    "ROC-AUC (OvR)": "{:.4f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

    with t3:
        use_eng_s3 = st.toggle("Sertakan 3 Fitur Rekayasa Morfologi", value=True, key="s3_eng")
        with st.spinner("Menjalankan GridSearchCV & Validation Curves..."):
            best_models, tuning_df, val_curves, eval_res = get_tuned_and_eval_results(df_clean, use_eng_s3)

        st.markdown("#### Hasil Optimasi Hyperparameter (`GridSearchCV` 10-Fold Stratified CV)")
        st.dataframe(
            tuning_df.style.format({"Best CV Accuracy": "{:.2%}"}),
            width="stretch",
            hide_index=True,
        )

        curve_choice = st.selectbox("Pilih Validation Curve Interaktif:", list(val_curves.keys()))
        st.plotly_chart(
            plot_validation_curve(val_curves[curve_choice], f"Validation Curve â€” {curve_choice}"),
            width="stretch",
        )

    with t4:
        use_eng_s4 = st.toggle("Evaluasi pada 7 Fitur (Asli + Rekayasa)", value=True, key="s4_eng")
        with st.spinner("Menghitung Leaderboard, Confusion Matrix, & Kurva ROC-AUC..."):
            _, _, _, eval_res = get_tuned_and_eval_results(df_clean, use_eng_s4)

        lb = eval_res["leaderboard"]
        st.markdown("#### Leaderboard Metrik Lengkap (10-Fold Stratified CV & Hold-Out 80:20)")
        st.dataframe(
            lb.style.format(
                {
                    "CV Accuracy": "{:.2%}",
                    "CV Std Dev": "{:.4f}",
                    "Hold-Out Acc": "{:.2%}",
                    "Macro Precision": "{:.2%}",
                    "Macro Recall": "{:.2%}",
                    "Macro F1-Score": "{:.2%}",
                    "ROC-AUC (OvR)": "{:.4f}",
                    "Train Time (ms)": "{:.2f}",
                    "Inference Time (ms)": "{:.2f}",
                }
            ),
            width="stretch",
            hide_index=True,
        )

        st.markdown("#### Confusion Matrix 3Ã—3 Berdampingan (Out-of-Fold 10-Fold CV)")
        cm_cols = st.columns(4)
        for col, algo in zip(cm_cols, ALGO_NAMES):
            with col:
                st.plotly_chart(
                    plot_confusion_matrix_plotly(eval_res["confusion_matrices"][algo], algo),
                    width="stretch",
                )

        c_roc, c_lat = st.columns(2)
        with c_roc:
            roc_algo = st.selectbox("Algoritma Kurva ROC-AUC (OvR):", ALGO_NAMES)
            st.plotly_chart(
                plot_roc_curves_plotly(eval_res["roc_data"], roc_algo),
                width="stretch",
            )
        with c_lat:
            st.plotly_chart(plot_latency_comparison(lb), width="stretch")


# ---------------------------------------------------------------------------
# PAGE 4: INTERPRETABILITAS & TRADE-OFF (SUB-CPMK 8.2.2)
# ---------------------------------------------------------------------------
elif selected_page == "ðŸŒ³ Interpretabilitas & Trade-Off":
    render_section_header("ðŸŒ³", "Interpretabilitas Model & Analisis Trade-Off (Sub-CPMK 8.2.2)")

    best_models, _, _, _ = get_tuned_and_eval_results(df_clean, use_engineered=True)
    dt_pipe = best_models["Decision Tree"]
    rf_pipe = best_models["Random Forest"]

    st.markdown("#### 1. Struktur Pohon Keputusan (CART) & Aturan Taksonomi IF-THEN")
    fig_dt = plot_decision_tree_dark(dt_pipe, ALL_FEATURES)
    st.pyplot(fig_dt, width="stretch")

    with st.expander("ðŸ“œ Lihat Aturan Taksonomi IF-THEN (Siap Baca Ahli Botani)"):
        rules_text = get_decision_tree_rules(dt_pipe, ALL_FEATURES)
        st.code(rules_text, language="text")

    st.markdown("#### 2. Perbandingan Decision Boundary 2D (`petal_length` vs `petal_width`)")
    fig_db = plot_decision_boundaries_2d(df_clean)
    st.pyplot(fig_db, width="stretch")

    c_imp, c_gnb = st.columns(2)
    with c_imp:
        st.plotly_chart(plot_feature_importance(dt_pipe, rf_pipe, ALL_FEATURES), width="stretch")
    with c_gnb:
        gnb_feat = st.selectbox(
            "Fitur Distribusi Densitas Gaussian NB:",
            ALL_FEATURES,
            index=2,
            format_func=lambda f: FEATURE_LABELS.get(f, f),
        )
        st.plotly_chart(plot_gnb_density_curves(df_clean_eng, gnb_feat), width="stretch")

    st.markdown("#### 3. Matriks Komparasi Trade-Off Algoritma")
    tradeoff_df = pd.DataFrame(
        [
            {
                "Algoritma": "K-Nearest Neighbors (KNN)",
                "Kompleksitas Latih": "O(1) â€” Lazy Learner",
                "Kompleksitas Inferensi": "O(n Â· d)",
                "Sensitivitas Skala": "Sangat Tinggi (Wajib Scaler)",
                "Sensitivitas Kolinearitas": "Sedang (Jarak terdistorsi)",
                "Interpretabilitas": "Grey-Box (Berbasis Tetangga)",
            },
            {
                "Algoritma": "Decision Tree (CART)",
                "Kompleksitas Latih": "O(n Â· d Â· log n)",
                "Kompleksitas Inferensi": "O(depth)",
                "Sensitivitas Skala": "Invarian (Tidak perlu Scaler)",
                "Sensitivitas Kolinearitas": "Rendah (Pilih fitur terbaik)",
                "Interpretabilitas": "White-Box (Aturan IF-THEN jelas)",
            },
            {
                "Algoritma": "Gaussian NaÃ¯ve Bayes",
                "Kompleksitas Latih": "O(n Â· d)",
                "Kompleksitas Inferensi": "O(c Â· d)",
                "Sensitivitas Skala": "Rendah (Distribusi per fitur)",
                "Sensitivitas Kolinearitas": "Tinggi (Asumsi independensi)",
                "Interpretabilitas": "Probabilistik Parametrik (Î¼, Ïƒ)",
            },
            {
                "Algoritma": "Random Forest",
                "Kompleksitas Latih": "O(T Â· n Â· âˆšd Â· log n)",
                "Kompleksitas Inferensi": "O(T Â· depth)",
                "Sensitivitas Skala": "Invarian",
                "Sensitivitas Kolinearitas": "Rendah (Subsampling fitur)",
                "Interpretabilitas": "Black-Box (Feature Importance)",
            },
        ]
    )
    st.dataframe(tradeoff_df, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 5: LIVE CLASSIFIER (SIMULASI PREDIKSI INTERAKTIF)
# ---------------------------------------------------------------------------
elif selected_page == "ðŸª» Live Classifier":
    render_section_header("ðŸª»", "Live Classifier â€” Simulasi Taksonomi Real-Time")

    bundle = get_production_bundle(df_clean)
    le = bundle["label_encoder"]

    tab_single, tab_batch = st.tabs(["ðŸ”¬ Simulasi Spesimen Tunggal", "ðŸ“‚ Prediksi Batch (CSV)"])

    with tab_single:
        # Session state defaults for sliders
        presets = {
            "setosa": (5.0, 3.4, 1.5, 0.2),
            "versicolor": (6.0, 2.8, 4.3, 1.3),
            "virginica": (6.7, 3.1, 5.6, 2.2),
            "ambigu": (6.2, 2.8, 4.8, 1.6),
        }
        if "sl" not in st.session_state:
            st.session_state.sl, st.session_state.sw, st.session_state.pl, st.session_state.pw = presets["ambigu"]

        col_in, col_out = st.columns([1.05, 1.25], gap="large")

        with col_in:
            st.markdown("**Preset Cepat Spesimen:**")
            p1, p2, p3, p4 = st.columns(4)
            if p1.button("ðŸŒ¿ Setosa", width="stretch"):
                st.session_state.sl, st.session_state.sw, st.session_state.pl, st.session_state.pw = presets["setosa"]
            if p2.button("ðŸŒ¼ Versicolor", width="stretch"):
                st.session_state.sl, st.session_state.sw, st.session_state.pl, st.session_state.pw = presets["versicolor"]
            if p3.button("ðŸª» Virginica", width="stretch"):
                st.session_state.sl, st.session_state.sw, st.session_state.pl, st.session_state.pw = presets["virginica"]
            if p4.button("âš ï¸ Zona Ambigu", width="stretch"):
                st.session_state.sl, st.session_state.sw, st.session_state.pl, st.session_state.pw = presets["ambigu"]

            sl = st.slider("Sepal Length (cm)", 4.0, 8.0, step=0.1, key="sl")
            sw = st.slider("Sepal Width (cm)", 1.8, 4.6, step=0.1, key="sw")
            pl = st.slider("Petal Length (cm)", 1.0, 7.2, step=0.1, key="pl")
            pw = st.slider("Petal Width (cm)", 0.1, 2.8, step=0.1, key="pw")

            c_m1, c_m2 = st.columns(2)
            with c_m1:
                model_choice = st.selectbox("Mode Model:", ["Compare All 4 Models"] + ALGO_NAMES)
            with c_m2:
                use_eng_live = st.toggle("Gunakan Fitur Rekayasa", value=True)

            # Build input vector
            sepal_ratio = round(sl / sw, 4)
            petal_ratio = round(pl / pw, 4)
            petal_area = round(pl * pw, 4)

            if use_eng_live:
                X_input = pd.DataFrame(
                    [[sl, sw, pl, pw, sepal_ratio, petal_ratio, petal_area]],
                    columns=ALL_FEATURES,
                )
                active_models = bundle["models_all"]
            else:
                X_input = pd.DataFrame([[sl, sw, pl, pw]], columns=RAW_FEATURES)
                active_models = bundle["models_raw"]

            # Determine primary prediction for SVG accent
            primary_algo = "Random Forest" if model_choice == "Compare All 4 Models" else model_choice
            primary_pipe = active_models[primary_algo]
            primary_pred_idx = int(primary_pipe.predict(X_input)[0])
            primary_species = str(le.inverse_transform([primary_pred_idx])[0])

            st.markdown(generate_iris_svg(sl, sw, pl, pw, primary_species), unsafe_allow_html=True)

        with col_out:
            probs_arr = primary_pipe.predict_proba(X_input)[0]
            probs_dict = {sp: float(probs_arr[i]) for i, sp in enumerate(SPECIES_ORDER)}
            top_conf = max(probs_dict.values()) * 100

            st.markdown(
                f"""
                <div class="glass-card" style="margin-bottom:0.9rem;">
                  <div style="font-size:0.75rem;text-transform:uppercase;letter-spacing:0.08em;color:#9CA3AF;font-weight:700;margin-bottom:0.45rem;">
                    Hasil Klasifikasi ({primary_algo})
                  </div>
                  <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:0.6rem;">
                    <div>{species_badge_html(primary_species)}</div>
                    <div class="mono-font" style="font-size:1.25rem;font-weight:700;color:#F9FAFB;">
                      Confidence: {top_conf:.1f}%
                    </div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if is_in_overlap_zone(pl, pw):
                render_callout(
                    "Spesimen berada di <strong>Zona Tumpang Tindih Versicolorâ€“Virginica</strong> "
                    "(<code>petal_length</code> 4.50â€“5.10 cm &amp; <code>petal_width</code> 1.40â€“1.80 cm). "
                    "Periksa probabilitas kedua kelas atau bandingkan keempat model secara bersamaan.",
                    variant="warning",
                    title="âš ï¸ Peringatan Zona Ambigu Morfologi",
                )

            # 3 Mini-cards engineered features
            e1, e2, e3 = st.columns(3)
            with e1:
                render_kpi_card("Sepal Ratio", f"{sepal_ratio:.2f}", "sepal_length / width", "#10B981")
            with e2:
                render_kpi_card("Petal Ratio", f"{petal_ratio:.2f}", "petal_length / width", "#F59E0B")
            with e3:
                render_kpi_card("Petal Area", f"{petal_area:.2f} cmÂ²", "petal_length Ã— width", "#8B5CF6")

            if model_choice == "Compare All 4 Models":
                comp_rows = []
                for algo in ALGO_NAMES:
                    p_idx = int(active_models[algo].predict(X_input)[0])
                    p_sp = str(le.inverse_transform([p_idx])[0])
                    p_prob = float(np.max(active_models[algo].predict_proba(X_input)[0]))
                    comp_rows.append(
                        {"Algoritma": algo, "Prediksi Spesies": p_sp, "Confidence": f"{p_prob*100:.1f}%"}
                    )
                st.markdown("#### Konsensus 4 Algoritma")
                st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

            st.plotly_chart(plot_prediction_probabilities(probs_dict), width="stretch")
            st.plotly_chart(
                plot_user_specimen_scatter(df_clean_eng, pl, pw, primary_species),
                width="stretch",
            )

    with tab_batch:
        st.markdown("Upload file CSV berisi kolom `sepal_length, sepal_width, petal_length, petal_width` untuk prediksi massal:")
        batch_algo = st.selectbox("Pilih Algoritma Batch:", ALGO_NAMES, index=3, key="batch_algo")
        batch_file = st.file_uploader("Upload CSV Batch", type=["csv"], key="batch_csv")
        if batch_file is not None:
            try:
                bdf = pd.read_csv(batch_file).dropna(how="all").reset_index(drop=True)
                missing_cols = [c for c in RAW_FEATURES if c not in bdf.columns]
                if missing_cols:
                    st.error(f"Kolom wajib tidak ditemukan: {missing_cols}")
                else:
                    bdf_eng = add_engineered_features(bdf)
                    model_b = bundle["models_all"][batch_algo]
                    preds = model_b.predict(bdf_eng[ALL_FEATURES])
                    probs = np.max(model_b.predict_proba(bdf_eng[ALL_FEATURES]), axis=1)
                    bdf_out = bdf.copy()
                    bdf_out["predicted_species"] = le.inverse_transform(preds)
                    bdf_out["confidence"] = np.round(probs * 100, 2)
                    st.success(f"Berhasil memprediksi {len(bdf_out)} spesimen menggunakan {batch_algo}.")
                    st.dataframe(bdf_out, width="stretch")
                    st.download_button(
                        "â¬‡ï¸ Download Hasil Prediksi (CSV)",
                        data=bdf_out.to_csv(index=False).encode("utf-8"),
                        file_name="iris_batch_predictions.csv",
                        mime="text/csv",
                    )
            except Exception as exc:
                st.error(f"Gagal memproses batch CSV: {exc}")


# ---------------------------------------------------------------------------
# PAGE 6: EKSPOR ARTEFAK & DOKUMENTASI
# ---------------------------------------------------------------------------
elif selected_page == "ðŸ“¦ Ekspor & Dokumentasi":
    render_section_header("ðŸ“¦", "Ekspor Artefak Riset & Model Terkalibrasi")

    df_s1 = get_scenario_1_results()
    df_s2 = get_scenario_2_results(df_clean)
    _, _, _, eval_res = get_tuned_and_eval_results(df_clean, use_engineered=True)
    bundle = get_production_bundle(df_clean)

    # Combine experiment summary CSV
    exp_summary = pd.concat(
        [
            df_s1.assign(Tahap="Skenario 1 - Dataset"),
            df_s2.rename(columns={"Konfigurasi": "Skenario"}).assign(Tahap="Skenario 2 - Preprocessing"),
            eval_res["leaderboard"].assign(Skenario="Skenario 4 - Tuned Final", Tahap="Skenario 4 - Final"),
        ],
        ignore_index=True,
    )

    joblib_buf = io.BytesIO()
    joblib.dump(bundle, joblib_buf)
    joblib_buf.seek(0)

    e1, e2, e3 = st.columns(3)
    with e1:
        st.markdown(
            """
            <div class="glass-card">
              <div style="color:#10B981;font-weight:700;font-size:0.95rem;margin-bottom:0.4rem;">
                ðŸ“„ bezdekIris_clean_149.csv
              </div>
              <p style="font-size:0.84rem;color:#9CA3AF;line-height:1.5;">
                Dataset terkoreksi (149 sampel unik bebas duplikasi) lengkap dengan 4 fitur asli dan 3 fitur rekayasa morfologi.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.download_button(
            "â¬‡ï¸ Download Dataset Clean (149)",
            data=df_clean_eng.to_csv(index=False).encode("utf-8"),
            file_name="bezdekIris_clean_149.csv",
            mime="text/csv",
            width="stretch",
        )

    with e2:
        st.markdown(
            """
            <div class="glass-card">
              <div style="color:#F59E0B;font-weight:700;font-size:0.95rem;margin-bottom:0.4rem;">
                ðŸ“Š experiment_summary.csv
              </div>
              <p style="font-size:0.84rem;color:#9CA3AF;line-height:1.5;">
                Rekapitulasi metrik seluruh skenario eksperimen (Accuracy, Precision, Recall, F1, ROC-AUC, &amp; Latensi ms).
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.download_button(
            "â¬‡ï¸ Download Ringkasan Eksperimen",
            data=exp_summary.to_csv(index=False).encode("utf-8"),
            file_name="iristaxon_experiment_summary.csv",
            mime="text/csv",
            width="stretch",
        )

    with e3:
        st.markdown(
            """
            <div class="glass-card">
              <div style="color:#8B5CF6;font-weight:700;font-size:0.95rem;margin-bottom:0.4rem;">
                ðŸ¤– iris_taxonomic_classifier.joblib
              </div>
              <p style="font-size:0.84rem;color:#9CA3AF;line-height:1.5;">
                Bundel model terkalibrasi (KNN, CART, GNB, RF) + StandardScaler Pipeline + LabelEncoder siap produksi.
              </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.download_button(
            "â¬‡ï¸ Download Model (.joblib)",
            data=joblib_buf.getvalue(),
            file_name="iris_taxonomic_classifier.joblib",
            mime="application/octet-stream",
            width="stretch",
        )

    render_section_header("ðŸ“˜", "Dokumentasi Teknis & Reproduksibilitas")
    render_callout(
        "Seluruh eksperimen menggunakan <code>random_state=42</code>, <strong>10-Fold Stratified Cross-Validation</strong>, "
        "dan <code>StandardScaler</code> yang dibungkus di dalam <code>sklearn.pipeline.Pipeline</code> sehingga parameter "
        "rata-rata dan simpangan baku hanya di-fit pada data latih di tiap fold (<strong>Zero Data Leakage</strong>).",
        variant="success",
        title="Jaminan Validitas Metodologi",
    )
