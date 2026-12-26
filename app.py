from pathlib import Path
import json
import statistics

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from predict import predict_image, load_checkpoint_metadata


# ============================================================
# KONFIGURASI APLIKASI
# ============================================================
st.set_page_config(
    page_title="Coral Bleaching AI Research Dashboard",
    page_icon="🪸",
    layout="wide",
)

ROOT = Path(__file__).parent
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

SCENARIO_ORDER = ["S1_ORIGINAL", "S2_AUGMENT", "S3_CLAHE_AUG"]
LOSS_ORDER = ["CE", "Focal"]
SEED_ORDER = [42, 123, 2026]

SCENARIO_LABELS = {
    "S1_ORIGINAL": "S1 - Original",
    "S2_AUGMENT": "S2 - Augmentation",
    "S3_CLAHE_AUG": "S3 - CLAHE + Augmentation",
}
LOSS_LABELS = {"CE": "Cross-Entropy", "Focal": "Focal Loss"}

METRICS = {
    "Test Macro-F1": "test_macro_f1",
    "Test Accuracy": "test_accuracy",
    "Macro-Precision": "test_macro_precision",
    "Macro-Recall": "test_macro_recall",
    "AUC": "test_auc",
    "Recall CORAL_BL": "CORAL_BL_recall",
    "F1 CORAL_BL": "CORAL_BL_f1",
    "Test Loss": "test_loss",
}


# ============================================================
# GAYA TAMPILAN
# ============================================================
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #071c2c, #0c3042 55%, #124b59);
        color: #f4fbff;
    }
    [data-testid="stSidebar"] {
        background: #061827;
    }
    [data-testid="stMetric"] {
        background: rgba(255,255,255,.08);
        border: 1px solid rgba(255,255,255,.10);
        padding: 14px;
        border-radius: 12px;
    }
    h1, h2, h3, h4, p, label, [data-testid="stMarkdownContainer"] {
        color: #f4fbff;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# MEMBACA 18 FILE JSON HASIL CODE OCEAN
# ============================================================
@st.cache_data
def load_experiment_results():
    if not RESULTS_DIR.exists():
        return pd.DataFrame(), []

    files = sorted(RESULTS_DIR.glob("*.json"))
    records = []
    errors = []

    for file_path in files:
        try:
            with file_path.open("r", encoding="utf-8") as f:
                item = json.load(f)

            required = [
                "scenario", "loss", "seed", "test_accuracy",
                "test_macro_f1", "test_macro_precision",
                "test_macro_recall", "test_auc", "confusion_matrix",
            ]
            missing = [key for key in required if key not in item]
            if missing:
                errors.append(f"{file_path.name}: field tidak ditemukan: {', '.join(missing)}")
                continue

            item["file_name"] = file_path.name
            records.append(item)

        except Exception as exc:
            errors.append(f"{file_path.name}: {exc}")

    df = pd.DataFrame(records)
    if not df.empty:
        df["seed"] = pd.to_numeric(df["seed"], errors="coerce")
        df["scenario"] = df["scenario"].astype(str)
        df["loss"] = df["loss"].astype(str)
        df = df.sort_values(["scenario", "loss", "seed"]).reset_index(drop=True)

    return df, errors


results_df, load_errors = load_experiment_results()

st.sidebar.title("🪸 Coral Bleaching AI")
st.sidebar.caption("Research & Experimental Analysis")
page = st.sidebar.radio(
    "Navigasi",
    [
        "Research Overview",
        "Dataset Exploration",
        "Image Prediction",
        "Model Comparison",
        "Experiment Analysis",
        "Confusion Matrix",
        "About Research",
    ],
)

st.title("Coral Bleaching Research & AI Dashboard")
st.caption(
    "Penerapan Focal Loss dan Cross-Entropy Loss pada Klasifikasi Citra "
    "Pemutihan Terumbu Karang Berbasis ResNet-50"
)

if load_errors:
    with st.expander("Peringatan pembacaan file hasil"):
        for error in load_errors:
            st.warning(error)

if results_df.empty:
    st.error(
        "Belum ada hasil JSON yang berhasil dibaca. Pastikan 18 file JSON "
        "berada langsung di folder 'results' yang sejajar dengan app.py."
    )
    st.code(
        "coral-bleaching-streamlit-v2/\n"
        "├── app.py\n"
        "├── predict.py\n"
        "├── models/\n"
        "└── results/\n"
        "    ├── S1_ORIGINAL_CE_seed42.json\n"
        "    └── ... (18 file JSON)"
    )
    st.stop()

# Konversi metrik proporsi (0-1) menjadi persen untuk tampilan.
PERCENT_COLUMNS = [
    "best_val_macro_f1", "test_accuracy", "test_macro_f1",
    "test_macro_precision", "test_macro_recall", "test_auc",
    "CORAL_precision", "CORAL_recall", "CORAL_f1",
    "CORAL_BL_precision", "CORAL_BL_recall", "CORAL_BL_f1",
]
for col in PERCENT_COLUMNS:
    if col in results_df.columns:
        results_df[col] = pd.to_numeric(results_df[col], errors="coerce")

# Enam konfigurasi: 3 skenario x 2 fungsi loss.
grouped = (
    results_df.groupby(["scenario", "loss"], dropna=False)
    .agg(
        jumlah_seed=("seed", "nunique"),
        test_accuracy_mean=("test_accuracy", "mean"),
        test_accuracy_std=("test_accuracy", "std"),
        test_macro_f1_mean=("test_macro_f1", "mean"),
        test_macro_f1_std=("test_macro_f1", "std"),
        macro_precision_mean=("test_macro_precision", "mean"),
        macro_precision_std=("test_macro_precision", "std"),
        macro_recall_mean=("test_macro_recall", "mean"),
        macro_recall_std=("test_macro_recall", "std"),
        auc_mean=("test_auc", "mean"),
        auc_std=("test_auc", "std"),
        coral_bl_recall_mean=("CORAL_BL_recall", "mean"),
        coral_bl_recall_std=("CORAL_BL_recall", "std"),
        coral_bl_f1_mean=("CORAL_BL_f1", "mean"),
        coral_bl_f1_std=("CORAL_BL_f1", "std"),
        val_macro_f1_mean=("best_val_macro_f1", "mean"),
        duration_mean=("duration_min", "mean"),
    )
    .reset_index()
)

# Susun sesuai rancangan penelitian.
scenario_rank = {name: i for i, name in enumerate(SCENARIO_ORDER)}
loss_rank = {name: i for i, name in enumerate(LOSS_ORDER)}
grouped["_scenario_order"] = grouped["scenario"].map(scenario_rank).fillna(99)
grouped["_loss_order"] = grouped["loss"].map(loss_rank).fillna(99)
grouped = grouped.sort_values(["_scenario_order", "_loss_order"]).drop(
    columns=["_scenario_order", "_loss_order"]
)

best_row = grouped.sort_values("test_macro_f1_mean", ascending=False).iloc[0]
best_scenario = best_row["scenario"]
best_loss = best_row["loss"]

# Header ringkas di sidebar.
st.sidebar.divider()
st.sidebar.metric("File hasil terbaca", f"{len(results_df)} / 18")
st.sidebar.caption("Hasil dihitung dari file JSON pada folder results/.")


# ============================================================
# HALAMAN 1: RINGKASAN PENELITIAN
# ============================================================
if page == "Research Overview":
    st.subheader("Ringkasan penelitian")

    total_images = 10419
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total citra", f"{total_images:,}".replace(",", "."))
    col2.metric("Kelas target", "2")
    col3.metric("Konfigurasi", "6")
    col4.metric("Eksperimen tersedia", f"{len(results_df)} / 18")

    st.markdown("### Desain penelitian")
    st.write(
        "Penelitian mengklasifikasikan citra karang keras sehat (CORAL) dan "
        "karang keras memutih (CORAL_BL) menggunakan ResNet-50 pralatih ImageNet. "
        "Tiga skenario data dibandingkan menggunakan Cross-Entropy dan Focal Loss, "
        "masing-masing dengan seed 42, 123, dan 2026."
    )
    st.info(
        "3 skenario × 2 fungsi loss × 3 seed = 18 eksperimen. "
        "Dashboard mengambil metrik langsung dari 18 file JSON hasil Code Ocean."
    )

    st.markdown("### Konfigurasi dengan rerata Test Macro-F1 tertinggi")
    c1, c2, c3 = st.columns(3)
    c1.metric("Skenario", SCENARIO_LABELS.get(best_scenario, best_scenario))
    c2.metric("Fungsi loss", LOSS_LABELS.get(best_loss, best_loss))
    c3.metric("Rerata Test Macro-F1", f"{best_row['test_macro_f1_mean'] * 100:.2f}%")

    st.caption(
        f"Perhitungan berdasarkan {int(best_row['jumlah_seed'])} seed. "
        "Angka pada kartu merupakan rerata hasil uji, bukan satu seed."
    )

    st.markdown("### Ringkasan seluruh konfigurasi")
    summary_view = grouped[
        [
            "scenario", "loss", "jumlah_seed",
            "test_accuracy_mean", "test_macro_f1_mean",
            "macro_precision_mean", "macro_recall_mean", "auc_mean",
        ]
    ].copy()
    summary_view["scenario"] = summary_view["scenario"].map(
        lambda x: SCENARIO_LABELS.get(x, x)
    )
    summary_view["loss"] = summary_view["loss"].map(
        lambda x: LOSS_LABELS.get(x, x)
    )
    for col in summary_view.columns[3:]:
        summary_view[col] = (summary_view[col] * 100).round(2)
    summary_view = summary_view.rename(
        columns={
            "scenario": "Skenario",
            "loss": "Loss Function",
            "jumlah_seed": "Jumlah Seed",
            "test_accuracy_mean": "Accuracy (%)",
            "test_macro_f1_mean": "Macro-F1 (%)",
            "macro_precision_mean": "Macro-Precision (%)",
            "macro_recall_mean": "Macro-Recall (%)",
            "auc_mean": "AUC (%)",
        }
    )
    st.dataframe(summary_view, width="stretch", hide_index=True)


# ============================================================
# HALAMAN 2: EKSPLORASI DATASET
# ============================================================
elif page == "Dataset Exploration":
    st.subheader("Eksplorasi dataset NOAA")

    dataset_df = pd.DataFrame(
        [
            ["Train", 4541, 2751, 7292],
            ["Validation", 973, 589, 1562],
            ["Test", 974, 591, 1565],
        ],
        columns=["Partisi", "CORAL", "CORAL_BL", "Total"],
    )

    a, b = st.columns(2)
    a.metric("Total citra", "10.419")
    b.metric("Ukuran citra", "224 × 224 piksel")

    st.dataframe(dataset_df, width="stretch", hide_index=True)
    long_df = dataset_df.melt(
        id_vars="Partisi",
        value_vars=["CORAL", "CORAL_BL"],
        var_name="Kelas",
        value_name="Jumlah citra",
    )
    fig = px.bar(
        long_df,
        x="Partisi",
        y="Jumlah citra",
        color="Kelas",
        barmode="group",
        title="Distribusi kelas pada train, validation, dan test",
        color_discrete_map={"CORAL": "#1687d9", "CORAL_BL": "#8bd3f7"},
    )
    st.plotly_chart(fig, width="stretch")

    st.markdown("**CORAL:** karang keras sehat.")
    st.markdown("**CORAL_BL:** karang keras memutih sesuai label dataset.")
    st.caption(
        "Pembagian data mengikuti manifest penelitian. Data validasi dan data uji "
        "digunakan untuk evaluasi, bukan untuk augmentasi acak pelatihan."
    )


# ============================================================
# HALAMAN 3: PREDIKSI CITRA
# ============================================================
elif page == "Image Prediction":
    st.subheader("Prediksi citra karang menggunakan ResNet-50")
    st.write(
        "Unggah satu citra karang untuk memperoleh prediksi kelas CORAL atau "
        "CORAL_BL dari checkpoint penelitian."
    )

    checkpoint_files = sorted(MODEL_DIR.glob("*.pth")) if MODEL_DIR.exists() else []
    if not checkpoint_files:
        st.error(
            "Checkpoint belum ditemukan. Letakkan file .pth di folder models/."
        )
    else:
        selected_checkpoint = st.selectbox(
            "Pilih checkpoint model",
            checkpoint_files,
            format_func=lambda p: p.name,
        )

        try:
            metadata = load_checkpoint_metadata(selected_checkpoint)
            st.caption(
                f"Konfigurasi checkpoint: {metadata.get('scenario', '-')} · "
                f"{metadata.get('loss', '-')} · Seed {metadata.get('seed', '-')} · "
                f"Epoch terbaik {metadata.get('best_epoch', '-')}"
            )
        except Exception as exc:
            st.warning(f"Metadata checkpoint tidak dapat dibaca: {exc}")

        uploaded_file = st.file_uploader(
            "Unggah citra karang (JPG/ JPEG / PNG)",
            type=["jpg", "jpeg", "png"],
        )

        if uploaded_file is not None:
            from PIL import Image

            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Citra masukan", width=420)

            if st.button("Analisis citra", type="primary"):
                with st.spinner("Model sedang melakukan inferensi..."):
                    try:
                        prediction = predict_image(image, selected_checkpoint)
                        label = prediction["label"]
                        confidence = prediction["confidence"]

                        if label == "CORAL_BL":
                            st.warning("Hasil klasifikasi: CORAL_BL (karang memutih)")
                        else:
                            st.success("Hasil klasifikasi: CORAL (karang sehat)")

                        st.metric("Confidence model", f"{confidence:.2f}%")
                        probability_df = pd.DataFrame(
                            {
                                "Kelas": ["CORAL", "CORAL_BL"],
                                "Probabilitas (%)": prediction["probabilities"],
                            }
                        )
                        probability_fig = px.bar(
                            probability_df,
                            x="Kelas",
                            y="Probabilitas (%)",
                            color="Kelas",
                            title="Probabilitas keluaran model",
                            color_discrete_map={
                                "CORAL": "#1687d9",
                                "CORAL_BL": "#f59e0b",
                            },
                        )
                        st.plotly_chart(probability_fig, width="stretch")
                        st.caption(
                            "Confidence merupakan probabilitas keluaran softmax, "
                            "bukan kepastian biologis atau diagnosis kondisi terumbu "
                            "karang di lapangan."
                        )
                    except Exception as exc:
                        st.error(f"Prediksi gagal: {exc}")
                        st.info(
                            "Periksa kecocokan checkpoint, dependensi, dan bobot "
                            "pretrained ResNet-50 yang digunakan oleh predict.py."
                        )


# ============================================================
# HALAMAN 4: PERBANDINGAN MODEL
# ============================================================
elif page == "Model Comparison":
    st.subheader("Perbandingan enam konfigurasi eksperimen")

    metric_label = st.selectbox(
        "Pilih metrik untuk dibandingkan",
        [
            "Test Macro-F1",
            "Test Accuracy",
            "Macro-Precision",
            "Macro-Recall",
            "AUC",
            "Recall CORAL_BL",
            "F1 CORAL_BL",
        ],
    )
    mean_column = {
        "Test Macro-F1": "test_macro_f1_mean",
        "Test Accuracy": "test_accuracy_mean",
        "Macro-Precision": "macro_precision_mean",
        "Macro-Recall": "macro_recall_mean",
        "AUC": "auc_mean",
        "Recall CORAL_BL": "coral_bl_recall_mean",
        "F1 CORAL_BL": "coral_bl_f1_mean",
    }[metric_label]
    std_column = {
        "Test Macro-F1": "test_macro_f1_std",
        "Test Accuracy": "test_accuracy_std",
        "Macro-Precision": "macro_precision_std",
        "Macro-Recall": "macro_recall_std",
        "AUC": "auc_std",
        "Recall CORAL_BL": "coral_bl_recall_std",
        "F1 CORAL_BL": "coral_bl_f1_std",
    }[metric_label]

    plot_df = grouped.copy()
    plot_df["Skenario"] = plot_df["scenario"].map(
        lambda x: SCENARIO_LABELS.get(x, x)
    )
    plot_df["Loss Function"] = plot_df["loss"].map(
        lambda x: LOSS_LABELS.get(x, x)
    )
    plot_df["Rerata (%)"] = plot_df[mean_column] * 100
    plot_df["Standar deviasi (%)"] = plot_df[std_column].fillna(0) * 100

    fig = px.bar(
        plot_df,
        x="Skenario",
        y="Rerata (%)",
        color="Loss Function",
        barmode="group",
        error_y="Standar deviasi (%)",
        title=f"Perbandingan {metric_label} (rerata ± standar deviasi dari seed)",
        color_discrete_map={
            "Cross-Entropy": "#1687d9",
            "Focal Loss": "#f59e0b",
        },
    )
    st.plotly_chart(fig, width="stretch")

    table = plot_df[
        [
            "Skenario", "Loss Function", "jumlah_seed",
            "Rerata (%)", "Standar deviasi (%)",
        ]
    ].copy()
    table["Rerata (%)"] = table["Rerata (%)"].round(2)
    table["Standar deviasi (%)"] = table["Standar deviasi (%)"].round(2)
    table = table.rename(columns={"jumlah_seed": "Jumlah seed"})
    st.dataframe(table, width="stretch", hide_index=True)

    st.caption(
        "Batang menunjukkan rerata antar-seed. Garis galat menunjukkan standar "
        "deviasi antar-seed. Jika jumlah seed kurang dari tiga, dashboard "
        "menampilkan jumlah seed yang benar-benar tersedia."
    )


# ============================================================
# HALAMAN 5: ANALISIS EKSPERIMEN
# ============================================================
elif page == "Experiment Analysis":
    st.subheader("Rancangan dan parameter eksperimen")

    p1, p2, p3 = st.columns(3)
    p1.metric("Skenario", "3")
    p2.metric("Loss function", "2")
    p3.metric("Seed", "3")

    st.code("3 skenario × 2 fungsi loss × 3 seed = 18 eksperimen")

    params = pd.DataFrame(
        [
            ["Arsitektur", "ResNet-50 pretrained ImageNet"],
            ["Fine-tuning", "Layer4 dan FC sesuai konfigurasi pelatihan"],
            ["Optimizer", "Adam"],
            ["Learning rate", "1 × 10⁻⁴"],
            ["Batch size", "32"],
            ["Epoch maksimum", "20"],
            ["Early stopping", "Patience 5"],
            ["Seed", "42, 123, 2026"],
            ["Pemilihan checkpoint", "Validation Macro-F1 tertinggi"],
            ["Focal Loss", "γ = 2, α tidak digunakan"],
        ],
        columns=["Parameter", "Pengaturan"],
    )
    st.dataframe(params, width="stretch", hide_index=True)

    st.markdown("### Skenario perlakuan data")
    st.markdown(
        """
        - **S1 Original:** data latih tanpa augmentasi tambahan.
        - **S2 Augmentation:** horizontal flip dan rotasi sesuai konfigurasi penelitian.
        - **S3 CLAHE Augmentation:** peningkatan kontras menggunakan CLAHE dan augmentasi.
        """
    )

    st.markdown("### Hasil setiap seed")
    detail = results_df.copy()
    detail["Skenario"] = detail["scenario"].map(
        lambda x: SCENARIO_LABELS.get(x, x)
    )
    detail["Loss Function"] = detail["loss"].map(
        lambda x: LOSS_LABELS.get(x, x)
    )
    detail["Test Macro-F1 (%)"] = (detail["test_macro_f1"] * 100).round(2)
    detail["Test Accuracy (%)"] = (detail["test_accuracy"] * 100).round(2)
    detail["Validation Macro-F1 (%)"] = (
        detail["best_val_macro_f1"] * 100
    ).round(2)
    detail["Recall CORAL_BL (%)"] = (
        detail["CORAL_BL_recall"] * 100
    ).round(2)

    detail_view = detail[
        [
            "Skenario", "Loss Function", "seed", "best_epoch",
            "Validation Macro-F1 (%)", "Test Accuracy (%)",
            "Test Macro-F1 (%)", "Recall CORAL_BL (%)",
        ]
    ].rename(
        columns={
            "seed": "Seed",
            "best_epoch": "Epoch terbaik",
        }
    )
    st.dataframe(detail_view, width="stretch", hide_index=True)

    csv_data = detail_view.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "Unduh tabel hasil eksperimen (CSV)",
        data=csv_data,
        file_name="hasil_18_eksperimen_coral_bleaching.csv",
        mime="text/csv",
    )

    st.markdown("### Durasi eksperimen")
    if "duration_min" in results_df.columns:
        duration_df = results_df[
            ["scenario", "loss", "seed", "duration_min"]
        ].copy()
        duration_df["Konfigurasi"] = (
            duration_df["scenario"] + " - " + duration_df["loss"]
        )
        duration_fig = px.bar(
            duration_df,
            x="Konfigurasi",
            y="duration_min",
            color="loss",
            title="Durasi pengujian setiap seed",
            labels={"duration_min": "Durasi (menit)", "loss": "Loss"},
        )
        st.plotly_chart(duration_fig, width="stretch")


# ============================================================
# HALAMAN 6: CONFUSION MATRIX
# ============================================================
elif page == "Confusion Matrix":
    st.subheader("Confusion matrix berdasarkan hasil JSON")

    scenario_choice = st.selectbox(
        "Pilih skenario",
        SCENARIO_ORDER,
        format_func=lambda x: SCENARIO_LABELS.get(x, x),
    )
    loss_choice = st.selectbox(
        "Pilih loss function",
        LOSS_ORDER,
        format_func=lambda x: LOSS_LABELS.get(x, x),
    )

    selected_rows = results_df[
        (results_df["scenario"] == scenario_choice)
        & (results_df["loss"] == loss_choice)
    ]

    if selected_rows.empty:
        st.warning("Belum ada hasil untuk kombinasi tersebut.")
    else:
        matrices = []
        for _, row in selected_rows.iterrows():
            cm = row.get("confusion_matrix")
            if isinstance(cm, list) and len(cm) == 2:
                try:
                    matrices.append(
                        [
                            [int(cm[0][0]), int(cm[0][1])],
                            [int(cm[1][0]), int(cm[1][1])],
                        ]
                    )
                except (TypeError, ValueError, IndexError):
                    pass

        if not matrices:
            st.error("Confusion matrix tidak ditemukan pada file JSON terpilih.")
        else:
            total_cm = [
                [
                    sum(matrix[0][0] for matrix in matrices),
                    sum(matrix[0][1] for matrix in matrices),
                ],
                [
                    sum(matrix[1][0] for matrix in matrices),
                    sum(matrix[1][1] for matrix in matrices),
                ],
            ]

            cm_df = pd.DataFrame(
                total_cm,
                index=["Aktual CORAL", "Aktual CORAL_BL"],
                columns=["Prediksi CORAL", "Prediksi CORAL_BL"],
            )

            left, right = st.columns([1, 1])
            with left:
                st.markdown("### Akumulasi confusion matrix")
                st.dataframe(cm_df, width="stretch")
                st.caption(
                    f"Penjumlahan confusion matrix dari {len(matrices)} seed "
                    "yang tersedia. Ini bukan confusion matrix dari satu model "
                    "gabungan."
                )

            with right:
                st.markdown("### Visualisasi")
                heatmap = go.Figure(
                    data=go.Heatmap(
                        z=total_cm,
                        x=["Prediksi CORAL", "Prediksi CORAL_BL"],
                        y=["Aktual CORAL", "Aktual CORAL_BL"],
                        text=total_cm,
                        texttemplate="%{text}",
                        colorscale="Blues",
                        showscale=True,
                    )
                )
                heatmap.update_layout(
                    title="Confusion matrix — akumulasi seed",
                    xaxis_title="Kelas prediksi",
                    yaxis_title="Kelas aktual",
                )
                st.plotly_chart(heatmap, width="stretch")

            tn, fp = total_cm[0]
            fn, tp = total_cm[1]
            st.markdown("### Interpretasi")
            x1, x2, x3, x4 = st.columns(4)
            x1.metric("CORAL benar", f"{tn:,}".replace(",", "."))
            x2.metric("CORAL salah", f"{fp:,}".replace(",", "."))
            x3.metric("CORAL_BL terlewat", f"{fn:,}".replace(",", "."))
            x4.metric("CORAL_BL benar", f"{tp:,}".replace(",", "."))

            st.warning(
                "CORAL_BL terlewat (false negative) berarti citra karang memutih "
                "diprediksi sebagai CORAL. Nilai ini penting diperhatikan ketika "
                "menilai kemampuan model mengenali karang memutih."
            )


# ============================================================
# HALAMAN 7: TENTANG PENELITIAN
# ============================================================
else:
    st.subheader("Tentang Penelitian")

    st.markdown(
        """
        Penelitian ini menggunakan model **ResNet-50** untuk mengenali citra
        karang sehat dan karang yang mengalami pemutihan. Beberapa skenario
        pengolahan citra serta dua fungsi loss—**Cross-Entropy** dan
        **Focal Loss**—dibandingkan untuk mengetahui pengaruhnya terhadap
        hasil klasifikasi.
        """
    )

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Tujuan penelitian")
        st.write(
            "Menilai pengaruh fungsi loss dan skenario pengolahan citra "
            "terhadap kemampuan model dalam membedakan karang sehat dan "
            "karang memutih."
        )

    with col2:
        st.markdown("### Kategori yang dikenali")
        st.markdown(
            """
            - **CORAL** — citra karang sehat.
            - **CORAL_BL** — citra karang yang mengalami pemutihan.
            """
        )

    st.markdown("---")

    st.markdown("### Evaluasi model")
    st.write(
        "Kinerja model dievaluasi menggunakan Accuracy, Macro-Precision, "
        "Macro-Recall, Macro-F1, AUC, metrik untuk setiap kelas, dan "
        "confusion matrix. Macro-F1 digunakan untuk melihat keseimbangan "
        "performa model pada kedua kelas."
    )
    st.info(
        "Nilai ringkasan konfigurasi merupakan rerata dari tiga seed "
        "yang tersedia."
    )

    st.markdown("### Batasan penggunaan")
    st.write(
        "Dashboard ini digunakan untuk menampilkan hasil penelitian dan "
        "mencoba prediksi pada gambar. Hasil prediksi merupakan keluaran "
        "model, sehingga tetap perlu ditinjau bersama pengamatan atau "
        "penilaian ahli. Model mengklasifikasikan gambar, tetapi belum "
        "menunjukkan area karang yang memutih atau mengukur luas "
        "pemutihan."
    )

    st.markdown("---")

    st.markdown("### Identitas penelitian")
    st.markdown(
        """
        **Program Studi Informatika**  
        Universitas Muhammadiyah Malang

        **Penulis:** Ken Irgi Putra Rudiansyah dan Muhammad Senopati Panotogomo
        """
    )

