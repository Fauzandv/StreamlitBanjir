"""
Aplikasi Streamlit - Peta Kerawanan Banjir (Model: SVM)
Dua mode: (1) peta choropleth seluruh kecamatan, (2) input manual + titik prediksi.

Cara menjalankan:
    streamlit run app_svm.py
"""

import streamlit as st
import pandas as pd
import geopandas as gpd
import joblib
import folium
from streamlit_folium import st_folium

st.set_page_config(page_title="Peta Kerawanan Banjir - SVM", page_icon="\U0001F30A", layout="wide")

# =========================================================
# MUAT MODEL & DATA GEOSPASIAL
# =========================================================
MODEL_PATH = "model_svm_banjir_streamlit.joblib"
GEOJSON_PATH = "BandungRaya_merged.geojson"
KOLOM_NAMA_KEC_GEOJSON = "kecamata"               # sudah cocok dengan kolom di CSV, tidak perlu diganti
PRED_CSV_PATH = "prediksi_svm_per_kecamatan.csv"

bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
features = bundle["features"]
classes = bundle["classes"]
stats = bundle["feature_stats"]

gdf = gpd.read_file(GEOJSON_PATH)
gdf["key_join"] = gdf[KOLOM_NAMA_KEC_GEOJSON].astype(str).str.strip().str.upper()

pred_df = pd.read_csv(PRED_CSV_PATH)
pred_df["key_join"] = pred_df["key_join"].astype(str).str.strip().str.upper()
gdf = gdf.merge(pred_df, on="key_join", how="left", suffixes=("", "_pred"))
if "kecamata_pred" in gdf.columns:
    gdf.drop(columns=["kecamata_pred"], inplace=True)
if "kab_kota_pred" in gdf.columns:
    gdf.drop(columns=["kab_kota_pred"], inplace=True)

WARNA = {
    "Rendah": "#2ecc71",
    "Sedang": "#f1c40f",
    "Tinggi": "#e67e22",
    "Sangat Tinggi": "#e74c3c",
}

def warna_kelas(kelas):
    return WARNA.get(kelas, "#999999")

# =========================================================
# ANTARMUKA
# =========================================================
st.title("\U0001F30A Peta Kerawanan Banjir \u2014 Model SVM")

tab1, tab2 = st.tabs(["\U0001F5FA\uFE0F Peta Keseluruhan", "\u270F\uFE0F Input Manual"])

# --- TAB 1: Choropleth semua kecamatan ---
with tab1:
    st.subheader("Prediksi SVM untuk seluruh kecamatan")

    centroid = gdf.geometry.centroid
    m = folium.Map(location=[centroid.y.mean(), centroid.x.mean()], zoom_start=9)

    folium.GeoJson(
        gdf,
        style_function=lambda f: {
            "fillColor": warna_kelas(f["properties"].get("pred_kerawanan")),
            "color": "black",
            "weight": 0.5,
            "fillOpacity": 0.7,
        },
        tooltip=folium.GeoJsonTooltip(
            fields=["kecamata", "pred_kerawanan"],
            aliases=["Kecamatan", "Prediksi"],
        ),
    ).add_to(m)

    st_folium(m, width=1000, height=600, key="peta_keseluruhan")

    legenda = " &nbsp;&nbsp; ".join(
        f'<span style="background:{c};padding:2px 8px;border-radius:3px;">{k}</span>'
        for k, c in WARNA.items()
    )
    st.markdown(f"**Legenda:** {legenda}", unsafe_allow_html=True)

# --- TAB 2: Input manual + titik prediksi ---
with tab2:
    st.subheader("Masukkan nilai fitur secara manual")

    daftar_kec = sorted(gdf["kecamata"].dropna().unique())
    kec_pilih = st.selectbox(
        "Pilih kecamatan (menentukan posisi titik di peta)", daftar_kec
    )

    nilai = {}
    cols = st.columns(3)
    for i, f in enumerate(features):
        s = stats[f]
        nilai[f] = cols[i % 3].slider(
            f, min_value=s["min"], max_value=s["max"], value=s["mean"]
        )

    if st.button("Prediksi & Tampilkan di Peta"):
        X_input = pd.DataFrame([nilai])[features]
        hasil = model.predict(X_input)[0]
        proba = dict(zip(classes, model.predict_proba(X_input)[0].round(3)))

        st.success(f"Prediksi kerawanan: **{hasil}**")
        st.write("Probabilitas tiap kelas:")
        st.json(proba)

        row = gdf[gdf["kecamata"] == kec_pilih]
        titik = row.geometry.centroid.iloc[0]

        m2 = folium.Map(location=[titik.y, titik.x], zoom_start=12)
        folium.GeoJson(
            gdf,
            style_function=lambda f: {
                "fillColor": warna_kelas(f["properties"].get("pred_kerawanan")),
                "color": "gray",
                "weight": 0.3,
                "fillOpacity": 0.35,
            },
        ).add_to(m2)
        folium.CircleMarker(
            location=[titik.y, titik.x],
            radius=10,
            color="black",
            fill=True,
            fill_color=warna_kelas(hasil),
            fill_opacity=1,
            popup=f"{kec_pilih}: {hasil}",
        ).add_to(m2)

        st_folium(m2, width=1000, height=600, key="peta_manual")
