import streamlit as st
import pandas as pd
import numpy as np
import pickle
import plotly.express as px
import folium
import joblib

from pathlib import Path
from streamlit_folium import st_folium
from datetime import datetime, timedelta


# ==========================================================
# 1. KONFIGURASI HALAMAN
# ==========================================================

st.set_page_config(
    page_title="Prediksi Tinggi Gelombang - MLP32",
    page_icon="🌊",
    layout="wide"
)

st.title("🌊 Prediksi Tinggi Gelombang Signifikan")
st.subheader(
    "Muara Sungai Kapuas Kecil, Pontianak"
)

st.markdown("""
Aplikasi ini digunakan untuk melakukan prediksi tinggi gelombang
signifikan (Significant Wave Height/SWH) satu jam ke depan
menggunakan algoritma Multi-Layer Perceptron (MLP32).

Model dikembangkan menggunakan data ERA5 periode 2021–2025
pada enam titik grid wilayah penelitian.
""")

st.markdown("""
Aplikasi ini digunakan untuk melakukan prediksi tinggi gelombang
signifikan (Significant Wave Height/SWH) satu jam ke depan
menggunakan algoritma Multi-Layer Perceptron (MLP32).

Data waktu telah disesuaikan ke zona Waktu Indonesia Barat (WIB).
""")

st.divider()


# ==========================================================
# 2. LOKASI FILE MODEL DAN SCALER
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "hasil_penelitian" / "model_final"
PREDIKSI_DIR = BASE_DIR / "hasil_penelitian" / "hasil_model"

MODEL_PATH = MODEL_DIR / "Model_Final_MLP32.pkl"
SCALER_X_PATH = MODEL_DIR / "Scaler_X.pkl"
SCALER_Y_PATH = MODEL_DIR / "Scaler_y.pkl"

PREDIKSI_PATH = (
    PREDIKSI_DIR / "Hasil_Prediksi_MLP32_Testing.csv"
)


# ==========================================================
# 3. MEMUAT MODEL DAN SCALER
# ==========================================================

@st.cache_resource
def load_model():

    with open(MODEL_PATH, "rb") as file:
        model = joblib.load(file)

    with open(SCALER_X_PATH, "rb") as file:
        scaler_X = joblib.load(file)

    with open(SCALER_Y_PATH, "rb") as file:
        scaler_y = joblib.load(file)

    return model, scaler_X, scaler_y


# Memeriksa keberadaan file
if not MODEL_PATH.exists():
    st.error(f"Model tidak ditemukan: {MODEL_PATH}")
    st.stop()

if not SCALER_X_PATH.exists():
    st.error(f"Scaler X tidak ditemukan: {SCALER_X_PATH}")
    st.stop()

if not SCALER_Y_PATH.exists():
    st.error(f"Scaler Y tidak ditemukan: {SCALER_Y_PATH}")
    st.stop()

try:
    model, scaler_X, scaler_y = load_model()

except Exception as e:
    st.error(f"Gagal memuat model atau scaler: {e}")
    st.stop()


# ==========================================================
# 4. URUTAN FITUR MODEL
# ==========================================================

fitur_model = [
    "latitude",
    "longitude",
    "u10",
    "v10",
    "fg10",
    "d2m_c",
    "t2m_c",
    "msl_hpa",
    "tp_mm",
    "mwd_sin",
    "mwd_cos",
    "mwp",
    "swh_t",
    "swh_lag_1",
    "swh_lag_2",
    "jam_sin",
    "jam_cos",
    "bulan_sin",
    "bulan_cos"
]


# ==========================================================
# 5. INPUT DATA CUACA
# ==========================================================

st.header("1. Input Parameter Cuaca ERA5")

st.info(
    "Masukkan parameter cuaca yang akan digunakan model "
    "untuk memperkirakan SWH satu jam berikutnya. "
    "Nilai awal di bawah hanya contoh, bukan data cuaca terkini."
)

col1, col2 = st.columns(2)

with col1:

    st.markdown("### Lokasi dan Waktu")

    latitude = st.selectbox(
        "Latitude",
        [-0.5, 0.0, 0.5],
        index=1
    )

    longitude = st.selectbox(
        "Longitude",
        [108.5, 109.0],
        index=0
    )

    tanggal = st.date_input(
    "Tanggal pengamatan",
    value=datetime(2025, 12, 31).date(),
    min_value=datetime(2021, 1, 1).date(),
    max_value=datetime(2025, 12, 31).date(),
    format="DD/MM/YYYY"
    )

    jam = st.selectbox(
    "Jam pengamatan (WIB)",
    list(range(24)),
    index=12,
    format_func=lambda x: f"{x:02d}:00 WIB"
    )

    st.markdown("### Parameter Angin")

    u10 = st.number_input(
        "Komponen angin U10 (m/s)",
        value=0.13,
        format="%.4f"
    )

    v10 = st.number_input(
        "Komponen angin V10 (m/s)",
        value=0.18,
        format="%.4f"
    )

    fg10 = st.number_input(
        "Kecepatan hembusan angin FG10 (m/s)",
        min_value=0.0,
        value=5.64,
        format="%.4f"
    )

    mwd = st.number_input(
        "Arah gelombang MWD (derajat)",
        min_value=0.0,
        max_value=360.0,
        value=180.0,
        format="%.2f"
    )

with col2:

    st.markdown("### Parameter Atmosfer")

    d2m_c = st.number_input(
        "Temperatur titik embun D2M (°C)",
        value=24.07,
        format="%.4f"
    )

    t2m_c = st.number_input(
        "Temperatur udara T2M (°C)",
        value=27.45,
        format="%.4f"
    )

    msl_hpa = st.number_input(
        "Tekanan permukaan laut MSL (hPa)",
        value=1009.70,
        format="%.4f"
    )

    tp_mm = st.number_input(
        "Curah hujan TP (mm)",
        min_value=0.0,
        value=0.32,
        format="%.4f"
    )

    st.markdown("### Parameter Gelombang")

    mwp = st.number_input(
        "Periode gelombang MWP (detik)",
        min_value=0.0,
        value=3.58,
        format="%.4f"
    )

    swh_t = st.number_input(
        "SWH saat ini (meter)",
        min_value=0.0,
        value=0.41,
        format="%.4f"
    )

    swh_lag_1 = st.number_input(
        "SWH satu jam sebelumnya (meter)",
        min_value=0.0,
        value=0.40,
        format="%.4f"
    )

    swh_lag_2 = st.number_input(
        "SWH dua jam sebelumnya (meter)",
        min_value=0.0,
        value=0.39,
        format="%.4f"
    )


# ==========================================================
# 6. PROSES PREDIKSI MLP32
# ==========================================================

st.divider()
st.header("2. Hasil Prediksi Tinggi Gelombang")

if st.button(
    "🌊 Prediksi Tinggi Gelombang",
    use_container_width=True
):

    # Mengubah arah gelombang menjadi sin dan cos
    mwd_rad = np.radians(mwd % 360)

    mwd_sin = np.sin(mwd_rad)
    mwd_cos = np.cos(mwd_rad)

    # Menghitung fitur waktu berdasarkan WIB
    # Waktu input sudah dalam WIB, tidak perlu konversi UTC lagi.

    jam_wib = jam
    bulan_wib = tanggal.month

    jam_sin = np.sin(2 * np.pi * jam_wib / 24)
    jam_cos = np.cos(2 * np.pi * jam_wib / 24)

    bulan_sin = np.sin(2 * np.pi * bulan_wib / 12)
    bulan_cos = np.cos(2 * np.pi * bulan_wib / 12)
    # Membuat data input sesuai urutan fitur pelatihan
    data_input = pd.DataFrame([{
        "latitude": latitude,
        "longitude": longitude,
        "u10": u10,
        "v10": v10,
        "fg10": fg10,
        "d2m_c": d2m_c,
        "t2m_c": t2m_c,
        "msl_hpa": msl_hpa,
        "tp_mm": tp_mm,
        "mwd_sin": mwd_sin,
        "mwd_cos": mwd_cos,
        "mwp": mwp,
        "swh_t": swh_t,
        "swh_lag_1": swh_lag_1,
        "swh_lag_2": swh_lag_2,
        "jam_sin": jam_sin,
        "jam_cos": jam_cos,
        "bulan_sin": bulan_sin,
        "bulan_cos": bulan_cos
    }], columns=fitur_model)

    try:

        # Normalisasi data input
        data_scaled = scaler_X.transform(data_input)

        # Prediksi menggunakan MLP32
        hasil_scaled = model.predict(data_scaled)

        # Mengembalikan hasil ke satuan meter
        hasil_prediksi = scaler_y.inverse_transform(
            np.asarray(hasil_scaled).reshape(-1, 1)
        )[0, 0]

        # Waktu pengamatan dalam WIB
        waktu_pengamatan = datetime.combine(
            tanggal,
            datetime.min.time()
        ) + timedelta(hours=jam)

        # Prediksi satu jam berikutnya dalam WIB
        waktu_prediksi = waktu_pengamatan + timedelta(hours=1)

        # Menampilkan hasil
        st.success("Prediksi berhasil dilakukan!")

        col1, col2 = st.columns(2)

        with col1:
            st.metric(
                "SWH Hasil Prediksi",
                f"{hasil_prediksi:.4f} meter"
            )

        with col2:
            st.metric(
                "Waktu Prediksi",
                waktu_prediksi.strftime("%d-%m-%Y %H:%M WIB")
            )

        st.caption(
            "Hasil prediksi merupakan estimasi SWH untuk satu jam "
            "setelah waktu pengamatan yang dimasukkan."
        )

        if hasil_prediksi < 0:
            st.warning(
                "Model menghasilkan nilai SWH negatif. "
                "Periksa kembali input dan konsistensi data model."
            )

    except Exception as e:
        st.error(f"Terjadi kesalahan saat prediksi: {e}")


# ==========================================================
# 7. GRAFIK AKTUAL VS PREDIKSI
# ==========================================================

st.divider()
st.header("3. Grafik Perbandingan Aktual vs Prediksi")

if PREDIKSI_PATH.exists():

    try:

        df_prediksi = pd.read_csv(PREDIKSI_PATH)

        kolom_wajib = [
            "waktu",
            "latitude",
            "longitude",
            "SWH_Aktual",
            "SWH_Prediksi"
        ]

        if not all(
            kolom in df_prediksi.columns
            for kolom in kolom_wajib
        ):
            st.warning(
                "Kolom pada file hasil prediksi tidak sesuai."
            )

        else:

            df_prediksi["waktu"] = pd.to_datetime(
                df_prediksi["waktu"]
            )

            # Waktu target adalah satu jam setelah waktu pengamatan
            df_prediksi["waktu_prediksi"] = (
                df_prediksi["waktu"] +
                pd.Timedelta(hours=1)
            )

            # Rata-rata enam titik grid untuk setiap waktu
            df_grafik = (
                df_prediksi.groupby(
                    "waktu_prediksi",
                    as_index=False
                )[["SWH_Aktual", "SWH_Prediksi"]]
                .mean()
            )

            pilihan = st.selectbox(
                "Pilih rentang waktu grafik",
                [
                    "7 Hari Terakhir",
                    "30 Hari Terakhir",
                    "1 Tahun Penuh"
                ]
            )

            waktu_akhir = df_grafik[
                "waktu_prediksi"
            ].max()

            if pilihan == "7 Hari Terakhir":

                batas_waktu = (
                    waktu_akhir - pd.Timedelta(days=7)
                )

            elif pilihan == "30 Hari Terakhir":

                batas_waktu = (
                    waktu_akhir - pd.Timedelta(days=30)
                )

            else:

                batas_waktu = (
                    waktu_akhir - pd.Timedelta(days=365)
                )

            df_tampil = df_grafik[
                df_grafik["waktu_prediksi"] >= batas_waktu
            ]

            # Membuat grafik
            fig = px.line(
                df_tampil,
                x="waktu_prediksi",
                y=[
                    "SWH_Aktual",
                    "SWH_Prediksi"
                ],
                color_discrete_map={
                    "SWH_Aktual": "#2563EB",      # Biru
                    "SWH_Prediksi": "#F59E0B"    # Oranye
                },
                labels={
                    "waktu_prediksi": "Waktu Prediksi",
                    "value": "Tinggi Gelombang (meter)",
                    "variable": "Keterangan"
                },
                title="SWH Aktual vs SWH Prediksi MLP32"
            )

            fig.update_traces(
                line=dict(width=2)
            )

            fig.update_layout(
                hovermode="x unified",
                xaxis_title="Waktu Prediksi",
                yaxis_title="SWH (meter)",
                legend_title="Keterangan",
                template="plotly_white"
            )


            st.plotly_chart(
                fig,
                use_container_width=True
            )

            # Menghitung metrik dari keseluruhan data testing
            mae = np.mean(
                np.abs(
                    df_prediksi["SWH_Aktual"] -
                    df_prediksi["SWH_Prediksi"]
                )
            )

            rmse = np.sqrt(
                np.mean(
                    (
                        df_prediksi["SWH_Aktual"] -
                        df_prediksi["SWH_Prediksi"]
                    ) ** 2
                )
            )

            col1, col2 = st.columns(2)

            col1.metric(
                "MAE Data Testing",
                f"{mae:.5f} meter"
            )

            col2.metric(
                "RMSE Data Testing",
                f"{rmse:.5f} meter"
            )

    except Exception as e:

        st.error(
            f"Gagal menampilkan grafik: {e}"
        )

else:

    st.warning(
        "File hasil prediksi testing tidak ditemukan. "
        "Periksa folder hasil_penelitian/hasil_model."
    )


# ==========================================================
# 8. PETA BOUNDING BOX WILAYAH PENELITIAN
# ==========================================================

st.divider()
st.header("4. Peta Wilayah Penelitian")

st.markdown("""
Peta berikut menunjukkan cakupan wilayah penelitian berdasarkan
bounding box ERA5 di sekitar Muara Sungai Kapuas Kecil, Pontianak.
Wilayah ini menggunakan enam titik grid koordinat.
""")

# Batas bounding box
LAT_MIN = -0.50
LAT_MAX = 0.50

LON_MIN = 108.50
LON_MAX = 109.00

# Enam titik grid ERA5
titik_grid = [
    (-0.5, 108.5),
    (-0.5, 109.0),
    (0.0, 108.5),
    (0.0, 109.0),
    (0.5, 108.5),
    (0.5, 109.0)
]

# Membuat peta
peta = folium.Map(
    location=[0.0, 108.75],
    zoom_start=8,
    tiles="OpenStreetMap"
)

# Menambahkan bounding box
folium.Rectangle(
    bounds=[
        [LAT_MIN, LON_MIN],
        [LAT_MAX, LON_MAX]
    ],
    color="red",
    weight=3,
    fill=True,
    fill_color="red",
    fill_opacity=0.10,
    tooltip="Bounding Box Wilayah Penelitian"
).add_to(peta)

# Menambahkan titik grid
for i, (lat, lon) in enumerate(
    titik_grid,
    start=1
):

    folium.CircleMarker(
        location=[lat, lon],
        radius=6,
        color="blue",
        fill=True,
        fill_color="blue",
        fill_opacity=1,
        tooltip=f"Titik Grid {i}",
        popup=(
            f"Titik Grid {i}<br>"
            f"Latitude: {lat}<br>"
            f"Longitude: {lon}"
        )
    ).add_to(peta)

# Menampilkan batas koordinat
col1, col2, col3 = st.columns(3)

col1.metric(
    "Latitude",
    "-0.50° hingga 0.50°"
)

col2.metric(
    "Longitude",
    "108.50° hingga 109.00°"
)

col3.metric(
    "Jumlah Titik Grid",
    "6 Titik"
)

# Menampilkan peta
st_folium(
    peta,
    width=None,
    height=500,
    use_container_width=True
)


# ==========================================================
# 9. INFORMASI MODEL
# ==========================================================

st.divider()
st.header("5. Informasi Model")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Algoritma",
    "MLP Regressor"
)

col2.metric(
    "Arsitektur",
    "32 Neuron"
)

col3.metric(
    "Horizon Prediksi",
    "1 Jam"
)

st.markdown("""
**Informasi penelitian:**

- Algoritma: Multi-Layer Perceptron (MLP)
- Model final: MLP32
- Sumber data: ERA5
- Periode data: 2021–2025
- Wilayah: Bounding box sekitar Muara Sungai Kapuas Kecil, Pontianak
- Jumlah titik grid: 6
- Target: Prediksi SWH satu jam berikutnya

**Catatan:** Aplikasi ini merupakan prototipe prediksi menggunakan
model yang telah dilatih. Input cuaca harus berasal dari data yang
sesuai dengan definisi fitur pelatihan. Aplikasi ini belum terhubung
secara otomatis dengan API ERA5 atau data cuaca terkini.

Nilai contoh pada formulir bukan data observasi aktual.
""")

st.caption(
    "Aplikasi Prediksi Tinggi Gelombang Signifikan "
    "| Model MLP32 | Data ERA5"
)