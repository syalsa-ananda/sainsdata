# app.py
# ============================================================
# DASHBOARD STREAMLIT: Cakupan Imunisasi Anak di Indonesia
# Data CLEAN (tanpa cleaning ulang)
# - EDA 1–4
# - Visualisasi Lanjutan (heatmap & tren multi-indikator)
# - Distribusi & Volatilitas
# - Ketersediaan Data & Tren
# - Prediksi MCV1 dari 8 fitur terpilih (Random Forest)
# ============================================================

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff

# ====== Optional (Model) ======
SKLEARN_OK = True
try:
    from sklearn.model_selection import train_test_split
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
except Exception:
    SKLEARN_OK = False

st.set_page_config(page_title="Dashboard Imunisasi Indonesia", layout="wide")

# =========================
# Util umum
# =========================
def pivot_by_indicator(df: pd.DataFrame) -> pd.DataFrame:
    """Pivot: index=YEAR (DISPLAY), kolom=GHO (DISPLAY), nilai=mean(Value_clean)."""
    need = {"YEAR (DISPLAY)", "GHO (DISPLAY)", "Value_clean"}
    if df.empty or not need.issubset(df.columns):
        return pd.DataFrame()
    return (df.groupby(["YEAR (DISPLAY)", "GHO (DISPLAY)"])["Value_clean"]
              .mean().unstack())

def safe_year_minmax(*idxs):
    vals = [int(i.min()) for i in idxs if i is not None and len(i)>0 and pd.notna(i.min())]
    valx = [int(i.max()) for i in idxs if i is not None and len(i)>0 and pd.notna(i.max())]
    return (min(vals), max(valx)) if vals and valx else (2000, 2025)

def compute_corr_strict(s1: pd.Series, s2: pd.Series):
    """
    Korelasi Pearson dengan aturan 'match Colab':
    - Ambil interseksi tahun index
    - Drop NaN di KEDUA kolom
    - Hitung Pearson (return r, n)
    """
    common_years = s1.dropna().index.intersection(s2.dropna().index)
    if len(common_years) == 0:
        return np.nan, 0, pd.DataFrame(columns=["YEAR","X","Y"])
    a = s1.loc[common_years]
    b = s2.loc[common_years]
    pair = pd.DataFrame({"YEAR": common_years, "X": a.values, "Y": b.values}).dropna()
    if len(pair) < 2:
        return np.nan, len(pair), pair
    return pair["X"].corr(pair["Y"]), len(pair), pair

def regression_line(x, y):
    """Hitung slope & intercept pakai polyfit, kembalikan x_sorted, yhat."""
    if len(x) < 2:
        return None, None
    coeffs = np.polyfit(x, y, 1)
    m, c = coeffs[0], coeffs[1]
    xs = np.linspace(min(x), max(x), 50)
    ys = m*xs + c
    return xs, ys

def year_slope(series: pd.Series):
    """Slope linear sederhana (np.polyfit) untuk tren per tahun."""
    s = series.dropna()
    if s.size < 3:
        return np.nan
    x = s.index.values.astype(float)
    y = s.values.astype(float)
    try:
        return np.polyfit(x, y, 1)[0]
    except Exception:
        return np.nan

def fmt_code_name(code: str, name: str):
    name_clean = name if (isinstance(name, str) and name.strip()) else "(nama imunisasi tidak tersedia)"
    return f"{code} — {name_clean}"

def parse_code_from_label(label: str):
    # label format: "<CODE> — <NAME>"
    return str(label).split(" — ", 1)[0].strip()

# =========================
# Load data CLEAN (sidebar)
# =========================
st.sidebar.title("⚙️ Pengaturan Data (CLEAN)")
path_nut = st.sidebar.text_input("File Nutrition (clean)", "nutrition_clean.csv", key="pth_nut")
path_wash = st.sidebar.text_input("File WASH (clean)", "wash_clean.csv", key="pth_wash")
path_health = st.sidebar.text_input("File Health (clean)", "health_clean.csv", key="pth_health")
path_immun = st.sidebar.text_input("File Immunization (clean)", "immun_clean.csv", key="pth_immun")

@st.cache_data(show_spinner=True)
def load_clean(pn, pw, ph, pi):
    nut = pd.read_csv(pn)
    wash = pd.read_csv(pw)
    health = pd.read_csv(ph)
    immun = pd.read_csv(pi)
    # Tahun numerik
    for df in (nut, wash, health, immun):
        if "YEAR (DISPLAY)" in df.columns:
            df["YEAR (DISPLAY)"] = pd.to_numeric(df["YEAR (DISPLAY)"], errors="coerce").astype("Int64")
    return nut, wash, health, immun

try:
    nutrition_clean, wash_clean, health_clean, immun_clean = load_clean(path_nut, path_wash, path_health, path_immun)
    st.sidebar.success("✅ Data CLEAN berhasil dimuat.")
except Exception as e:
    st.sidebar.error(f"Gagal memuat data: {e}")
    st.stop()

st.title("🧒📈 Dashboard Cakupan Imunisasi Anak di Indonesia")
st.caption("Faktor Kesehatan (Health), Gizi (Nutrition), dan Lingkungan (WASH) • EDA, Visualisasi Lanjutan & Prediksi (MCV1)")

# Pivot per domain
nutri_pivot  = pivot_by_indicator(nutrition_clean)
wash_pivot   = pivot_by_indicator(wash_clean)
health_pivot = pivot_by_indicator(health_clean)
immun_pivot  = pivot_by_indicator(immun_clean)

# Slider tahun
min_year, max_year = safe_year_minmax(nutri_pivot.index, wash_pivot.index, health_pivot.index, immun_pivot.index)
year_range = st.sidebar.slider("Rentang Tahun", min_value=min_year, max_value=max_year, value=(min_year, max_year), step=1)
yr_mask = slice(year_range[0], year_range[1])

# Mapping KODE — NAMA (Imun)
immun_codes = []
if {"GHO (CODE)","GHO (DISPLAY)"}.issubset(immun_clean.columns):
    codes_df = immun_clean[["GHO (CODE)","GHO (DISPLAY)"]].drop_duplicates()
    # Beberapa kode lama (contoh) yang kadang tidak ada nama → tambahkan manual jika mau
    code_alias_extra = {
        "WHS8_110": "Measles-containing-vaccine first-dose (MCV1) immunization coverage among 1-year-olds (%)",
        "WHS3_42":  "(nama imunisasi tidak tersedia)",
        "WHS3_50":  "(nama imunisasi tidak tersedia)"
    }
    codes_df["GHO (DISPLAY)"] = codes_df.apply(
        lambda r: r["GHO (DISPLAY)"] if isinstance(r["GHO (DISPLAY)"], str) and r["GHO (DISPLAY)"].strip()
        else code_alias_extra.get(str(r["GHO (CODE)"]), "(nama imunisasi tidak tersedia)"),
        axis=1
    )
    immun_codes = sorted([fmt_code_name(c, d) for c, d in codes_df.values])

# Dropdown Nutrition label (bukan ketik) — tampilkan semua indikator Nutrition yang ada
nutri_labels = sorted([c for c in nutri_pivot.columns]) if not nutri_pivot.empty else []

# Default pilihan
default_immun_label = None
for lbl in immun_codes:
    if lbl.startswith("WHS8_110"):
        default_immun_label = lbl
        break
if default_immun_label is None and immun_codes:
    default_immun_label = immun_codes[0]

default_nutri_label = None
# Prioritaskan label yang mengandung 'underweight' atau 'stunting'
prio = [t for t in nutri_labels if "underweight" in str(t).lower()] \
    or [t for t in nutri_labels if "stunting" in str(t).lower()]
if prio:
    default_nutri_label = prio[0]
elif nutri_labels:
    default_nutri_label = nutri_labels[0]

# =========================
# Tabs
# =========================
tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9 = st.tabs([
    "🏠 Ringkasan",
    "❓ EDA 1: Gizi vs Imunisasi",
    "❓ EDA 2: WASH vs Imunisasi",
    "❓ EDA 3: Urban vs Rural (Sanitasi)",
    "📌 EDA 4: Top Hubungan Gizi ↔ Imunisasi",
    "🧭 Visualisasi Lanjutan",
    "📦 Distribusi & Volatilitas",
    "🧩 Ketersediaan Data & Tren",
    "🎯 Prediksi MCV1"
])

# =========================
# TAB 1: Ringkasan
# =========================
with tab1:
    st.subheader("Ringkasan Dataset")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Indikator Gizi", len(nutri_pivot.columns))
    c2.metric("Indikator WASH", len(wash_pivot.columns))
    c3.metric("Indikator Health", len(health_pivot.columns))
    c4.metric("Indikator Imunisasi", len(immun_pivot.columns))

    st.write("**Contoh (nilai rata-rata per indikator/tahun):**")
    min_cov = st.slider("Minimum kelengkapan kolom yang ditampilkan (% terisi)", 0, 100, 10, 5)/100.0

    def _trim(pvt):
        if pvt is None or pvt.empty:
            return pd.DataFrame()
        tmp = pvt.loc[yr_mask].copy()
        if tmp.empty:
            return tmp
        coverage = 1 - tmp.isna().mean()
        keep_cols = coverage[coverage >= min_cov].index
        tmp = tmp.loc[:, keep_cols]
        return tmp.fillna("")
    blocks = []
    if not nutri_pivot.empty:  blocks.append(("Nutrition", _trim(nutri_pivot).head(10)))
    if not wash_pivot.empty:   blocks.append(("WASH", _trim(wash_pivot).head(10)))
    if not health_pivot.empty: blocks.append(("Health", _trim(health_pivot).head(10)))
    if not immun_pivot.empty:  blocks.append(("Immun", _trim(immun_pivot).head(10)))

    if blocks:
        st.dataframe(pd.concat(dict(blocks), axis=1))
    else:
        st.warning("Tidak ada data pada rentang tahun ini. Coba geser slider ke periode lain.")

# =========================
# TAB 2: EDA 1 — Gizi vs Imunisasi (match Colab, bisa Keyword ATAU Spesifik)
# =========================
with tab2:
    st.subheader("EDA 1 — Apakah Gizi berkorelasi dengan Cakupan Imunisasi?")

    if not immun_codes:
        st.info("Dataset imunisasi belum memiliki kode yang cukup.")
    else:
        # --- Cara pilih indikator Gizi ---
        mode_gizi = st.radio(
            "Mode pemilihan indikator Gizi",
            ["Kata kunci (contains)", "Indikator spesifik"],
            horizontal=True,
            key="eda1_mode_gizi"
        )

        if mode_gizi == "Kata kunci (contains)":
            # kata kunci default: underweight
            kw = st.text_input(
                "Kata kunci Gizi (dipakai .str.contains pada GHO (DISPLAY))",
                value="underweight",
                key="eda1_kw"
            ).strip()

            if kw == "":
                st.warning("Masukkan kata kunci terlebih dulu.")
                s_nut = pd.Series(dtype=float)
            else:
                # Ambil dari tabel mentah nutrition_clean → filter yg mengandung keyword → rata-rata per tahun
                mask = nutrition_clean["GHO (DISPLAY)"].astype(str).str.contains(kw, case=False, na=False)
                s_nut = (nutrition_clean.loc[mask]
                                    .groupby("YEAR (DISPLAY)")["Value_clean"]
                                    .mean())
        else:
            # Indikator spesifik dari pivot Nutrition (seperti sebelumnya)
            if not nutri_labels:
                st.info("Tidak ada indikator Nutrition di pivot.")
                s_nut = pd.Series(dtype=float)
            else:
                nutri_label = st.selectbox(
                    "Pilih 1 indikator Gizi (GHO DISPLAY)",
                    options=nutri_labels,
                    index=nutri_labels.index(default_nutri_label) if default_nutri_label in nutri_labels else 0,
                    key="eda1_nutri_spec"
                )
                s_nut = nutri_pivot.get(nutri_label)

        # Batasi ke rentang tahun
        if s_nut is not None and not s_nut.empty:
            s_nut = s_nut.loc[yr_mask]
        else:
            s_nut = pd.Series(dtype=float)

        # --- Pilih target imunisasi lewat GHO CODE (KODE — Nama) ---
        immun_label = st.selectbox(
            "Pilih Kode Imunisasi (GHO CODE — Nama)",
            options=immun_codes,
            index=immun_codes.index(default_immun_label) if default_immun_label in immun_codes else 0,
            key="eda1_immun_label_final"
        )
        immun_code = parse_code_from_label(immun_label)

        # Ambil seri imunisasi dari tabel mentah imunisasi → rata-rata per tahun per KODE
        s_imm = (immun_clean.loc[immun_clean["GHO (CODE)"] == immun_code]
                             .groupby("YEAR (DISPLAY)")["Value_clean"]
                             .mean())
        s_imm = s_imm.loc[yr_mask] if not s_imm.empty else pd.Series(dtype=float)

        # --- Korelasi ketat (match Colab): intersect tahun & drop NaN di KEDUANYA ---
        r, n, pair = compute_corr_strict(s_nut, s_imm)

        if n < 2:
            st.info("Tidak cukup overlap tahun untuk menghitung korelasi pada kombinasi ini.")
        else:
            st.markdown(f"**Korelasi Pearson (match Colab)** = **{r:.3f}** • Overlap tahun = **{n}**")

            # Scatter + garis tren merah
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=pair["X"], y=pair["Y"], mode="markers",
                text=pair["YEAR"].astype(str),
                hovertemplate="Tahun=%{text}<br>X (Gizi)=%{x:.2f}<br>Y (Imunisasi)=%{y:.2f}<extra></extra>",
                name="Data"
            ))
            xs, ys = regression_line(pair["X"].values, pair["Y"].values)
            if xs is not None:
                fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines",
                                         name="Garis Tren (OLS)", line=dict(color="red")))
            # Label sumbu X untuk kedua mode
            x_label = f"Gizi (keyword: {kw})" if mode_gizi == "Kata kunci (contains)" else str(nutri_label)
            fig.update_layout(
                title=f"Hubungan Gizi vs Imunisasi — {immun_label}",
                xaxis_title=x_label,
                yaxis_title=str(immun_label),
                template="plotly_white"
            )
            st.plotly_chart(fig, use_container_width=True)

            # Tren tahun ke tahun
            pair_sorted = pair.sort_values("YEAR")
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=pair_sorted["YEAR"], y=pair_sorted["X"],
                                      mode="lines+markers",
                                      name=x_label))
            fig2.add_trace(go.Scatter(x=pair_sorted["YEAR"], y=pair_sorted["Y"],
                                      mode="lines+markers",
                                      name=str(immun_label)))
            fig2.update_layout(title="Tren Tahun ke Tahun",
                               xaxis_title="Tahun", yaxis_title="Nilai",
                               template="plotly_white")
            st.plotly_chart(fig2, use_container_width=True)


# =========================
# TAB 3: EDA 2 — WASH vs Imunisasi (dua mode: Gabung / Spesifik)
# =========================
with tab3:
    st.subheader("EDA 2 — Apakah WASH (air & sanitasi) berhubungan dengan Imunisasi?")

    if wash_clean.empty or immun_clean.empty or not immun_codes:
        st.info("Dataset WASH/Imunisasi belum cukup.")
    else:
        # Pilih mode perhitungan
        mode = st.radio(
            "Pilih Mode Perhitungan",
            ["Gabung (mean semua indikator WASH per tahun) — match Colab", "Spesifik indikator WASH"],
            horizontal=False,
            key="eda2_mode_radio"
        )

        # Pilih kode imunisasi (CODE — NAME), default ke WHS8_110 (MCV1) jika ada
        immun_label2 = st.selectbox(
            "Pilih Kode Imunisasi (GHO CODE — NAME)",
            options=immun_codes,
            index=immun_codes.index(default_immun_label) if default_immun_label in immun_codes else 0,
            key="eda2_immun_label"
        )
        immun_code2 = parse_code_from_label(immun_label2)

        # Target imunisasi: mean per tahun untuk kode terpilih
        s_imm2 = (
            immun_clean.loc[immun_clean["GHO (CODE)"] == immun_code2]
            .groupby("YEAR (DISPLAY)")["Value_clean"]
            .mean()
        )

        if mode.startswith("Gabung"):
            # =======================
            # MODE 1: Gabung (mean semua indikator WASH per tahun) — match Colab
            # =======================
            s_wash_x = (
                wash_clean
                .groupby("YEAR (DISPLAY)")["Value_clean"]
                .mean()
            )

            # batasi rentang tahun dari slider
            s_wash_x = s_wash_x.loc[yr_mask] if not s_wash_x.empty else pd.Series(dtype=float)
            s_imm2   = s_imm2.loc[yr_mask]   if not s_imm2.empty   else pd.Series(dtype=float)

            # korelasi strict (intersect tahun + drop NaN) → ini yang match Colab (ekspektasi ~ 0.224 untuk MCV1)
            r2, n2, pair2 = compute_corr_strict(s_wash_x, s_imm2)

            if n2 < 2 or np.isnan(r2):
                st.info("Tidak cukup overlap tahun untuk menghitung korelasi pada kombinasi ini.")
            else:
                st.markdown(
                    f"**Korelasi Pearson (MATCH Colab)** = **{r2:.3f}**  •  Overlap tahun = **{n2}**  \n"
                    f"_Catatan:_ WASH dihitung sebagai **rata-rata semua indikator per tahun**."
                )

                # Scatter + regresi merah
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=pair2["X"], y=pair2["Y"], mode="markers",
                    text=pair2["YEAR"].astype(str),
                    hovertemplate="Tahun=%{text}<br>WASH (mean)=%{x:.2f}<br>Imunisasi=%{y:.2f}<extra></extra>",
                    name="Data"
                ))
                xs, ys = regression_line(pair2["X"].values, pair2["Y"].values)
                if xs is not None:
                    fig.add_trace(go.Scatter(
                        x=xs, y=ys, mode="lines",
                        name="Regresi (merah)", line=dict(color="red")
                    ))
                fig.update_layout(
                    title=f"Hubungan WASH (mean semua indikator) vs {immun_label2}",
                    xaxis_title="WASH_Value (mean semua indikator per tahun)",
                    yaxis_title=immun_label2,
                    template="plotly_white"
                )
                st.plotly_chart(fig, use_container_width=True)

                # Tren
                pair2_sorted = pair2.sort_values("YEAR")
                fig2 = go.Figure()
                fig2.add_trace(go.Scatter(
                    x=pair2_sorted["YEAR"], y=pair2_sorted["X"],
                    mode="lines+markers", name="WASH (mean semua indikator)"
                ))
                fig2.add_trace(go.Scatter(
                    x=pair2_sorted["YEAR"], y=pair2_sorted["Y"],
                    mode="lines+markers", name=immun_label2
                ))
                fig2.update_layout(
                    title="Tren Tahun ke Tahun: WASH (mean) vs Imunisasi",
                    xaxis_title="Tahun", yaxis_title="Nilai",
                    template="plotly_white"
                )
                st.plotly_chart(fig2, use_container_width=True)

        else:
            # =======================
            # MODE 2: Spesifik indikator WASH
            # =======================
            wash_label = st.selectbox(
                "Pilih Indikator WASH (GHO DISPLAY)",
                options=sorted(wash_pivot.columns.tolist()),
                key="eda2_wash_label_specific"
            )

            s_wash_specific = wash_pivot.get(wash_label)

            # batasi rentang tahun dari slider
            s_wash_specific = s_wash_specific.loc[yr_mask] if s_wash_specific is not None else pd.Series(dtype=float)
            s_imm2          = s_imm2.loc[yr_mask]          if not s_imm2.empty           else pd.Series(dtype=float)

            r2, n2, pair2 = compute_corr_strict(s_wash_specific, s_imm2)

            if n2 < 2 or np.isnan(r2):
                st.info("Tidak cukup overlap tahun untuk menghitung korelasi pada kombinasi ini.")
            else:
                st.markdown(
                    f"**Korelasi Pearson** = **{r2:.3f}**  •  Overlap tahun = **{n2}**  \n"
                    f"_Catatan:_ WASH memakai **indikator spesifik**: **{wash_label}**."
                )

                # Scatter + regresi merah
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=pair2["X"], y=pair2["Y"], mode="markers",
                    text=pair2["YEAR"].astype(str),
                    hovertemplate="Tahun=%{text}<br>WASH=%{x:.2f}<br>Imunisasi=%{y:.2f}<extra></extra>",
                    name="Data"
                ))
                xs, ys = regression_line(pair2["X"].values, pair2["Y"].values)
                if xs is not None:
                    fig.add_trace(go.Scatter(
                        x=xs, y=ys, mode="lines",
                        name="Regresi (merah)", line=dict(color="red")
                    ))
                fig.update_layout(
                    title=f"Hubungan {wash_label} vs {immun_label2}",
                    xaxis_title=str(wash_label),
                    yaxis_title=immun_label2,
                    template="plotly_white"
                )
                st.plotly_chart(fig, use_container_width=True)

                # Tren
                pair2_sorted = pair2.sort_values("YEAR")
                fig2 = go.Figure()
                fig2.add_trace(go.Scatter(
                    x=pair2_sorted["YEAR"], y=pair2_sorted["X"],
                    mode="lines+markers", name=str(wash_label)
                ))
                fig2.add_trace(go.Scatter(
                    x=pair2_sorted["YEAR"], y=pair2_sorted["Y"],
                    mode="lines+markers", name=immun_label2
                ))
                fig2.update_layout(
                    title="Tren Tahun ke Tahun",
                    xaxis_title="Tahun", yaxis_title="Nilai",
                    template="plotly_white"
                )
                st.plotly_chart(fig2, use_container_width=True)

# =========================
# TAB 3: EDA 3 — Urban vs Rural (Sanitasi) (mode gabungan & spesifik)
# =========================
with tab4:
    st.subheader("EDA 3 — Perbedaan Akses Sanitasi: Urban vs Rural")

    if not {"DIMENSION (CODE)","YEAR (DISPLAY)","Value_clean","GHO (DISPLAY)"}.issubset(wash_clean.columns):
        st.warning("Kolom DIMENSION (CODE) / YEAR (DISPLAY) / Value_clean / GHO (DISPLAY) tidak lengkap di WASH.")
    else:
        # Filter hanya Urban & Rural + rentang tahun slider
        base_mask = wash_clean["DIMENSION (CODE)"].isin(["RESIDENCEAREATYPE_URB","RESIDENCEAREATYPE_RUR"]) & \
                    wash_clean["YEAR (DISPLAY)"].between(year_range[0], year_range[1])
        df_ur = wash_clean.loc[base_mask].copy()

        if df_ur.empty:
            st.info("Tidak ada data Urban/Rural pada rentang tahun ini.")
        else:
            mode = st.radio(
                "Pilih Mode Analisis",
                ["Gabungan semua indikator", "Spesifik indikator Urban/Rural"],
                key="eda3_mode"
            )

            # Helper untuk label wilayah
            label_map = {
                "RESIDENCEAREATYPE_URB": "Urban",
                "RESIDENCEAREATYPE_RUR": "Rural"
            }

            if mode == "Gabungan semua indikator":
                st.caption("Mode ini menghitung statistik **rata-rata lintas semua indikator WASH** pada masing-masing wilayah (Urban vs Rural) untuk rentang tahun terpilih.")

                # ---------- Statistik gabungan ----------
                grp = (df_ur.groupby("DIMENSION (CODE)")["Value_clean"]
                           .describe()[["count","mean","std","min","25%","50%","75%","max"]])
                # tampilkan tabel
                st.write("**Statistik deskriptif (gabungan semua indikator):**")
                st.dataframe(grp)

                # Bar rata-rata gabungan
                mean_df = grp["mean"].reset_index()
                mean_df["Wilayah"] = mean_df["DIMENSION (CODE)"].map(label_map)
                fig_bar = px.bar(
                    mean_df, x="Wilayah", y="mean",
                    labels={"mean":"Rata-rata (%)"},
                    title="Rata-rata Akses Sanitasi (Gabungan Semua Indikator) — Urban vs Rural"
                )
                st.plotly_chart(fig_bar, use_container_width=True)

                # ---------- Tren gabungan per tahun ----------
                st.markdown("---")
                st.write("**Tren gabungan per tahun** (rata-rata semua indikator WASH di masing-masing wilayah).")
                by_year = (df_ur.groupby(["YEAR (DISPLAY)", "DIMENSION (CODE)"])["Value_clean"]
                               .mean().reset_index())
                by_year["Wilayah"] = by_year["DIMENSION (CODE)"].map(label_map)

                fig_line = px.line(
                    by_year, x="YEAR (DISPLAY)", y="Value_clean", color="Wilayah",
                    markers=True, title="Tren Rata-rata (Gabungan) per Tahun — Urban vs Rural",
                    labels={"YEAR (DISPLAY)":"Tahun", "Value_clean":"Rata-rata (%)"}
                )
                st.plotly_chart(fig_line, use_container_width=True)

                # ---------- Gap Urban - Rural per tahun ----------
                st.write("**Gap (Urban − Rural) per tahun** — nilai positif artinya Urban > Rural.")
                # pivot agar mudah hitung selisih
                pvt = by_year.pivot(index="YEAR (DISPLAY)", columns="Wilayah", values="Value_clean")
                if {"Urban","Rural"}.issubset(set(pvt.columns)):
                    pvt = pvt.sort_index()
                    pvt["Gap (Urban - Rural)"] = pvt["Urban"] - pvt["Rural"]
                    fig_gap = px.line(
                        pvt.reset_index(), x="YEAR (DISPLAY)", y="Gap (Urban - Rural)", markers=True,
                        title="Tren Gap Urban − Rural (Gabungan Semua Indikator)",
                        labels={"YEAR (DISPLAY)":"Tahun", "Gap (Urban - Rural)":"Selisih (poin persentase)"}
                    )
                    st.plotly_chart(fig_gap, use_container_width=True)
                else:
                    st.info("Tidak lengkap nilai Urban/Rural untuk menghitung gap gabungan.")

            else:
                # ================== Mode Spesifik indikator ==================
                st.caption("Mode ini menampilkan **perbandingan Urban vs Rural untuk 1 indikator WASH tertentu** serta trennya per tahun.")
                wash_disp_options = sorted(df_ur["GHO (DISPLAY)"].dropna().unique().tolist())
                sel_wash_disp = st.selectbox(
                    "Pilih indikator WASH (GHO DISPLAY)",
                    options=wash_disp_options, key="eda3_wash_disp_specific"
                )

                dfi = df_ur.loc[df_ur["GHO (DISPLAY)"] == sel_wash_disp].copy()
                if dfi.empty:
                    st.info("Tidak ada data untuk indikator tersebut pada rentang tahun ini.")
                else:
                    # ---------- Statistik spesifik indikator ----------
                    grp = (dfi.groupby("DIMENSION (CODE)")["Value_clean"]
                              .describe()[["count","mean","std","min","25%","50%","75%","max"]])
                    st.write(f"**Statistik deskriptif — {sel_wash_disp}**")
                    st.dataframe(grp)

                    mean_df = grp["mean"].reset_index()
                    mean_df["Wilayah"] = mean_df["DIMENSION (CODE)"].map(label_map)
                    fig_bar = px.bar(
                        mean_df, x="Wilayah", y="mean",
                        labels={"mean":"Rata-rata (%)"},
                        title=f"Rata-rata Akses Sanitasi — Urban vs Rural — {sel_wash_disp}"
                    )
                    st.plotly_chart(fig_bar, use_container_width=True)

                    # ---------- Tren spesifik indikator per tahun ----------
                    st.markdown("---")
                    st.write("**Tren per tahun** untuk indikator terpilih (Urban vs Rural).")
                    by_year = (dfi.groupby(["YEAR (DISPLAY)","DIMENSION (CODE)"])["Value_clean"]
                                  .mean().reset_index())
                    by_year["Wilayah"] = by_year["DIMENSION (CODE)"].map(label_map)

                    fig_line = px.line(
                        by_year, x="YEAR (DISPLAY)", y="Value_clean", color="Wilayah",
                        markers=True,
                        title=f"Tren per Tahun — {sel_wash_disp} — Urban vs Rural",
                        labels={"YEAR (DISPLAY)":"Tahun", "Value_clean":"Nilai (%)"}
                    )
                    st.plotly_chart(fig_line, use_container_width=True)

                    # ---------- Gap spesifik indikator per tahun ----------
                    st.write("**Gap (Urban − Rural) per tahun** — indikator terpilih.")
                    pvt = by_year.pivot(index="YEAR (DISPLAY)", columns="Wilayah", values="Value_clean")
                    if {"Urban","Rural"}.issubset(set(pvt.columns)):
                        pvt = pvt.sort_index()
                        pvt["Gap (Urban - Rural)"] = pvt["Urban"] - pvt["Rural"]
                        fig_gap = px.line(
                            pvt.reset_index(), x="YEAR (DISPLAY)", y="Gap (Urban - Rural)", markers=True,
                            title=f"Tren Gap Urban − Rural — {sel_wash_disp}",
                            labels={"YEAR (DISPLAY)":"Tahun", "Gap (Urban - Rural)":"Selisih (poin persentase)"}
                        )
                        st.plotly_chart(fig_gap, use_container_width=True)
                    else:
                        st.info("Tidak lengkap nilai Urban/Rural untuk menghitung gap indikator ini.")

# =========================
# TAB 5: EDA 4 — Top Hubungan Gizi ↔ Imunisasi (2 mode: Korelasi / Selisih Absolut)
# =========================
with tab5:
    st.subheader("EDA 4 — Indikator Gizi mana yang paling kuat hubungannya dengan indikator Imunisasi?")

    if nutri_pivot.empty and nutrition_clean.empty:
        st.warning("Dataset Nutrition kosong.")
    elif immun_pivot.empty and immun_clean.empty:
        st.warning("Dataset Immunization kosong.")
    else:
        # Pilih mode perhitungan
        mode_calc = st.radio(
            "Pilih Metode Perhitungan",
            ["Korelasi (Pearson)", "Selisih Absolut (Difference)"],
            key="eda4_modecalc"
        )

        if mode_calc == "Korelasi (Pearson)":
            # ===== Mode 1: Korelasi berbasis seri tahunan (match Streamlit sebelumnya)
            colA, colB, colC = st.columns(3)
            top_k = colA.number_input("Tampilkan Top-K pasangan", 5, 100, 15, 5, key="eda4_topk_corr")
            min_overlap = colB.number_input("Minimal tahun overlap", 3, 25, 5, 1, key="eda4_minov")
            sort_mode = colC.selectbox("Urut berdasarkan", ["|korelasi| terbesar","korelasi positif saja","korelasi negatif saja"], key="eda4_sort_corr")

            rows = []
            for ncol in nutri_pivot.columns:
                for icol in immun_pivot.columns:
                    # gabung berdasar tahun (inner), drop NA
                    pair = nutri_pivot[[ncol]].join(immun_pivot[[icol]], how="inner").loc[yr_mask].dropna()
                    if len(pair) >= min_overlap:
                        rows.append({
                            "Nutri": ncol,
                            "Immun": icol,
                            "n_overlap": len(pair),
                            "pearson_corr": pair[ncol].corr(pair[icol])
                        })

            if not rows:
                st.info("Tidak cukup overlap tahun untuk menghitung korelasi pada rentang tahun ini.")
            else:
                res = pd.DataFrame(rows)
                if sort_mode == "|korelasi| terbesar":
                    res["sorter"] = res["pearson_corr"].abs()
                    res = res.sort_values(["sorter","n_overlap"], ascending=[False,False])
                elif sort_mode == "korelasi positif saja":
                    res = res[res["pearson_corr"]>0].sort_values(["pearson_corr","n_overlap"], ascending=[False,False])
                else:  # korelasi negatif saja
                    res = res[res["pearson_corr"]<0].sort_values(["pearson_corr","n_overlap"], ascending=[True,False])

                top = res.head(top_k)
                st.dataframe(top, use_container_width=True)

                # Bar horizontal
                top_vis = top.copy()
                top_vis["pair"] = top_vis["Nutri"].str.slice(0,60) + " ↔ " + top_vis["Immun"].str.slice(0,60)
                fig_barh = px.bar(
                    top_vis.sort_values("pearson_corr"),
                    x="pearson_corr", y="pair",
                    color="n_overlap", orientation="h",
                    title="Top Hubungan Terkuat (Pearson Corr)",
                    labels={"pearson_corr":"Korelasi (r)","pair":"Pasangan Indikator","n_overlap":"Overlap Tahun"}
                )
                st.plotly_chart(fig_barh, use_container_width=True)

        else:
            # ===== Mode 2: Selisih Absolut (Difference) — match kode Colab
            st.caption("Mode ini menghitung selisih absolut antara **rata-rata** indikator Gizi dan Imunisasi (seperti di Colab).")
            use_year_filter = st.checkbox(
                "Gunakan rentang tahun slider (jika dicentang, hanya tahun di rentang slider yang dihitung)",
                value=False, key="eda4_use_years"
            )

            # Siapkan subset sesuai pilihan tahun (default: semua tahun, agar sama dengan Colab)
            if use_year_filter and "YEAR (DISPLAY)" in nutrition_clean.columns and "YEAR (DISPLAY)" in immun_clean.columns:
                nut_src = nutrition_clean[nutrition_clean["YEAR (DISPLAY)"].between(yr_mask.start, yr_mask.stop)]
                imm_src = immun_clean[immun_clean["YEAR (DISPLAY)"].between(yr_mask.start, yr_mask.stop)]
            else:
                nut_src = nutrition_clean
                imm_src = immun_clean

            # Agregasi rata-rata per indikator (tanpa dimensi tahun) → persis seperti Colab
            nutri_ind = nut_src.groupby(['GHO (CODE)', 'GHO (DISPLAY)'], as_index=False)['Value_clean'].mean()
            nutri_ind.rename(columns={'Value_clean': 'Nutrition_Value'}, inplace=True)

            immun_ind = imm_src.groupby(['GHO (CODE)', 'GHO (DISPLAY)'], as_index=False)['Value_clean'].mean()
            immun_ind.rename(columns={'Value_clean': 'Immun_Value'}, inplace=True)

            # Cross join dan hitung Difference
            pairs_sorted = nutri_ind.merge(immun_ind, how='cross', suffixes=('_Nutri', '_Immun'))
            pairs_sorted['Difference'] = (pairs_sorted['Nutrition_Value'] - pairs_sorted['Immun_Value']).abs()
            pairs_sorted = pairs_sorted.sort_values('Difference', ascending=True)

            top_k_diff = st.number_input("Tampilkan Top-K (Difference terkecil)", 5, 100, 15, 5, key="eda4_topk_diff")
            top_diff = pairs_sorted.head(top_k_diff)

            st.dataframe(top_diff, use_container_width=True)

            # Visualisasi bar Difference
            top_diff["pair"] = (
                top_diff["GHO (DISPLAY)_Nutri"].str.slice(0,60) +
                " ↔ " +
                top_diff["GHO (DISPLAY)_Immun"].str.slice(0,60)
            )
            fig_diff = px.bar(
                top_diff.sort_values("Difference"),
                x="Difference", y="pair", orientation="h",
                title="Top Pasangan dengan Selisih Absolut Terkecil (Difference)",
                labels={"Difference":"Selisih Absolut", "pair":"Pasangan Indikator"}
            )
            st.plotly_chart(fig_diff, use_container_width=True)

# =========================
# TAB 6: Visualisasi Lanjutan (MATCH COLAB)
# =========================
with tab6:
    st.subheader("Visualisasi Lanjutan: Korelasi Global & Tren Multi Indikator (Match Colab)")

    # --- 1) SUSUN DATA PERSIS SEPERTI DI COLAB ---
    # Ambil kolom [YEAR (DISPLAY), Value_clean] dari tiap domain,
    # lalu gabungkan SECARA POSISIONAL (axis=1) TANPA menyelaraskan tahun.
    # Ini yang membuat hasil corr() sama persis dengan notebook.
    def _take(df, new_name):
        sub = df[["YEAR (DISPLAY)", "Value_clean"]].copy()
        sub.rename(columns={"Value_clean": new_name}, inplace=True)
        return sub.reset_index(drop=True)  # penting: posisional

    parts = [
        _take(nutrition_clean, "Nutrition_Value"),
        _take(wash_clean,      "WASH_Value"),
        _take(health_clean,    "Health_Value"),
        _take(immun_clean,     "Immun_Value"),
    ]
    df_combined = pd.concat(parts, axis=1)
    # buang duplikat kolom tahun, pertahankan yang pertama
    df_combined = df_combined.loc[:, ~df_combined.columns.duplicated()]

    # pastikan numerik
    for c in ["Nutrition_Value", "WASH_Value", "Health_Value", "Immun_Value"]:
        df_combined[c] = pd.to_numeric(df_combined[c], errors="coerce")

    # --- 2) KORELASI: langsung ke seluruh dataframe mentah (pairwise NaN), sama seperti di Colab ---
    corr_matrix = df_combined.select_dtypes(include="number").corr(method="pearson", min_periods=1)

    # --- 3) TAMPILKAN HEATMAP KORELASI ---
    z = corr_matrix.values
    axes = corr_matrix.columns.tolist()
    fig_hm = ff.create_annotated_heatmap(
        z, x=axes, y=axes, colorscale="YlGnBu", zmin=-1, zmax=1,
        annotation_text=np.round(z, 2).astype(str), showscale=True
    )
    fig_hm.update_layout(title="Heatmap Korelasi Antar Faktor (rata-rata per kolom mentah, match Colab)")
    st.plotly_chart(fig_hm, use_container_width=True)

    # --- 4) CETAK 'Korelasi terhadap Cakupan Imunisasi' seperti di Colab ---
    if "Immun_Value" in corr_matrix.columns:
        corr_to_immun = corr_matrix["Immun_Value"].sort_values(ascending=False).to_frame("r")
        st.markdown("**Korelasi terhadap Cakupan Imunisasi (Immun_Value):**")
        st.dataframe(corr_to_immun)

    # --- 5) TREN: baru dikelompokkan per tahun lalu dirata-ratakan (sesuai Colab) ---
    # Perhatikan: tren juga mengikuti data gabungan POSISIONAL, kemudian groupby tahun.
    df_trend = df_combined.groupby("YEAR (DISPLAY)", as_index=False).mean(numeric_only=True)

    if df_trend.empty:
        st.info("Data tidak cukup untuk visual lanjutan pada kombinasi ini. Coba cek file CLEAN.")
    else:
        fig_tr = go.Figure()
        for col, name in [
            ("Nutrition_Value", "Gizi"),
            ("WASH_Value", "Sanitasi"),
            ("Health_Value", "Kesehatan"),
            ("Immun_Value", "Imunisasi"),
        ]:
            if col in df_trend.columns:
                fig_tr.add_trace(go.Scatter(
                    x=df_trend["YEAR (DISPLAY)"], y=df_trend[col],
                    mode="lines+markers", name=name
                ))
        fig_tr.update_layout(
            title="Tren Multi-Indikator Kesehatan di Indonesia (per Tahun)",
            xaxis_title="Tahun", yaxis_title="Nilai Rata-rata (%)",
            template="plotly_white"
        )
        st.plotly_chart(fig_tr, use_container_width=True)

# =========================
# TAB 7: Distribusi & Volatilitas
# =========================
with tab7:
    st.subheader("Distribusi Nilai & Volatilitas Indikator")
    domain = st.radio("Pilih domain indikator:", ["Nutrition","WASH","Health","Immunization"], horizontal=True, key="dist_domain")
    pvt = {"Nutrition":nutri_pivot, "WASH":wash_pivot, "Health":health_pivot, "Immunization":immun_pivot}[domain]
    if pvt.empty:
        st.warning(f"Tidak ada data untuk domain {domain}.")
    else:
        sel_col = st.selectbox(f"Pilih indikator {domain}", options=pvt.columns, key="dist_col")
        series = pvt.loc[yr_mask, sel_col].dropna()
        if series.empty:
            st.info("Tidak ada data pada rentang tahun ini.")
        else:
            fig_hist = px.histogram(series, nbins=min(20, max(5, series.size//2)),
                                    title=f"Histogram — {sel_col}", labels={"value":"Nilai","count":"Frekuensi"})
            st.plotly_chart(fig_hist, use_container_width=True)

            fig_box = px.box(series, points="all", title=f"Boxplot — {sel_col}", labels={"value":"Nilai"})
            st.plotly_chart(fig_box, use_container_width=True)

        st.markdown("---")
        st.write("**Ranking volatilitas (std dev) indikator dalam domain tersebut:**")
        vol = pvt.loc[yr_mask].std().sort_values(ascending=False).to_frame("std")
        st.dataframe(vol.head(15))

# =========================
# TAB 8: Ketersediaan Data & Tren
# =========================
with tab8:
    st.subheader("Ketersediaan Data & Tren Perubahan Indikator")

    # 8A. Heatmap ketersediaan
    st.markdown("### 🔎 Heatmap Ketersediaan (non-null) per Tahun–Indikator")
    dom = st.selectbox("Pilih domain untuk heatmap:", ["Nutrition","WASH","Health","Immunization"], key="avail_dom")
    pvt_h = {"Nutrition":nutri_pivot, "WASH":wash_pivot, "Health":health_pivot, "Immunization":immun_pivot}[dom]
    if pvt_h.empty:
        st.warning(f"Tidak ada data untuk domain {dom}.")
    else:
        avail = (~pvt_h.loc[yr_mask].isna()).astype(int)
        if avail.shape[0] == 0 or avail.shape[1] == 0:
            st.info("Tidak ada data pada rentang tahun ini.")
        else:
            fig_av = px.imshow(avail.T, aspect="auto", color_continuous_scale="Blues",
                               labels=dict(x="Tahun", y="Indikator", color="Ada Data (1/0)"),
                               title=f"Availability Matrix — {dom}")
            st.plotly_chart(fig_av, use_container_width=True)

    st.markdown("---")

    # 8B. Top naik/turun (slope)
    st.markdown("### 📈 Top Indikator Naik/Turun (Slope per Tahun)")
    dom2 = st.selectbox("Pilih domain tren:", ["Immunization","WASH","Nutrition","Health"], index=0, key="trend_dom")
    pvt_s = {"Nutrition":nutri_pivot, "WASH":wash_pivot, "Health":health_pivot, "Immunization":immun_pivot}[dom2]

    if pvt_s.empty:
        st.warning(f"Tidak ada data untuk domain {dom2}.")
    else:
        slopes = []
        for col in pvt_s.columns:
            s = year_slope(pvt_s.loc[yr_mask, col])
            if not np.isnan(s):
                slopes.append((col, s))
        if not slopes:
            st.info("Tidak cukup data untuk menghitung tren (butuh ≥3 titik).")
        else:
            sl_df = pd.DataFrame(slopes, columns=["indicator","slope"]).sort_values("slope", ascending=False)
            c1, c2 = st.columns(2)
            top_n = c1.slider("Top-N indikator naik", 3, 20, 10, 1, key="trend_top")
            bot_n = c2.slider("Top-N indikator turun", 3, 20, 10, 1, key="trend_bot")

            fig_up = px.bar(sl_df.head(top_n), x="slope", y="indicator", orientation="h",
                            title=f"Top {top_n} Tren Naik — {dom2}",
                            labels={"slope":"Slope (kenaikan/tahun)","indicator":"Indikator"})
            st.plotly_chart(fig_up, use_container_width=True)

            fig_dn = px.bar(sl_df.tail(bot_n).sort_values("slope"), x="slope", y="indicator", orientation="h",
                            title=f"Top {bot_n} Tren Turun — {dom2}",
                            labels={"slope":"Slope (penurunan/tahun)","indicator":"Indikator"})
            st.plotly_chart(fig_dn, use_container_width=True)

# =========================
# TAB 9: Prediksi MCV1
# =========================
with tab9:
    st.subheader("🎯 Prediksi Cakupan Imunisasi MCV1 (%) dari 8 Fitur")
    st.caption("Model: Random Forest dilatih dari data clean pada rentang tahun yang dipilih. Target = MCV1 (WHS8_110).")

    # --- Siapkan dataset modeling (mengikuti pipeline pre-modeling yang sudah dipilih) ---
    # 1) Pilih target = MCV1 (WHS8_110) → rata-rata per tahun
    mcv1_series = (immun_clean.loc[immun_clean["GHO (CODE)"]=="WHS8_110"]
                               .groupby("YEAR (DISPLAY)")["Value_clean"].mean())
    mcv1_series = mcv1_series.loc[yr_mask]

    # 2) Fitur yang digunakan (8 fitur final dari proses sebelumnya)
    feature_names = [
        "Low birth weight prevalence (%)",
        "Population using safely managed drinking-water services (%)",
        "Prevalence of underweight among adults, BMI < 18 (age-standardized estimate) (%)",
        "Prevalence of underweight among adults, BMI < 18 (crude estimate) (%)",
        "Prevalence of obesity among children and adolescents, BMI > +2 standard deviations above the median (crude estimate) (%)",
        "Population using at least basic sanitation services (%)",
        "Prevalence of overweight among adults, BMI ≥ 25 (crude estimate) (%)",
        "Prevalence of overweight among adults, BMI ≥ 25 (age-standardized estimate) (%)",
    ]

    # Bangun pivot Nutrition & WASH dan ambil kolom fitur yang ada
    nut_pvt = pivot_by_indicator(nutrition_clean)
    wash_pvt = pivot_by_indicator(wash_clean)

    # Mapping beberapa nama yang mengandung entitas HTML: "≥"
    # Jika di dataset tercatat sebagai "&GreaterEqual;", ganti agar cocok:
    rename_map = {}
    for col in list(nut_pvt.columns):
        if "GreaterEqual" in str(col):
            rename_map[col] = str(col).replace("&GreaterEqual;", "≥")
    if rename_map:
        nut_pvt = nut_pvt.rename(columns=rename_map)

    # Gabungkan fitur (ambil dari nutrition + wash), index=YEAR
    fdf = pd.DataFrame(index=sorted(list(set(nut_pvt.index) | set(wash_pvt.index))))
    for fname in feature_names:
        if fname in nut_pvt.columns:
            fdf[fname] = nut_pvt[fname]
        elif fname in wash_pvt.columns:
            fdf[fname] = wash_pvt[fname]
        else:
            # jika kolom tidak ditemukan, isi NaN
            fdf[fname] = np.nan

    # Join target
    df_model = fdf.join(mcv1_series.to_frame("TARGET"), how="inner").loc[yr_mask].dropna()
    if df_model.empty or df_model.shape[0] < 8:
        st.warning("Data untuk modeling tidak cukup (butuh ≥8 baris setelah join fitur + target). Coba ubah rentang tahun.")
    else:
        st.write("**Contoh data modeling (head):**")
        st.dataframe(df_model.head())

        # --- Latih & evaluasi model ---
        if not SKLEARN_OK:
            st.error("scikit-learn belum terpasang. Jalankan:  pip install scikit-learn")
        else:
            # Split 80/20 acak (seperti di Colab)
            X = df_model[feature_names]
            y = df_model["TARGET"]
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            rf_model = RandomForestRegressor(n_estimators=200, max_depth=6, random_state=42)
            rf_model.fit(X_train, y_train)
            y_pred = rf_model.predict(X_test)

            r2  = r2_score(y_test, y_pred)
            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))

            c1, c2, c3 = st.columns(3)
            c1.metric("R²", f"{r2:.3f}")
            c2.metric("MAE", f"{mae:.3f}")
            c3.metric("RMSE", f"{rmse:.3f}")

            # Tampilkan feature importance
            fi = pd.DataFrame({"Feature": feature_names, "Importance": rf_model.feature_importances_})\
                    .sort_values("Importance", ascending=False)
            st.write("**Feature Importance (semakin besar → kontribusi lebih besar di model):**")
            st.dataframe(fi)

            # --- Form Prediksi Skenario ---
            st.markdown("---")
            st.subheader("🧮 Coba Prediksi Skenario")
            st.caption("Masukkan nilai (%) untuk 8 fitur di bawah ini, lalu klik **Prediksi**.")

            # Default = median dari data modeling
            med = X.median()

            c1, c2 = st.columns(2)
            lbw = c1.number_input("Low birth weight prevalence (%)", 0.0, 100.0, float(med[feature_names[0]]), 0.1, key="in_lbw")
            water = c2.number_input("Safely managed drinking-water (%)", 0.0, 100.0, float(med[feature_names[1]]), 0.1, key="in_water")

            under_as = c1.number_input("Underweight adults <18 (Age-Std) (%)", 0.0, 100.0, float(med[feature_names[2]]), 0.1, key="in_under_as")
            under_cr = c2.number_input("Underweight adults <18 (Crude) (%)", 0.0, 100.0, float(med[feature_names[3]]), 0.1, key="in_under_cr")

            ob_child = c1.number_input("Obesity children/adolescents (crude) (%)", 0.0, 100.0, float(med[feature_names[4]]), 0.1, key="in_ob_child")
            basic_san = c2.number_input("At least basic sanitation services (%)", 0.0, 100.0, float(med[feature_names[5]]), 0.1, key="in_san")

            over_cr = c1.number_input("Overweight adults ≥25 (Crude) (%)", 0.0, 100.0, float(med[feature_names[6]]), 0.1, key="in_over_cr")
            over_as = c2.number_input("Overweight adults ≥25 (Age-Std) (%)", 0.0, 100.0, float(med[feature_names[7]]), 0.1, key="in_over_as")

            if st.button("🔮 Prediksi MCV1", type="primary", use_container_width=True):
                row = np.array([[lbw, water, under_as, under_cr, ob_child, basic_san, over_cr, over_as]])
                y_hat = rf_model.predict(row)[0]
                st.success(f"✅ Prediksi Cakupan Imunisasi **MCV1**: **{y_hat:.2f}%**")
                