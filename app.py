from __future__ import annotations

import gzip
import io
import os
from dataclasses import replace

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_utils import (LABEL_BIN, BIN_DURASI, adalah_file_harian, agregasi_mentah,
                        estimasi_fraksi_mangkrak, muat_harian, seri_harian)
from model import (Parameter, faktor_mingguan, integrasi, kalibrasi_tau, kondisi_awal,
                   proyeksi_lambda, ringkas_kinerja, simulasi_harian, solusi_analitik,
                   tau_little, uji_kondisi_ekstrem, uji_konvergensi, validasi)

st.set_page_config(page_title="Simulasi Dinamika Pengaduan Layanan Publik",
                   page_icon="📨", layout="wide")

WARNA = {"aktual": "#374151", "sim": "#2563eb", "skenario": "#ea580c",
         "masuk": "#0891b2", "selesai": "#16a34a", "mangkrak": "#9333ea", "rk4": "#dc2626"}
PATH_DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "harian.csv.gz")


def tata_letak(fig, judul="", y="", tinggi=380):
    fig.update_layout(title=judul, height=tinggi, margin=dict(l=10, r=10, t=50, b=10),
                      yaxis_title=y, hovermode="x unified",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    return fig


def fmt(x, d=0):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "∞"
    return f"{x:,.{d}f}".replace(",", "_").replace(".", ",").replace("_", ".")


# ============================================================================ data
@st.cache_data(show_spinner="Memuat data harian…")
def baca_harian_dari_path(path):
    return muat_harian(path)


@st.cache_data(show_spinner="Mengolah file yang di-upload (bisa beberapa menit untuk file besar)…")
def baca_upload(isi: bytes, nama: str):
    if nama.endswith(".gz"):
        isi = gzip.decompress(isi)
    kolom = pd.read_csv(io.BytesIO(isi), nrows=0).columns
    if adalah_file_harian(kolom):
        return muat_harian(io.BytesIO(isi)), None
    return agregasi_mentah(io.BytesIO(isi))


@st.cache_data(show_spinner="Mengkalibrasi parameter τ…")
def kalibrasi_cache(lam, aktual, f, kapasitas, B0, M0, dt):
    p = Parameter(f_mangkrak=f, kapasitas=kapasitas)
    return kalibrasi_tau(lam, aktual, p, B0, M0, dt=dt)


st.sidebar.title("📨 Simulasi Pengaduan")
st.sidebar.caption("Dynamic System Modelling – NYC 311 Service Requests")

upload = st.sidebar.file_uploader("Upload data",
                                  type=["csv", "gz"])
info_agregasi = None
if upload is not None:
    try:
        data, info_agregasi = baca_upload(upload.getvalue(), upload.name)
    except Exception as e:  # noqa: BLE001
        st.error(f"Gagal membaca file: {e}")
        st.stop()
elif os.path.exists(PATH_DATA):
    data = baca_harian_dari_path(PATH_DATA)
else:
    st.title("Dinamika Akumulasi dan Penyelesaian Pengaduan Masyarakat")
    st.warning("Belum ada data. Upload CSV 311 dari Kaggle di sidebar, atau jalankan "
               "`python prep_data.py file_311.csv` lalu simpan hasilnya di `data/harian.csv.gz`.")
    st.stop()

# ---------------------------------------------------------------- filter
semua_jenis = sorted(data["jenis"].unique())
semua_borough = sorted(data["borough"].unique())
pilih_jenis = st.sidebar.multiselect("Jenis pengaduan", semua_jenis, default=semua_jenis)
pilih_borough = st.sidebar.multiselect("Wilayah (borough)", semua_borough, default=semua_borough)
if not pilih_jenis or not pilih_borough:
    st.warning("Pilih minimal satu jenis pengaduan dan satu wilayah.")
    st.stop()

try:
    seri = seri_harian(data, pilih_jenis, pilih_borough)
except ValueError as e:
    st.warning(str(e))
    st.stop()

tgl_min, tgl_max = seri.index.min().date(), seri.index.max().date()
awal_default = max(tgl_min, (seri.index.max() - pd.Timedelta(days=364)).date())
rentang = st.sidebar.slider("Jendela analisis (kalibrasi)", min_value=tgl_min, max_value=tgl_max,
                            value=(awal_default, tgl_max), format="DD/MM/YYYY")
jendela = seri.loc[pd.Timestamp(rentang[0]):pd.Timestamp(rentang[1])]
if len(jendela) < 14:
    st.warning("Jendela analisis terlalu pendek (minimal 14 hari).")
    st.stop()

st.sidebar.markdown("---")
st.sidebar.subheader("Pengaturan numerik")
dt = st.sidebar.select_slider("Langkah waktu dt (hari)", options=[1.0, 0.5, 0.25, 0.1, 0.05, 0.025, 0.01], value=0.025)
metode = st.sidebar.radio("Metode integrasi", ["euler", "rk4"], horizontal=True,
                          format_func=lambda m: {"euler": "Euler", "rk4": "Runge-Kutta 4"}[m])
batasi_kap = st.sidebar.checkbox("Batasi kapasitas penyelesaian (C)", value=False)
persentil_kap = st.sidebar.slider("C = persentil penyelesaian harian", 80, 100, 99,
                                  disabled=not batasi_kap)
sensor = st.sidebar.number_input("Masa sensor untuk fraksi mangkrak (hari)", 7, 365, 90)

# ---------------------------------------------------------------- estimasi parameter
f_est = estimasi_fraksi_mangkrak(seri, sensor)
kapasitas = float(np.percentile(jendela["selesai"], persentil_kap)) if batasi_kap else np.inf
B0, M0 = kondisi_awal(seri, jendela.index[0], f_est)
lam_hist = jendela["masuk"].to_numpy(float)
aktual = jendela["backlog_aktual"].to_numpy(float)
M_kira = M0 + f_est * np.cumsum(lam_hist)
tau_L = tau_little(jendela, M_kira)
tau_cal, rmse_cal = kalibrasi_cache(lam_hist, aktual, f_est, kapasitas, B0, M0, dt)
P_dasar = Parameter(tau=tau_cal, kapasitas=kapasitas, f_mangkrak=f_est)
sim = simulasi_harian(lam_hist, P_dasar, B0, M0, dt=dt, metode=metode)
sim.index = jendela.index

# ============================================================================ tampilan utama
st.title("Dinamika Akumulasi dan Penyelesaian Pengaduan Masyarakat pada Layanan Publik")
st.caption(f"Data: NYC 311 Service Requests · {fmt(len(data))} baris agregat · "
           f"periode {tgl_min:%d/%m/%Y} – {tgl_max:%d/%m/%Y} · jendela analisis "
           f"{rentang[0]:%d/%m/%Y} – {rentang[1]:%d/%m/%Y} ({len(jendela)} hari)")

tab_data, tab_model, tab_valid, tab_sken, tab_teori, tab_info = st.tabs(
    ["📊 Data", "🧩 Struktur Model", "✅ Kalibrasi & Validasi",
     "🔮 Skenario Kebijakan", "🧪 Uji Teori Numerik", "ℹ️ Metodologi"])

# ---------------------------------------------------------------- TAB DATA
with tab_data:
    if info_agregasi:
        with st.expander("Ringkasan pengolahan file upload"):
            st.json(info_agregasi)
    c = st.columns(5)
    c[0].metric("Pengaduan masuk", fmt(jendela["masuk"].sum()))
    c[1].metric("Pengaduan selesai", fmt(jendela["selesai"].sum()))
    c[2].metric("Rata-rata masuk/hari", fmt(jendela["masuk"].mean(), 1))
    n_dur = jendela["n_dur"].sum()
    c[3].metric("Rata-rata durasi selesai", f"{fmt(jendela['dur_sum'].sum() / n_dur, 2)} hari" if n_dur else "–")
    c[4].metric("Fraksi mangkrak (f)", f"{fmt(100 * f_est, 2)} %")

    fig = go.Figure()
    fig.add_scatter(x=jendela.index, y=jendela["masuk"], name="Masuk (harian)",
                    line=dict(color=WARNA["masuk"], width=1), opacity=0.4)
    fig.add_scatter(x=jendela.index, y=jendela["selesai"], name="Selesai (harian)",
                    line=dict(color=WARNA["selesai"], width=1), opacity=0.4)
    fig.add_scatter(x=jendela.index, y=jendela["masuk"].rolling(7).mean(), name="Masuk (rerata 7 hari)",
                    line=dict(color=WARNA["masuk"], width=2.5))
    fig.add_scatter(x=jendela.index, y=jendela["selesai"].rolling(7).mean(), name="Selesai (rerata 7 hari)",
                    line=dict(color=WARNA["selesai"], width=2.5))
    st.plotly_chart(tata_letak(fig, "Aliran masuk dan keluar pengaduan", "pengaduan/hari"),
                    use_container_width=True)

    kiri, kanan = st.columns(2)
    with kiri:
        fig = go.Figure()
        fig.add_scatter(x=seri.index, y=seri["backlog_aktual"], name="Backlog total aktual",
                        line=dict(color=WARNA["aktual"]))
        fig.add_vrect(x0=jendela.index[0], x1=jendela.index[-1], fillcolor="#2563eb", opacity=0.08,
                      line_width=0, annotation_text="jendela analisis")
        st.plotly_chart(tata_letak(fig, "Stok pengaduan terbuka (Σmasuk − Σselesai)", "pengaduan"),
                        use_container_width=True)
    with kanan:
        hist = jendela[[b[0] for b in BIN_DURASI]].sum()
        fig = go.Figure(go.Bar(x=[LABEL_BIN[k] for k in hist.index], y=hist.values,
                               marker_color=WARNA["sim"]))
        st.plotly_chart(tata_letak(fig, "Distribusi durasi penyelesaian", "jumlah pengaduan"),
                        use_container_width=True)

    kiri, kanan = st.columns(2)
    with kiri:
        fw = faktor_mingguan(jendela)
        fig = go.Figure(go.Bar(x=["Sen", "Sel", "Rab", "Kam", "Jum", "Sab", "Min"], y=fw,
                               marker_color=WARNA["masuk"]))
        fig.add_hline(y=1, line_dash="dot")
        st.plotly_chart(tata_letak(fig, "Indeks musiman mingguan laju masuk", "indeks"),
                        use_container_width=True)
    with kanan:
        d = data[(data["jenis"].isin(pilih_jenis)) & (data["borough"].isin(pilih_borough))
                 & (data["tanggal"] >= pd.Timestamp(rentang[0])) & (data["tanggal"] <= pd.Timestamp(rentang[1]))]
        tab_j = d.groupby("jenis").agg(masuk=("masuk", "sum"), dur_sum=("dur_sum", "sum"),
                                       n_dur=("n_dur", "sum"), tidak_selesai=("tidak_selesai", "sum"))
        tab_j["rata_durasi_hari"] = tab_j["dur_sum"] / tab_j["n_dur"].replace(0, np.nan)
        tab_j["persen_belum_selesai"] = 100 * tab_j["tidak_selesai"] / tab_j["masuk"]
        st.markdown("**Ringkasan per jenis pengaduan**")
        st.dataframe(tab_j[["masuk", "rata_durasi_hari", "persen_belum_selesai"]]
                     .sort_values("masuk", ascending=False).round(2), use_container_width=True)

    st.download_button("⬇️ Unduh deret harian (CSV)", jendela.to_csv().encode(), "deret_harian.csv",
                       "text/csv")

# ---------------------------------------------------------------- TAB MODEL
with tab_model:
    kiri, kanan = st.columns(2)
    with kiri:
        st.markdown("**Causal Loop Diagram (CLD)**")
        st.graphviz_chart("""
        digraph CLD {
          rankdir=LR; node [shape=plaintext, fontname="Helvetica", fontsize=11];
          L [label="Laju pengaduan\\nmasuk"]; B [label="Backlog\\naktif"];
          R [label="Laju\\npenyelesaian"]; U [label="Pengaduan\\nberulang"];
          T [label="Tekanan\\nkerja"]; P [label="Produktivitas\\npetugas"];
          M [label="Pengaduan\\nmangkrak"];
          L -> B [label="+"]; B -> R [label="+"]; R -> B [label="−"];
          B -> U [label="+"]; U -> L [label="+"];
          B -> T [label="+"]; T -> P [label="+"]; P -> R [label="+"];
          L -> M [label="+"];
          { rank=same; U; T }
        }""")
        st.caption("B1: penyelesaian mengurangi backlog · R1: backlog memicu pengaduan berulang · "
                   "B2: tekanan kerja menaikkan produktivitas.")
    with kanan:
        st.markdown("**Diagram stok dan aliran (Stock-Flow Diagram)**")
        st.graphviz_chart("""
        digraph SFD {
          rankdir=LR; node [fontname="Helvetica", fontsize=11];
          src [shape=none, label="☁"]; snk [shape=none, label="☁"];
          B [shape=box, style=filled, fillcolor="#dbeafe", label="Backlog Aktif\\nB(t)"];
          M [shape=box, style=filled, fillcolor="#f3e8ff", label="Pengaduan Mangkrak\\nM(t)"];
          in_b [shape=circle, label="in_B", width=0.6]; R [shape=circle, label="R", width=0.6];
          in_m [shape=circle, label="in_M", width=0.6];
          src -> in_b -> B -> R -> snk [penwidth=2.5];
          src -> in_m -> M [penwidth=2.5];
          tau [shape=plaintext, label="τ"]; C [shape=plaintext, label="C"];
          f [shape=plaintext, label="f"]; lam [shape=plaintext, label="λ(t) data"];
          tau -> R [style=dashed]; C -> R [style=dashed]; B -> R [style=dashed];
          f -> in_b [style=dashed]; f -> in_m [style=dashed];
          lam -> in_b [style=dashed]; lam -> in_m [style=dashed];
        }""")

    st.markdown("**Persamaan model**")
    st.latex(r"\lambda_e(t)=\lambda(t)+\rho\,B(t)")
    st.latex(r"P(B)=\min\!\left(P_{maks},\;1+k\,\max\!\left(0,\tfrac{B}{B_{ref}}-1\right)\right)")
    st.latex(r"R(t)=P(B)\cdot\min\!\left(\tfrac{B(t)}{\tau},\;C\right)")
    st.latex(r"\frac{dB}{dt}=(1-f)\,\lambda_e(t)-R(t)\qquad\frac{dM}{dt}=f\,\lambda_e(t)")
    st.latex(r"\text{Euler: }B_{n+1}=B_n+\Delta t\,[(1-f)\lambda_e(t_n)-R(t_n)]")

    st.markdown("**Parameter hasil estimasi dari data**")
    st.dataframe(pd.DataFrame([
        ["λ̄", "Rata-rata laju pengaduan masuk", fmt(lam_hist.mean(), 2), "pengaduan/hari", "rata-rata data"],
        ["f", "Fraksi pengaduan mangkrak", fmt(f_est, 4), "–", f"data, sensor {sensor} hari"],
        ["τ (Little)", "Waktu penyelesaian, Hukum Little", fmt(tau_L, 3), "hari", "B̄ / R̄"],
        ["τ (kalibrasi)", "Waktu penyelesaian terkalibrasi", fmt(tau_cal, 3), "hari", "golden-section, min RMSE"],
        ["C", "Kapasitas maksimum penyelesaian", fmt(kapasitas, 1), "pengaduan/hari",
         f"persentil {persentil_kap}" if batasi_kap else "tidak dibatasi"],
        ["B(0)", "Backlog aktif awal", fmt(B0, 1), "pengaduan", "data"],
        ["M(0)", "Pengaduan mangkrak awal", fmt(M0, 1), "pengaduan", "f × Σ masuk sebelumnya"],
        ["ρ, k", "Loop pengaduan berulang & tekanan kerja", "0 (dasar)", "1/hari, –", "parameter skenario"],
    ], columns=["Simbol", "Keterangan", "Nilai", "Satuan", "Sumber"]), hide_index=True,
        use_container_width=True)

# ---------------------------------------------------------------- TAB VALIDASI
with tab_valid:
    v = validasi(sim["total"].to_numpy(), aktual)
    v_flow = validasi(sim["selesai_sim"].rolling(7, min_periods=1).mean().to_numpy(),
                      jendela["selesai"].rolling(7, min_periods=1).mean().to_numpy())
    c = st.columns(6)
    c[0].metric("AME (≤ 5%)", f"{fmt(100 * v['AME'], 3)} %", "Lolos" if v["AME_lolos"] else "Tidak lolos",
                delta_color="normal" if v["AME_lolos"] else "inverse")
    c[1].metric("AVE (≤ 30%)", f"{fmt(100 * v['AVE'], 3)} %", "Lolos" if v["AVE_lolos"] else "Tidak lolos",
                delta_color="normal" if v["AVE_lolos"] else "inverse")
    c[2].metric("MAPE", f"{fmt(100 * v['MAPE'], 2)} %")
    c[3].metric("RMSE", fmt(v["RMSE"], 1))
    c[4].metric("R²", fmt(v["R2"], 4))
    c[5].metric("τ terkalibrasi", f"{fmt(tau_cal, 3)} hari")

    fig = go.Figure()
    fig.add_scatter(x=jendela.index, y=aktual, name="Aktual", line=dict(color=WARNA["aktual"], width=2))
    fig.add_scatter(x=sim.index, y=sim["total"], name=f"Simulasi ({metode.upper()}, dt={dt})",
                    line=dict(color=WARNA["sim"], width=2, dash="dash"))
    fig.add_scatter(x=sim.index, y=sim["M"], name="Komponen mangkrak M(t)",
                    line=dict(color=WARNA["mangkrak"], width=1))
    st.plotly_chart(tata_letak(fig, "Backlog total: aktual vs simulasi", "pengaduan", 420),
                    use_container_width=True)

    kiri, kanan = st.columns(2)
    with kiri:
        fig = go.Figure()
        fig.add_scatter(x=jendela.index, y=aktual - M_kira, name="Aktual (perkiraan aktif)",
                        line=dict(color=WARNA["aktual"]))
        fig.add_scatter(x=sim.index, y=sim["B"], name="Simulasi B(t)", line=dict(color=WARNA["sim"]))
        st.plotly_chart(tata_letak(fig, "Backlog aktif", "pengaduan"), use_container_width=True)
    with kanan:
        fig = go.Figure()
        fig.add_scatter(x=jendela.index, y=jendela["selesai"].rolling(7).mean(), name="Aktual (rerata 7 hari)",
                        line=dict(color=WARNA["aktual"]))
        fig.add_scatter(x=sim.index, y=sim["selesai_sim"].rolling(7).mean(), name="Simulasi (rerata 7 hari)",
                        line=dict(color=WARNA["sim"]))
        st.plotly_chart(tata_letak(fig, f"Laju penyelesaian · AME {fmt(100 * v_flow['AME'], 2)} %, "
                                        f"R² {fmt(v_flow['R2'], 3)}", "pengaduan/hari"),
                        use_container_width=True)

    resid = sim["total"].to_numpy() - aktual
    fig = go.Figure(go.Bar(x=jendela.index, y=resid, marker_color=WARNA["sim"]))
    st.plotly_chart(tata_letak(fig, "Residual (simulasi − aktual)", "pengaduan", 280), use_container_width=True)

    with st.expander("Tabel hasil simulasi"):
        tabel = pd.DataFrame({"masuk": lam_hist, "selesai_aktual": jendela["selesai"],
                              "selesai_sim": sim["selesai_sim"], "backlog_aktual": aktual,
                              "B_sim": sim["B"], "M_sim": sim["M"], "total_sim": sim["total"]},
                             index=jendela.index).round(2)
        st.dataframe(tabel, use_container_width=True)
        st.download_button("⬇️ Unduh hasil validasi (CSV)", tabel.to_csv().encode(), "hasil_validasi.csv")

# ---------------------------------------------------------------- TAB SKENARIO
with tab_sken:
    st.markdown("Proyeksi dimulai dari kondisi akhir simulasi terkalibrasi. Laju masuk dasar = rata-rata "
                "90 hari terakhir jendela analisis × indeks musiman mingguan.")
    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown("**Beban pengaduan**")
        horizon = st.slider("Horizon proyeksi (hari)", 30, 730, 180, 10)
        tumbuh = st.slider("Pertumbuhan pengaduan per tahun (%)", -30, 50, 0) / 100
        lonjak = st.slider("Lonjakan sementara (%)", 0, 200, 0) / 100
        lonjak_mulai = st.slider("Lonjakan mulai hari ke-", 0, 700, 30)
        lonjak_lama = st.slider("Lama lonjakan (hari)", 0, 180, 30)
    with k2:
        st.markdown("**Kebijakan layanan**")
        ubah_tau = st.slider("Perubahan waktu penyelesaian τ (%)", -70, 100, 0,
                             help="Negatif = proses lebih cepat (mis. digitalisasi, SOP baru)") / 100
        kap_aktif = st.checkbox("Terapkan batas kapasitas C", value=batasi_kap)
        kap_ref = kapasitas if np.isfinite(kapasitas) else float(np.percentile(jendela["selesai"], 99))
        kap_baru = st.number_input("Kapasitas C (pengaduan/hari)", min_value=0.0, value=round(kap_ref, 1),
                                   step=10.0, disabled=not kap_aktif)
        f_baru = st.slider("Fraksi mangkrak f (%)", 0.0, 20.0, round(100 * f_est, 2), 0.05) / 100
    with k3:
        st.markdown("**Umpan balik perilaku**")
        rho = st.slider("Laju pengaduan berulang ρ (per hari)", 0.0, 0.20, 0.0, 0.005,
                        help="Proporsi backlog yang memicu pengaduan ulang setiap hari (loop R1)")
        k_tek = st.slider("Sensitivitas tekanan kerja k", 0.0, 2.0, 0.0, 0.05,
                          help="Kenaikan produktivitas saat backlog di atas normal (loop B2)")
        p_maks = st.slider("Batas pengali produktivitas Pmaks", 1.0, 3.0, 1.5, 0.1)

    lam_dasar = float(jendela["masuk"].iloc[-90:].mean())
    fw = faktor_mingguan(jendela)
    tgl_p, lam_base = proyeksi_lambda(lam_dasar, jendela.index[-1] + pd.Timedelta(days=1), horizon, fw)
    _, lam_sken = proyeksi_lambda(lam_dasar, jendela.index[-1] + pd.Timedelta(days=1), horizon, fw,
                                  tumbuh, lonjak, lonjak_mulai, lonjak_lama)
    B_akhir, M_akhir = float(sim["B"].iloc[-1]), float(sim["M"].iloc[-1])
    b_ref = (1 - f_est) * lam_dasar * tau_cal

    P_sken = replace(P_dasar, tau=tau_cal * (1 + ubah_tau), kapasitas=kap_baru if kap_aktif else np.inf,
                     f_mangkrak=f_baru, rho_ulang=rho, k_tekanan=k_tek, p_maks=p_maks, b_ref=b_ref)
    s_base = simulasi_harian(lam_base, P_dasar, B_akhir, M_akhir, dt=dt, metode=metode)
    s_sken = simulasi_harian(lam_sken, P_sken, B_akhir, M_akhir, dt=dt, metode=metode)
    s_base.index = s_sken.index = tgl_p

    ekor = jendela.index[-min(90, len(jendela)):]
    fig = go.Figure()
    fig.add_scatter(x=ekor, y=sim.loc[ekor, "B"], name="Historis (simulasi)", line=dict(color=WARNA["aktual"]))
    fig.add_scatter(x=tgl_p, y=s_base["B"], name="Dasar (business as usual)", line=dict(color=WARNA["sim"]))
    fig.add_scatter(x=tgl_p, y=s_sken["B"], name="Skenario", line=dict(color=WARNA["skenario"], width=2.5))
    st.plotly_chart(tata_letak(fig, "Proyeksi backlog aktif B(t)", "pengaduan", 420), use_container_width=True)

    kiri, kanan = st.columns(2)
    with kiri:
        fig = go.Figure()
        fig.add_scatter(x=tgl_p, y=s_base["masuk_efektif"], name="Masuk – dasar", line=dict(color=WARNA["sim"], dash="dot"))
        fig.add_scatter(x=tgl_p, y=s_sken["masuk_efektif"], name="Masuk – skenario", line=dict(color=WARNA["skenario"], dash="dot"))
        fig.add_scatter(x=tgl_p, y=s_sken["selesai_sim"], name="Selesai – skenario", line=dict(color=WARNA["selesai"]))
        st.plotly_chart(tata_letak(fig, "Aliran pada skenario", "pengaduan/hari"), use_container_width=True)
    with kanan:
        fig = go.Figure()
        fig.add_scatter(x=tgl_p, y=s_base["M"], name="Mangkrak – dasar", line=dict(color=WARNA["sim"]))
        fig.add_scatter(x=tgl_p, y=s_sken["M"], name="Mangkrak – skenario", line=dict(color=WARNA["mangkrak"]))
        st.plotly_chart(tata_letak(fig, "Akumulasi pengaduan mangkrak M(t)", "pengaduan"), use_container_width=True)

    kb, ks = ringkas_kinerja(s_base, M_akhir), ringkas_kinerja(s_sken, M_akhir)
    tabel_kpi = pd.DataFrame({"Dasar": kb, "Skenario": ks})
    tabel_kpi["Perubahan (%)"] = 100 * (tabel_kpi["Skenario"] - tabel_kpi["Dasar"]) / tabel_kpi["Dasar"].replace(0, np.nan)
    st.markdown("**Indikator kinerja layanan**")
    st.dataframe(tabel_kpi.round(2), use_container_width=True)

    st.markdown("**Perbandingan skenario standar** (horizon & beban sama dengan skenario dasar)")
    standar = {
        "S0 Dasar": P_dasar,
        "S1 Digitalisasi (τ −30%)": replace(P_dasar, tau=tau_cal * 0.7),
        "S2 Kapasitas terbatas (C = 90% λ̄)": replace(P_dasar, kapasitas=0.9 * lam_dasar),
        "S3 Tambah petugas (C = 110% λ̄)": replace(P_dasar, kapasitas=1.1 * lam_dasar),
        "S4 Pengaduan berulang (ρ = 0,05)": replace(P_dasar, rho_ulang=0.05),
        "S5 Berulang + tekanan kerja (ρ = 0,05; k = 0,5)": replace(P_dasar, rho_ulang=0.05, k_tekanan=0.5, b_ref=b_ref),
    }
    hasil_std, fig = {}, go.Figure()
    for nama, prm in standar.items():
        s = simulasi_harian(lam_base, prm, B_akhir, M_akhir, dt=dt, metode=metode)
        hasil_std[nama] = ringkas_kinerja(s, M_akhir)
        fig.add_scatter(x=tgl_p, y=s["B"], name=nama)
    st.plotly_chart(tata_letak(fig, "Backlog aktif pada skenario standar", "pengaduan", 400),
                    use_container_width=True)
    tabel_std = pd.DataFrame(hasil_std).T.round(2)
    st.dataframe(tabel_std, use_container_width=True)
    st.download_button("⬇️ Unduh tabel skenario (CSV)", tabel_std.to_csv().encode(), "skenario.csv")

# ---------------------------------------------------------------- TAB UJI TEORI
with tab_teori:
    st.markdown("Kasus uji: λ konstan, tanpa batas kapasitas, f = 0. Model memiliki solusi analitik "
                r"$B(t)=\lambda\tau+(B_0-\lambda\tau)e^{-t/\tau}$ sehingga galat metode numerik dapat dihitung tepat.")
    c = st.columns(4)
    lam_u = c[0].number_input("λ uji (pengaduan/hari)", 1.0, 1e6, round(float(lam_hist.mean()), 1))
    tau_u = c[1].number_input("τ uji (hari)", 0.01, 365.0, round(float(tau_cal), 3), format="%.3f")
    B0_u = c[2].number_input("B(0) uji", 0.0, 1e7, 0.0)
    kali = c[3].slider("Rentang waktu (× τ)", 2, 20, 8)
    t_akhir = kali * tau_u

    dt_uji = st.select_slider("dt yang dibandingkan (relatif terhadap τ)",
                              options=[2.5, 1.5, 1.0, 0.5, 0.25, 0.1], value=0.5)
    t_halus = np.linspace(0, t_akhir, 400)
    he = integrasi(lambda t: lam_u, Parameter(tau=tau_u), B0_u, 0, t_akhir, dt_uji * tau_u, "euler", jepit=False)
    hr = integrasi(lambda t: lam_u, Parameter(tau=tau_u), B0_u, 0, t_akhir, dt_uji * tau_u, "rk4", jepit=False)
    fig = go.Figure()
    fig.add_scatter(x=t_halus, y=solusi_analitik(t_halus, lam_u, tau_u, B0_u), name="Analitik",
                    line=dict(color=WARNA["aktual"], width=3))
    fig.add_scatter(x=he["t"], y=he["B"], name="Euler", mode="lines+markers", line=dict(color=WARNA["sim"]))
    fig.add_scatter(x=hr["t"], y=hr["B"], name="RK4", mode="lines+markers", line=dict(color=WARNA["rk4"], dash="dot"))
    fig.add_hline(y=lam_u * tau_u, line_dash="dash", annotation_text="B* = λτ (Hukum Little)")
    st.plotly_chart(tata_letak(fig, f"Solusi analitik vs numerik (dt = {dt_uji}τ = {fmt(dt_uji * tau_u, 4)} hari)",
                               "B(t)", 420), use_container_width=True)
    if dt_uji > 2:
        st.error("dt > 2τ: metode Euler TIDAK STABIL (|1 − dt/τ| > 1), solusi berosilasi dan membesar.")
    elif dt_uji > 1:
        st.warning("τ < dt < 2τ: Euler stabil tetapi berosilasi di sekitar keseimbangan.")

    kon = uji_konvergensi(lam_u, tau_u, B0_u, t_akhir, [tau_u * r for r in (0.5, 0.25, 0.125, 0.0625, 0.03125)])
    kiri, kanan = st.columns([3, 2])
    with kiri:
        fig = go.Figure()
        for m, w in (("EULER", WARNA["sim"]), ("RK4", WARNA["rk4"])):
            g = kon[kon["metode"] == m]
            fig.add_scatter(x=g["dt"], y=g["galat_maks"], name=f"{m} (orde ≈ {fmt(kon.attrs['orde'].get(m, np.nan), 2)})",
                            mode="lines+markers", line=dict(color=w))
        fig.update_xaxes(type="log", title="dt (hari)")
        fig.update_yaxes(type="log")
        st.plotly_chart(tata_letak(fig, "Konvergensi galat maksimum (skala log-log)", "galat maks"),
                        use_container_width=True)
    with kanan:
        st.dataframe(kon.round(6), hide_index=True, use_container_width=True)
        st.caption("Teori: galat global Euler ∝ dt¹, RK4 ∝ dt⁴.")

    st.markdown("#### Uji kondisi ekstrem (validasi struktur)")
    B_ek = max(B0, lam_hist.mean() * tau_cal)
    ek = uji_kondisi_ekstrem(P_dasar, B_ek, lam_hist.mean(),
                             n_hari=max(60, int(10 * tau_cal)))
    k = st.columns(4)
    uji = [("λ = 0 → backlog meluruh ke 0", ek["lambda_nol"]["B"]),
           ("C = 0 → backlog naik linear", ek["kapasitas_nol"]["B"]),
           ("C = 0,7λ → tanpa keseimbangan", ek["kapasitas_kurang"]["B"]),
           ("C = ∞ → menuju B* = (1−f)λτ", ek["keseimbangan"]["B"])]
    for kol, (judul, y) in zip(k, uji):
        fig = go.Figure(go.Scatter(y=y, line=dict(color=WARNA["sim"])))
        if "B*" in judul:
            fig.add_hline(y=ek["B_bintang_teori"], line_dash="dash")
        kol.plotly_chart(tata_letak(fig, judul, "B", 280), use_container_width=True)
    kemiringan = float(np.diff(ek["kapasitas_nol"]["B"]).mean())
    st.dataframe(pd.DataFrame([
        ["λ = 0", "B → 0", fmt(ek["lambda_nol"]["B"].iloc[-1], 4), bool(ek["lambda_nol"]["B"].iloc[-1] < 1e-3 * B_ek + 1e-6)],
        ["C = 0", f"dB/dt = (1−f)λ = {fmt((1 - f_est) * lam_hist.mean(), 2)}", fmt(kemiringan, 2),
         bool(abs(kemiringan - (1 - f_est) * lam_hist.mean()) < 1e-6 * lam_hist.mean() + 1e-9)],
        ["C = 0,7λ", "B naik terus", fmt(ek["kapasitas_kurang"]["B"].iloc[-1], 1),
         bool(np.all(np.diff(ek["kapasitas_kurang"]["B"].to_numpy()[5:]) > 0))],
        ["C = ∞", f"B* = {fmt(ek['B_bintang_teori'], 2)}", fmt(ek["keseimbangan"]["B"].iloc[-1], 2),
         bool(abs(ek["keseimbangan"]["B"].iloc[-1] - ek["B_bintang_teori"]) < 0.01 * ek["B_bintang_teori"])],
    ], columns=["Kondisi", "Perilaku yang diharapkan", "Hasil simulasi", "Sesuai"]),
        hide_index=True, use_container_width=True)

# ---------------------------------------------------------------- TAB INFO
with tab_info:
    st.markdown(f"""
### Metodologi
1. **Data** – NYC 311 Service Requests (Kaggle: *pablomonleon/311-service-requests-nyc*). Setiap baris adalah satu
   pengaduan dengan waktu dibuat (*Created Date*) dan waktu ditutup (*Closed Date*). Data diringkas menjadi deret
   harian: jumlah pengaduan masuk, jumlah pengaduan selesai, dan durasi penyelesaian. Tanggal tutup yang lebih awal
   dari tanggal buat dianggap anomali dan dibuang.
2. **Konseptualisasi** – Causal Loop Diagram dengan loop penyeimbang B1 (penyelesaian), loop penguat R1 (pengaduan
   berulang) dan loop penyeimbang B2 (tekanan kerja).
3. **Formulasi** – Stock-flow dengan dua stok (backlog aktif dan pengaduan mangkrak), diselesaikan dengan metode
   Euler (dt = {dt} hari) dan dibandingkan dengan Runge-Kutta orde 4.
4. **Estimasi parameter** – f dari proporsi pengaduan yang tidak pernah ditutup (mengabaikan {sensor} hari terakhir
   karena tersensor), τ awal dari Hukum Little, lalu τ dikalibrasi dengan golden-section search meminimalkan RMSE.
5. **Validasi** – Validasi struktur (uji kondisi ekstrem, konsistensi dimensi) dan validasi perilaku Barlas
   (AME ≤ 5 %, AVE ≤ 30 %), ditambah MAPE, RMSE dan R².
6. **Skenario kebijakan** – perubahan τ (digitalisasi/SOP), kapasitas petugas C, lonjakan pengaduan, serta
   aktivasi loop umpan balik.

### Satuan
B, M: pengaduan · λ, R, C: pengaduan/hari · τ: hari · f: tanpa satuan · ρ: 1/hari · k: tanpa satuan.
""")
