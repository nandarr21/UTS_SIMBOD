from __future__ import annotations

import numpy as np
import pandas as pd

# Kandidat nama kolom (dataset 311 punya beberapa variasi penamaan)
KOLOM_KANDIDAT = {
    "created": ["created date", "created_date", "createddate", "created"],
    "closed": ["closed date", "closed_date", "closeddate", "closed"],
    "jenis": ["complaint type", "complaint_type", "complainttype", "problem"],
    "borough": ["borough", "park borough", "park_borough"],
}

BIN_DURASI = [  # (nama kolom, batas bawah, batas atas) dalam hari
    ("d_lt1", 0, 1),
    ("d_1_3", 1, 3),
    ("d_3_7", 3, 7),
    ("d_7_30", 7, 30),
    ("d_gt30", 30, np.inf),
]
LABEL_BIN = {"d_lt1": "< 1 hari", "d_1_3": "1–3 hari", "d_3_7": "3–7 hari",
             "d_7_30": "7–30 hari", "d_gt30": "> 30 hari"}

KOLOM_ANGKA = ["masuk", "selesai", "tidak_selesai", "dur_sum", "n_dur"] + [b[0] for b in BIN_DURASI]


def _norm(nama: str) -> str:
    return str(nama).strip().lower().replace("_", " ")


def deteksi_kolom(columns) -> dict:
    """Mencocokkan nama kolom dataset dengan kandidat yang dikenal."""
    peta = {_norm(c): c for c in columns}
    hasil = {}
    for kunci, kandidat in KOLOM_KANDIDAT.items():
        for k in kandidat:
            if _norm(k) in peta:
                hasil[kunci] = peta[_norm(k)]
                break
    return hasil


def parse_tanggal(s: pd.Series) -> pd.Series:
    """Parsing tanggal yang tahan terhadap beberapa format 311 (NYC Open Data / BigQuery)."""
    n_isi = s.notna().sum()
    if n_isi == 0:
        return pd.to_datetime(s, errors="coerce")
    for fmt in ("%m/%d/%Y %I:%M:%S %p", "%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%m/%d/%Y %H:%M"):
        d = pd.to_datetime(s, format=fmt, errors="coerce")
        if d.notna().sum() >= 0.95 * n_isi:
            return d
    d = pd.to_datetime(s, errors="coerce", format="mixed", utc=True)
    return d.dt.tz_convert(None)


def _ringkas_potongan(chunk: pd.DataFrame, kol: dict) -> tuple[pd.DataFrame, pd.DataFrame, int]:
    """Meringkas satu potongan data mentah. Mengembalikan (agregat_masuk, agregat_selesai, n_anomali)."""
    cr = parse_tanggal(chunk[kol["created"]])
    if "closed" in kol:
        cl = parse_tanggal(chunk[kol["closed"]])
    else:
        cl = pd.Series(pd.NaT, index=chunk.index)

    jenis = (chunk[kol["jenis"]].fillna("Tidak diketahui").astype(str).str.strip()
             if "jenis" in kol else pd.Series("Semua", index=chunk.index))
    borough = (chunk[kol["borough"]].fillna("UNSPECIFIED").astype(str).str.strip().str.upper()
               if "borough" in kol else pd.Series("SEMUA", index=chunk.index))

    # Anomali: tanggal tutup lebih awal dari tanggal buat (mis. 01/01/1900) -> dibuang
    anomali = cl.notna() & cr.notna() & (cl < cr)
    sah = cr.notna() & ~anomali

    dur = (cl - cr).dt.total_seconds() / 86400.0
    df = pd.DataFrame({
        "tanggal": cr.dt.normalize(),
        "tgl_tutup": cl.dt.normalize(),
        "jenis": jenis,
        "borough": borough,
        "dur": dur,
    })[sah]

    a = pd.DataFrame({
        "tanggal": df["tanggal"], "jenis": df["jenis"], "borough": df["borough"],
        "masuk": 1,
        "tidak_selesai": df["dur"].isna().astype(int),
        "dur_sum": df["dur"].fillna(0.0),
        "n_dur": df["dur"].notna().astype(int),
    })
    for nama, lo, hi in BIN_DURASI:
        a[nama] = ((df["dur"] >= lo) & (df["dur"] < hi)).astype(int)
    g_masuk = a.groupby(["tanggal", "jenis", "borough"], as_index=False).sum()

    tutup = df[df["tgl_tutup"].notna()]
    g_selesai = (tutup.groupby(["tgl_tutup", "jenis", "borough"]).size()
                 .rename("selesai").reset_index().rename(columns={"tgl_tutup": "tanggal"}))
    return g_masuk, g_selesai, int(anomali.sum())


def agregasi_mentah(sumber, chunksize: int = 500_000, top_n: int = 12, progres=None) -> tuple[pd.DataFrame, dict]:
    """
    Membaca CSV mentah 311 (path atau file-like) per potongan dan meringkasnya menjadi tabel harian.

    Parameters
    ----------
    sumber    : path file CSV / objek file
    chunksize : banyak baris per potongan
    top_n     : jumlah jenis pengaduan terbanyak yang dipertahankan; sisanya digabung "Lainnya"
    progres   : fungsi callback(n_baris) opsional untuk menampilkan kemajuan

    Returns
    -------
    (df_harian, info)
    """
    header = pd.read_csv(sumber, nrows=0)
    kol = deteksi_kolom(header.columns)
    if "created" not in kol:
        raise ValueError(f"Kolom tanggal pembuatan (Created Date) tidak ditemukan. Kolom tersedia: {list(header.columns)}")
    if hasattr(sumber, "seek"):
        sumber.seek(0)

    list_masuk, list_selesai = [], []
    n_baris, n_anomali = 0, 0
    for chunk in pd.read_csv(sumber, usecols=list(kol.values()), chunksize=chunksize,
                             dtype=str, low_memory=False):
        gm, gs, an = _ringkas_potongan(chunk, kol)
        list_masuk.append(gm)
        list_selesai.append(gs)
        n_baris += len(chunk)
        n_anomali += an
        if progres:
            progres(n_baris)

    kunci = ["tanggal", "jenis", "borough"]
    masuk = pd.concat(list_masuk).groupby(kunci, as_index=False).sum()
    selesai = pd.concat(list_selesai).groupby(kunci, as_index=False).sum()
    df = masuk.merge(selesai, on=kunci, how="outer")

    # Batasi pada rentang tanggal pembuatan pengaduan
    t0, t1 = masuk["tanggal"].min(), masuk["tanggal"].max()
    df = df[(df["tanggal"] >= t0) & (df["tanggal"] <= t1)]
    for c in KOLOM_ANGKA:
        df[c] = df[c].fillna(0)

    # Ciutkan jenis pengaduan ke top-N
    total_jenis = df.groupby("jenis")["masuk"].sum().sort_values(ascending=False)
    teratas = set(total_jenis.head(top_n).index)
    df["jenis"] = np.where(df["jenis"].isin(teratas), df["jenis"], "Lainnya")
    df = df.groupby(kunci, as_index=False)[KOLOM_ANGKA].sum()
    for c in KOLOM_ANGKA:
        if c != "dur_sum":
            df[c] = df[c].astype("int64")
    df["dur_sum"] = df["dur_sum"].round(4)

    info = {
        "kolom_terdeteksi": kol,
        "baris_dibaca": n_baris,
        "baris_anomali_dibuang": n_anomali,
        "tanggal_awal": str(t0.date()),
        "tanggal_akhir": str(t1.date()),
        "jumlah_jenis_asli": int(len(total_jenis)),
    }
    return df.sort_values(kunci).reset_index(drop=True), info


def muat_harian(sumber) -> pd.DataFrame:
    """Memuat tabel harian hasil agregasi (CSV atau CSV.GZ)."""
    df = pd.read_csv(sumber, parse_dates=["tanggal"])
    hilang = {"tanggal", "jenis", "borough", "masuk", "selesai"} - set(df.columns)
    if hilang:
        raise ValueError(f"Bukan file data harian yang valid, kolom hilang: {hilang}")
    for c in KOLOM_ANGKA:
        if c not in df.columns:
            df[c] = 0
    return df


def adalah_file_harian(columns) -> bool:
    return {"tanggal", "masuk", "selesai"}.issubset(set(columns))


def seri_harian(df: pd.DataFrame, jenis=None, borough=None) -> pd.DataFrame:
    """
    Menyusun deret waktu harian untuk subset (jenis, borough) yang dipilih.
    Backlog aktual dihitung dari awal data: backlog(t) = Σ masuk − Σ selesai.
    """
    d = df
    if jenis:
        d = d[d["jenis"].isin(jenis)]
    if borough:
        d = d[d["borough"].isin(borough)]
    if d.empty:
        raise ValueError("Tidak ada data untuk filter yang dipilih.")
    s = d.groupby("tanggal")[KOLOM_ANGKA].sum()
    rentang = pd.date_range(df["tanggal"].min(), df["tanggal"].max(), freq="D")
    s = s.reindex(rentang, fill_value=0)
    s.index.name = "tanggal"
    s["backlog_aktual"] = (s["masuk"] - s["selesai"]).cumsum()
    s["kum_tidak_selesai"] = s["tidak_selesai"].cumsum()
    return s


def estimasi_fraksi_mangkrak(seri: pd.DataFrame, sensor_hari: int = 90) -> float:
    """
    Fraksi pengaduan yang tidak pernah diselesaikan. Pengaduan yang dibuat dalam
    `sensor_hari` terakhir diabaikan karena wajar jika belum sempat ditutup (data tersensor).
    """
    batas = seri.index.max() - pd.Timedelta(days=sensor_hari)
    s = seri[seri.index <= batas]
    if len(s) == 0 or s["masuk"].sum() == 0:
        s = seri
    total = s["masuk"].sum()
    return float(s["tidak_selesai"].sum() / total) if total > 0 else 0.0
