from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd


# ----------------------------------------------------------------------------- parameter
@dataclass
class Parameter:
    tau: float = 5.0                 # waktu penyelesaian rata-rata (hari)
    kapasitas: float = np.inf        # kapasitas maksimum penyelesaian C (pengaduan/hari)
    f_mangkrak: float = 0.0          # fraksi pengaduan yang tidak pernah terselesaikan
    rho_ulang: float = 0.0           # laju pengaduan berulang dari backlog (1/hari)
    k_tekanan: float = 0.0           # sensitivitas produktivitas terhadap tekanan kerja
    p_maks: float = 1.5              # batas atas pengali produktivitas
    b_ref: float = 0.0               # backlog acuan (normal) untuk tekanan kerja


def laju(B: float, lam: float, p: Parameter):
    """Menghitung seluruh aliran pada satu titik waktu. Mengembalikan (dB/dt, dM/dt, R, λe)."""
    B = max(B, 0.0)
    lam_e = lam + p.rho_ulang * B
    in_b = (1.0 - p.f_mangkrak) * lam_e
    in_m = p.f_mangkrak * lam_e
    if p.k_tekanan > 0 and p.b_ref > 0:
        pengali = min(p.p_maks, 1.0 + p.k_tekanan * max(0.0, B / p.b_ref - 1.0))
    else:
        pengali = 1.0
    R = pengali * min(B / p.tau, p.kapasitas)
    return in_b - R, in_m, R, lam_e


# ----------------------------------------------------------------------------- integrator
def integrasi(lam_fn, p: Parameter, B0: float, M0: float, t_akhir: float, dt: float,
              metode: str = "euler", jepit: bool = True) -> dict:
    """
    Integrasi numerik dB/dt dan dM/dt dari t=0 sampai t_akhir.

    lam_fn : fungsi t -> λ(t)
    metode : 'euler' atau 'rk4'
    jepit  : jika True, backlog tidak boleh negatif (penyelesaian per langkah ≤ isi stok)
    """
    n = int(round(t_akhir / dt))
    t = np.arange(n + 1) * dt
    B = np.empty(n + 1)
    M = np.empty(n + 1)
    R = np.zeros(n + 1)
    LE = np.zeros(n + 1)
    B[0], M[0] = B0, M0

    for i in range(n):
        ti, bi = t[i], B[i]
        if metode == "euler":
            dB, dM, r, le = laju(bi, lam_fn(ti), p)
            if jepit:
                in_b = dB + r
                r = min(r, bi / dt + in_b)           # tidak bisa menyelesaikan lebih dari yang ada
                dB = in_b - r
            B[i + 1] = bi + dt * dB
            M[i + 1] = M[i] + dt * dM
        elif metode == "rk4":
            k1 = laju(bi, lam_fn(ti), p)
            k2 = laju(bi + dt / 2 * k1[0], lam_fn(ti + dt / 2), p)
            k3 = laju(bi + dt / 2 * k2[0], lam_fn(ti + dt / 2), p)
            k4 = laju(bi + dt * k3[0], lam_fn(ti + dt), p)
            dB = (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]) / 6
            dM = (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]) / 6
            r = (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2]) / 6
            le = (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3]) / 6
            B[i + 1] = bi + dt * dB
            if jepit and B[i + 1] < 0:
                r += B[i + 1] / dt
                B[i + 1] = 0.0
            M[i + 1] = M[i] + dt * dM
        else:
            raise ValueError("metode harus 'euler' atau 'rk4'")
        R[i], LE[i] = r, le
    return {"t": t, "B": B, "M": M, "R": R, "LE": LE}


def _lam_tangga(lam_harian: np.ndarray):
    """λ(t) konstan sepanjang satu hari (piecewise constant) sesuai data harian."""
    lam = np.asarray(lam_harian, dtype=float)
    n = len(lam)

    def f(t):
        return lam[min(int(np.floor(t + 1e-9)), n - 1)]
    return f


def simulasi_harian(lam_harian, p: Parameter, B0: float, M0: float = 0.0,
                    dt: float = 1.0, metode: str = "euler") -> pd.DataFrame:
    """
    Simulasi dengan masukan λ harian. Output dicatat di setiap batas hari.
    Baris ke-i = kondisi pada AKHIR hari ke-i (sesudah aliran hari tsb).
    """
    lam = np.asarray(lam_harian, dtype=float)
    n_hari = len(lam)
    n_sub = max(1, int(round(1.0 / dt)))
    dt = 1.0 / n_sub
    h = integrasi(_lam_tangga(lam), p, B0, M0, n_hari, dt, metode)
    idx = np.arange(1, n_hari + 1) * n_sub
    # aliran harian = jumlah (laju × dt) selama hari tsb
    R_hari = h["R"][:-1].reshape(n_hari, n_sub).sum(axis=1) * dt
    LE_hari = h["LE"][:-1].reshape(n_hari, n_sub).sum(axis=1) * dt
    return pd.DataFrame({
        "hari": np.arange(1, n_hari + 1),
        "lambda": lam,
        "masuk_efektif": LE_hari,
        "selesai_sim": R_hari,
        "B": h["B"][idx],
        "M": h["M"][idx],
        "total": h["B"][idx] + h["M"][idx],
    })


# ----------------------------------------------------------------------------- estimasi & kalibrasi
def tau_little(seri: pd.DataFrame, M_seri: np.ndarray | None = None) -> float:
    """
    Estimasi τ dengan Hukum Little: τ = rata-rata backlog aktif / rata-rata laju penyelesaian.
    """
    B_aktif = seri["backlog_aktual"].to_numpy(float)
    if M_seri is not None:
        B_aktif = B_aktif - M_seri
    rata_selesai = seri["selesai"].mean()
    if rata_selesai <= 0:
        return np.nan
    return float(max(np.mean(B_aktif), 1e-6) / rata_selesai)


def kondisi_awal(seri_penuh: pd.DataFrame, awal: pd.Timestamp, f: float) -> tuple[float, float]:
    """
    Kondisi awal stok pada hari sebelum jendela analisis.
    M0 diperkirakan sebagai f × kumulatif pengaduan masuk sebelumnya, B0 = backlog aktual − M0.
    """
    sebelum = seri_penuh[seri_penuh.index < awal]
    if len(sebelum) == 0:
        return 0.0, 0.0
    total = float(sebelum["backlog_aktual"].iloc[-1])
    M0 = min(total, f * float(sebelum["masuk"].sum()))
    return max(total - M0, 0.0), M0


def _rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def kalibrasi_tau(lam, aktual, p: Parameter, B0, M0, batas=(0.02, 365.0), iterasi=60,
                  dt: float = 0.1) -> tuple[float, float]:
    """
    Mencari τ yang meminimalkan RMSE backlog total simulasi vs aktual
    menggunakan golden-section search pada skala logaritmik.
    """
    def galat(log_tau):
        q = replace(p, tau=float(np.exp(log_tau)))
        sim = simulasi_harian(lam, q, B0, M0, dt=dt)
        return _rmse(sim["total"], aktual)

    a, b = np.log(batas[0]), np.log(batas[1])
    gr = (np.sqrt(5) - 1) / 2
    c, d = b - gr * (b - a), a + gr * (b - a)
    fc, fd = galat(c), galat(d)
    for _ in range(iterasi):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = galat(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = galat(d)
        if b - a < 1e-4:
            break
    tau = float(np.exp((a + b) / 2))
    return tau, galat(np.log(tau))


# ----------------------------------------------------------------------------- validasi
def validasi(sim: np.ndarray, akt: np.ndarray) -> dict:
    """
    Uji validasi perilaku model:
    - AME (Absolute Mean Error) Barlas, kriteria ≤ 5 %
    - AVE (Absolute Variation Error) Barlas, kriteria ≤ 30 %
    - MAPE, RMSE, MAE, R²
    """
    sim = np.asarray(sim, float)
    akt = np.asarray(akt, float)
    mean_s, mean_a = sim.mean(), akt.mean()
    sd_s, sd_a = sim.std(ddof=1), akt.std(ddof=1)
    ame = abs(mean_s - mean_a) / abs(mean_a) if mean_a != 0 else np.nan
    ave = abs(sd_s - sd_a) / sd_a if sd_a != 0 else np.nan
    nz = akt != 0
    mape = float(np.mean(np.abs((akt[nz] - sim[nz]) / akt[nz]))) if nz.any() else np.nan
    ss_res = np.sum((akt - sim) ** 2)
    ss_tot = np.sum((akt - mean_a) ** 2)
    return {
        "AME": float(ame), "AVE": float(ave), "MAPE": mape,
        "RMSE": _rmse(sim, akt), "MAE": float(np.mean(np.abs(sim - akt))),
        "R2": float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan,
        "AME_lolos": bool(ame <= 0.05), "AVE_lolos": bool(ave <= 0.30),
    }


# ----------------------------------------------------------------------------- proyeksi & skenario
def faktor_mingguan(seri: pd.DataFrame) -> np.ndarray:
    """Indeks musiman mingguan (Senin=0 … Minggu=6) dari laju pengaduan masuk."""
    m = seri["masuk"].groupby(seri.index.dayofweek).mean()
    m = m.reindex(range(7)).fillna(m.mean())
    rata = m.mean()
    return (m / rata).to_numpy() if rata > 0 else np.ones(7)


def proyeksi_lambda(lam_dasar: float, tgl_mulai: pd.Timestamp, n_hari: int, faktor: np.ndarray,
                    tumbuh_tahunan: float = 0.0, lonjakan: float = 0.0,
                    lonjakan_mulai: int = 0, lonjakan_lama: int = 0) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """λ masa depan = λ_dasar × musiman mingguan × pertumbuhan × (1 + lonjakan pada periode tertentu)."""
    tgl = pd.date_range(tgl_mulai, periods=n_hari, freq="D")
    hari = np.arange(n_hari)
    lam = lam_dasar * faktor[tgl.dayofweek] * (1 + tumbuh_tahunan) ** (hari / 365.0)
    if lonjakan and lonjakan_lama > 0:
        aktif = (hari >= lonjakan_mulai) & (hari < lonjakan_mulai + lonjakan_lama)
        lam = lam * np.where(aktif, 1 + lonjakan, 1.0)
    return tgl, lam


def ringkas_kinerja(sim: pd.DataFrame, M0: float = 0.0) -> dict:
    """Indikator kinerja layanan dari hasil simulasi."""
    rata_R = sim["selesai_sim"].mean()
    return {
        "Backlog aktif akhir": float(sim["B"].iloc[-1]),
        "Backlog aktif puncak": float(sim["B"].max()),
        "Rata-rata backlog aktif": float(sim["B"].mean()),
        "Mangkrak bertambah": float(sim["M"].iloc[-1] - M0),
        "Rata-rata penyelesaian/hari": float(rata_R),
        # Hukum Little: waktu tunggu rata-rata = backlog rata-rata / throughput rata-rata
        "Waktu tunggu rata-rata (hari)": float(sim["B"].mean() / rata_R) if rata_R > 0 else np.inf,
        "Total pengaduan masuk": float(sim["masuk_efektif"].sum()),
        "Total diselesaikan": float(sim["selesai_sim"].sum()),
    }


# ----------------------------------------------------------------------------- uji teori
def solusi_analitik(t, lam: float, tau: float, B0: float):
    """Solusi eksak dB/dt = λ − B/τ (λ konstan, tanpa batas kapasitas): B = λτ + (B0 − λτ)e^(−t/τ)."""
    t = np.asarray(t, float)
    return lam * tau + (B0 - lam * tau) * np.exp(-t / tau)


def uji_konvergensi(lam: float, tau: float, B0: float, t_akhir: float, daftar_dt) -> pd.DataFrame:
    """Galat Euler dan RK4 terhadap solusi analitik untuk beberapa ukuran langkah dt."""
    p = Parameter(tau=tau)
    baris = []
    for dt in daftar_dt:
        for metode in ("euler", "rk4"):
            h = integrasi(lambda t: lam, p, B0, 0.0, t_akhir, dt, metode, jepit=False)
            eksak = solusi_analitik(h["t"], lam, tau, B0)
            galat = np.abs(h["B"] - eksak)
            baris.append({"dt": dt, "metode": metode.upper(), "galat_maks": galat.max(),
                          "galat_akhir": galat[-1],
                          "galat_relatif_%": 100 * galat.max() / max(abs(eksak).max(), 1e-12)})
    df = pd.DataFrame(baris)
    # orde konvergensi empiris: kemiringan log(galat) vs log(dt)
    orde = {}
    for m, g in df.groupby("metode"):
        g = g[g["galat_maks"] > 1e-12]
        if len(g) >= 2:
            orde[m] = float(np.polyfit(np.log(g["dt"]), np.log(g["galat_maks"]), 1)[0])
    df.attrs["orde"] = orde
    return df


def uji_kondisi_ekstrem(p: Parameter, B0: float, lam: float, n_hari: int = 60) -> dict:
    """
    Uji kondisi ekstrem (validasi struktur model sistem dinamik):
    1. Tidak ada pengaduan masuk (λ = 0)      → backlog harus meluruh menuju 0.
    2. Kapasitas nol (C = 0)                    → backlog naik linear sebesar (1−f)·λ per hari.
    3. Kapasitas < λ                            → tidak ada keseimbangan, backlog tumbuh tanpa batas.
    4. Kapasitas tak terbatas, λ konstan        → keseimbangan B* = (1−f)·λ·τ (Hukum Little).
    """
    q = replace(p, rho_ulang=0.0, k_tekanan=0.0)
    hasil = {}
    hasil["lambda_nol"] = simulasi_harian(np.zeros(n_hari), q, B0)
    hasil["kapasitas_nol"] = simulasi_harian(np.full(n_hari, lam), replace(q, kapasitas=0.0), B0)
    hasil["kapasitas_kurang"] = simulasi_harian(np.full(n_hari, lam), replace(q, kapasitas=0.7 * lam), B0)
    q_inf = replace(q, kapasitas=np.inf)
    hasil["keseimbangan"] = simulasi_harian(np.full(max(n_hari, int(10 * q.tau) + 1), lam), q_inf, B0, dt=0.05)
    hasil["B_bintang_teori"] = (1 - q.f_mangkrak) * lam * q.tau
    return hasil


# ============================================================================ uji mandiri
if __name__ == "__main__":
    # Jalankan:  python model.py   (membutuhkan data/harian.csv.gz hasil prep_data.py)
    import os
    import sys

    from data_utils import estimasi_fraksi_mangkrak, muat_harian, seri_harian

    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join("data", "harian.csv.gz")
    if not os.path.exists(path):
        sys.exit(f"File {path} tidak ditemukan. Jalankan dulu: python prep_data.py <file_311.csv>")

    seri = seri_harian(muat_harian(path))
    lam = seri["masuk"].to_numpy(float)
    aktual = seri["backlog_aktual"].to_numpy(float)
    f = estimasi_fraksi_mangkrak(seri)
    print(f"Data       : {seri.index[0].date()} s.d. {seri.index[-1].date()} ({len(seri)} hari)")
    print(f"λ rata-rata: {lam.mean():.2f} pengaduan/hari")
    print(f"f mangkrak : {f:.4f}")
    print(f"τ (Little) : {tau_little(seri, f * np.cumsum(lam)):.4f} hari")

    p = Parameter(f_mangkrak=f)
    tau, rmse = kalibrasi_tau(lam, aktual, p, 0.0, 0.0, dt=0.1)
    p = replace(p, tau=tau)
    print(f"τ kalibrasi: {tau:.4f} hari (RMSE {rmse:.2f})")

    for metode in ("euler", "rk4"):
        sim = simulasi_harian(lam, p, 0.0, 0.0, dt=0.1, metode=metode)
        v = validasi(sim["total"], aktual)
        print(f"\nValidasi {metode.upper()} (dt = 0,1 hari)")
        print(f"  AME  = {100 * v['AME']:.3f} %  -> {'LOLOS' if v['AME_lolos'] else 'TIDAK LOLOS'} (≤ 5 %)")
        print(f"  AVE  = {100 * v['AVE']:.3f} %  -> {'LOLOS' if v['AVE_lolos'] else 'TIDAK LOLOS'} (≤ 30 %)")
        print(f"  MAPE = {100 * v['MAPE']:.2f} %   RMSE = {v['RMSE']:.2f}   R² = {v['R2']:.4f}")

    kon = uji_konvergensi(lam.mean(), tau, 0.0, 8 * tau, [tau * r for r in (0.5, 0.25, 0.125, 0.0625)])
    print("\nUji konvergensi terhadap solusi analitik")
    print(kon.round(5).to_string(index=False))
    print("Orde empiris:", {k: round(v, 2) for k, v in kon.attrs["orde"].items()})
