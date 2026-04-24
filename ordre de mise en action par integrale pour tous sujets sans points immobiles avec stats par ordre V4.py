# -*- coding: utf-8 -*-
"""
Analyse de l'ordre de mise en action V6.1
- Statistiques descriptives complètes (Mean, Std, Median, IQR)
- Kendall's W filtré sur le noyau dur (80% présence)
- Matrices de Spearman & Heatmaps couleur
- Bilan global avec corrélations moyennes et médianes
"""

import os
import glob
import re
import numpy as np
import pandas as pd
import scipy.signal as signal
from scipy.interpolate import CubicSpline
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, chi2

# =========================
# 📁 CHEMINS
# =========================
data_folder = r"C:\Users\felima\Documents\Python Scripts\Sujets Sains\Data astre face\tous_sujet_decoupe"
export_folder = r"C:\Users\felima\Documents\Python Scripts\AstreFace\ordre_marqueurs\V2 04-2026"
export_path = os.path.join(export_folder, "export")
os.makedirs(export_path, exist_ok=True)

# =========================
# 🔧 PARAMÈTRES
# =========================
N_POINTS = 105
N_NORM = 100
STATIC_THRESHOLD = 1.5
DERIV_THRESHOLD = 20
DERIV_WINDOW = 50
INTEGRAL_THRESHOLD = 1
MIN_PRESENCE_FOR_W = 0.80  
N_PERM = 200
RANDOM_SEED = 42

# =========================
# 🔧 FONCTIONS
# =========================
def butter_lowpass_filter(data, cutoff=5, fs=100, order=4):
    nyq = 0.5 * fs
    b, a = signal.butter(order, cutoff / nyq, btype='low')
    return signal.filtfilt(b, a, data, axis=0)

def change_of_basis_matrix(filt_data, nP):
    nF = filt_data.shape[0]
    trans = np.zeros((nF, nP, 3))
    for i in range(nF):
        f = filt_data[i]
        origin, x_pt, y_pt = f[0:3], f[3:6], f[6:9]
        pts = f[9:].reshape(nP, 3)
        vx = (x_pt - origin) / np.linalg.norm(x_pt - origin)
        vz_raw = np.cross(vx, (y_pt - origin) / np.linalg.norm(y_pt - origin))
        vz = vz_raw / np.linalg.norm(vz_raw)
        vy = np.cross(vz, vx)
        R = np.column_stack((vx, vy, vz))
        trans[i] = (pts - origin) @ R
    return trans.reshape(nF, nP * 3)

def kendalls_w_robust(rank_matrix):
    x = np.asarray(rank_matrix, dtype=float)
    n, m = x.shape
    if n < 2 or m < 2: return np.nan, np.nan, np.nan
    col_means = np.nanmean(x, axis=0)
    inds = np.where(np.isnan(x))
    x[inds] = np.take(col_means, inds[1])
    R = np.sum(x, axis=1)
    S = np.sum((R - np.mean(R))**2)
    W = (12 * S) / (m**2 * (n**3 - n))
    W = min(max(W, 0.0), 1.0)
    chi2_stat = m * (n - 1) * W
    p = 1 - chi2.cdf(chi2_stat, df=n - 1)
    return W, chi2_stat, p

def fast_permutation_kendall(rank_matrix, n_perm=200, seed=42):
    rng = np.random.default_rng(seed)
    obs_w, _, _ = kendalls_w_robust(rank_matrix.copy())
    count_sup = 0
    for _ in range(n_perm):
        perm_mat = rank_matrix.copy()
        for j in range(perm_mat.shape[1]):
            col = perm_mat[:, j]
            mask = ~np.isnan(col)
            if np.sum(mask) > 1:
                vals = col[mask]
                rng.shuffle(vals)
                col[mask] = vals
        w_p, _, _ = kendalls_w_robust(perm_mat)
        if w_p >= obs_w: count_sup += 1
    return obs_w, (count_sup + 1) / (n_perm + 1)

# =========================
# 🔄 TRAITEMENT PRINCIPAL
# =========================
csv_files = glob.glob(os.path.join(data_folder, "*.csv"))
results = {f"M{i}": [] for i in range(1, 6)}
names = {f"M{i}": [] for i in range(1, 6)}

for file in csv_files:
    fname = os.path.basename(file)
    m_match = re.search(r"M[1-5]", fname)
    if not m_match: continue
    mov = m_match.group(0)

    print(f"Analyse : {fname}")
    try:
        raw = pd.read_csv(file, header=None, skiprows=5, sep=None, engine='python').iloc[:, 2:].values
        filt = butter_lowpass_filter(raw)
        trans = change_of_basis_matrix(filt, N_POINTS)
        
        t_old, t_new = np.linspace(0, 1, filt.shape[0]), np.linspace(0, 1, N_NORM)
        norm_data = np.zeros((N_NORM, N_POINTS * 3))
        for c in range(N_POINTS * 3):
            y = trans[:, c]
            mask = ~np.isnan(y)
            if np.sum(mask) > 4:
                norm_data[:, c] = CubicSpline(t_old[mask], y[mask])(t_new)
            else: norm_data[:, c] = np.nan

        pts_reshaped = norm_data.reshape(N_NORM, N_POINTS, 3)
        disp = np.linalg.norm(pts_reshaped, axis=2)
        static = (np.nanmax(disp, axis=0) - np.nanmin(disp, axis=0)) < STATIC_THRESHOLD
        deriv = np.zeros_like(disp)
        deriv[:-1, :] = np.abs(np.diff(disp, axis=0)) * 100

        instants = []
        for i in range(N_POINTS):
            if static[i]: instants.append(np.nan); continue
            idx_act = np.where(deriv[:DERIV_WINDOW, i] > DERIV_THRESHOLD)[0]
            t0 = idx_act[0] if len(idx_act) > 0 else 0
            d_cum = np.abs(np.cumsum(disp[t0:, i] - disp[t0, i]))
            cross = np.where(d_cum >= INTEGRAL_THRESHOLD)[0]
            instants.append(cross[0] if len(cross) > 0 else np.nan)

        results[mov].append(np.array(instants))
        names[mov].append(fname)
    except Exception as e:
        print(f"⚠️ Erreur sur {fname} : {e}")


# =========================
# 📊 STATISTIQUES ET EXPORT
# =========================
summary_stats = []

for m in results:
    if not results[m]: continue
    
    arr = np.column_stack(results[m])
    n_subj = arr.shape[1]
    presence_rate = np.sum(~np.isnan(arr), axis=1) / n_subj
    
    # Export CSV Individuels
    df_m = pd.DataFrame(arr, columns=names[m])
    df_m["Mean"], df_m["Std"] = np.nanmean(arr, axis=1), np.nanstd(arr, axis=1)
    df_m["Median"], df_m["IQR"] = np.nanmedian(arr, axis=1), np.nanpercentile(arr, 75, axis=1) - np.nanpercentile(arr, 25, axis=1)
    df_m["Presence_Rate"] = presence_rate
    df_m.to_csv(os.path.join(export_path, f"{m}_results.csv"))

    # Matrices de Spearman
    rho_vals = []
    rho_mat = np.full((n_subj, n_subj), np.nan)
    if n_subj > 1:
        for i in range(n_subj):
            for j in range(i, n_subj):
                mask = ~np.isnan(arr[:, i]) & ~np.isnan(arr[:, j])
                if np.sum(mask) >= 3:
                    r, _ = spearmanr(arr[mask, i], arr[mask, j])
                    rho_mat[i, j] = rho_mat[j, i] = r
                    if i != j: rho_vals.append(r)
                elif i == j: rho_mat[i, j] = 1.0
        
        pd.DataFrame(rho_mat, index=names[m], columns=names[m]).to_csv(os.path.join(export_path, f"{m}_spearman_matrix.csv"))

        # Heatmap
        plt.figure(figsize=(10, 8))
        plt.imshow(rho_mat, cmap='coolwarm', vmin=-1, vmax=1)
        plt.colorbar(label="Spearman Rho")
        plt.title(f"Heatmap de concordance inter-sujets - {m}")
        plt.tight_layout()
        plt.savefig(os.path.join(export_path, f"{m}_heatmap_spearman.png"), dpi=300)
        plt.close()

    # Kendall W (Sur points actifs)
    mask_active = presence_rate >= MIN_PRESENCE_FOR_W
    filtered_arr = arr[mask_active, :]
    
    if filtered_arr.shape[0] >= 5:
        rank_arr = np.apply_along_axis(lambda x: pd.Series(x).rank(na_option='keep'), 0, filtered_arr)
        w, _, _ = kendalls_w_robust(rank_arr.copy())
        _, p_perm = fast_permutation_kendall(rank_arr, n_perm=N_PERM, seed=RANDOM_SEED)
        pts_count = filtered_arr.shape[0]
    else:
        w, p_perm, pts_count = np.nan, np.nan, filtered_arr.shape[0]

    summary_stats.append({
        "Mouvement": m, "Sujets": n_subj,
        "Kendall_W_Filtré": round(w, 4) if not np.isnan(w) else "N/A",
        "P_Value_Perm": round(p_perm, 4) if not np.isnan(p_perm) else "N/A",
        "Nb_Points_Analysés": pts_count,
        "Spearman_Moyen": round(np.nanmean(rho_vals), 4) if rho_vals else "N/A",
        "Spearman_Médian": round(np.nanmedian(rho_vals), 4) if rho_vals else "N/A"
    })

pd.DataFrame(summary_stats).to_csv(os.path.join(export_path, "global_summary_stats.csv"), index=False)
print(f"\n✅ TERMINÉ. Les dossiers d'export sont à jour dans : {export_path}")