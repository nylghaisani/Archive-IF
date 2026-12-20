import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.exceptions import ConvergenceWarning

warnings.filterwarnings("ignore", category=ConvergenceWarning)
DATA_PATH = "default_of_credit_card_clients.csv"   # file CSV kamu


# =====================================================================
# 1. FUNGSI lu_decompose(A) -> Screenshot: code_lu_decompose.png
# =====================================================================
def lu_decompose(A, pivot=True, tol=1e-12):
    """
    Faktorisasi PA = LU dengan partial pivoting (opsional).
    P disimpan sebagai vektor permutasi 1D berukuran n.
    Mendeteksi pivot yang mendekati nol (|a_kk| < tol).
    """
    A = np.array(A, dtype=np.float64, copy=True)
    n = A.shape[0]
    L = np.eye(n, dtype=np.float64)
    U = A.copy()
    P = np.arange(n, dtype=int)  # vektor permutasi

    for k in range(n - 1):
        if pivot:
            p = k + np.argmax(np.abs(U[k:, k]))
            if p != k:
                U[[k, p], k:] = U[[p, k], k:]
                P[[k, p]] = P[[p, k]]
                if k > 0:
                    L[[k, p], :k] = L[[p, k], :k]

        if abs(U[k, k]) < tol:
            raise ValueError(f"Pivot mendekati nol ({U[k, k]:.3e}) pada kolom {k}")

        # eliminasi semua baris di bawah pivot sekaligus.
        # Matematikanya sama: l_ik = a_ik / a_kk, lalu
        # baris_i <- baris_i - l_ik * baris_k untuk semua i > k.
        factors = U[k + 1:, k] / U[k, k]
        L[k + 1:, k] = factors
        U[k + 1:, k:] -= np.outer(factors, U[k, k:])
        U[k + 1:, k] = 0.0

    if abs(U[n - 1, n - 1]) < tol:
        raise ValueError(f"Pivot mendekati nol ({U[n-1, n-1]:.3e}) pada kolom {n-1}")

    return P, L, U


# =====================================================================
# 2. SUBSTITUSI MAJU & MUNDUR -> Screenshot: code_substitution.png
# =====================================================================
def forward_substitution(L, b, P=None):
    """Menyelesaikan L y = P b."""
    n = L.shape[0]
    pb = b[P] if P is not None else b.copy()
    y = np.zeros(n, dtype=np.float64)
    for i in range(n):
        y[i] = pb[i] - np.dot(L[i, :i], y[:i])
    return y


def backward_substitution(U, y, tol=1e-12):
    """Menyelesaikan U x = y."""
    n = U.shape[0]
    x = np.zeros(n, dtype=np.float64)
    for i in range(n - 1, -1, -1):
        if abs(U[i, i]) < tol:
            raise ValueError(f"Pivot nol pada substitusi mundur di indeks {i}")
        x[i] = (y[i] - np.dot(U[i, i + 1:], x[i + 1:])) / U[i, i]
    return x


def lu_solve(A, b, pivot=True):
    P, L, U = lu_decompose(A, pivot=pivot)
    y = forward_substitution(L, b, P)
    return backward_substitution(U, y)


# =====================================================================
# 3. ELM FIT & PREDICT -> Screenshot: code_elm.png
# =====================================================================
def relu(Z):
    return np.maximum(0.0, Z)


def elm_fit(X, t, L, lam=1e-2, seed=42, use_own_lu=True, pivot=True):
    """Melatih ELM dengan menyelesaikan (H^T H + lam*I) beta = H^T t."""
    rng = np.random.default_rng(seed)
    d = X.shape[1]
    W = rng.standard_normal((L, d))
    b = rng.standard_normal(L)
    H = relu(X @ W.T + b)

    HtH = H.T @ H
    Htt = H.T @ t
    A = HtH + lam * np.eye(L)
    c = Htt

    if use_own_lu:
        beta = lu_solve(A, c, pivot=pivot)
    else:
        beta = np.linalg.solve(A, c)

    return W, b, beta, HtH, Htt, A, c


def elm_predict(X, W, b, beta, threshold=0.5):
    """Menghitung skor kontinu f(x) dan label biner."""
    H = relu(X @ W.T + b)
    scores = H @ beta
    labels = (scores >= threshold).astype(int)
    return scores, labels


# =====================================================================
# 4. UPDATE STATISTIK TERAKUMULASI -> Screenshot: code_update.png
# =====================================================================
def update_statistics(HtH_old, Htt_old, X_batch, t_batch, W, b, lam=1e-2):
    """
    Memperbarui statistik H^T H dan H^T t dengan batch baru (Eq. 10),
    lalu melakukan faktorisasi LU satu kali.
    """
    H_b = relu(X_batch @ W.T + b)
    HtH_new = HtH_old + (H_b.T @ H_b)
    Htt_new = Htt_old + (H_b.T @ t_batch)
    L = HtH_new.shape[0]
    A_new = HtH_new + lam * np.eye(L)
    beta_new = lu_solve(A_new, Htt_new, pivot=True)
    return HtH_new, Htt_new, beta_new


# =====================================================================
# 5. UTILITAS DATASET & METRIK
# =====================================================================
def load_dataset(path=DATA_PATH):
    """Memuat dataset UCI (dukung .xls/.xlsx atau .csv)."""
    if path.endswith(".csv"):
        df = pd.read_csv(path)
    else:
        df = pd.read_excel(path, header=1)

    # Hapus kolom ID dan ambil target
    df = df.drop(columns=["ID"], errors="ignore")   # hapus kolom ID saja
    target_col = df.columns[-1]
    X = df.drop(columns=[target_col]).to_numpy(dtype=np.float64)
    t = df[target_col].to_numpy(dtype=np.float64)
    return X, t


def eval_metrics(t_true, scores, labels):
    return {
        "acc": accuracy_score(t_true, labels),
        "prec": precision_score(t_true, labels, zero_division=0),
        "rec": recall_score(t_true, labels, zero_division=0),
        "f1": f1_score(t_true, labels, zero_division=0),
        "auc": roc_auc_score(t_true, scores),
    }


def ms(values):
    """Format rata-rata dan standar deviasi antar-seed: mean+-std."""
    return f"{np.mean(values):.4f}+-{np.std(values):.4f}"


def rel_residual(A, x, b):
    return np.linalg.norm(A @ x - b) / np.linalg.norm(b)


# =====================================================================
# 6. SKRIP EKSPERIMEN UTAMA (E1 - E5) -> Screenshot: code_main.png
# =====================================================================
def main():
    # --- Parameter Utama ---
    SEEDS = [42, 43, 44, 45, 46]
    LAM_DEFAULT = 1e-2
    L_LIST = [50, 100, 250, 500, 1000, 2000]
    L_E3_E4 = 500
    # nilai eigen terkecil H^T H sekitar 10^2-10^3, jadi lambda <= 1
    # tidak berpengaruh. Rentang digeser supaya efek lambda terlihat.
    LAM_LIST = [1e-2, 1e0, 1e2, 1e3, 1e4, 1e5, 1e6]
    MLP_PARAMS = dict(hidden_layer_sizes=(L_E3_E4,), activation="relu",
                      solver="adam", learning_rate_init=1e-3,
                      batch_size=256, max_iter=50, early_stopping=True,
                      n_iter_no_change=5)

    # --- Phase 1: Preprocessing ---
    X, t = load_dataset(DATA_PATH)
    X_tr, X_te, t_tr, t_te = train_test_split(
        X, t, test_size=0.2, stratify=t, random_state=42
    )
    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)
    print(f"Dataset dimuat: X_tr={X_tr.shape}, X_te={X_te.shape}")

    # --- E1: Pengaruh Jumlah Neuron L ---
    print("\n=== E1: ELM-LU vs Jumlah Neuron L (lambda={}) ===".format(LAM_DEFAULT))
    for L in L_LIST:
        res_list, times = [], []
        for s in SEEDS:
            t0 = time.perf_counter()
            W, b, beta, _, _, _, _ = elm_fit(X_tr, t_tr, L, lam=LAM_DEFAULT, seed=s)
            times.append(time.perf_counter() - t0)
            scores, labels = elm_predict(X_te, W, b, beta)
            res_list.append(eval_metrics(t_te, scores, labels))
        # tampilkan mean+-std antar 5 seed
        print(
            f"L={L:4d} | Acc={ms([r['acc'] for r in res_list])} "
            f"| Prec={ms([r['prec'] for r in res_list])} "
            f"| Rec={ms([r['rec'] for r in res_list])} "
            f"| F1={ms([r['f1'] for r in res_list])} "
            f"| AUC={ms([r['auc'] for r in res_list])} "
            f"| Time={np.mean(times):.3f}+-{np.std(times):.3f}s"
        )

    # --- E2: LU Sendiri vs numpy.linalg.solve ---
    # yang diukur hanya waktu menyelesaikan A beta = c,
    # karena membentuk H dan H^T H sama untuk kedua metode.
    print("\n=== E2: LU Sendiri vs numpy.linalg.solve ===")
    for L in [250, 500, 1000, 2000]:
        r_lu, r_np, diff, t_lu, t_np = [], [], [], [], []
        for s in SEEDS:
            _, _, _, _, _, A, c = elm_fit(X_tr, t_tr, L, lam=LAM_DEFAULT, seed=s,
                                          use_own_lu=False)
            t0 = time.perf_counter()
            beta_lu = lu_solve(A, c, pivot=True)
            t_lu.append(time.perf_counter() - t0)

            t0 = time.perf_counter()
            beta_np = np.linalg.solve(A, c)
            t_np.append(time.perf_counter() - t0)

            r_lu.append(rel_residual(A, beta_lu, c))
            r_np.append(rel_residual(A, beta_np, c))
            diff.append(np.linalg.norm(beta_lu - beta_np))
        print(
            f"L={L:4d} | r_LU={np.mean(r_lu):.2e} | r_solve={np.mean(r_np):.2e} "
            f"| ||dbeta||={np.mean(diff):.2e} | t_LU={np.mean(t_lu):.3f}s "
            f"| t_solve={np.mean(t_np):.3f}s"
        )

    # --- E3: Pivoting, Regularisasi, dan Conditioning ---
    print(f"\n=== E3: Pengaruh lambda dan Pivoting (L={L_E3_E4}) ===")
    kappas = []
    for lam in LAM_LIST:
        k_list, rp_list, rnp_list, f1_list = [], [], [], []
        for s in SEEDS:
            # bentuk A sekali, lalu selesaikan dengan & tanpa pivot
            W, b, _, _, _, A, c = elm_fit(X_tr, t_tr, L_E3_E4, lam=lam, seed=s,
                                          use_own_lu=False)
            k_list.append(np.linalg.cond(A, 2))
            try:
                beta_p = lu_solve(A, c, pivot=True)
                rp_list.append(rel_residual(A, beta_p, c))
                scores, labels = elm_predict(X_te, W, b, beta_p)
                f1_list.append(f1_score(t_te, labels, zero_division=0))
            except ValueError:
                rp_list.append(np.nan)
                f1_list.append(np.nan)
            try:
                beta_np = lu_solve(A, c, pivot=False)
                rnp_list.append(rel_residual(A, beta_np, c))
            except ValueError:
                rnp_list.append(np.nan)
        k_mean = np.mean(k_list)
        kappas.append(k_mean)
        print(
            f"lam={lam:.0e} | kappa={k_mean:.2e} | r_piv={np.nanmean(rp_list):.2e} "
            f"| r_nopiv={np.nanmean(rnp_list):.2e} | F1={np.nanmean(f1_list):.4f}+-{np.nanstd(f1_list):.4f}"
        )

    # Simpan grafik plot_kappa_lambda.png
    plt.figure(figsize=(6, 3.8))
    plt.loglog(LAM_LIST, kappas, marker="o", linewidth=1.8, color="#1f4e79")
    plt.xlabel(r"Regularization parameter $\lambda$")
    plt.ylabel(r"Condition number $\kappa_2(A)$")
    plt.title(f"Condition Number of $A$ vs. $\\lambda$ ($L={L_E3_E4}$)")
    plt.grid(True, which="both", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("plot_kappa_lambda.png", dpi=200)
    plt.close()

    # --- E3b: Kapan pivoting penting? (matriks tidak SPD) ---
    # A = H^T H + lam I selalu SPD, jadi tanpa pivoting pun stabil.
    # Contoh kecil ini menunjukkan kegagalan LU tanpa pivoting
    # ketika pivot pertama sangat kecil.
    print("\n=== E3b: Demo pivot kecil (A=[[eps,1],[1,1]], b=[1,2]) ===")
    for eps in [1e-4, 1e-8, 1e-12, 1e-16]:
        A_d = np.array([[eps, 1.0], [1.0, 1.0]])
        b_d = np.array([1.0, 2.0])
        x_true = np.linalg.solve(A_d, b_d)
        x_p = lu_solve(A_d, b_d, pivot=True)
        try:
            x_np = lu_solve(A_d, b_d, pivot=False)
            err_np = np.linalg.norm(x_np - x_true) / np.linalg.norm(x_true)
        except ValueError:
            err_np = None   # pivot < tol terdeteksi, faktorisasi ditolak
        err_p = np.linalg.norm(x_p - x_true) / np.linalg.norm(x_true)
        txt_np = "ditolak (pivot ~ 0)" if err_np is None else f"{err_np:.2e}"
        print(f"eps={eps:.0e} | err_pivot={err_p:.2e} | err_nopivot={txt_np}")

    # --- E4: ELM-LU vs Backpropagation (MLP + Adam) ---
    print(f"\n=== E4: ELM-LU vs MLP+Adam (L={L_E3_E4}) ===")
    elm_m, elm_t, mlp_m, mlp_t, mlp_ep = [], [], [], [], []
    for s in SEEDS:
        t0 = time.perf_counter()
        W, b, beta, _, _, _, _ = elm_fit(X_tr, t_tr, L_E3_E4, lam=LAM_DEFAULT, seed=s)
        elm_t.append(time.perf_counter() - t0)
        sc, lb = elm_predict(X_te, W, b, beta)
        elm_m.append(eval_metrics(t_te, sc, lb))

        mlp = MLPClassifier(random_state=s, **MLP_PARAMS)
        t0 = time.perf_counter()
        mlp.fit(X_tr, t_tr)
        mlp_t.append(time.perf_counter() - t0)
        prob = mlp.predict_proba(X_te)[:, 1]
        mlp_m.append(eval_metrics(t_te, prob, (prob >= 0.5).astype(int)))
        mlp_ep.append(mlp.n_iter_)

    for name, m_list, t_list, ep in [("ELM-LU", elm_m, elm_t, [1] * len(SEEDS)),
                                     ("MLP   ", mlp_m, mlp_t, mlp_ep)]:
        print(f"{name} | Acc={ms([m['acc'] for m in m_list])} "
              f"| F1={ms([m['f1'] for m in m_list])} "
              f"| AUC={ms([m['auc'] for m in m_list])} "
              f"| Time={np.mean(t_list):.3f}+-{np.std(t_list):.3f}s "
              f"| Ep={np.mean(ep):.1f}+-{np.std(ep):.1f}")

    # --- E5: Update Model Secara Inkremental (4 Batch) ---
    print(f"\n=== E5: Waktu Update Model per Batch (L={L_E3_E4}) ===")
    n_init = len(X_tr) // 2
    batches = np.array_split(np.arange(n_init, len(X_tr)), 4)
    W, b, _, HtH, Htt, _, _ = elm_fit(X_tr[:n_init], t_tr[:n_init], L_E3_E4, lam=LAM_DEFAULT, seed=42)
    cur_idx = np.arange(n_init)

    for i, b_idx in enumerate(batches, 1):
        t0 = time.perf_counter()
        HtH, Htt, beta = update_statistics(HtH, Htt, X_tr[b_idx], t_tr[b_idx], W, b, lam=LAM_DEFAULT)
        t_elm_upd = time.perf_counter() - t0
        _, lb = elm_predict(X_te, W, b, beta)          # cek kualitas model
        f1_elm = f1_score(t_te, lb, zero_division=0)

        cur_idx = np.concatenate([cur_idx, b_idx])
        mlp = MLPClassifier(random_state=42, **MLP_PARAMS)
        t0 = time.perf_counter()
        mlp.fit(X_tr[cur_idx], t_tr[cur_idx])
        t_mlp_upd = time.perf_counter() - t0
        f1_mlp = f1_score(t_te, mlp.predict(X_te), zero_division=0)

        print(f"Batch {i} | n={len(cur_idx)} | ELM-LU update={t_elm_upd:.3f}s (F1={f1_elm:.4f}) "
              f"| MLP retrain={t_mlp_upd:.3f}s (F1={f1_mlp:.4f})")


if __name__ == "__main__":
    main()