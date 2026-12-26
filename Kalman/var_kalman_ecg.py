# -*- coding: utf-8 -*-
"""
VAR + Фильтр Калмана / RTS-сглаживание для 8-канальной ЭКГ.

Задачи:
1. Обучить векторную авторегрессию VAR(p) на чистом участке train (8 отведений).
2. Оценить ковариацию шума измерений R на участке test без использования эталона ref
   (методом максимального правдоподобия по невязкам фильтра Калмана и по 4-м разностям).
3. Применить модель VAR(p) в пространстве состояний в фильтре Калмана (каузальная фильтрация)
   и сглаживателе Рауха–Тунга–Штрибеля / Дурбина–Купмана (RTS) на зашумлённом участке test
   с двумя полными (по всем 8 отведениям) пропусками.
4. Сравнить результаты с эталоном ref_* (наблюдаемые точки, короткий пропуск, длинный пропуск,
   наблюдаемые пики QRS и пик QRS, попавший в длинный пропуск) и построить диагностические графики.
"""

from __future__ import annotations

import glob
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.signal import find_peaks
from statsmodels.tsa.api import VAR


LEADS = ["I", "II", "V1", "V2", "V3", "V4", "V5", "V6"]
OBS_COLS = [f"obs_{l}" for l in LEADS]
REF_COLS = [f"ref_{l}" for l in LEADS]
FS = 250.0
DT = 1.0 / FS


@dataclass
class VARModel:
    p: int
    A_coefs: np.ndarray   # (p, K, K)
    c: np.ndarray         # (K,)
    Q: np.ndarray         # (K, K)
    max_eig: float
    aic: float
    bic: float
    hqic: float


@dataclass
class KalmanResult:
    p: int
    label: str
    y_filt: np.ndarray
    P_filt_y: np.ndarray
    y_smooth: np.ndarray
    P_smooth_y: Optional[np.ndarray]
    loglik: float
    sigma_r_mle: float


def locate_input_csv(base_dir: str) -> str:
    """Надёжный поиск входного CSV независимо от NFD/NFC нормализации кириллицы."""
    candidates = sorted(glob.glob(os.path.join(base_dir, "*.csv")))
    for path in candidates:
        name = os.path.basename(path)
        if "ЭКГ" in name or "Калман" in name:
            return path
    if not candidates:
        raise FileNotFoundError(f"В папке {base_dir!r} не найдено CSV-файлов.")
    return candidates[0]


def fit_var_model(train_y: np.ndarray, p: int) -> VARModel:
    """Обучение OLS VAR(p) на train и проверка стационарности сопутствующей матрицы."""
    model = VAR(train_y)
    res = model.fit(p)
    K = train_y.shape[1]
    m = K * p
    F = np.zeros((m, m))
    F[:K, :] = res.coefs.transpose(1, 0, 2).reshape(K, m)
    if p > 1:
        F[K:, :-K] = np.eye(m - K)
    max_eig = float(np.max(np.abs(np.linalg.eigvals(F))))
    return VARModel(
        p=p,
        A_coefs=res.coefs.copy(),
        c=res.intercept.copy(),
        Q=res.sigma_u.copy(),
        max_eig=max_eig,
        aic=float(res.aic),
        bic=float(res.bic),
        hqic=float(res.hqic),
    )


def estimate_blind_r_diff4(Y: np.ndarray) -> np.ndarray:
    """Слепая оценка СКО белого шума по 4-м конечным разностям на наблюдаемых фрагментах."""
    valid = ~np.isnan(Y[:, 0])
    padded = np.concatenate([[False], valid, [False]])
    starts = np.where(padded[1:] & ~padded[:-1])[0]
    ends = np.where(~padded[1:] & padded[:-1])[0]
    chunks = [np.diff(Y[s:e], n=4, axis=0) for s, e in zip(starts, ends) if e - s > 10]
    d4 = np.vstack(chunks)
    # Для белого шума Var(Delta^4 v_t) = C(8, 4) * sigma^2 = 70 * sigma^2
    return np.sqrt(np.var(d4, axis=0, ddof=1) / 70.0)


def run_var_kalman_smoother(
    Y: np.ndarray,
    var_model: VARModel,
    R: np.ndarray,
    x0: np.ndarray,
    P0: np.ndarray,
    compute_smooth: bool = True,
    compute_smooth_cov: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], Optional[np.ndarray], float]:
    """
    Точный фильтр Калмана в сопутствующей форме пространства состояний для VAR(p)
    + точный сглаживатель Дурбина–Купмана (эквивалентен RTS без обращения сингулярных матриц).

    Модель пространства состояний (m = K * p):
        x_t = F x_{t-1} + d + w_t,    w_t ~ N(0, Q_tilde)
        z_t = H_t x_t + v_t,          v_t ~ N(0, R_t)
    где x_t = [y_t^T, y_{t-1}^T, ..., y_{t-p+1}^T]^T.
    Поддерживает произвольные частичные и полные (по всем отведениям) пропуски NaN.
    """
    T, K = Y.shape
    p = var_model.p
    m = K * p
    A = var_model.A_coefs.transpose(1, 0, 2).reshape(K, m)  # (K, m)
    c = var_model.c
    Q = var_model.Q

    y_filt = np.zeros((T, K))
    P_filt_y = np.zeros((T, K, K))
    y_pred_store = np.zeros((T, K)) if compute_smooth else None
    Pp_top = np.zeros((T, K, m)) if compute_smooth else None
    K_gains: List[Optional[np.ndarray]] = [None] * T
    Sinv_nu_list: List[Optional[np.ndarray]] = [None] * T
    Sinv_list: List[Optional[np.ndarray]] = [None] * T
    obs_idx_list: List[Optional[np.ndarray]] = [None] * T

    x_prev = x0.copy()
    P_prev = P0.copy()
    loglik = 0.0

    for t in range(T):
        # 1. Шаг прогноза (используем блочную структуру сопутствующей матрицы F)
        xp = np.empty(m)
        xp[:K] = A @ x_prev + c
        if p > 1:
            xp[K:] = x_prev[:-K]

        AP = A @ P_prev  # (K, m)
        Pp = np.empty((m, m))
        Pp[:K, :K] = AP @ A.T + Q
        if p > 1:
            Pp[:K, K:] = AP[:, :-K]
            Pp[K:, :K] = Pp[:K, K:].T
            Pp[K:, K:] = P_prev[:-K, :-K]
        Pp = 0.5 * (Pp + Pp.T)

        if compute_smooth:
            y_pred_store[t] = xp[:K]
            Pp_top[t] = Pp[:K, :]

        # 2. Шаг коррекции (если есть хотя бы одно наблюдаемое отведение)
        obs_mask = ~np.isnan(Y[t])
        if np.any(obs_mask):
            idx = np.where(obs_mask)[0]
            obs_idx_list[t] = idx
            yt = Y[t, idx]
            nu = yt - xp[idx]
            S = Pp[np.ix_(idx, idx)] + R[np.ix_(idx, idx)]
            S = 0.5 * (S + S.T)

            L = np.linalg.cholesky(S)
            logdet = 2.0 * np.sum(np.log(np.diag(L)))
            Sinv_nu = np.linalg.solve(L.T, np.linalg.solve(L, nu))
            loglik += -0.5 * (len(idx) * np.log(2.0 * np.pi) + logdet + float(nu @ Sinv_nu))

            PHt = Pp[:, idx]  # (m, k_obs)
            Kg = np.linalg.solve(L.T, np.linalg.solve(L, PHt.T)).T  # (m, k_obs)

            xf = xp + Kg @ nu
            Pf = Pp - Kg @ PHt.T
            Pf = 0.5 * (Pf + Pf.T)

            if compute_smooth:
                K_gains[t] = Kg
                Sinv_nu_list[t] = Sinv_nu
                if compute_smooth_cov:
                    Sinv_list[t] = np.linalg.solve(L.T, np.linalg.solve(L, np.eye(len(idx))))
        else:
            # Полный пропуск: коррекция не выполняется (K_t = 0)
            xf = xp
            Pf = Pp

        y_filt[t] = xf[:K]
        P_filt_y[t] = Pf[:K, :K]
        x_prev = xf
        P_prev = Pf

    if not compute_smooth:
        return y_filt, P_filt_y, None, None, loglik

    # 3. Обратный проход сглаживания (Durbin–Koopman, математически идентичен RTS)
    y_smooth = np.zeros((T, K))
    r = np.zeros(m)
    for t in range(T - 1, -1, -1):
        u = A.T @ r[:K]
        if p > 1:
            u[:-K] += r[K:]
        idx = obs_idx_list[t]
        if idx is not None:
            Kg = K_gains[t]
            r_prev = u.copy()
            r_prev[idx] += Sinv_nu_list[t] - (Kg.T @ u)
        else:
            r_prev = u
        y_smooth[t] = y_pred_store[t] + Pp_top[t] @ r_prev
        r = r_prev

    P_smooth_y = None
    if compute_smooth_cov:
        P_smooth_y = np.zeros((T, K, K))
        N = np.zeros((m, m))
        for t in range(T - 1, -1, -1):
            W = A.T @ N[:K, :K] @ A
            if p > 1:
                AtN12 = A.T @ N[:K, K:]
                W[:, :-K] += AtN12
                W[:-K, :] += AtN12.T
                W[:-K, :-K] += N[K:, K:]
            idx = obs_idx_list[t]
            if idx is not None:
                Kg = K_gains[t]
                WKg = W @ Kg
                KgTWKg = Kg.T @ WKg
                N_prev = W
                N_prev[:, idx] -= WKg
                N_prev[idx, :] -= WKg.T
                N_prev[np.ix_(idx, idx)] += KgTWKg + Sinv_list[t]
                N_prev = 0.5 * (N_prev + N_prev.T)
            else:
                N_prev = 0.5 * (W + W.T)
            Ps = Pp_top[t][:, :K] - Pp_top[t] @ N_prev @ Pp_top[t].T
            P_smooth_y[t] = 0.5 * (Ps + Ps.T)
            N = N_prev

    return y_filt, P_filt_y, y_smooth, P_smooth_y, loglik


def estimate_mle_sigma_r(
    Y: np.ndarray,
    var_model: VARModel,
    x0: np.ndarray,
    P0: np.ndarray,
) -> float:
    """Слепая оценка СКО шума измерений sigma_R (R = sigma_R^2 I) максимизацией правдоподобия Калмана."""
    K = Y.shape[1]

    def neg_ll(sigma: float) -> float:
        R = np.eye(K) * (sigma ** 2)
        _, _, _, _, ll = run_var_kalman_smoother(
            Y, var_model, R, x0, P0, compute_smooth=False, compute_smooth_cov=False
        )
        return -ll

    opt = minimize_scalar(neg_ll, bounds=(0.015, 0.09), method="bounded", options={"xatol": 5e-4})
    return float(opt.x)


def linear_interp_gaps(y_base: np.ndarray, gap_mask: np.ndarray) -> np.ndarray:
    """Линейная интерполяция на пропусках (базовый ориентир без динамической модели)."""
    out = y_base.copy()
    idx_all = np.arange(len(y_base))
    valid = ~gap_mask
    for k in range(y_base.shape[1]):
        out[gap_mask, k] = np.interp(idx_all[gap_mask], idx_all[valid], y_base[valid, k])
    return out


def compute_metrics(pred: np.ndarray, ref: np.ndarray) -> Dict[str, float]:
    err = pred - ref
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    sig_pow = float(np.mean(ref ** 2))
    err_pow = float(np.mean(err ** 2))
    snr_db = float(10.0 * np.log10(sig_pow / max(err_pow, 1e-15)))
    corr = float(np.corrcoef(pred.ravel(), ref.ravel())[0, 1])
    return {"rmse": rmse, "mae": mae, "snr_db": snr_db, "corr": corr}


def pure_var_forecast_gap(var_model: VARModel, clean_hist: np.ndarray, steps: int) -> np.ndarray:
    """Теоретический предел линейного VAR(p) без шума: чистый прогноз на `steps` шагов вперёд."""
    p = var_model.p
    K = clean_hist.shape[1]
    buf = clean_hist[-p:].copy()
    fc = np.zeros((steps, K))
    for h in range(steps):
        y_next = var_model.c.copy()
        for i in range(p):
            y_next += var_model.A_coefs[i] @ buf[-1 - i]
        fc[h] = y_next
        buf = np.vstack([buf[1:], y_next])
    return fc


def setup_plot_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 200,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#cccccc",
    })


def main() -> None:
    t_start = time.time()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(base_dir, "results")
    os.makedirs(out_dir, exist_ok=True)

    csv_path = locate_input_csv(base_dir)
    df = pd.read_csv(csv_path)
    print(f"Загружен датасет: {csv_path} ({len(df)} строк, fs={FS:.0f} Гц)")

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    train_ref = train_df[REF_COLS].values
    test_ref = test_df[REF_COLS].values
    test_obs = test_df[OBS_COLS].values
    test_time = test_df["time_s"].values

    # Автоматическое определение пропусков на test
    gap_mask_all = np.isnan(test_obs[:, 0])
    obs_mask = ~gap_mask_all
    padded = np.concatenate([[False], gap_mask_all, [False]])
    g_starts = np.where(padded[1:] & ~padded[:-1])[0]
    g_ends = np.where(~padded[1:] & padded[:-1])[0]
    gaps = [(int(s), int(e)) for s, e in zip(g_starts, g_ends)]
    print("Обнаруженные пропуски на test (локальные индексы и время):")
    for idx_g, (s, e) in enumerate(gaps, 1):
        print(f"  Пропуск {idx_g}: idx={s}..{e-1} (длина {e-s} отсч. = {(e-s)*4} мс), t={test_time[s]:.3f}..{test_time[e-1]:.3f} с")

    g1_s, g1_e = gaps[0]
    g2_s, g2_e = gaps[1]
    gap1_slice = slice(g1_s, g1_e)
    gap2_slice = slice(g2_s, g2_e)

    # Поиск пиков QRS на test по норме эталонного 8-канального сигнала
    ref_norm = np.linalg.norm(test_ref, axis=1)
    r_peaks_test, _ = find_peaks(ref_norm, distance=100, height=0.5)
    missing_r_peaks = [int(p) for p in r_peaks_test if g2_s <= p < g2_e]
    obs_r_peaks = [int(p) for p in r_peaks_test if not (g2_s <= p < g2_e)]
    rpk_gap2 = missing_r_peaks[0]
    print(f"Пиков QRS на test: {len(r_peaks_test)} (наблюдаемых: {len(obs_r_peaks)}, в длинном пропуске: idx={rpk_gap2}, t={test_time[rpk_gap2]:.3f} с)")

    # 1. Критерии выбора порядка VAR(p) на train (p = 1..50)
    print("\n--- 1. Подбор порядка VAR(p) на train ---")
    var_engine = VAR(train_ref)
    order_rows = []
    for p in range(1, 51):
        res_p = var_engine.fit(p)
        order_rows.append({
            "p": p,
            "window_ms": p * 4.0,
            "aic": float(res_p.aic),
            "bic": float(res_p.bic),
            "hqic": float(res_p.hqic),
            "mean_resid_std": float(np.mean(np.sqrt(np.diag(res_p.sigma_u)))),
        })
    order_df = pd.DataFrame(order_rows)
    p_bic = int(order_df.loc[order_df["bic"].idxmin(), "p"])
    p_hqic = int(order_df.loc[order_df["hqic"].idxmin(), "p"])
    p_aic = int(order_df.loc[order_df["aic"].idxmin(), "p"])
    print(f"Оптимальный порядок на train: BIC -> p={p_bic}, HQIC -> p={p_hqic}, AIC -> p={p_aic}")

    # Слепая оценка шума по 4-м разностям (для справки и сравнения с MLE)
    sigma_d4 = estimate_blind_r_diff4(test_obs)
    true_noise_std = np.std(test_obs[obs_mask] - test_ref[obs_mask], axis=0)
    print(f"Слепая оценка шума (4-е разности): mean sigma = {sigma_d4.mean():.5f} мВ (истинное СКО = {true_noise_std.mean():.5f} мВ)")

    # 2. Обучение и прогон моделей VAR(p) в фильтре Калмана + RTS-сглаживателе
    # Сравниваем 3 осмысленных порядка:
    #   - p = p_bic (18, 72 мс)  — оптимальный по BIC (классический парсимоничный выбор)
    #   - p = p_aic (32, 128 мс) — оптимальный по AIC (основная стандартная модель)
    #   - p = 50    (200 мс)     — расширенное окно, охватывающее интервал P–R (~179 мс)
    selected_specs = [
        (p_bic, f"VAR({p_bic}) [BIC, {p_bic*4} мс]"),
        (p_aic, f"VAR({p_aic}) [AIC, {p_aic*4} мс]"),
        (50,    "VAR(50) [PR-окно, 200 мс]"),
    ]

    var_models: Dict[int, VARModel] = {}
    kf_results: Dict[int, KalmanResult] = {}
    K = len(LEADS)

    print("\n--- 2. Фильтр Калмана и RTS-сглаживание на test ---")
    for p, label in selected_specs:
        t0 = time.time()
        vm = fit_var_model(train_ref, p)
        var_models[p] = vm
        # Инициализация состояния из последних p чистых отсчётов train (test продолжает train через 4 мс)
        x0 = np.concatenate([train_ref[-1 - i] for i in range(p)])
        P0 = np.eye(K * p) * 1e-8

        # Слепая оценка sigma_R по MLE правдоподобия фильтра Калмана на test_obs
        sigma_r_mle = estimate_mle_sigma_r(test_obs, vm, x0, P0)
        R_mle = np.eye(K) * (sigma_r_mle ** 2)

        yf, Pf, ys, Ps, ll = run_var_kalman_smoother(
            test_obs, vm, R_mle, x0, P0, compute_smooth=True, compute_smooth_cov=True
        )
        kf_results[p] = KalmanResult(
            p=p, label=label, y_filt=yf, P_filt_y=Pf,
            y_smooth=ys, P_smooth_y=Ps, loglik=ll, sigma_r_mle=sigma_r_mle
        )
        print(
            f"  {label:28s} | max|λ|={vm.max_eig:.5f} | σ_R(MLE)={sigma_r_mle:.5f} | "
            f"LogLik={ll:.1f} | время={time.time()-t0:.1f}с"
        )

    # Дополнительно: кривая качества по p для графика чувствительности (без ковариации сглаживания — быстро)
    sweep_ps = [2, 4, 6, 8, 10, 12, 15, 18, 23, 25, 32, 40, 50, 65]
    sweep_rows = []
    R_sweep = np.eye(K) * (kf_results[p_aic].sigma_r_mle ** 2)
    print("\n--- 3. Скан по порядку p = 2..65 ---")
    for p in sweep_ps:
        if p in kf_results:
            kr = kf_results[p]
            yf, ys, ll = kr.y_filt, kr.y_smooth, kr.loglik
            vm = var_models[p]
        else:
            vm = fit_var_model(train_ref, p)
            x0 = np.concatenate([train_ref[-1 - i] for i in range(p)])
            P0 = np.eye(K * p) * 1e-8
            yf, _, ys, _, ll = run_var_kalman_smoother(
                test_obs, vm, R_sweep, x0, P0, compute_smooth=True, compute_smooth_cov=False
            )
        fc_clean = pure_var_forecast_gap(vm, test_ref[:g2_s], g2_e - g2_s)
        sweep_rows.append({
            "p": p,
            "window_ms": p * 4.0,
            "max_eig": vm.max_eig,
            "loglik": ll,
            "obs_rmse_kf": compute_metrics(yf[obs_mask], test_ref[obs_mask])["rmse"],
            "obs_rmse_rts": compute_metrics(ys[obs_mask], test_ref[obs_mask])["rmse"],
            "gap1_rmse_kf": compute_metrics(yf[gap1_slice], test_ref[gap1_slice])["rmse"],
            "gap1_rmse_rts": compute_metrics(ys[gap1_slice], test_ref[gap1_slice])["rmse"],
            "gap2_rmse_kf": compute_metrics(yf[gap2_slice], test_ref[gap2_slice])["rmse"],
            "gap2_rmse_rts": compute_metrics(ys[gap2_slice], test_ref[gap2_slice])["rmse"],
            "gap2_corr_rts": compute_metrics(ys[gap2_slice], test_ref[gap2_slice])["corr"],
            "rpk_II_kf": float(np.max(yf[gap2_slice, 1])),
            "rpk_II_rts": float(np.max(ys[gap2_slice, 1])),
            "rpk_II_clean_fc": float(np.max(fc_clean[:, 1])),
            "rpk_II_ref": float(test_ref[rpk_gap2, 1]),
        })
    sweep_df = pd.DataFrame(sweep_rows)

    # 3. Сводная таблица метрик (включая линейную интерполяцию как ориентир)
    noisy_obs_m = compute_metrics(test_obs[obs_mask], test_ref[obs_mask])
    # Линейная интерполяция по сглаженным границам VAR(32)
    lin_interp = linear_interp_gaps(kf_results[p_aic].y_smooth, gap_mask_all)

    summary_rows = [
        {
            "method": "Исходные наблюдения (obs)",
            "all_rmse": np.nan,
            "obs_rmse": noisy_obs_m["rmse"],
            "obs_mae": noisy_obs_m["mae"],
            "obs_snr_db": noisy_obs_m["snr_db"],
            "gap1_rmse": np.nan,
            "gap2_rmse": np.nan,
            "gap2_corr": np.nan,
            "gap2_II_peak_mV": np.nan,
            "gap2_II_peak_pct": np.nan,
            "gap2_II_dt_ms": np.nan,
        },
        {
            "method": "Лин. интерполяция (границы RTS)",
            "all_rmse": compute_metrics(lin_interp, test_ref)["rmse"],
            "obs_rmse": compute_metrics(lin_interp[obs_mask], test_ref[obs_mask])["rmse"],
            "obs_mae": compute_metrics(lin_interp[obs_mask], test_ref[obs_mask])["mae"],
            "obs_snr_db": compute_metrics(lin_interp[obs_mask], test_ref[obs_mask])["snr_db"],
            "gap1_rmse": compute_metrics(lin_interp[gap1_slice], test_ref[gap1_slice])["rmse"],
            "gap2_rmse": compute_metrics(lin_interp[gap2_slice], test_ref[gap2_slice])["rmse"],
            "gap2_corr": compute_metrics(lin_interp[gap2_slice], test_ref[gap2_slice])["corr"],
            "gap2_II_peak_mV": float(np.max(lin_interp[gap2_slice, 1])),
            "gap2_II_peak_pct": float(np.max(lin_interp[gap2_slice, 1]) / test_ref[rpk_gap2, 1] * 100.0),
            "gap2_II_dt_ms": float((np.argmax(lin_interp[gap2_slice, 1]) - (rpk_gap2 - g2_s)) * 4.0),
        },
    ]

    for p, label in selected_specs:
        kr = kf_results[p]
        for mode_name, est in [("Калман (фильтр)", kr.y_filt), ("Калман (RTS-сглаж.)", kr.y_smooth)]:
            m_all = compute_metrics(est, test_ref)
            m_obs = compute_metrics(est[obs_mask], test_ref[obs_mask])
            m_g1 = compute_metrics(est[gap1_slice], test_ref[gap1_slice])
            m_g2 = compute_metrics(est[gap2_slice], test_ref[gap2_slice])
            pk_ii = float(np.max(est[gap2_slice, 1]))
            pk_idx = int(np.argmax(est[gap2_slice, 1]))
            dt_ms = (pk_idx - (rpk_gap2 - g2_s)) * 4.0
            summary_rows.append({
                "method": f"{label} — {mode_name}",
                "all_rmse": m_all["rmse"],
                "obs_rmse": m_obs["rmse"],
                "obs_mae": m_obs["mae"],
                "obs_snr_db": m_obs["snr_db"],
                "gap1_rmse": m_g1["rmse"],
                "gap2_rmse": m_g2["rmse"],
                "gap2_corr": m_g2["corr"],
                "gap2_II_peak_mV": pk_ii,
                "gap2_II_peak_pct": pk_ii / test_ref[rpk_gap2, 1] * 100.0,
                "gap2_II_dt_ms": dt_ms,
            })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(out_dir, "metrics_summary.csv"), index=False)
    sweep_df.to_csv(os.path.join(out_dir, "lag_order_sweep.csv"), index=False)
    order_df.to_csv(os.path.join(out_dir, "var_train_order_selection.csv"), index=False)

    # 4. Детальная статистика по всем 8 отведениям (для основной модели AIC VAR(32) и PR-модели VAR(50))
    per_lead_rows = []
    for p in [p_bic, p_aic, 50]:
        kr = kf_results[p]
        sd_rts = np.sqrt(np.diagonal(kr.P_smooth_y, axis1=1, axis2=2))
        for j, lead in enumerate(LEADS):
            obs_err_raw = np.sqrt(np.mean((test_obs[obs_mask, j] - test_ref[obs_mask, j]) ** 2))
            obs_err_kf = np.sqrt(np.mean((kr.y_filt[obs_mask, j] - test_ref[obs_mask, j]) ** 2))
            obs_err_rts = np.sqrt(np.mean((kr.y_smooth[obs_mask, j] - test_ref[obs_mask, j]) ** 2))
            g1_err_rts = np.sqrt(np.mean((kr.y_smooth[gap1_slice, j] - test_ref[gap1_slice, j]) ** 2))
            g2_err_rts = np.sqrt(np.mean((kr.y_smooth[gap2_slice, j] - test_ref[gap2_slice, j]) ** 2))
            # Экстремум комплекса QRS в длинном пропуске (R для I, II, V3..V6; глубокий S для V1, V2)
            ext_offset = int(np.argmax(np.abs(test_ref[gap2_slice, j])))
            ref_ext = float(test_ref[gap2_slice, j][ext_offset])
            if ref_ext >= 0:
                rec_ext_kf = float(np.max(kr.y_filt[gap2_slice, j]))
                rec_ext_rts = float(np.max(kr.y_smooth[gap2_slice, j]))
                rec_off_rts = int(np.argmax(kr.y_smooth[gap2_slice, j]))
            else:
                rec_ext_kf = float(np.min(kr.y_filt[gap2_slice, j]))
                rec_ext_rts = float(np.min(kr.y_smooth[gap2_slice, j]))
                rec_off_rts = int(np.argmin(kr.y_smooth[gap2_slice, j]))
            # Z-оценка в точке истинного экстремума QRS
            z_ext = abs(kr.y_smooth[g2_s + ext_offset, j] - ref_ext) / max(sd_rts[g2_s + ext_offset, j], 1e-12)
            # Сохранение амплитуды на 18 наблюдаемых пиках QRS
            obs_pk_ratios = []
            for rp in obs_r_peaks:
                w = slice(max(rp - 12, 0), min(rp + 15, len(test_ref)))
                e_i = int(np.argmax(np.abs(test_ref[w, j])))
                rv = test_ref[w, j][e_i]
                sv = np.max(kr.y_smooth[w, j]) if rv >= 0 else np.min(kr.y_smooth[w, j])
                obs_pk_ratios.append(sv / rv * 100.0)
            per_lead_rows.append({
                "p": p,
                "lead": lead,
                "raw_obs_rmse": obs_err_raw,
                "kf_obs_rmse": obs_err_kf,
                "rts_obs_rmse": obs_err_rts,
                "noise_reduction_x": obs_err_raw / obs_err_rts,
                "rts_gap1_rmse": g1_err_rts,
                "rts_gap2_rmse": g2_err_rts,
                "obs_qrs_amp_preserved_pct": float(np.mean(obs_pk_ratios)),
                "gap2_qrs_ref_mV": ref_ext,
                "gap2_qrs_kf_mV": rec_ext_kf,
                "gap2_qrs_rts_mV": rec_ext_rts,
                "gap2_qrs_rts_pct": rec_ext_rts / ref_ext * 100.0,
                "gap2_qrs_dt_ms": (rec_off_rts - ext_offset) * 4.0,
                "gap2_qrs_zscore": float(z_ext),
                "obs_95ci_coverage_pct": float(
                    np.mean(np.abs(kr.y_smooth[obs_mask, j] - test_ref[obs_mask, j]) <= 1.96 * sd_rts[obs_mask, j]) * 100.0
                ),
            })
    per_lead_df = pd.DataFrame(per_lead_rows)
    per_lead_df.to_csv(os.path.join(out_dir, "per_lead_metrics.csv"), index=False)

    # 5. Экспорт восстановленных рядов на test (основная AIC VAR(32) + VAR(50))
    export_df = pd.DataFrame({"time_s": test_time, "is_gap": gap_mask_all.astype(int)})
    kr_main = kf_results[p_aic]
    kr_ext = kf_results[50]
    sd_main = np.sqrt(np.diagonal(kr_main.P_smooth_y, axis1=1, axis2=2))
    sd_ext = np.sqrt(np.diagonal(kr_ext.P_smooth_y, axis1=1, axis2=2))
    for j, lead in enumerate(LEADS):
        export_df[f"obs_{lead}"] = test_obs[:, j]
        export_df[f"ref_{lead}"] = test_ref[:, j]
        export_df[f"kf_var{p_aic}_{lead}"] = kr_main.y_filt[:, j]
        export_df[f"rts_var{p_aic}_{lead}"] = kr_main.y_smooth[:, j]
        export_df[f"rts_var{p_aic}_std_{lead}"] = sd_main[:, j]
        export_df[f"rts_var50_{lead}"] = kr_ext.y_smooth[:, j]
        export_df[f"rts_var50_std_{lead}"] = sd_ext[:, j]
    export_df.to_csv(os.path.join(out_dir, "reconstructed_test_var_kalman.csv"), index=False)

    # Печать основных сводок в консоль
    print("\n=== СВОДКА МЕТРИК НА TEST ===")
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 160)
    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print(f"\n=== ПО ОТВЕДЕНИЯМ: VAR({p_aic}) [AIC] ===")
    print(per_lead_df[per_lead_df["p"] == p_aic].drop(columns=["p"]).to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    print("\n=== ПО ОТВЕДЕНИЯМ: VAR(50) [PR-окно] ===")
    print(per_lead_df[per_lead_df["p"] == 50].drop(columns=["p"]).to_string(index=False, float_format=lambda x: f"{x:.3f}"))

    # =========================================================================
    # 6. ПОСТРОЕНИЕ ДИАГНОСТИЧЕСКИХ ГРАФИКОВ
    # =========================================================================
    setup_plot_style()

    # --- Рис. 1: Выбор порядка VAR(p), скан по p и общий обзор отведения II на test ---
    fig = plt.figure(figsize=(14, 9.2), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05])

    # 1a: Информационные критерии на train
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(order_df["p"], order_df["aic"], label=f"AIC (мин. p={p_aic})", color="#1f77b4", lw=2)
    ax1.plot(order_df["p"], order_df["hqic"], label=f"HQIC (мин. p={p_hqic})", color="#2ca02c", lw=2)
    ax1.plot(order_df["p"], order_df["bic"], label=f"BIC (мин. p={p_bic})", color="#d62728", lw=2)
    ax1.axvline(p_bic, color="#d62728", ls=":", lw=1.3, alpha=0.8)
    ax1.axvline(p_aic, color="#1f77b4", ls=":", lw=1.3, alpha=0.8)
    ax1.set_xlim(4, 50)
    ax1.set_ylim(-170.0, -143.0)
    ax1.set_xlabel("Порядок модели VAR(p)")
    ax1.set_ylabel("Информационный критерий (train)")
    ax1.set_title("А. Подбор порядка VAR(p) на train (AIC / HQIC / BIC)")
    ax1.legend(loc="upper right", fontsize=9)

    # 1b: Влияние порядка p на RMSE (наблюдаемые и пропуски) и восстановление пика R в Lead II
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(sweep_df["p"], sweep_df["obs_rmse_rts"] * 1000, "o-", color="#1f77b4", lw=2, ms=4, label="RMSE наблюдаемых (RTS, мкВ)")
    ax2.plot(sweep_df["p"], sweep_df["gap1_rmse_rts"] * 1000, "s-", color="#2ca02c", lw=2, ms=4, label="RMSE пропуск 1 (80 мс, RTS)")
    ax2.set_xlabel("Порядок модели VAR(p) [1 лаг = 4 мс]")
    ax2.set_ylabel("RMSE, мкВ", color="#1f77b4")
    ax2.tick_params(axis="y", labelcolor="#1f77b4")
    ax2.set_ylim(0, 118)
    ax2.set_title("Б. Зависимость точности RTS и высоты пика R (Lead II) от порядка p")

    ax2b = ax2.twinx()
    ax2b.spines["top"].set_visible(False)
    ax2b.plot(sweep_df["p"], sweep_df["rpk_II_rts"] / test_ref[rpk_gap2, 1] * 100, "^--", color="#d62728", lw=2, ms=5, label="Пик R в пропуске 2 (RTS, % от ref)")
    ax2b.plot(sweep_df["p"], sweep_df["rpk_II_clean_fc"] / test_ref[rpk_gap2, 1] * 100, "d:", color="#ff7f0e", lw=1.7, ms=4, label="Теор. предел VAR без шума (%)")
    ax2b.axhline(100.0, color="#555555", ls="--", lw=1.0, alpha=0.6)
    ax2b.set_ylabel("Восстановленная амплитуда пика R, % от эталона", color="#d62728")
    ax2b.tick_params(axis="y", labelcolor="#d62728")
    ax2b.set_ylim(0, 118)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2b.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper right", bbox_to_anchor=(0.99, 0.84), fontsize=8.3)

    # 1c: Обзор всего участка test (отведение II, 15 с) с выделением обоих пропусков
    ax3 = fig.add_subplot(gs[1, :])
    ax3.plot(test_time, test_obs[:, 1], color="#bbbbbb", lw=0.7, alpha=0.8, label="Наблюдения obs_II (шум σ≈0.045 мВ)")
    ax3.plot(test_time, test_ref[:, 1], color="#111111", lw=1.2, label="Эталон ref_II")
    ax3.plot(test_time, kf_results[p_aic].y_smooth[:, 1], color="#d62728", lw=1.15, alpha=0.92, label=f"RTS-сглаживание VAR({p_aic}) [AIC]")
    ax3.axvspan(test_time[g1_s], test_time[g1_e - 1], color="#2ca02c", alpha=0.22, label=f"Короткий пропуск 1 (80 мс, t={test_time[g1_s]:.2f} с)")
    ax3.axvspan(test_time[g2_s], test_time[g2_e - 1], color="#ff7f0e", alpha=0.26, label=f"Длинный пропуск 2 (180 мс, QRS, t={test_time[rpk_gap2]:.2f} с)")
    ax3.set_xlim(test_time[0], test_time[-1])
    ax3.set_ylim(-0.42, 1.50)
    ax3.set_xlabel("Время, с")
    ax3.set_ylabel("Отведение II, мВ")
    ax3.set_title("В. Участок test целиком (отведение II): шумоподавление (RMSE 0.0452 → 0.0113 мВ, −75%) и расположение пропусков")
    ax3.legend(loc="upper center", ncol=3, fontsize=8.5)

    fig.savefig(os.path.join(out_dir, "fig1_var_order_and_overview.png"))
    plt.close(fig)

    # --- Рис. 2: Детальный разбор шумоподавления и короткого пропуска 1 (80 мс, спад зубца T) ---
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), constrained_layout=True)

    # 2a: Наблюдаемый комплекс QRS (t=40.60..41.15 с, Lead II) — проверка, что наблюдаемые R-пики НЕ срезаются
    w_obs = (test_time >= 40.58) & (test_time <= 41.18)
    ax = axes[0, 0]
    ax.scatter(test_time[w_obs], test_obs[w_obs, 1], s=10, color="#999999", alpha=0.65, label="Наблюдения obs_II", zorder=2)
    ax.plot(test_time[w_obs], test_ref[w_obs, 1], color="#111111", lw=2.0, label="Эталон ref_II", zorder=4)
    ax.plot(test_time[w_obs], kf_results[p_aic].y_filt[w_obs, 1], color="#1f77b4", lw=1.4, ls="--", label=f"Фильтр Калмана VAR({p_aic})", zorder=3)
    ax.plot(test_time[w_obs], kf_results[p_aic].y_smooth[w_obs, 1], color="#d62728", lw=1.8, label=f"RTS-сглаживание VAR({p_aic})", zorder=5)
    sd_w = np.sqrt(kf_results[p_aic].P_smooth_y[w_obs, 1, 1])
    ax.fill_between(test_time[w_obs], kf_results[p_aic].y_smooth[w_obs, 1] - 1.96 * sd_w,
                    kf_results[p_aic].y_smooth[w_obs, 1] + 1.96 * sd_w, color="#d62728", alpha=0.16, label="95% ДИ RTS")
    ax.set_title("А. Наблюдаемый комплекс P–QRS–T (Lead II, t=40.81 с)")
    ax.set_xlabel("Время, с")
    ax.set_ylabel("Амплитуда, мВ")
    ax.legend(loc="upper right", fontsize=8.3)

    # 2b: Подавление шума по всем 8 отведениям (столбчатая диаграмма RMSE)
    ax = axes[0, 1]
    sub_aic = per_lead_df[per_lead_df["p"] == p_aic].set_index("lead").loc[LEADS]
    x_pos = np.arange(K)
    w_bar = 0.27
    ax.bar(x_pos - w_bar, sub_aic["raw_obs_rmse"] * 1000, width=w_bar, color="#bbbbbb", edgecolor="#666666", label="Шум obs")
    ax.bar(x_pos, sub_aic["kf_obs_rmse"] * 1000, width=w_bar, color="#1f77b4", label=f"Фильтр Калмана VAR({p_aic})")
    ax.bar(x_pos + w_bar, sub_aic["rts_obs_rmse"] * 1000, width=w_bar, color="#d62728", label=f"RTS-сглаживание VAR({p_aic})")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(LEADS)
    ax.set_ylim(0, 58)
    ax.set_ylabel("RMSE на наблюдаемых точках, мкВ")
    ax.set_title("Б. Подавление шума по всем 8 отведениям (в ~4.0× меньше)")
    ax.legend(loc="upper center", ncol=3, fontsize=8.3)

    # 2c: Короткий пропуск 1 (80 мс, Lead II) — сравнение VAR(18), VAR(32), VAR(50)
    w_g1 = (test_time >= 36.22) & (test_time <= 36.52)
    ax = axes[1, 0]
    ax.axvspan(test_time[g1_s], test_time[g1_e - 1], color="#2ca02c", alpha=0.16, label="Пропуск 1 (80 мс)")
    ax.scatter(test_time[w_g1], test_obs[w_g1, 1], s=12, color="#999999", alpha=0.6, label="obs_II")
    ax.plot(test_time[w_g1], test_ref[w_g1, 1], color="#111111", lw=2.2, label="Эталон ref_II")
    ax.plot(test_time[w_g1], kf_results[p_bic].y_smooth[w_g1, 1], color="#9467bd", lw=1.5, ls=":", label=f"RTS VAR({p_bic}) [BIC]")
    ax.plot(test_time[w_g1], kf_results[p_aic].y_smooth[w_g1, 1], color="#1f77b4", lw=1.6, ls="--", label=f"RTS VAR({p_aic}) [AIC]")
    ax.plot(test_time[w_g1], kf_results[50].y_smooth[w_g1, 1], color="#d62728", lw=1.9, label="RTS VAR(50) [PR-окно]")
    sd_g1 = np.sqrt(kf_results[50].P_smooth_y[w_g1, 1, 1])
    ax.fill_between(test_time[w_g1], kf_results[50].y_smooth[w_g1, 1] - 1.96 * sd_g1,
                    kf_results[50].y_smooth[w_g1, 1] + 1.96 * sd_g1, color="#d62728", alpha=0.14, label="95% ДИ VAR(50)")
    ax.set_title("В. Короткий пропуск 1 (80 мс, спад зубца T, Lead II)")
    ax.set_xlabel("Время, с")
    ax.set_ylabel("Амплитуда, мВ")
    ax.legend(loc="upper right", fontsize=8.0)

    # 2d: Короткий пропуск 1 (Lead V4 — наибольшая амплитуда зубца T)
    ax = axes[1, 1]
    ax.axvspan(test_time[g1_s], test_time[g1_e - 1], color="#2ca02c", alpha=0.16, label="Пропуск 1 (80 мс)")
    ax.scatter(test_time[w_g1], test_obs[w_g1, 5], s=12, color="#999999", alpha=0.6, label="obs_V4")
    ax.plot(test_time[w_g1], test_ref[w_g1, 5], color="#111111", lw=2.2, label="Эталон ref_V4")
    ax.plot(test_time[w_g1], kf_results[p_aic].y_filt[w_g1, 5], color="#1f77b4", lw=1.5, ls="--", label=f"Фильтр VAR({p_aic})")
    ax.plot(test_time[w_g1], kf_results[p_aic].y_smooth[w_g1, 5], color="#ff7f0e", lw=1.6, ls="-.", label=f"RTS VAR({p_aic})")
    ax.plot(test_time[w_g1], kf_results[50].y_smooth[w_g1, 5], color="#d62728", lw=1.9, label="RTS VAR(50)")
    ax.set_title("Г. Короткий пропуск 1 (80 мс, спад зубца T, Lead V4)")
    ax.set_xlabel("Время, с")
    ax.set_ylabel("Амплитуда, мВ")
    ax.legend(loc="upper right", fontsize=8.2)

    fig.savefig(os.path.join(out_dir, "fig2_denoising_and_gap1.png"))
    plt.close(fig)

    # --- Рис. 3: ГЛАВНЫЙ ГРАФИК — Длинный пропуск 2 (180 мс) и попытка восстановления пика QRS ---
    w_g2 = (test_time >= 41.35) & (test_time <= 41.92)
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 8.8), constrained_layout=True)

    # 3a: Lead II — сравнение моделей VAR(18), VAR(32), VAR(50) (RTS) + чистый предел VAR(50)
    ax = axes[0, 0]
    ax.axvspan(test_time[g2_s], test_time[g2_e - 1], color="#ff7f0e", alpha=0.18, label="Длинный пропуск 2 (180 мс, все 8 отв.)")
    ax.scatter(test_time[w_g2], test_obs[w_g2, 1], s=11, color="#aaaaaa", alpha=0.65, label="Наблюдения obs_II", zorder=2)
    ax.plot(test_time[w_g2], test_ref[w_g2, 1], color="#111111", lw=2.3, label=f"Эталон ref_II (R = +{test_ref[rpk_gap2,1]:.2f} мВ)", zorder=5)
    ax.plot(test_time[w_g2], kf_results[p_bic].y_smooth[w_g2, 1], color="#9467bd", lw=1.7, ls=":", label=f"RTS VAR({p_bic}) [BIC]: макс {np.max(kf_results[p_bic].y_smooth[gap2_slice,1]):.2f} мВ")
    ax.plot(test_time[w_g2], kf_results[p_aic].y_smooth[w_g2, 1], color="#1f77b4", lw=1.9, ls="--", label=f"RTS VAR({p_aic}) [AIC]: макс {np.max(kf_results[p_aic].y_smooth[gap2_slice,1]):.2f} мВ")
    ax.plot(test_time[w_g2], kf_results[50].y_smooth[w_g2, 1], color="#d62728", lw=2.1, label=f"RTS VAR(50) [PR]: макс {np.max(kf_results[50].y_smooth[gap2_slice,1]):.2f} мВ")
    # Теоретический чистый прогноз VAR(50) внутри пропуска
    fc50_clean = pure_var_forecast_gap(var_models[50], test_ref[:g2_s], g2_e - g2_s)
    ax.plot(test_time[gap2_slice], fc50_clean[:, 1], color="#2ca02c", lw=1.6, ls="-.", label=f"VAR(50) без шума: макс {np.max(fc50_clean[:,1]):.2f} мВ")
    # Аннотации зубцов P, QRS, T
    ax.annotate("Зубец P\n(наблюдаем)", xy=(41.432, 0.16), xytext=(41.36, 0.40),
                arrowprops=dict(arrowstyle="->", color="#444444", lw=1.0), fontsize=8.5, color="#333333")
    ax.annotate("Зубец T\n(наблюдаем)", xy=(41.852, 0.295), xytext=(41.78, 0.48),
                arrowprops=dict(arrowstyle="->", color="#444444", lw=1.0), fontsize=8.5, color="#333333")
    ax.annotate("Истинный пик R\n(t=41.612 с, +1.03 мВ)", xy=(41.612, 1.028), xytext=(41.36, 0.96),
                arrowprops=dict(arrowstyle="->", color="#111111", lw=1.2), fontsize=8.5, fontweight="bold")
    ax.set_title("А. Отведение II: сравнение порядков VAR(p) в длинном пропуске")
    ax.set_xlabel("Время, с")
    ax.set_ylabel("Отведение II, мВ")
    ax.set_ylim(-0.32, 1.24)
    ax.legend(loc="upper right", fontsize=7.6)

    # 3b: Lead II — фильтр Калмана (каузальный) vs RTS-сглаживание + 95% доверительный интервал (VAR(32))
    ax = axes[0, 1]
    ax.axvspan(test_time[g2_s], test_time[g2_e - 1], color="#ff7f0e", alpha=0.18, label="Пропуск 2 (180 мс)")
    ax.plot(test_time[w_g2], test_ref[w_g2, 1], color="#111111", lw=2.3, label="Эталон ref_II")
    ax.plot(test_time[w_g2], kf_results[p_aic].y_filt[w_g2, 1], color="#1f77b4", lw=1.8, ls="--", label=f"Фильтр Калмана VAR({p_aic}) [каузальный]")
    ax.plot(test_time[w_g2], kf_results[p_aic].y_smooth[w_g2, 1], color="#d62728", lw=2.0, label=f"RTS-сглаживание VAR({p_aic}) [двусторон.]")
    sd_g2_32 = np.sqrt(kf_results[p_aic].P_smooth_y[w_g2, 1, 1])
    ax.fill_between(test_time[w_g2], kf_results[p_aic].y_smooth[w_g2, 1] - 1.96 * sd_g2_32,
                    kf_results[p_aic].y_smooth[w_g2, 1] + 1.96 * sd_g2_32, color="#d62728", alpha=0.18, label="95% ДИ RTS (±1.96σ)")
    ax.annotate("Истинный R-пик\nотстоит на 4.6σ от RTS!", xy=(41.612, 1.028), xytext=(41.36, 0.90),
                arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.3), fontsize=8.5, color="#b2182b", fontweight="bold")
    ax.set_title(f"Б. Фильтр vs RTS и 95% ДИ (Lead II, VAR({p_aic}))")
    ax.set_xlabel("Время, с")
    ax.set_ylabel("Отведение II, мВ")
    ax.set_ylim(-0.32, 1.24)
    ax.legend(loc="upper right", fontsize=8.0)

    # 3c: Отведение V2 (глубокий отрицательный зубец S = -0.80 мВ в пропуске)
    ax = axes[1, 0]
    ax.axvspan(test_time[g2_s], test_time[g2_e - 1], color="#ff7f0e", alpha=0.18, label="Пропуск 2 (180 мс)")
    ax.scatter(test_time[w_g2], test_obs[w_g2, 3], s=10, color="#aaaaaa", alpha=0.6)
    ax.plot(test_time[w_g2], test_ref[w_g2, 3], color="#111111", lw=2.2, label="Эталон ref_V2 (S = −0.80 мВ)")
    ax.plot(test_time[w_g2], kf_results[p_bic].y_smooth[w_g2, 3], color="#9467bd", lw=1.6, ls=":", label=f"RTS VAR({p_bic})")
    ax.plot(test_time[w_g2], kf_results[p_aic].y_smooth[w_g2, 3], color="#1f77b4", lw=1.8, ls="--", label=f"RTS VAR({p_aic})")
    ax.plot(test_time[w_g2], kf_results[50].y_smooth[w_g2, 3], color="#d62728", lw=2.0, label="RTS VAR(50)")
    sd_v2 = np.sqrt(kf_results[50].P_smooth_y[w_g2, 3, 3])
    ax.fill_between(test_time[w_g2], kf_results[50].y_smooth[w_g2, 3] - 1.96 * sd_v2,
                    kf_results[50].y_smooth[w_g2, 3] + 1.96 * sd_v2, color="#d62728", alpha=0.15, label="95% ДИ VAR(50)")
    ax.set_title("В. Отведение V2: провал зубца S в длинном пропуске")
    ax.set_xlabel("Время, с")
    ax.set_ylabel("Отведение V2, мВ")
    ax.legend(loc="lower right", fontsize=8.2)

    # 3d: Сравнение % сохранённой амплитуды QRS по всем 8 отведениям: наблюдаемые vs пропуск 2
    ax = axes[1, 1]
    x_pos = np.arange(K)
    w_bar = 0.21
    pl_18 = per_lead_df[per_lead_df["p"] == p_bic].set_index("lead").loc[LEADS]
    pl_32 = per_lead_df[per_lead_df["p"] == p_aic].set_index("lead").loc[LEADS]
    pl_50 = per_lead_df[per_lead_df["p"] == 50].set_index("lead").loc[LEADS]
    ax.bar(x_pos - 1.5 * w_bar, pl_32["obs_qrs_amp_preserved_pct"], width=w_bar, color="#2ca02c", label="Набл. пики QRS (18 шт., VAR 32)")
    ax.bar(x_pos - 0.5 * w_bar, pl_18["gap2_qrs_rts_pct"], width=w_bar, color="#9467bd", label=f"Пропуск 2: RTS VAR({p_bic})")
    ax.bar(x_pos + 0.5 * w_bar, pl_32["gap2_qrs_rts_pct"], width=w_bar, color="#1f77b4", label=f"Пропуск 2: RTS VAR({p_aic})")
    ax.bar(x_pos + 1.5 * w_bar, pl_50["gap2_qrs_rts_pct"], width=w_bar, color="#d62728", label="Пропуск 2: RTS VAR(50)")
    ax.axhline(100.0, color="#333333", ls="--", lw=1.0, alpha=0.7)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(LEADS)
    ax.set_ylim(0, 128)
    ax.set_ylabel("Восстановленная амплитуда QRS, % от эталона")
    ax.set_title("Г. Амплитуда QRS по 8 отведениям: наблюдаемые vs пропуск 2")
    ax.legend(loc="upper center", fontsize=7.9, ncol=2)

    fig.savefig(os.path.join(out_dir, "fig3_gap2_qrs_reconstruction.png"))
    plt.close(fig)

    # --- Рис. 4: Все 8 отведений в окне длинного пропуска 2 ---
    fig, axes = plt.subplots(4, 2, figsize=(13.5, 11.2), sharex=True, constrained_layout=True)
    w_all8 = (test_time >= 41.38) & (test_time <= 41.90)
    for j, lead in enumerate(LEADS):
        ax = axes[j // 2, j % 2]
        ax.axvspan(test_time[g2_s], test_time[g2_e - 1], color="#ff7f0e", alpha=0.17)
        ax.scatter(test_time[w_all8], test_obs[w_all8, j], s=7, color="#bbbbbb", alpha=0.55)
        ax.plot(test_time[w_all8], test_ref[w_all8, j], color="#111111", lw=2.0, label="Эталон")
        ax.plot(test_time[w_all8], kf_results[p_bic].y_smooth[w_all8, j], color="#9467bd", lw=1.4, ls=":", label=f"VAR({p_bic})")
        ax.plot(test_time[w_all8], kf_results[p_aic].y_smooth[w_all8, j], color="#1f77b4", lw=1.5, ls="--", label=f"VAR({p_aic})")
        ax.plot(test_time[w_all8], kf_results[50].y_smooth[w_all8, j], color="#d62728", lw=1.7, label="VAR(50)")
        pct32 = pl_32.loc[lead, "gap2_qrs_rts_pct"]
        pct50 = pl_50.loc[lead, "gap2_qrs_rts_pct"]
        ax.set_title(f"Отведение {lead}  |  пик QRS: VAR({p_aic})={pct32:.0f}%, VAR(50)={pct50:.0f}%", fontsize=10)
        ax.set_ylabel("мВ")
        if j >= 6:
            ax.set_xlabel("Время, с")
        if j == 0:
            ax.legend(loc="upper right", fontsize=8.0, ncol=2)

    fig.suptitle("Все 8 отведений ЭКГ в области длинного пропуска 2 (t = 41.540..41.716 с, 180 мс)", fontsize=12.5, fontweight="bold")
    fig.savefig(os.path.join(out_dir, "fig4_all8_leads_gap2.png"))
    plt.close(fig)

    print(f"\nГотово за {time.time() - t_start:.1f} с! Результаты и графики сохранены в: {out_dir}")


if __name__ == "__main__":
    main()
