# pipeline_bl_cf_gbm_multiperiod.py
"""
PIPELINE MONOLÍTICO
Black-Litterman + Cornish-Fisher + Cholesky + GBM (multiperiod)
- Descarga precios y market caps (yfinance)
- Limpia series (winsor + clipping)
- Prior BL (market-implied)
- Simula retornos no-normales correlacionados con Cornish-Fisher + Cholesky (multiperiod)
- Genera momentos simulados (mean, cov)
- Elige momentos (sim vs hist) por criterio de escala
- Optimiza separadamente para Colombia (rf=6%) y US (rf=3%) probando solvers
- Grafica resultados y 200 trayectorias simuladas para ISA.CL
NOTA: No hace backtesting ni ejecución de órdenes.
"""

import numpy as np
import pandas as pd
import yfinance as yf
import time
import warnings
warnings.filterwarnings("ignore")

from pypfopt import risk_models, black_litterman
from pypfopt import EfficientFrontier
from pypfopt.black_litterman import BlackLittermanModel
from pypfopt.risk_models import fix_nonpositive_semidefinite

import matplotlib.pyplot as plt
import seaborn as sns
import cvxpy as cp

# ------------------------------
# Settings
# ------------------------------
TRADING_DAYS = 252
np.random.seed(42)

# ------------------------------
# Utilities: limpieza y winsor
# ------------------------------

def winsorize_df(df, lower_q=0.01, upper_q=0.99):
    lo = df.quantile(lower_q)
    hi = df.quantile(upper_q)
    return df.clip(lower=lo, upper=hi, axis=1)


def clean_prices_to_returns(prices, min_valid_frac=0.80, winsor_q=0.01, clip_bounds=(-0.5, 0.5)):
    returns = prices.pct_change()
    returns = returns.replace([np.inf, -np.inf], np.nan)

    # eliminar columnas con menos de min_valid_frac de observaciones válidas
    min_valid = int(min_valid_frac * len(returns))
    returns = returns.dropna(axis=1, thresh=min_valid)

    # rellenar medianas por columna (muy conservador)
    returns = returns.fillna(returns.median())

    # winsorizar y clip
    returns = winsorize_df(returns, lower_q=winsor_q, upper_q=1-winsor_q)
    returns = returns.clip(lower=clip_bounds[0], upper=clip_bounds[1])
    returns = returns.dropna(axis=1, how='any')

    return returns

# ------------------------------
# Cornish–Fisher (applied per-innovation) + Cholesky + GBM (multiperiod)
# ------------------------------

def cornish_fisher_transform(z, skew, kurt_excess):
    s = skew
    k = kurt_excess
    z2 = z**2
    z3 = z**3
    term_s = (s / 6.0) * (z2 - 1.0)
    term_k = (k / 24.0) * (z3 - 3.0 * z)
    term_s2 = - (s**2 / 36.0) * (2.0 * z3 - 5.0 * z)
    return z + term_s + term_k + term_s2


def simulate_multiperiod_CF_cholesky_GBM(rets_bl, cov_bl, hist_prices,
                                           n_sims=1000, horizon_years=5.0,
                                           random_state=42, plot_asset=None,
                                           n_paths_plot=200):
    """
    Multiperiod simulation using Cornish-Fisher adjusted shocks and Cholesky correlation.
    Returns:
      - mean_sim (Series, annualized over horizon)
      - cov_sim (DataFrame, annualized)
      - price_paths: dict asset -> price matrix (n_steps+1 x n_sims) for assets included
      - arith_ret_matrix: (n_assets x n_sims_total) aggregated returns over horizon (useful for moments)

    Implementation notes:
      - We simulate in steps of dt = 1/TRADING_DAYS (daily)
      - At each step generate independent standard normals per asset and apply CF transform using
        historical skew/kurt estimated from log-returns.
      - Correlate those shocks with daily Cholesky of daily covariance (cov_bl / TRADING_DAYS).
    """
    rng = np.random.default_rng(random_state)
    assets = list(rets_bl.index)
    n = len(assets)
    steps = int(np.round(horizon_years * TRADING_DAYS))
    dt = 1.0 / TRADING_DAYS

    # Prepare historical log-returns for skew/kurtosis
    logrets = np.log(hist_prices[assets]).diff().dropna()
    if logrets.shape[0] < 5:
        raise ValueError("Pocos datos históricos para estimar skew/kurtosis (necesitas >5 filas).")

    skewness = logrets.skew().reindex(assets).fillna(0.0).values
    kurt_ex = logrets.kurtosis().reindex(assets).fillna(0.0).values

    # Ensure cov_bl is annual - convert to daily for step simulation
    cov_bl = cov_bl.reindex(index=assets, columns=assets).fillna(0.0)
    cov_daily = cov_bl / TRADING_DAYS

    # Regularize and cholesky
    cov_daily = (cov_daily + cov_daily.T) / 2.0
    cov_daily = fix_nonpositive_semidefinite(cov_daily)
    cov_daily = cov_daily.replace([np.inf, -np.inf], 0.0).fillna(0.0)

    try:
        L = np.linalg.cholesky(cov_daily.values)
    except np.linalg.LinAlgError:
        eps = 1e-8
        L = np.linalg.cholesky(cov_daily.values + np.eye(n) * eps)

    # Starting prices
    S0 = hist_prices[assets].iloc[-1].values

    # Parameters for GBM: convert annual expected returns and vol to per-step
    mu_annual = rets_bl.reindex(assets).fillna(0.0).values
    sigma_annual = np.sqrt(np.clip(np.diag(cov_bl.values), 0, None))

    # Preallocate arrays
    # price_paths: dict of asset -> (steps+1, n_sims) matrix
    price_paths = {a: np.zeros((steps+1, n_sims)) for a in assets}
    for i, a in enumerate(assets):
        price_paths[a][0, :] = S0[i]

    # We'll store final arithmetic returns across sims (per asset)
    arith_returns_over_horizon = np.zeros((n, n_sims))

    # Simulate step-by-step
    # To avoid huge memory, simulate in chunks if n_sims large; here we simulate all at once
    for s_idx in range(n_sims):
        # initialize log-price for this sim
        logS = np.log(S0).copy()
        for t in range(1, steps+1):
            # generate independent normals per asset
            z = rng.standard_normal(n)
            # apply CF transform elementwise
            z_cf = cornish_fisher_transform(z, skewness, kurt_ex)
            # impose correlation: eps = L @ z_cf
            eps = L @ z_cf
            # per-step mu and sigma (per-step)
            mu_step = (mu_annual - 0.5 * sigma_annual**2) * dt
            sigma_step = sigma_annual * np.sqrt(dt)
            # update logS
            logS = logS + mu_step + sigma_step * eps
            # store prices
            for i, a in enumerate(assets):
                price_paths[a][t, s_idx] = np.exp(logS[i])
        # compute arithmetic return over horizon per asset for this sim
        for i in range(n):
            S_start = S0[i]
            S_end = price_paths[assets[i]][-1, s_idx]
            arith_returns_over_horizon[i, s_idx] = (S_end / S_start) - 1.0

    # moments from simulated arith returns aggregated over sims (these are horizon returns)
    rets_sim_mean = pd.Series(arith_returns_over_horizon.mean(axis=1) / horizon_years, index=assets)  # annualized mean
    cov_sim = np.cov(arith_returns_over_horizon) / (horizon_years**2)  # approximate annualized cov of annualized returns
    cov_sim_df = pd.DataFrame(cov_sim, index=assets, columns=assets)

    return rets_sim_mean, cov_sim_df, price_paths, arith_returns_over_horizon

# ------------------------------
# Run pipeline (monolithic) with separate optimizations per country
# ------------------------------

def run_pipeline(start="2020-01-01", end="2025-10-01", n_sims=1000, horizon_years=5.0,
                 min_valid_frac=0.80, n_paths_plot=1000):

    universo = {
        "Colombia": ["PFGRUPOARG.CL", "GRUPOARGOS.CL", "CEMARGOS.CL", "GEB.CL", "ISA.CL",  "CELSIA.CL"],#,"ECOPETROL.CL","BOGOTA.CL", "GRUPOSURA.CL",, "PROMIGAS.CL"],
        "US": ["NVDA","MSFT","AAPL","GOOG","AMZN","META","AVGO","TSLA","ORCL","JPM","V","MA","WMT","KO","KHC","K","CMG","STZ","XOM","CAT","LLY","PFE","AWR"]
    }
    todos = [t for sub in universo.values() for t in sub]

    # Download prices and mcaps
    precios = pd.DataFrame()
    mcaps = {}
    print("Descargando precios y market caps (yfinance)...")
    for t in todos:
        try:
            tk = yf.Ticker(t)
            hist = tk.history(start=start, end=end)
            if hist.empty:
                print(" - no data:", t)
                continue
            col = "Adj Close" if "Adj Close" in hist.columns else "Close"
            precios[t] = hist[col]
            try:
                info = tk.info
                mcap = info.get("marketCap", 0) or 0
            except Exception:
                mcap = 0
            mcaps[t] = mcap
            time.sleep(0.08)
        except Exception as e:
            print("error ticker", t, e)

    print("Activos con precios descargados:", len(precios.columns))
    precios = precios.ffill().bfill().dropna(axis=1, how='all')
    if precios.empty:
        raise RuntimeError("No hay precios válidos para el universo.")

    # convert .CL mcaps with historical FX if needed
    try:
        tipo_cambio = yf.download("USDCOP=X", start=start, end=end)['Close']
        tasa_prom = float(tipo_cambio.mean())
    except Exception:
        tasa_prom = None

    mcaps_adj = mcaps.copy()
    if tasa_prom is not None:
        for k in list(mcaps_adj.keys()):
            if k.endswith('.CL') and mcaps_adj[k] and mcaps_adj[k] > 1e6:
                mcaps_adj[k] = mcaps_adj[k] / tasa_prom

    # Clean returns for Ledoit-Wolf
    returns_clean = clean_prices_to_returns(precios, min_valid_frac=min_valid_frac)
    print("Retornos limpios para Ledoit-Wolf:", returns_clean.shape)

    # compute historical cov (annualized)
    try:
        cov_hist = risk_models.CovarianceShrinkage(returns_clean).ledoit_wolf() * TRADING_DAYS
    except Exception as e:
        print("Ledoit-Wolf falló:", e, "-> usando covariance empírica + regularización")
        cov_hist = returns_clean.cov() * TRADING_DAYS

    # Market weights
    mcaps_series = pd.Series(mcaps_adj)
    mcaps_series = mcaps_series[mcaps_series > 0]
    mcaps_series = mcaps_series[mcaps_series.index.isin(precios.columns)]
    if mcaps_series.sum() == 0:
        print("Warning: market caps no disponibles; usando pesos uniformes.")
        market_weights = pd.Series(1.0, index=returns_clean.columns)
        market_weights = market_weights / market_weights.sum()
    else:
        market_weights = mcaps_series / mcaps_series.sum()

    # Prior BL (use cov_hist)
    delta = 3.0
    rf_global = 0.04
    prior = black_litterman.market_implied_prior_returns(
        market_caps=market_weights,
        risk_aversion=delta,
        cov_matrix=cov_hist,
        risk_free_rate=rf_global
    )

    # Views
    views = {
        "PFGRUPOARG.CL": prior.get("PFGRUPOARG.CL", 0.0) - 0.03,
        "CEMARGOS.CL":   prior.get("CEMARGOS.CL", 0.0)   - 0.02,
        "GEB.CL":        prior.get("GEB.CL", 0.0)        - 0.01,
        "ISA.CL":        prior.get("ISA.CL", 0.0)        - 0.01,
    }
    omega = np.diag([0.02**2, 0.015**2, 0.01**2, 0.01**2])

    # Apply BL
    bl = BlackLittermanModel(cov_hist, pi=prior, absolute_views=views, omega=omega)
    rets_bl = bl.bl_returns()
    cov_bl = bl.bl_cov()

    # Prepare assets intersection
    assets_order = [a for a in rets_bl.index if a in precios.columns]
    precios_sim = precios.reindex(columns=assets_order).dropna(how='all', axis=1)

    # Simulate multiperiod with CF+Cholesky+GBM
    print("Iniciando simulación multiperiod (Cornish-Fisher + Cholesky + GBM)...")
    rets_sim_mean, rets_sim_cov, price_paths, arith_ret_mat = simulate_multiperiod_CF_cholesky_GBM(
        rets_bl.reindex(assets_order),
        cov_bl.reindex(index=assets_order, columns=assets_order),
        precios_sim[assets_order],
        n_sims=n_sims,
        horizon_years=horizon_years,
        random_state=42,
        plot_asset='ISA.CL',
        n_paths_plot=n_paths_plot
    )

    # Compare simulated moments vs historical robust moments
    rets_hist_log = np.log(precios_sim[assets_order]).diff().dropna()
    mu_hist_annual = rets_hist_log.mean() * TRADING_DAYS
    cov_ledoit = cov_hist.reindex(index=assets_order, columns=assets_order).fillna(0.0)

    use_simulation = False
    sim_var_med = np.median(np.diag(rets_sim_cov)) if rets_sim_cov is not None else np.nan
    hist_var_med = np.median(np.diag(cov_ledoit)) if cov_ledoit is not None else np.nan
    ratio = sim_var_med / (hist_var_med + 1e-16)
    print(f"Ratio mediana var (sim/hist): {ratio:.3f}")
    if 0.05 < ratio < 20:
        use_simulation = True
        rets_used = rets_sim_mean.copy()
        cov_used = rets_sim_cov.copy()
        print("Usando momentos simulados (no-normal).")
    else:
        rets_used = mu_hist_annual.reindex(assets_order).fillna(0.0)
        cov_used = cov_ledoit.reindex(index=assets_order, columns=assets_order).fillna(0.0)
        print("Usando momentos históricos (Ledoit-Wolf).")

    # Final numerical cleanup
    cov_used = cov_used.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    cov_used = (cov_used + cov_used.T) / 2.0
    cov_used = fix_nonpositive_semidefinite(cov_used)

    eigs = np.linalg.eigvals(cov_used.values)
    min_eig = float(np.min(eigs))
    max_eig = float(np.max(eigs))
    print(f"Eigenvalues cov_used: min {min_eig:.3e}, max {max_eig:.3e}")

    if min_eig < -1e-8:
        cov_used += np.eye(cov_used.shape[0]) * (abs(min_eig) + 1e-8)
        cov_used = fix_nonpositive_semidefinite(cov_used)

    # Ensure rets_used index
    rets_used = rets_used.reindex(index=cov_used.index).fillna(0.0)

    # ------------------
    # Separate optimizations per country
    # ------------------
    results = {}
    country_rfs = {"Colombia": 0.06, "US": 0.03}

    for country, tickers in universo.items():
        tickers_in = [t for t in tickers if t in rets_used.index]
        if len(tickers_in) == 0:
            print(f"No hay activos para optimizar en {country}")
            continue

        rets_country = rets_used.reindex(tickers_in).fillna(0.0)
        cov_country = cov_used.reindex(index=tickers_in, columns=tickers_in).fillna(0.0)

        # Adjust prior/risk_free for country-specific rf when computing performance
        rf_country = country_rfs[country]

        # Try solvers
        cp.settings.SOLVER_DEFAULT = "ECOS"
        solvers_to_try = ["ECOS", "SCS", "OSQP"]
        last_exc = None
        ef = None
        weights = None

        for s in solvers_to_try:
            try:
                print(f"Optimizing {country} using solver {s}...")
                cp.settings.SOLVER_DEFAULT = s
                ef = EfficientFrontier(rets_country, cov_country, weight_bounds=(0, 1))
                ef.max_sharpe()
                weights = ef.clean_weights()
                print(f"Solver {s} funcionó para {country}")
                break
            except Exception as e:
                print(f"Solver {s} falló para {country}: {e}")
                last_exc = e
                continue

        if weights is None:
            raise RuntimeError(f"Todos los solvers fallaron para {country}.") from last_exc

        pesos_series = pd.Series(weights).sort_values(ascending=False)
        perf = ef.portfolio_performance(verbose=True, risk_free_rate=rf_country)

        results[country] = {
            "pesos": pesos_series,
            "ef": ef,
            "perf": perf
        }

    # ------------------
    # Plot: Histórico + Simulaciones ISA.CL (200 paths)
    # ------------------

    asset_plot = 'ISA.CL'

    if asset_plot in price_paths and asset_plot in precios.columns:

        # --- Datos históricos ---
        series_hist = precios[asset_plot].dropna()
        T_hist = len(series_hist)
        fechas_hist = series_hist.index

        # --- Simulaciones ---
        mat = price_paths[asset_plot]      # shape: [n_steps , n_paths]
        n_steps = mat.shape[0]
        n_paths = mat.shape[1]
        n_plot = min(n_paths_plot, n_paths)

        # Elegir paths aleatorios
        idx = np.linspace(0, n_paths-1, n_plot, dtype=int)

        # Crear eje temporal extendido
        dias_future = pd.date_range(
            start=fechas_hist[-1],
            periods=n_steps+1,
            freq='D'
        )[1:]  # eliminar el primer día (ya es histórico)

        # --- Gráfico ---
        plt.figure(figsize=(11, 6))

        # Plot histórico
        plt.plot(fechas_hist, series_hist, color='black', lw=2.2, label="Histórico")

        # Plot simulaciones
        for j in idx:
            plt.plot(dias_future, mat[:, j], alpha=0.35, linewidth=1)

        plt.title(f"ISA.CL – Histórico + {n_plot} trayectorias simuladas a {horizon_years} años")
        plt.xlabel("Fecha")
        plt.ylabel("Precio")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show()

    else:
        print("❌ ISA.CL no disponible para graficar histórico + simulaciones.")

    # Additional summary plots
    plt.figure(figsize=(12,5))
    # compare priors
    df_cmp = pd.DataFrame({
        'Prior': prior.reindex(rets_used.index),
        'BL': rets_bl.reindex(rets_used.index),
        'Used': rets_used.reindex(rets_used.index)
    }).fillna(0.0)
    df_cmp.plot(kind='bar', figsize=(12,5))
    plt.title('Prior vs BL vs Used (annual returns)')
    plt.tight_layout()
    plt.show()

    return {
        'results_by_country': results,
        'rets_used': rets_used,
        'cov_used': cov_used,
        'sim_ok': True,
        'price_paths': price_paths,
        'arith_ret_mat': arith_ret_mat
    }


if __name__ == '__main__':
    out = run_pipeline(n_sims=1000, horizon_years=5.0, n_paths_plot=1000)
    print('\nPipeline terminado. Pesos Colombia (top 10):')
    if 'Colombia' in out['results_by_country']:
        print(out['results_by_country']['Colombia']['pesos'].head(10))
    print('\nPesos US (top 10):')
    if 'US' in out['results_by_country']:
        print(out['results_by_country']['US']['pesos'].head(10))
