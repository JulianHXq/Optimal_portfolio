#---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
#-----------------------------------------------------------------------MV modelo para portafolios (sin short-positions)------------------------------------------------------------------
#---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
import time
import math
import numpy as np
import pandas as pd
import seaborn as sns
import yfinance as to_csv
import matplotlib.pyplot as plt
from pypfopt import expected_returns, risk_models, EfficientFrontier, plotting
from pypfopt.discrete_allocation import DiscreteAllocation, get_latest_prices

# ---------- Parámetros ----------
activos = ["EC","GRUPOSURA.CL","GRUPOARGOS.CL","PFAVAL.CL","CEMARGOS.CL",
           "EXITO.CL","NUTRESA.CL","ISA.CL","BVC.CL","CIB","CORFICOLCF.CL","GEB.CL"]

periodicidad = "1d"
start = "2019-09-01"
end = "2024-10-01"

# ---------- 1) Descarga de precios ----------
precios = pd.DataFrame()
for ticker in activos:
    try:
        print(f"Descargando {ticker}...")
        s = yf.Ticker(ticker).history(start=start, end=end, interval=periodicidad)['Close']
        precios[ticker] = s
        time.sleep(1.5)
    except Exception as e:
        print(f"Error con {ticker}: {e}")

precios = precios.ffill().bfill()
print("Datos descargados. Shape:", precios.shape)

# ==============================
# Retornos esperados y covarianza (anualizados)
# ==============================
mu = expected_returns.mean_historical_return(precios)  # anual
S = risk_models.sample_cov(precios)                    # anual

# tasa libre de riesgo anual (ajusta si quieres)
rf = 0.095

# ==============================
# Portafolios óptimos (no mutan el ef usado para plot)
# ==============================
ef_frontier = EfficientFrontier(mu, S, weight_bounds=(0, 1))    # usado solo para dibujar la frontera

# Max Sharpe (nuevo objeto para no romper ef_frontier)
ef_sharpe = EfficientFrontier(mu, S, weight_bounds=(0, 1))
w_sharpe = ef_sharpe.max_sharpe(risk_free_rate=rf)
ret_sharpe, vol_sharpe, sharpe_ratio = ef_sharpe.portfolio_performance()
clean_w_sharpe = ef_sharpe.clean_weights()

clean_w_sharpe_df = pd.DataFrame.from_dict(clean_w_sharpe, orient='index', columns=['Weight'])

plt.figure(figsize=(10, 6))
clean_w_sharpe_df.plot(kind='bar', legend=False)
plt.title('Pesos del Portafolio Máx Sharpe', fontsize=16)
plt.ylabel('Peso', fontsize=14)
plt.xlabel('Activo', fontsize=14)
plt.xticks(rotation=45)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig(r"C:\Users\User\Desktop\Econ_Financiera\Portafolio\Pesos_portafolio_max_sharpe.png", dpi=200)
plt.show()

# Min Volatility
ef_minvol = EfficientFrontier(mu, S, weight_bounds=(0, 1))
w_minvol = ef_minvol.min_volatility()
ret_minvol, vol_minvol, sharpe_minvol = ef_minvol.portfolio_performance()
clean_w_minvol = ef_minvol.clean_weights()

# ==============================
# Portafolios aleatorios (n_random)
# ==============================
n_random = 5000   # ajusta según CPU (más => más puntos)
n_assets = len(mu)
W = np.random.dirichlet(np.ones(n_assets), size=n_random)  # filas suman 1

# convertir mu y S a numpy
mu_arr = mu.values
S_arr = S.values

rets_rand = W.dot(mu_arr)                                   # expected returns
vols_rand = np.sqrt(np.einsum("ij,jk,ik->i", W, S_arr, W))  # efficient vol calc para cada fila
sharpes_rand = (rets_rand - rf) / vols_rand

# ==============================
# Plot: frontera, random portfolios, activos y óptimos
# ==============================
fig, ax = plt.subplots(figsize=(11, 8))

# (a) Random portfolios (coloreadas por Sharpe)
sc = ax.scatter(vols_rand, rets_rand, c=sharpes_rand, cmap="viridis", s=8, alpha=0.6, label="Random portfolios")
cbar = plt.colorbar(sc, ax=ax)
cbar.set_label("Sharpe ratio (random)")

# (b) Frontera eficiente
plotting.plot_efficient_frontier(ef_frontier, ax=ax, show_assets=False, points=200, color='black', lw=2)

# (c) Activos individuales (riesgo = sqrt(var), retorno = mu)
asset_stds = np.sqrt(np.diag(S_arr))
ax.scatter(asset_stds, mu_arr, marker='x', s=80, color='red', label='Activos individuales')
for i, t in enumerate(mu.index):
    ax.annotate(t, (asset_stds[i], mu_arr[i]), fontsize=8, xytext=(5,0), textcoords='offset points')

# (d) Máx Sharpe y Mín Vol
ax.scatter(vol_sharpe, ret_sharpe, marker='*', color='gold', s=220, edgecolors='black', label='Máx Sharpe')
ax.scatter(vol_minvol, ret_minvol, marker='D', color='orange', s=100, edgecolors='black', label='Mín Volatilidad')

# (e) Línea de mercado de capitales (CML) con pendiente del portafolio tangente
x_lim = ax.get_xlim()
x = np.linspace(0, max(x_lim[1], vol_sharpe*1.2), 200)
y = rf + ((ret_sharpe - rf) / vol_sharpe) * x
ax.plot(x, y, linestyle='--', color='purple', label='CML (Capital Market Line)')

# Estética
ax.set_title("Frontera eficiente + Portafolios aleatorios + Activos + Óptimos", fontsize=14)
ax.set_xlabel("Volatilidad anualizada (σ)")
ax.set_ylabel("Retorno esperado anualizado (μ)")
ax.grid(alpha=0.3)
ax.legend(loc='upper left', fontsize=9)
plt.tight_layout()

plt.savefig("C:\Users\User\Desktop\Econ_Financiera\Portafolio\frontera_eficiente_completa_con_random.png", dpi=200)
plt.show()



# ==============================
# Imprimir pesos y performance
# ==============================
print("\nPortafolio Máx Sharpe:")
print(clean_w_sharpe)
print(f"Ret: {ret_sharpe:.4f}, Vol: {vol_sharpe:.4f}, Sharpe: {sharpe_ratio:.4f}")

print("\nPortafolio Min Vol:")
print(clean_w_minvol)
print(f"Ret: {ret_minvol:.4f}, Vol: {vol_minvol:.4f}, Sharpe: {sharpe_minvol:.4f}")

ax = precios.plot(figsize=(10,6))
ax.set_title("Evolución de precios por activo (con las acciones seleccionados)", fontsize=14)
ax.set_xlabel("Fecha")
ax.set_ylabel("Precio de Cierre (COP)")
plt.grid(True)
plt.savefig(r"C:\Users\User\Desktop\Econ_Financiera\Portafolio\Evolucion_precios_activos.png")
plt.show()

# Calculo de los retornos anualizados
retornos = np.log(precios/precios.shift(1)).dropna()
mu = retornos.mean()*12
round(mu, 4)

# Histograma de los retornos
# número total de columnas
n = len(retornos.columns)

# definir cuadrícula (por ejemplo, 2 columnas)
cols = 2
rows = math.ceil(n / cols)

fig, axes = plt.subplots(rows, cols, figsize=(20, 4 * rows))
axes = axes.flatten()

for i, col in enumerate(retornos.columns):
    data = retornos[col]
    mean = data.mean()
    
    # Histograma
    axes[i].hist(data, bins=15, alpha=0.6, color='blue', edgecolor='black')
    
    # Línea de la media
    axes[i].axvline(mean, color='red', linestyle='--', linewidth=2, label=f"Media = {mean:.4f}")
    
    # Título y leyenda
    axes[i].set_title(col, pad=15)
    axes[i].set_ylabel('Frecuencia')
    axes[i].legend()

# Eliminar subplots vacíos si hay
for j in range(i + 1, len(axes)):
    fig.delaxes(axes[j])

fig.suptitle("Distribución de retornos por activo", fontsize=40, y=1.02)
plt.tight_layout()
plt.subplots_adjust(hspace=0.3, wspace=0.3)
plt.savefig(r"C:\Users\User\Desktop\Econ_Financiera\Portafolio\distri_retunrs.png")
plt.show()

# Medidas de riesgo de los activos
# covarianzas anualizadas
cov = retornos.cov()
cov = cov*12
round(cov,4)

# Matriz de correlaciones
corr = retornos.corr()

# Crear el mapa de calor
plt.figure(figsize=(10,8))
sns.heatmap(corr, annot=True, cmap='coolwarm', center=0, fmt=".2f", linewidths=0.5)
plt.title("Mapa de calor de correlaciones entre activos", fontsize=16)
plt.tight_layout()
plt.savefig(r"C:\Users\User\Desktop\Econ_Financiera\Portafolio\corr_assets.png")
plt.show()

"""
strong_corr = corr[(corr > 0.7) | (corr < -0.7)]
sns.heatmap(strong_corr, annot=True, cmap='coolwarm', center=0, fmt=".2f", linewidths=0.5)
plt.title("Correlaciones fuertes entre activos", fontsize=16)
plt.show()
"""
