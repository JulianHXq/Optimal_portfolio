import pypfopt
import time
import numpy as np
import datetime as dt
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import seaborn as sns
from pypfopt import risk_models, black_litterman, EfficientFrontier
from pypfopt.black_litterman import BlackLittermanModel
from pypfopt import objective_functions

# Configuración inicial
def setup_universo():
    """Define el universo completo de activos por país"""
    
    # Activos Colombia (local currency)
    activos_colombia = [
        "ECOPETROL.CL", "PFGRUPOARG.CL", "GRUPOARGOS.CL", 
        "CEMARGOS.CL", "GEB.CL", "ISA.CL", "BOGOTA.CL",
        "GRUPOSURA.CL", "CELSIA.CL", "PROMIGAS.CL"
    ]
    
    activos_us = [
    # Mega-cap tecnología y líderes del mercado
    "NVDA",  # NVIDIA
    "MSFT",  # Microsoft
    "AAPL",  # Apple
    "GOOG",  # Alphabet (Google) - puedes usar GOOGL si prefieres clase A
    "AMZN",  # Amazon
    "META",  # Meta Platforms
    "AVGO",  # Broadcom
    "TSLA",  # Tesla
    "ORCL",  # Oracle

    # Finanzas y holdings
    "BRK.B", # Berkshire Hathaway
    "JPM",   # JPMorgan Chase
    "V",     # Visa
    "MA",    # Mastercard

    # Consumo masivo y staples
    "WMT",   # Walmart
    "KO",    # Coca-Cola
    "KHC",   # Kraft Heinz
    "K",     # Kellanova (antes Kellogg’s)
    "CMG",   # Chipotle
    "STZ",   # Constellation Brands

    # Energía
    "XOM",   # Exxon Mobil

    # Industria
    "CAT",   # Caterpillar

    # Salud
    "LLY",   # Eli Lilly
    "PFE",   # Pfizer

    # Utilities / agua
    "AWR",   # American States Water
]

    
    return {
        'Colombia': activos_colombia,
        'US': activos_us,
        
    }
# Descargar tasa histórica COP/USD
tipo_cambio = yf.download("USDCOP=X", start="2020-01-01", end="2025-10-01")['Close']

# 🟢 Usar tasa de cambio promedio histórica
tasa_cambio_promedio = tipo_cambio.mean()
print(f"Tasa promedio histórica COP/USD: {tasa_cambio_promedio}")

def descargar_datos_globales(universo, start="2020-01-01", end="2025-10-01"):
    """Descarga precios y market caps para todo el universo"""
    
    print("Iniciando descarga de datos globales...")
    precios = pd.DataFrame()
    mcaps_dict = {}
    divisas = {}
    
    for pais, tickers in universo.items():
        print(f"\nDescargando {pais}...")
        
        for ticker in tickers:
            try:
                tk = yf.Ticker(ticker)
                
                # Descargar histórico
                hist = tk.history(start=start, end=end, interval="1d")
                
                if not hist.empty:
                    # Usar Adjusted Close
                    col_precio = 'Adj Close' if 'Adj Close' in hist.columns else 'Close'
                    precios[ticker] = hist[col_precio]
                    
                    # Obtener market cap y moneda
                    try:
                        info = tk.info
                        mcap = info.get('marketCap', 0)
                        
                        # Para Colombia, asumimos que los .CL están en COP
                        if '.CL' in ticker:
                            divisas[ticker] = 'COP'
                            # Convertir COP a USD para consistencia (tasa aproximada)
                            tasa_cambio = 4000  # Ajusta esta tasa según necesidad
                            mcap_usd = mcap / tasa_cambio if mcap > 0 else 0
                        else:
                            divisas[ticker] = 'USD' 
                            mcap_usd = mcap
                            
                        mcaps_dict[ticker] = mcap_usd
                        
                    except:
                        mcaps_dict[ticker] = 0
                        divisas[ticker] = 'Unknown'
                
                print(f"✓ {ticker}")
                time.sleep(0.3)
                
            except Exception as e:
                print(f"✗ Error en {ticker}: {e}")
    
    return precios, mcaps_dict, divisas

def calcular_pesos_mercado_global(mcaps_dict, universo):
    """Calcula pesos de mercado considerando la estructura global"""
    
    mcaps = pd.Series(mcaps_dict)
    mcaps = mcaps[mcaps > 0]  # Filtrar valores inválidos
    
    print(f"\nMarket Caps por País:")
    for pais, tickers in universo.items():
        mcap_pais = mcaps[mcaps.index.isin(tickers)].sum()
        print(f"{pais}: ${mcap_pais:,.0f} USD")
    
    return mcaps / mcaps.sum()

# --- EJECUCIÓN PRINCIPAL ---

# 1. Configurar universo
universo = setup_universo()
todos_activos = [ticker for sublist in universo.values() for ticker in sublist]

# 2. Descargar datos
precios, mcaps_dict, divisas = descargar_datos_globales(universo)

# Limpieza de datos
precios = precios.ffill().bfill().dropna(axis=1, how='all')
activos_disponibles = precios.columns

print(f"\nActivos disponibles después de limpieza: {len(activos_disponibles)}")
print(f"Período de datos: {len(precios)} días")

# 3. Calcular pesos de mercado globales
market_weights = calcular_pesos_mercado_global(mcaps_dict, universo)

# Asegurar que los pesos coincidan con los precios disponibles
market_weights = market_weights[market_weights.index.isin(activos_disponibles)]
market_weights = market_weights / market_weights.sum()  # Renormalizar

# 4. Matriz de covarianza global
print("\nCalculando matriz de covarianza global...")
cov_matrix = risk_models.CovarianceShrinkage(precios).ledoit_wolf()

# 5. Parámetros Black-Litterman
delta = 3.0  # Aversión al riesgo
risk_free = 0.04  # Tasa libre de riesgo US (4%)

prior_returns = black_litterman.market_implied_prior_returns(
    market_caps=market_weights,
    risk_aversion=delta, 
    cov_matrix=cov_matrix,
    risk_free_rate=risk_free
)

# 6. Definir Views Globales (¡Aquí está la clave!)
viewdict = {
   

    # Podrías añadir views relativas más explícitas aquí
}

print("\nAplicando modelo Black-Litterman...")
bl = BlackLittermanModel(cov_matrix, pi=prior_returns, absolute_views=viewdict)
rets_bl = bl.bl_returns()
S_bl = bl.bl_cov()

# 7. Optimización Global (todo el universo)
print("\n--- OPTIMIZACIÓN GLOBAL ---")
ef_global = EfficientFrontier(rets_bl, S_bl)

# Añadir constraints por país si deseas (opcional)
# Por ejemplo, límite máximo por país
pesos_colombia = [activo for activo in activos_disponibles if '.CL' in activo]
pesos_us = [activo for activo in activos_disponibles if activo in universo['US']]

# Constraints básicas
ef_global.add_constraint(lambda x: x[0] <= 0.4)  # Máximo 40% en cualquier activo

# Optimizar
ef_global.max_sharpe()
weights_global = ef_global.clean_weights()

# 8. Resultados
print("\n--- PESOS ÓPTIMOS GLOBALES ---")
pesos_finales = pd.Series(weights_global)

# Mostrar por categoría
print("\nPor País:")
for pais, tickers in universo.items():
    peso_pais = sum(pesos_finales.get(ticker, 0) for ticker in tickers if ticker in pesos_finales)
    print(f"{pais}: {peso_pais*100:.1f}%")

print("\nTop 10 activos:")
top_10 = pesos_finales.nlargest(10)
for activo, peso in top_10.items():
    pais = "Colombia" if '.CL' in activo else "US" if activo in universo['US'] else "Internacional"
    print(f"{activo} ({pais}): {peso*100:.2f}%")

# 9. Métricas de performance
print("\n--- MÉTRICAS DEL PORTAFOLIO ---")
rendimiento, volatilidad, sharpe = ef_global.portfolio_performance(verbose=True)

# 10. Análisis de contribución al riesgo (opcional)
print("\n--- ANÁLISIS DE RIESGO ---")
from pypfopt import risk_models

# Calcular contribución al riesgo
weights_array = np.array([weights_global[activo] for activo in activos_disponibles])
cov_array = cov_matrix.values
mrc = cov_array @ weights_array  # Marginal Risk Contribution
trc = weights_array * mrc        # Total Risk Contribution

contribucion_riesgo = pd.DataFrame({
    'Activo': activos_disponibles,
    'Peso': weights_array,
    'Contribución_Riesgo': trc
}).sort_values('Contribución_Riesgo', ascending=False)

print("\nTop contribuyentes al riesgo:")
print(contribucion_riesgo.head(10))

# 11. Visualización
plt.figure(figsize=(15, 10))

# Pie chart por país
plt.subplot(2, 2, 1)
pesos_por_pais = []
labels = []
for pais, tickers in universo.items():
    peso = sum(pesos_finales.get(ticker, 0) for ticker in tickers if ticker in pesos_finales)
    if peso > 0.001:  # Solo mostrar si peso > 0.1%
        pesos_por_pais.append(peso)
        labels.append(pais)
plt.pie(pesos_por_pais, labels=labels, autopct='%1.1f%%')
plt.title('Distribución por País')

# Top 15 activos
plt.subplot(2, 2, 2)
top_15 = pesos_finales.nlargest(15)
plt.barh(range(len(top_15)), top_15.values)
plt.yticks(range(len(top_15)), top_15.index)
plt.title('Top 15 Activos')
plt.xlabel('Ponderación')

plt.tight_layout()
plt.show()

print(f"\n✅ Optimización global completada!")
print(f"📊 Total activos considerados: {len(activos_disponibles)}")
print(f"🌎 Distribución internacional automática")

views_stagflation = {
    "KO": 0.09,             # Consumo defensivo (bebidas)
    "WMT": 0.08,            # Retail defensivo
    "AWR": 0.07,            # Water utilities
    "XOM": 0.10,            # Energía beneficiada por inflación
    "PROMIGAS.CL": 0.06,    # Energía/regulado en Colombia
    "GEB.CL": 0.05,         # Infraestructura/utilities
}

views_overheating = {
    "CMG": 0.10,            # Consumo cíclico (restaurantes premium)
    "STZ": 0.09,            # Bebidas premium
    "JPM": 0.08,            # Bancos (mayor intermediación financiera)
    "CAT": 0.07,            # Infraestructura y maquinaria
    "TSLA": 0.06,           # Innovación dinámica
    "GRUPOARGOS.CL": 0.05,  # Infraestructura en LATAM
}

views_goldilocks = {
    "NVDA": 0.13,  # Inteligencia artificial / liderazgo de sector
    "AAPL": 0.12,  # Innovación con flujo de caja estable
    "MSFT": 0.11,  # Software empresarial / nube
    "GOOG": 0.10,  # Publicidad digital y AI
    "AMZN": 0.08,  # Comercio y cloud computing
    "META": 0.07,  # Crecimiento digital
}

views_recesion = {
    "PFE": 0.09,            # Salud (defensivo)
    "WMT": 0.08,            # Retail defensivo (low price)
    "KO": 0.07,             # Consumo estable
    "AWR": 0.06,            # Servicio público
    "KHC": 0.06,            # Consumo básico (alimentación)
    "ISA.CL": 0.05,         # Infraestructura regulada Colombia
}

scenario_views = {
    "stagflation": views_stagflation,
    "overheating": views_overheating,
    "goldilocks": views_goldilocks,
    "recesion": views_recesion
}

from pypfopt import EfficientFrontier
from pypfopt.black_litterman import BlackLittermanModel

scenario_portfolios = {}

for escenario, views in scenario_views.items():
    print(f"\n🔹 Procesando escenario: {escenario.upper()}")

    try:
        # 1. Crear el modelo Black-Litterman con views del escenario
        bl_scenario = BlackLittermanModel(
            cov_matrix,
            pi=prior_returns,
            absolute_views=views
        )

        # 2. Obtener nuevos retornos y covarianza ajustados por views
        rets_scenario = bl_scenario.bl_returns()
        cov_scenario = bl_scenario.bl_cov()

        # 3. Optimizar portafolio (máx. Sharpe)
        ef_scenario = EfficientFrontier(rets_scenario, cov_scenario)
        ef_scenario.max_sharpe()

        # 4. Guardar resultados
        weights_scenario = ef_scenario.clean_weights()
        rendimiento, volatilidad, sharpe = ef_scenario.portfolio_performance(verbose=False)

        scenario_portfolios[escenario] = {
            "weights": weights_scenario,
            "expected_return": rendimiento,
            "volatility": volatilidad,
            "sharpe_ratio": sharpe
        }

        print(f"   📈 Retorno: {rendimiento:.2%}  |  📉 Vol: {volatilidad:.2%}  |  ⚖ Sharpe: {sharpe:.2f}")

    except Exception as e:
        print(f"⚠️ Error en escenario {escenario}: {e}")

print("\n\n📊 RESULTADOS FINALES POR ESCENARIO")
for escenario, datos in scenario_portfolios.items():
    print(f"\n--- {escenario.upper()} ---")
    print(f"Retorno esperado: {datos['expected_return']:.2%}")
    print(f"Volatilidad:      {datos['volatility']:.2%}")
    print(f"Sharpe ratio:     {datos['sharpe_ratio']:.2f}")
    print("Top 5 activos:")
    top = pd.Series(datos["weights"]).nlargest(5)
    for activo, peso in top.items():
        print(f"   - {activo}: {peso*100:.2f}%")
import matplotlib.pyplot as plt

sharpe_scores = {k: v["sharpe_ratio"] for k, v in scenario_portfolios.items()}
plt.bar(sharpe_scores.keys(), sharpe_scores.values())
plt.ylabel("Sharpe Ratio")
plt.title("Comparación por Escenario Macroeconómico")
plt.show()

# =====================================================
# 📌 IMPRESIÓN FINAL DE VECTORES DE PONDERACIONES
# =====================================================

print("\n\n🧮 VECTOR DE PONDERACIONES - PORTAFOLIO BASE (sin escenarios):")
print(pesos_finales.to_string())

print("\n\n🧮 VECTORES DE PONDERACIONES POR ESCENARIO MACRO:")
for escenario, datos in scenario_portfolios.items():
    print(f"\n--- {escenario.upper()} ---")
    print(pd.Series(datos["weights"]).to_string())

# =====================================================
# 🔁 SIMULACIÓN MONTE CARLO POR ESCENARIO MACRO (Activos del código)
# =====================================================
def importar_datos(acciones, inicio, final):
    datosstock = yf.download(acciones, start=inicio, end=final)['Close']

    retornos = datosstock.pct_change()
    retornosmedia = retornos.mean()
    matrizCov = retornos.cov()
    return retornosmedia, matrizCov 

print("\n🚀 Iniciando simulación Monte Carlo para cada escenario usando activos definidos en el código...")

NumSim = 1000    # Número de simulaciones
T = 365          # Días (1 año)
portafolio_inicial = 1_000_000  # Valor inicial USD

finalFecha = dt.datetime.now()
inicioFecha = finalFecha - dt.timedelta(days=1600)

montes_resultados = {}

def mcVaR(retornos,alpha=5):
    if isinstance(retornos, pd.Series):
        return np.percentile(retornos, alpha)
    else:
        raise TypeError("Input tiene que ser una serie pandas")

def mcCVaR(retornos,alpha=5):
    if isinstance(retornos, pd.Series):
        menorVaR = retornos <= mcVaR(retornos, alpha=alpha)
        return retornos[menorVaR].mean()
    else:
        raise TypeError("Input tiene que ser una serie pandas")

# 🔹 Usar los activos del portafolio optimizado previamente
activos_sim = list(activos_disponibles)  
print(f"\n📌 Activos utilizados en todas las simulaciones: {len(activos_sim)}")

# Importar retornos históricos una sola vez
retornosmedia_sim, matrizCov_sim = importar_datos(activos_sim, inicioFecha, finalFecha)

for escenario, datos in scenario_portfolios.items():
    print(f"\n🟦 Escenario: {escenario.upper()}")

    # Asegurar correspondencia de ponderaciones con los activos_sim
    pesos_esc = np.array([datos["weights"].get(a, 0) for a in activos_sim])
    
    # Normalizar si hay pesos positivos
    if pesos_esc.sum() == 0:
        print(f"⚠️ No se asignaron pesos para este escenario ({escenario}). Se omite.")
        continue
    
    pesos_esc = pesos_esc / pesos_esc.sum()

    print(f"✔ Número de activos con ponderación asignada: {(pesos_esc>0).sum()}")

    # Preparar matrices para simulación
    mediaM_esc = np.full(shape=(T, len(activos_sim)), fill_value=retornosmedia_sim).T
    portafolio_sims_esc = np.full(shape=(T, NumSim), fill_value=0.0)

    for sim in range(NumSim):
        Z = np.random.normal(size=(T, len(activos_sim)))
        try:
            L_esc = np.linalg.cholesky(matrizCov_sim)
        except np.linalg.LinAlgError:
            matrizCov_sim += np.eye(matrizCov_sim.shape[0]) * 1e-6
            L_esc = np.linalg.cholesky(matrizCov_sim)
        
        retornosDiarios = mediaM_esc + np.inner(L_esc, Z)
        portafolio_sims_esc[:, sim] = np.cumprod(np.inner(pesos_esc, retornosDiarios.T) + 1) * portafolio_inicial

    # Calcular VaR y CVaR
    resultado_final = pd.Series(portafolio_sims_esc[-1, :])
    VaR_esc = portafolio_inicial - mcVaR(resultado_final, alpha=5)
    CVaR_esc = portafolio_inicial - mcCVaR(resultado_final, alpha=5)

    # Guardar resultados
    montes_resultados[escenario] = {
        "VaR": VaR_esc,
        "CVaR": CVaR_esc,
        "Mean_Final": resultado_final.mean(),
        "Std_Final": resultado_final.std()
    }

    print(f"📉 VaR (95%):  ${VaR_esc:,.2f}")
    print(f"⚠️ CVaR (95%): ${CVaR_esc:,.2f}")
    print(f"📊 Valor final promedio: ${resultado_final.mean():,.2f}")

    # Plot simulación
    plt.figure(figsize=(10, 5))
    plt.plot(portafolio_sims_esc, alpha=0.15)
    plt.xlabel("Días")
    plt.ylabel("Valor del Portafolio (USD)")
    plt.title(f"Simulación Monte Carlo - Escenario {escenario.upper()}")
    plt.show()


# RESUMEN FINAL
print("\n📊 RESUMEN FINAL MONTE CARLO POR ESCENARIO")
resumen_mc = pd.DataFrame(montes_resultados).T
print(resumen_mc)

plt.figure(figsize=(8, 5))
plt.bar(resumen_mc.index, resumen_mc["VaR"])
plt.ylabel("USD")
plt.title("Comparación VaR (95%) por Escenario")
plt.show()

plt.figure(figsize=(8, 5))
plt.bar(resumen_mc.index, resumen_mc["CVaR"])
plt.ylabel("USD")
plt.title("Comparación CVaR (95%) por Escenario")
plt.show()
