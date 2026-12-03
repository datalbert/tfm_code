"""
config.py — Constantes de la simulación (solo constantes).

Se puede elegir entre dos escenarios de canal:
  - "elayach": modelo geométrico simplificado de El Ayach et al. (IEEE TWC 2014).
               Se usa para validar el simulador frente a los resultados publicados.
  - "3gpp":    3GPP TR 38.901 V19.5.0 (Release 19), UMi Street Canyon NLOS, fc = 28 GHz.
               Tabla 7.5-6 Part-1 (columna UMi-SC NLOS), Tablas 7.5-2, 7.5-3 y 7.2-1.
               Referencia: ETSI TR 138 901 V19.5.0 (2026-09).

Para cambiar de escenario:
  - edita ESCENARIO aquí, o
  - ejecuta:  python main.py --escenario elayach   (o 3gpp)
"""
import os
import numpy as np

# =====================================================================
# 0. SELECCIÓN DE ESCENARIO
# =====================================================================
ESCENARIO = os.environ.get("TFM_ESCENARIO", "3gpp")   # "3gpp" o "elayach"
if ESCENARIO not in ("3gpp", "elayach"):
    raise ValueError(f"Escenario desconocido: {ESCENARIO!r} (usa '3gpp' o 'elayach')")

# =====================================================================
# 1. EQUIPO TRANSMISOR (estación base) — común a los dos escenarios
# =====================================================================
N_T = 64                 # antenas TX (panel de 64 elementos a 28 GHz)
N_RF = 4                 # cadenas RF en TX (arquitectura híbrida, N_RF << N_T)

# =====================================================================
# 2. EQUIPO RECEPTOR (terminal) — común
# =====================================================================
N_R = 16                 # antenas RX
SECTOR_RX_DEG = 180.0    # el ULA del terminal ve el semiplano frontal (±90°)

# Geometría de los arrays (TX y RX)
TIPO_ARRAY = "ULA"       # simplificación: solo azimut
D_LAMBDA = 0.5           # separación entre antenas en longitudes de onda

# =====================================================================
# 3. ESCENARIO DE PROPAGACIÓN — depende de ESCENARIO
# =====================================================================
if ESCENARIO == "elayach":
    # --- El Ayach et al. (2014): clusters de igual potencia, ángulos uniformes
    N_CL = 8                 # clusters
    N_RAY = 10               # rayos por cluster
    C_ASD_DEG = 7.5          # dispersión dentro de cada cluster, TX (laplaciana)
    C_ASA_DEG = 7.5          # dispersión dentro de cada cluster, RX (laplaciana)
    SECTOR_TX_DEG = 60.0     # sector del transmisor (±30°)

else:
    # --- 3GPP TR 38.901 V19.5.0, UMi Street Canyon NLOS
    FC_GHZ = 28.0            # frecuencia portadora (banda n257)
    _LOG_FC = np.log10(1 + FC_GHZ)   # término log10(1+fc) de la Tabla 7.5-6

    N_CL = 19                # Number of clusters N
    N_RAY = 20               # Number of rays per cluster M
    C_ASD_DEG = 10.0         # Cluster ASD (dispersión dentro de cada cluster, TX)
    C_ASA_DEG = 22.0         # Cluster ASA (dispersión dentro de cada cluster, RX)
    SECTOR_TX_DEG = 120.0    # BS de 3 sectores (Tabla 7.2-1)
    ZETA_DB = 3.0            # Per cluster shadowing std ζ
    R_TAU = 2.1              # Delay scaling parameter r_τ
    C_PHI_NLOS = 1.273       # Tabla 7.5-2, factor de escala para N = 19 clusters
    UMBRAL_CLUSTER_DB = -25.0  # se eliminan clusters 25 dB por debajo del más fuerte

    # Parámetros de gran escala: log10 del valor, media y desviación típica
    MU_LG_DS = -0.22 * _LOG_FC - 6.87       # log10(DS / 1 s)
    SIGMA_LG_DS = 0.19 * _LOG_FC + 0.22
    MU_LG_ASD = -0.24 * _LOG_FC + 1.54      # log10(ASD / 1°)
    SIGMA_LG_ASD = 0.10 * _LOG_FC + 0.33
    MU_LG_ASA = -0.07 * _LOG_FC + 1.76      # log10(ASA / 1°)
    SIGMA_LG_ASA = 0.05 * _LOG_FC + 0.27
    ANG_MAX_DEG = 104.0      # ASD = min(ASD, 104), ASA = min(ASA, 104)

    # Tabla 7.5-3: desplazamientos de los 20 rayos (dispersión rms normalizada a 1)
    ALFA_M = np.array([0.0447, -0.0447, 0.1413, -0.1413, 0.2492, -0.2492,
                       0.3715, -0.3715, 0.5129, -0.5129, 0.6797, -0.6797,
                       0.8844, -0.8844, 1.1481, -1.1481, 1.5195, -1.5195,
                       2.1551, -2.1551])

    # Valores de referencia para validar el canal generado (OE1)
    ASD_MEDIANA_DEG = 10 ** MU_LG_ASD       # ≈ 15,5°
    ASA_MEDIANA_DEG = 10 ** MU_LG_ASA       # ≈ 45,5°
    DS_MEDIANA_S = 10 ** MU_LG_DS           # ≈ 64 ns

# =====================================================================
# 4. SISTEMA — común
# =====================================================================
N_S_LISTA = [1, 2]               # flujos de datos
SNR_DB = np.arange(-40, 1, 5)    # SNR por antena antes del beamforming [dB]

# =====================================================================
# 5. ALGORITMO DE REFERENCIA (OMP) — común
# =====================================================================
DICCIONARIO = "rejilla"  # "rejilla" (línea base oficial) o "real" (cota superior)
G_REJILLA = 128          # ángulos de la rejilla (ajustar con el experimento de G)

# =====================================================================
# 6. SIMULACIÓN Y MEDIDA DEL TIEMPO — común
# =====================================================================
N_MC = 200               # realizaciones de canal (Monte Carlo)
SEMILLA = 1              # semilla fija para reproducibilidad
N_HILOS = 1              # las medidas de tiempo se hacen en un solo hilo
CARPETA_RESULTADOS = "resultados"