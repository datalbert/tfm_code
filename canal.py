"""canal.py -- vectores de respuesta y generación del canal mmWave.

canal_mmwave(rng) elige el modelo según config.ESCENARIO:
  - "elayach": canal_elayach  (El Ayach et al., 2014)
  - "3gpp":    canal_3gpp     (3GPP TR 38.901 V19.5.0, UMi Street Canyon NLOS)
Las dos funciones devuelven lo mismo: H (N_R, N_T) y ang_t (ángulos de salida
de todos los rayos, en radianes), así que el resto del código no cambia.
"""
import numpy as np
import config as cfg
from config import N_T, N_R, N_CL, N_RAY, C_ASD_DEG, C_ASA_DEG, SECTOR_TX_DEG, D_LAMBDA


def steering(n_ant, ang):
    """Vectores de respuesta de un ULA (ec. 6 de El Ayach).

    ang: array de ángulos (rad), forma (K,).
    Devuelve matriz (n_ant, K), cada columna normalizada con 1/sqrt(n_ant).
    """
    n = np.arange(n_ant)[:, None]
    fase = 2j * np.pi * D_LAMBDA * n * np.sin(ang)[None, :]
    return np.exp(fase) / np.sqrt(n_ant)


# =====================================================================
# Escenario "elayach": modelo geométrico simplificado
# =====================================================================
def canal_elayach(rng):
    """Canal de clusters de El Ayach (ec. 4): clusters de igual potencia,
    ángulo medio uniforme en el sector y rayos con dispersión laplaciana."""
    sector = np.deg2rad(SECTOR_TX_DEG) / 2
    escala_t = np.deg2rad(C_ASD_DEG) / np.sqrt(2)   # laplaciana: std = sqrt(2)*escala
    escala_r = np.deg2rad(C_ASA_DEG) / np.sqrt(2)

    media_t = rng.uniform(-sector, sector, N_CL)
    media_r = rng.uniform(-np.pi / 2, np.pi / 2, N_CL)

    ang_t = media_t[:, None] + rng.laplace(0, escala_t, (N_CL, N_RAY))
    ang_r = media_r[:, None] + rng.laplace(0, escala_r, (N_CL, N_RAY))
    # Simplificación: recortar al sector en lugar de anular el rayo
    ang_t = np.clip(ang_t, -sector, sector).ravel()
    ang_r = np.clip(ang_r, -np.pi / 2, np.pi / 2).ravel()

    # Ganancias complejas CN(0,1), misma potencia en todos los clusters
    L = N_CL * N_RAY
    alfa = (rng.standard_normal(L) + 1j * rng.standard_normal(L)) / np.sqrt(2)

    a_t = steering(N_T, ang_t)
    a_r = steering(N_R, ang_r)
    H = np.sqrt(N_T * N_R / L) * (a_r * alfa) @ a_t.conj().T
    return H, ang_t


# =====================================================================
# Escenario "3gpp": TR 38.901 V19.5.0, UMi Street Canyon NLOS
# =====================================================================
def _envolver_ula(ang_deg):
    """Un ULA no distingue delante de detrás: el ángulo φ y 180°-φ dan el mismo
    vector de respuesta. Se lleva cada ángulo a su equivalente en [-90°, 90°]."""
    return np.arcsin(np.sin(np.deg2rad(ang_deg)))      # radianes


def canal_3gpp(rng, devolver_info=False):
    """Canal según el apartado 7.5 del TR 38.901 (pasos 4 a 8), solo azimut,
    banda estrecha, una polarización y condición NLOS."""
    # Paso 4: parámetros de gran escala (sin correlación cruzada: simplificación)
    ds = 10 ** rng.normal(cfg.MU_LG_DS, cfg.SIGMA_LG_DS)                        # s
    asd = min(10 ** rng.normal(cfg.MU_LG_ASD, cfg.SIGMA_LG_ASD), cfg.ANG_MAX_DEG)  # grados
    asa = min(10 ** rng.normal(cfg.MU_LG_ASA, cfg.SIGMA_LG_ASA), cfg.ANG_MAX_DEG)

    # Paso 5: retardos de los clusters, ec. (7.5-1) y (7.5-2)
    tau = -cfg.R_TAU * ds * np.log(rng.uniform(size=N_CL))
    tau = np.sort(tau - tau.min())

    # Paso 6: potencias, ec. (7.5-5) y (7.5-6)
    z = rng.normal(0.0, cfg.ZETA_DB, N_CL)
    p = np.exp(-tau * (cfg.R_TAU - 1) / (cfg.R_TAU * ds)) * 10 ** (-z / 10)
    p = p / p.sum()
    # Eliminar clusters 25 dB por debajo del más fuerte
    p = p[p >= p.max() * 10 ** (cfg.UMBRAL_CLUSTER_DB / 10)]
    n_cl = p.size
    p = p / p.sum()   # se renormaliza para que E[||H||_F^2] = N_T*N_R, como en El Ayach

    # Paso 7: ángulos de los clusters, ec. (7.5-9) y (7.5-11)
    # Dirección del usuario: uniforme en el sector de la BS; en el terminal, ±90°
    phi_los_t = rng.uniform(-SECTOR_TX_DEG / 2, SECTOR_TX_DEG / 2)
    phi_los_r = rng.uniform(-cfg.SECTOR_RX_DEG / 2, cfg.SECTOR_RX_DEG / 2)

    def angulos_cluster(dispersion, phi_los):
        base = 2 * (dispersion / 1.4) * np.sqrt(-np.log(p / p.max())) / cfg.C_PHI_NLOS
        signo = rng.choice([-1.0, 1.0], n_cl)
        y = rng.normal(0.0, dispersion / 7, n_cl)
        return signo * base + y + phi_los                       # grados

    aod_cl = angulos_cluster(asd, phi_los_t)
    aoa_cl = angulos_cluster(asa, phi_los_r)

    # Rayos: desplazamientos fijos de la Tabla 7.5-3, ec. (7.5-13)
    aod = aod_cl[:, None] + C_ASD_DEG * cfg.ALFA_M[None, :N_RAY]
    aoa = aoa_cl[:, None] + C_ASA_DEG * cfg.ALFA_M[None, :N_RAY]
    # Paso 8: emparejamiento aleatorio de AOD y AOA dentro de cada cluster
    aoa = rng.permuted(aoa, axis=1)

    ang_t = _envolver_ula(aod).ravel()                          # radianes
    ang_r = _envolver_ula(aoa).ravel()

    # Ganancias: potencia P_n/M por rayo y fase aleatoria
    pot = np.repeat(p / N_RAY, N_RAY)
    alfa = np.sqrt(pot) * np.exp(1j * rng.uniform(0, 2 * np.pi, pot.size))

    a_t = steering(N_T, ang_t)
    a_r = steering(N_R, ang_r)
    H = np.sqrt(N_T * N_R) * (a_r * alfa) @ a_t.conj().T

    if devolver_info:
        info = {"ds": ds, "asd": asd, "asa": asa, "n_cl": n_cl, "p": p,
                "aod_deg": aod.ravel(), "aoa_deg": aoa.ravel(), "pot_rayo": pot}
        return H, ang_t, info
    return H, ang_t


# =====================================================================
# Selector
# =====================================================================
def canal_mmwave(rng):
    """Genera un canal del escenario elegido en config.ESCENARIO."""
    if cfg.ESCENARIO == "elayach":
        return canal_elayach(rng)
    return canal_3gpp(rng)