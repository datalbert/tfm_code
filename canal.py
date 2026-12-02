"""canal.py -- vectores de respuesta (steering) y canal mmWave."""
import numpy as np
from config import (N_T, N_R, N_CL, N_RAY, SPREAD_DEG,
                    SECTOR_TX_DEG, D_LAMBDA)


def steering(n_ant, ang):
    """Vectores de respuesta de un ULA (ec. 6 del articulo).

    ang: array de angulos (rad), forma (K,).
    Devuelve matriz (n_ant, K), cada columna normalizada con 1/sqrt(n_ant).
    """
    n = np.arange(n_ant)[:, None]
    fase = 2j * np.pi * D_LAMBDA * n * np.sin(ang)[None, :]
    return np.exp(fase) / np.sqrt(n_ant)


def canal_mmwave(rng):
    """Canal geometrico de clusters (ec. 4 del articulo).

    Devuelve:
      H     : matriz (N_R, N_T)
      ang_t : angulos de salida de todos los rayos, forma (N_CL*N_RAY,)
    """
    sector = np.deg2rad(SECTOR_TX_DEG) / 2
    spread = np.deg2rad(SPREAD_DEG)
    escala = spread / np.sqrt(2)          # laplaciana: std = sqrt(2)*escala

    # Angulo medio de cada cluster
    media_t = rng.uniform(-sector, sector, N_CL)
    media_r = rng.uniform(-np.pi / 2, np.pi / 2, N_CL)

    # Angulos de cada rayo: media del cluster + laplaciana
    ang_t = media_t[:, None] + rng.laplace(0, escala, (N_CL, N_RAY))
    ang_r = media_r[:, None] + rng.laplace(0, escala, (N_CL, N_RAY))
    # Simplificacion: recortar al sector en lugar de anular el rayo
    ang_t = np.clip(ang_t, -sector, sector).ravel()
    ang_r = np.clip(ang_r, -np.pi / 2, np.pi / 2).ravel()

    # Ganancias complejas CN(0,1), misma potencia en todos los clusters
    alfa = (rng.standard_normal(N_CL * N_RAY)
            + 1j * rng.standard_normal(N_CL * N_RAY)) / np.sqrt(2)

    a_t = steering(N_T, ang_t)            # (N_T, L)
    a_r = steering(N_R, ang_r)            # (N_R, L)
    # H = sqrt(NtNr/L) * sum_l alfa_l * a_r,l * a_t,l^*
    H = np.sqrt(N_T * N_R / (N_CL * N_RAY)) * (a_r * alfa) @ a_t.conj().T
    return H, ang_t