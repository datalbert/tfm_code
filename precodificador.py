"""precodificador.py -- F optimo (SVD), diccionario, OMP y beam steering."""
import numpy as np
from config import N_T, SECTOR_TX_DEG, DICCIONARIO, G_REJILLA
from canal import steering


def f_opt(H, n_s):
    """Precodificador optimo sin restricciones: V1 de la SVD (H = U S V^*)."""
    _, _, Vh = np.linalg.svd(H)           # numpy devuelve V^*, no V
    V = Vh.conj().T
    return V[:, :n_s]                     # V1: (N_T, N_s)


def construir_diccionario(ang_t_reales):
    """Diccionario A_t de vectores de respuesta (N_T, G)."""
    if DICCIONARIO == "real":
        return steering(N_T, ang_t_reales)
    sector = np.deg2rad(SECTOR_TX_DEG) / 2
    rejilla = np.linspace(-sector, sector, G_REJILLA)
    return steering(N_T, rejilla)


def omp(F_opt, A_t, n_rf):
    """Algoritmo 1 del articulo: precodificacion espacialmente dispersa.

    Devuelve F_RF (N_T, n_rf) y F_BB (n_rf, N_s).
    """
    n_s = F_opt.shape[1]
    F_res = F_opt.copy()
    F_RF = np.zeros((A_t.shape[0], 0), dtype=complex)
    elegidas = []

    for _ in range(n_rf):
        Psi = A_t.conj().T @ F_res                       # correlaciones (G, N_s)
        energia = np.real(np.sum(Psi * Psi.conj(), axis=1))  # diag(Psi Psi^*)
        energia[elegidas] = -np.inf                      # no repetir columnas
        k = int(np.argmax(energia))
        elegidas.append(k)
        F_RF = np.hstack([F_RF, A_t[:, [k]]])
        # minimos cuadrados con las columnas elegidas
        F_BB = np.linalg.lstsq(F_RF, F_opt, rcond=None)[0]
        resto = F_opt - F_RF @ F_BB
        F_res = resto / np.linalg.norm(resto, "fro")

    # Normalizacion de potencia: ||F_RF F_BB||_F^2 = N_s
    F_BB = np.sqrt(n_s) * F_BB / np.linalg.norm(F_RF @ F_BB, "fro")
    return F_RF, F_BB


def beam_steering(H, A_t, n_s):
    """Referencia simple: cada flujo por una de las Ns mejores direcciones.

    Elige las Ns columnas de A_t con mayor ganancia ||H a||. No considera
    interferencia entre flujos (es una referencia basica).
    """
    ganancia = np.linalg.norm(H @ A_t, axis=0)
    idx = np.argsort(ganancia)[::-1][:n_s]
    F = A_t[:, idx]
    return np.sqrt(n_s) * F / np.linalg.norm(F, "fro")