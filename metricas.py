"""metricas.py -- eficiencia espectral y comprobaciones."""
import numpy as np


def eficiencia_espectral(H, F, snr_lineal, n_s):
    """Informacion mutua con senalizacion gaussiana (ec. 8), sigma_n^2 = 1.

    R = log2 det( I + (rho / N_s) H F F^* H^* )
    """
    HF = H @ F
    M = np.eye(H.shape[0]) + (snr_lineal / n_s) * (HF @ HF.conj().T)
    _, logdet = np.linalg.slogdet(M)
    return logdet / np.log(2)


def comprobar(F_RF, F_BB):
    """Devuelve la potencia ||F_RF F_BB||_F^2 y la dispersion de modulos de F_RF."""
    potencia = np.linalg.norm(F_RF @ F_BB, "fro") ** 2
    modulos = np.abs(F_RF)
    return potencia, modulos.max() - modulos.min()