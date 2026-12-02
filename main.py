"""main.py -- unico archivo que se ejecuta: python main.py

Bucle de Monte Carlo, medicion de tiempo, comprobaciones y guardado.
"""
import time
import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import (N_T, N_R, N_RF, N_S_LISTA, SNR_DB, N_MC, SEMILLA,
                    DICCIONARIO)
from canal import canal_mmwave
from precodificador import f_opt, construir_diccionario, omp, beam_steering
from metricas import eficiencia_espectral, comprobar


def main():

    


    rng = np.random.default_rng(SEMILLA)
    snr_lin = 10 ** (SNR_DB / 10)

    # res[n_s][metodo] -> SE (spectral efficiency) media por cada SNR
    res = {ns: {"Optimo": np.zeros(len(SNR_DB)),
                "OMP": np.zeros(len(SNR_DB)),
                "Beam steering": np.zeros(len(SNR_DB))} for ns in N_S_LISTA}
    t_omp = {ns: 0.0 for ns in N_S_LISTA}
    err_pot, err_mod = 0.0, 0.0

    for _ in range(N_MC):
        H, ang_t = canal_mmwave(rng)
        A_t = construir_diccionario(ang_t)

        for ns in N_S_LISTA:
           
            # El tiempo calculado de la OMP incluye desde que Se tiene el canal hasta que
            # se obtiene F_RF y F_BB que incluye tambien la SVD del canal para obtener la f_opt
            t0 = time.perf_counter()
            F_o = f_opt(H, ns)
            F_RF, F_BB = omp(F_o, A_t, N_RF)
            t_omp[ns] += time.perf_counter() - t0

            F_h = F_RF @ F_BB
            F_b = beam_steering(H, A_t, ns)

            p, m = comprobar(F_RF, F_BB)
            err_pot = max(err_pot, abs(p - ns))
            err_mod = max(err_mod, m)

            for i, s in enumerate(snr_lin):
                res[ns]["Optimo"][i] += eficiencia_espectral(H, F_o, s, ns)
                res[ns]["OMP"][i] += eficiencia_espectral(H, F_h, s, ns)
                res[ns]["Beam steering"][i] += eficiencia_espectral(H, F_b, s, ns)

    for ns in N_S_LISTA:
        for k in res[ns]:
            res[ns][k] /= N_MC

    # ---- Comprobaciones y tiempos ----
    print(f"Comprobacion potencia   max|P - Ns| = {err_pot:.2e}")
    print(f"Comprobacion modulo cte max(|F_RF|)-min(|F_RF|) = {err_mod:.2e}")
    for ns in N_S_LISTA:
        print(f"Tiempo medio OMP (Ns={ns}): {1e3 * t_omp[ns] / N_MC:.3f} ms")
        print(f"SE a {SNR_DB[-1]} dB (Ns={ns}):  "
              f"optimo={res[ns]['Optimo'][-1]:.2f}  "
              f"OMP={res[ns]['OMP'][-1]:.2f}  "
              f"beam={res[ns]['Beam steering'][-1]:.2f}  bits/s/Hz")

    # ---- Grafica ----
    estilos = {"Optimo": ("g", "s"), "OMP": ("b", "o"),
               "Beam steering": ("r", "d")}
    plt.figure(figsize=(7, 5))
    for ns in N_S_LISTA:
        for nombre, (c, mk) in estilos.items():
            plt.plot(SNR_DB, res[ns][nombre], color=c, marker=mk,
                     linestyle="-" if ns == 1 else "--",
                     label=f"{nombre} (Ns={ns})")
    plt.xlabel("SNR (dB)")
    plt.ylabel("Eficiencia espectral (bits/s/Hz)")
    plt.title(f"{N_T}x{N_R}, {N_RF} cadenas RF, diccionario '{DICCIONARIO}'")
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig("./resultados/piloto_omp.png", dpi=150)
    np.savez("./resultados/piloto_omp_resultados.npz", snr_db=SNR_DB,
             **{f"ns{ns}_{k}": v for ns in N_S_LISTA for k, v in res[ns].items()})
    print("Guardado: piloto_omp.png y piloto_omp_resultados.npz")


if __name__ == "__main__":
    main()