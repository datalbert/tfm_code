"""main.py -- unico archivo que se ejecuta.

    python main.py                       # usa el escenario de config.py
    python main.py --escenario elayach   # El Ayach et al. (validación)
    python main.py --escenario 3gpp      # 3GPP TR 38.901 UMi-SC NLOS

Bucle de Monte Carlo, medicion de tiempo, comprobaciones y guardado.
"""
import os
import sys
import json
import time
import platform
import argparse

# Un solo hilo para medir tiempos (antes de importar numpy)
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

# El escenario se elige antes de importar config
_parser = argparse.ArgumentParser(description="Piloto OMP")
_parser.add_argument("--escenario", choices=["3gpp", "elayach"],
                     help="escenario de canal (por defecto, el de config.py)")
_args = _parser.parse_args()
if _args.escenario:
    os.environ["TFM_ESCENARIO"] = _args.escenario

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
from config import (ESCENARIO, N_T, N_R, N_RF, N_S_LISTA, SNR_DB, N_MC, SEMILLA,
                    DICCIONARIO, G_REJILLA, N_CL, N_RAY, C_ASD_DEG, C_ASA_DEG,
                    SECTOR_TX_DEG, CARPETA_RESULTADOS)
from canal import canal_mmwave
from precodificador import f_opt, construir_diccionario, omp, beam_steering
from metricas import eficiencia_espectral, comprobar


def main():
    os.makedirs(CARPETA_RESULTADOS, exist_ok=True)
    print(f"Escenario: {ESCENARIO} | {N_T}x{N_R}, N_RF={N_RF}, "
          f"{N_CL} clusters x {N_RAY} rayos | diccionario '{DICCIONARIO}'")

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
            # El tiempo calculado de la OMP incluye desde que se tiene el canal hasta que
            # se obtiene F_RF y F_BB, incluida la SVD del canal para obtener F_opt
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
    resumen = {}
    for ns in N_S_LISTA:
        t_ms = 1e3 * t_omp[ns] / N_MC
        opt, om, bs = (res[ns][k][-1] for k in ("Optimo", "OMP", "Beam steering"))
        print(f"Tiempo medio OMP (Ns={ns}): {t_ms:.3f} ms")
        print(f"SE a {SNR_DB[-1]} dB (Ns={ns}):  optimo={opt:.2f}  OMP={om:.2f}  "
              f"beam={bs:.2f}  bits/s/Hz  (OMP/optimo = {100 * om / opt:.1f} %)")
        resumen[f"Ns={ns}"] = {"tiempo_medio_ms": t_ms, "SE_0dB_optimo": opt,
                               "SE_0dB_OMP": om, "SE_0dB_beam": bs,
                               "OMP_sobre_optimo_pct": 100 * om / opt}

    # ---- Grafica ----
    sufijo = f"{ESCENARIO}_{DICCIONARIO}"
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
    nombre_esc = "El Ayach et al." if ESCENARIO == "elayach" else "3GPP UMi-SC NLOS, 28 GHz"
    plt.title(f"{nombre_esc}: {N_T}x{N_R}, {N_RF} cadenas RF, diccionario '{DICCIONARIO}'",
              fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    ruta_png = os.path.join(CARPETA_RESULTADOS, f"piloto_omp_{sufijo}.png")
    ruta_npz = os.path.join(CARPETA_RESULTADOS, f"piloto_omp_{sufijo}.npz")
    ruta_json = os.path.join(CARPETA_RESULTADOS, f"piloto_omp_{sufijo}.json")
    plt.savefig(ruta_png, dpi=150)
    np.savez(ruta_npz, snr_db=SNR_DB,
             **{f"ns{ns}_{k}": v for ns in N_S_LISTA for k, v in res[ns].items()})

    # ---- Metadatos: escenario, equipo y protocolo de medida ----
    meta = {
        "escenario": ESCENARIO,
        "parametros": {"N_T": N_T, "N_R": N_R, "N_RF": N_RF, "N_S": N_S_LISTA,
                       "N_CL": N_CL, "N_RAY": N_RAY, "C_ASD_deg": C_ASD_DEG,
                       "C_ASA_deg": C_ASA_DEG, "SECTOR_TX_deg": SECTOR_TX_DEG,
                       "DICCIONARIO": DICCIONARIO, "G_REJILLA": G_REJILLA,
                       "SNR_dB": SNR_DB.tolist(), "N_MC": N_MC, "SEMILLA": SEMILLA},
        "equipo": {"sistema": platform.platform(), "procesador": platform.processor(),
                   "maquina": platform.machine(), "python": sys.version.split()[0],
                   "numpy": np.__version__, "hilos": os.environ["OMP_NUM_THREADS"]},
        "tiempo_cronometrado": "SVD (f_opt) + OMP; fuera: canal, diccionario, F_RF@F_BB, SE",
        "resultados": resumen,
    }
    if ESCENARIO == "3gpp":
        meta["parametros"].update({"FC_GHz": cfg.FC_GHZ, "fuente":
                                   "3GPP TR 38.901 V19.5.0, UMi-SC NLOS, Tabla 7.5-6"})
    with open(ruta_json, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"Guardado: {ruta_png}, {ruta_npz} y {ruta_json}")


if __name__ == "__main__":
    main()