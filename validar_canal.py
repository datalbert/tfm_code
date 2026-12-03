"""validar_canal.py -- comprueba que el canal 3GPP generado tiene las
dispersiones del TR 38.901 (evidencia para OE1).

    python validar_canal.py

Genera muchos canales y compara:
  - la mediana de la ASD/ASA sorteadas con la del estándar (Tabla 7.5-6);
  - la dispersión angular rms medida sobre los rayos (ponderada por potencia);
  - cuántos clusters quedan tras eliminar los de -25 dB.
"""
import os
os.environ["TFM_ESCENARIO"] = "3gpp"

import numpy as np
import config as cfg
from canal import canal_3gpp

N_CANALES = 2000


def dispersion_rms(ang_deg, pot):
    """Dispersión angular rms ponderada por potencia (grados)."""
    pot = pot / pot.sum()
    media = np.sum(pot * ang_deg)
    return np.sqrt(np.sum(pot * (ang_deg - media) ** 2))


def main():
    rng = np.random.default_rng(cfg.SEMILLA)
    asd, asa, asd_med, asa_med, n_cl, ds = [], [], [], [], [], []
    for _ in range(N_CANALES):
        _, _, info = canal_3gpp(rng, devolver_info=True)
        asd.append(info["asd"]); asa.append(info["asa"]); ds.append(info["ds"])
        asd_med.append(dispersion_rms(info["aod_deg"], info["pot_rayo"]))
        asa_med.append(dispersion_rms(info["aoa_deg"], info["pot_rayo"]))
        n_cl.append(info["n_cl"])

    print(f"Validación del canal 3GPP UMi-SC NLOS a {cfg.FC_GHZ:.0f} GHz ({N_CANALES} canales)")
    print(f"{'':28s}{'Estándar':>10s}{'Sorteada':>10s}{'Medida':>10s}")
    print(f"{'ASD mediana (°)':28s}{cfg.ASD_MEDIANA_DEG:10.1f}{np.median(asd):10.1f}{np.median(asd_med):10.1f}")
    print(f"{'ASA mediana (°)':28s}{cfg.ASA_MEDIANA_DEG:10.1f}{np.median(asa):10.1f}{np.median(asa_med):10.1f}")
    print(f"{'DS mediana (ns)':28s}{cfg.DS_MEDIANA_S * 1e9:10.1f}{np.median(ds) * 1e9:10.1f}")
    print(f"Clusters tras eliminar los de -25 dB: media {np.mean(n_cl):.1f}, "
          f"mín {min(n_cl)}, máx {max(n_cl)} (de {cfg.N_CL})")


if __name__ == "__main__":
    main()