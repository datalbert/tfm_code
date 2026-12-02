"""config.py -- solo constantes, sin funciones ni logica."""
import numpy as np

#Sistema
N_T = 64                 # antenas del transmisor
N_R = 16                 # antenas del receptor
N_RF = 4                 # cadenas de RF del transmisor
N_S_LISTA = [1, 2]       # numero de flujos a simular

#Canal
N_CL = 8                 # clusters
N_RAY = 10               # rayos por cluster
SPREAD_DEG = 7.5         # dispersion angular (desviacion tipica, grados)
SECTOR_TX_DEG = 60.0     # sector del transmisor (ancho en azimut)
D_LAMBDA = 0.5           # separacion entre antenas en longitudes de onda

#Diccionario
DICCIONARIO = "rejilla"     # "real" (angulos del canal) o "rejilla"
G_REJILLA = 256          # columnas si DICCIONARIO == "rejilla"

#Simulacion
SNR_DB = np.arange(-40, 1, 5)    # rango de SNR (dB)
N_MC = 200               # realizaciones de Monte Carlo
SEMILLA = 1