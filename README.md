# tfm
Repositorio destinado al Trabajo de fin de master

Qué va en cada archivo
config.py: solo constantes, sin funciones ni lógica. Es lo único que tocas para probar otros casos, por ejemplo cambiar N_RF de 4 a 8.
canal.py: steering y canal_mmwave. Importa los parámetros de config.
precodificador.py: f_opt y omp. Corresponde a los bloques de tu esquema 3.
metricas.py: la fórmula de la eficiencia espectral, separada para poder reutilizarla.
main.py: es el único que ejecutas (python main.py). Aquí van el bucle de Monte Carlo, la medición de tiempo y el guardado.

