# Aprendizaje por refuerzo en CliffWalking resbaladizo

Práctica de Manipuladores (Grado en Ingeniería Robótica, Universidad de Alicante, curso 2026/27).

Compara **Monte Carlo, SARSA, Q-Learning y Deep Q-Learning** con las políticas **greedy, ε-greedy y softmax** en `CliffWalking-v1` (`is_slippery=True`).

## Resultado

Recompensa media de la política aprendida (8 semillas, 5000 episodios). El óptimo teórico es −64.7.

| Algoritmo | greedy | ε-greedy | softmax |
|---|---|---|---|
| Monte Carlo | −809.3 | −100.1 | −850.5 |
| SARSA | −67.1 | −85.3 | −66.1 |
| **Q-Learning** | **−66.0** | **−66.5** | **−66.4** |
| DQN | −77.9 | −74.3 | −70.3 |

La configuración final, Q-Learning con softmax y α decreciente, llega a **−64.9 ± 0.4** (10 semillas), con un 100 % de éxito y sin caídas.

## Contenido

| Archivo | Qué es |
|---|---|
| `Practica1.ipynb` | Implementación, experimentos, figuras y análisis, ya ejecutado |
| `Practica1.py` | El mismo código como script |
| `Memoria/Memoria_Practica1.pdf` | Memoria (fuente en `Memoria/Practica1.tex`) |

## Cómo ejecutarlo

```bash
conda create -n rl_env python=3.11
conda activate rl_env
pip install -r requirements.txt
```

Después, abre `Practica1.ipynb` con ese entorno. Completo tarda unos 13 minutos con 12 procesos en paralelo.

Para una prueba rápida de los experimentos, define `CLIFF_RAPIDO=1` antes de abrirlo. Los números de esa versión no son válidos como resultados:

```bash
CLIFF_RAPIDO=1 python Practica1.py
```

En Windows los experimentos no se ejecutan en paralelo, así que tardan bastante más.
