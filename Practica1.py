# Práctica 1 - Aprendizaje por Refuerzo en CliffWalking-v1 (generado a partir de Practica1.ipynb)


# %% [markdown]
# # Aprendizaje por Refuerzo en `CliffWalking-v1`
#
# Implementación y evaluación de Monte Carlo, SARSA, Q-Learning y Deep Q-Learning (DQN) en el entorno estocástico **CliffWalking-v1** (`is_slippery=True`).
#
# | Sección | Contenido |
# |---|---|
# | 1 a 4 | Entorno, funciones auxiliares, política óptima de referencia y políticas de acción |
# | 5 | Los cuatro algoritmos |
# | 6 | Metodología: métricas, semillas y criterio de convergencia |
# | 7 | Comparación de algoritmos × políticas |
# | 8 y 9 | Decaimiento de ε y τ, y gridsearch de parámetros |
# | 10 | Función de valor aprendida frente a la óptima |
# | 11 | Por qué falla Monte Carlo |
# | 12 | Ablación de la DQN |
# | 13 a 16 | Configuración final, dificultades del entorno, justificaciones y conclusiones |
#
# **Resultado principal:** Q-Learning con softmax y α decreciente llega a −64.9 ± 0.4 (10 semillas). El óptimo teórico es −64.7.
#
# El notebook completo tarda unos 13 minutos con 12 procesos en paralelo. Con la variable de entorno `CLIFF_RAPIDO=1`, los experimentos de las secciones 5.4 a 13 se ejecutan en versión reducida, solo para comprobar que funcionan.

# %% [markdown]
# ## 1. Importación de librerías y configuración inicial
#
# Cargamos las dependencias necesarias (`gymnasium`, `numpy`, `matplotlib`, etc.) y fijamos la semilla (`SEED = 42`) para garantizar la reproducibilidad de los experimentos.
#

# %%
import os
# Un hilo por proceso: los experimentos ya se reparten entre procesos
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
from collections import defaultdict
import multiprocessing
import math
import random
import time

import pandas as pd
from IPython.display import display


SEED = 42
np.random.seed(SEED)


# %% [markdown]
# ## 2. Definición del espacio de acciones y creación del entorno
#
# Definimos las constantes de dirección (`UP`, `RIGHT`, `DOWN`, `LEFT`) e instanciamos el entorno `CliffWalking-v1` con superficie resbaladiza (`is_slippery=True`).
#

# %%
UP = 0
RIGHT = 1
DOWN = 2
LEFT = 3

# %%
env = gym.make("CliffWalking-v1", render_mode="rgb_array", is_slippery=True)
env.action_space.seed(SEED)

# %% [markdown]
# ## 3. Exploración inicial del entorno
#
# Reiniciamos el entorno para visualizar el estado de partida y ejecutamos 10 pasos con una política completamente aleatoria para observar la dinámica y las recompensas.
#

# %%
obs, info = env.reset(seed=SEED)
print("Initial Observation:", obs) 

frame = env.render()
if isinstance(frame, np.ndarray):
    plt.imshow(frame)
    plt.axis('off')
    plt.show()

# %%
for i in range(10):
    action = env.action_space.sample()  # Random action
    obs, reward, done, truncated, info = env.step(action)
    print(f"Step {i+1}: Action: {action}, Observation: {obs}, Reward: {reward}, Done: {done}, Truncated: {truncated}")
    
    frame = env.render()
    if isinstance(frame, np.ndarray):
        plt.imshow(frame)
        plt.axis('off')
        plt.show()
    
    if done or truncated:
        print("Episode ended")
        break

# %% [markdown]
# ## 4. Funciones auxiliares de validación y visualización
#
# Definimos tres funciones reutilizables para validar cualquier algoritmo entrenado (Monte Carlo, Q-Learning, SARSA, etc.):
# 1. `evaluar_episodio`: Ejecuta un episodio siguiendo la política *greedy* ($\arg\max_a Q(s,a)$) y renderiza el estado final.
# 2. `graficar_entrenamiento`: Dibuja las curvas de recompensa total y pasos por episodio junto con su media móvil.
# 3. `mostrar_politica`: Imprime la cuadrícula $4 \times 12$ con la acción óptima aprendida en cada celda.
#

# %%
def evaluar_episodio(env, Q, seed=SEED, max_steps=1000, titulo_algoritmo=""):
    """Reproduce un episodio greedy con la política aprendida y renderiza el estado final."""
    state, _ = env.reset(seed=seed)
    done, truncated = False, False
    steps = 0
    last_ep_reward = 0.0
    last_action = None

    action_names = {0: "UP", 1: "RIGHT", 2: "DOWN", 3: "LEFT"}

    while not (done or truncated) and steps < max_steps:
        action = int(np.argmax(Q[state]))
        next_state, reward, done, truncated, _ = env.step(action)
        last_ep_reward += float(reward)
        last_action = action
        steps += 1
        state = next_state

    # Renderizar solo el estado final del episodio
    frame = env.render()
    if isinstance(frame, np.ndarray):
        plt.figure(figsize=(6, 3))
        plt.imshow(frame)
        plt.axis("off")
        prefijo = f"{titulo_algoritmo} | " if titulo_algoritmo else ""
        plt.title(
            f"{prefijo}Final | Paso {steps} | Estado {state} | Última acción: {action_names.get(last_action, last_action)} "
            f"| Recompensa total: {last_ep_reward:.1f}"
        )
        plt.show()

    print(f"Episodio finalizado en {steps} pasos | Recompensa total: {last_ep_reward:.1f}")
    return steps, last_ep_reward


# %%
def graficar_entrenamiento(graph_rewards, graph_lengths, window=50, titulo_algoritmo=""):
    """Grafica la evolución de recompensas totales y longitud de episodios con media móvil."""
    moving_reward = np.convolve(graph_rewards, np.ones(window) / window, mode="valid")
    moving_steps = np.convolve(graph_lengths, np.ones(window) / window, mode="valid")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    if titulo_algoritmo:
        fig.suptitle(f"Curvas de aprendizaje - {titulo_algoritmo}", fontsize=13, fontweight="bold")

    axes[0].plot(graph_rewards, alpha=0.3, label="Episodio")
    axes[0].plot(
        range(window - 1, len(graph_rewards)),
        moving_reward,
        linewidth=2,
        label=f"Media móvil ({window})",
    )
    axes[0].set_title("Recompensa total por episodio")
    axes[0].set_xlabel("Episodio")
    axes[0].set_ylabel("Recompensa")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(graph_lengths, alpha=0.3, color="tab:orange", label="Episodio")
    axes[1].plot(
        range(window - 1, len(graph_lengths)),
        moving_steps,
        linewidth=2,
        color="tab:red",
        label=f"Media móvil ({window})",
    )
    axes[1].set_title("Longitud del recorrido (pasos)")
    axes[1].set_xlabel("Episodio")
    axes[1].set_ylabel("Pasos")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    print(
        f"Últimos {window} ep. -> Recompensa media: {np.mean(graph_rewards[-window:]):.2f} | "
        f"Pasos medios: {np.mean(graph_lengths[-window:]):.1f}"
    )


# %%
def mostrar_politica(Q, rows=4, cols=12, titulo_algoritmo=""):
    """Muestra en consola la cuadrícula 4x12 con la acción óptima aprendida por estado."""
    cliff_states = set(range(37, 47))
    goal_state = 47

    action_arrows = {
        0: "↑",
        1: "→",
        2: "↓",
        3: "←",
    }

    encabezado = f"Política final ({rows}x{cols}) - {titulo_algoritmo}:" if titulo_algoritmo else f"Política final ({rows}x{cols}):"
    print(encabezado)
    for r in range(rows):
        row_symbols = []
        for c in range(cols):
            s = r * cols + c
            if s == goal_state:
                row_symbols.append("G")
            elif s in cliff_states:
                row_symbols.append("X")
            elif s not in Q:
                row_symbols.append("·")
            else:
                best_a = int(np.argmax(Q[s]))
                row_symbols.append(action_arrows[best_a])
        print("  ".join(f"{cell:^2}" for cell in row_symbols))


# %% [markdown]
# ### 4.1 Modelo del entorno y política óptima de referencia
#
# `env.unwrapped.P` contiene el modelo completo del entorno. **Ningún agente lo usa para aprender**; aquí sirve para tres cosas:
#
# 1. **Simular rápido.** Se leen de él las mismas transiciones que ejecuta Gymnasium, sin el coste de `env.step`. Así se pueden repetir los experimentos con muchas semillas.
# 2. **Calcular la $V^*$ óptima** con *value iteration*, para medir el error de lo aprendido.
# 3. **Evaluar sin ruido.** El valor esperado de una política fija se calcula de forma exacta con la matriz de transición, en lugar de estimarlo con unos pocos episodios.

# %%
N_S, N_A = 48, 4
INICIO, META = 36, 47
VALIDOS = list(range(37))          # estados no terminales en los que puede estar el agente

# Modelo del entorno como tablas: TRANS[s][a] = [(s', r, terminal) x 3], equiprobables
TRANS = [[[(int(s2), float(r), bool(fin)) for _, s2, r, fin in env.unwrapped.P[s][a]]
          for a in range(N_A)] for s in range(N_S)]

P_sas = np.zeros((N_S, N_A, N_S))  # P(s'|s,a)
R_sa = np.zeros((N_S, N_A))        # E[r|s,a]
C_sa = np.zeros((N_S, N_A))        # P(caer|s,a)
for s in range(N_S):
    for a in range(N_A):
        if s == META:
            P_sas[s, a, s] = 1.0   # la meta es absorbente y sin coste
            continue
        for s2, r, fin in TRANS[s][a]:
            P_sas[s, a, s2] += 1 / 3
            R_sa[s, a] += r / 3
            C_sa[s, a] += (r == -100) / 3


def value_iteration(gamma, tol=1e-10):
    V = np.zeros(N_S)
    while True:
        Q = R_sa + gamma * P_sas @ V
        V_new = Q.max(axis=1)
        if np.abs(V_new - V).max() < tol:
            return V_new, Q
        V = V_new


def evaluar_exacto(politica, horizonte=2000):
    """Valor esperado EXACTO desde la salida de una política determinista en `horizonte` pasos.
    Devuelve (recompensa, P(éxito), caídas, pasos)."""
    idx = np.arange(N_S)
    M = P_sas[idx, politica]
    c = np.stack([R_sa[idx, politica], C_sa[idx, politica], (idx != META) * 1.0], axis=1)
    acum, dist = np.zeros(3), np.eye(N_S)[INICIO]
    n = horizonte                  # duplicación: coste de 2^k pasos a partir del de 2^(k-1)
    while n:
        if n & 1:
            acum += dist @ c
            dist = dist @ M
        c = c + M @ c
        M = M @ M
        n >>= 1
    return acum[0], dist[META], acum[1], acum[2]

# %% [markdown]
# Comprobamos que el modelo coincide con el entorno real midiendo las frecuencias de transición con `env.step`, y calculamos la política óptima.

# %%
env_test = gym.make("CliffWalking-v1", is_slippery=True)
env_test.reset(seed=SEED)
N_MUESTRAS, desv = 2000, 0.0
for s in VALIDOS:
    for a in range(N_A):
        cuenta = np.zeros(N_S)
        for _ in range(N_MUESTRAS):
            env_test.unwrapped.s = s
            s1, *_ = env_test.step(a)
            cuenta[s1] += 1
            if s1 == META:
                env_test.reset()
        desv = max(desv, np.abs(cuenta / N_MUESTRAS - P_sas[s, a]).max())
print(f"Máxima diferencia |frecuencia medida - modelo| en {len(VALIDOS) * N_A} pares (s,a): {desv:.3f} "
      f"(error típico de muestreo: {np.sqrt(2 / 9 / N_MUESTRAS):.3f})")

V_OPT, Q_OPT = value_iteration(0.99)
PI_OPT = Q_OPT.argmax(axis=1)
J_OPT, exito_opt, caidas_opt, pasos_opt = evaluar_exacto(PI_OPT)
print(f"Política óptima: recompensa esperada {J_OPT:.2f} | éxito {100 * exito_opt:.1f} % | "
      f"caídas por episodio {caidas_opt:.4f} | pasos {pasos_opt:.1f}")
mostrar_politica({s: Q_OPT[s] for s in VALIDOS}, titulo_algoritmo="Óptima (value iteration, γ = 0.99)")

# %% [markdown]
# **El entorno.** Hay 48 estados (cuadrícula 4×12) y 4 acciones. Cada paso cuesta −1. Caer al acantilado cuesta −100 y devuelve a la salida, pero **no termina el episodio**: el único estado terminal es la meta (47).
#
# **El deslizamiento.** La acción elegida solo se ejecuta con probabilidad 1/3. Con 1/3 cada una, el agente se mueve en una de las dos direcciones perpendiculares. Nunca se mueve en sentido contrario al elegido.
#
# **La política óptima aprovecha esa regla:**
#
# - **En la fila 2, pegada al acantilado, elige ↑.** Los únicos movimientos posibles son ↑, ← y →, así que no puede caer. Avanza gracias a los resbalones laterales.
# - **En la salida elige ←.** Ir hacia arriba podría resbalar a la derecha, al acantilado. Con ← solo puede moverse a ←, ↑ o ↓, y acaba subiendo por un resbalón.
#
# Con esta política el agente **no cae nunca** y necesita 64.7 pasos de media, por lo que su recompensa esperada es **−64.7**. Es la referencia para todo lo que sigue. Además, con esta misma política la recompensa de un episodio varía unos ±25 solo por azar. Por eso los episodios sueltos con los que se evalúa en la sección 5 no sirven para ordenar los algoritmos.

# %% [markdown]
# ### 4.2 Políticas de selección de acción
#
# Se comparan las tres políticas vistas en teoría:
#
# - **Greedy:** siempre $\arg\max_a Q(s,a)$. Solo explota.
# - **$\varepsilon$-greedy:** con probabilidad $\varepsilon$ elige una acción al azar, y si no, la mejor. Explora sin distinguir entre una acción mediocre y una desastrosa.
# - **Softmax:** elige según el valor de cada acción, con temperatura $\tau$. Con $\tau$ grande es casi aleatoria y con $\tau$ pequeña es casi greedy:
#
# $$\pi(a\mid s) = \frac{e^{Q(s,a)/\tau}}{\sum_b e^{Q(s,b)/\tau}}$$
#
# Tanto $\varepsilon$ como $\tau$ decaen tras cada episodio: $p \leftarrow \max(p_{min},\ \delta\, p)$.

# %%
def elegir_accion(q, politica, p, rng):
    """q: lista con los 4 valores Q(s,·); p: epsilon o tau según la política."""
    if politica == "softmax":
        m = max(q)
        w = [math.exp((x - m) / p) for x in q]     # restar el máximo evita desbordamientos
        u, ac = rng.random() * sum(w), 0.0
        for a, x in enumerate(w):
            ac += x
            if u < ac:
                return a
        return N_A - 1
    if politica == "egreedy" and rng.random() < p:
        return int(rng.random() * N_A)
    return q.index(max(q))                         # greedy (empates: primera acción)

# %% [markdown]
# # 5. Algoritmos de RL

# %%
# Parámetros de entrenamiento

epsilon_ini = 0.5    # Empieza explorando más
delta = 0.9999       # Decaimiento de epsilon tras cada episodio (delta in (0, 1])
epsilon_min = 0.01

alpha = 0.05         # Tasa de aprendizaje
gamma = 0.99

max_steps = 2000
n_episodes = 50000

# %%
# --- Configuración de los experimentos (secciones 5.4 a 12) ---
RAPIDO = os.environ.get("CLIFF_RAPIDO") == "1"   # True: prueba corta para comprobar que todo funciona
N_SEMILLAS = 2 if RAPIDO else 8
N_PROCESOS = max(1, min(12, (os.cpu_count() or 2) - 2))


def esc(n):
    """Reduce el número de episodios en modo rápido."""
    return n // 10 if RAPIDO else n


# Un color fijo por algoritmo y por política en todas las gráficas
COLOR = {"Monte Carlo": "#2a78d6", "SARSA": "#eb6834", "Q-Learning": "#1baf7a", "DQN": "#4a3aa7"}
COLOR_POL = {"greedy": "#2a78d6", "egreedy": "#eb6834", "softmax": "#1baf7a"}
NOMBRE_POL = {"greedy": "greedy", "egreedy": "ε-greedy", "softmax": "softmax"}
ALGORITMOS, POLITICAS = list(COLOR), list(COLOR_POL)
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.alpha": 0.25, "legend.frameon": False})

# %% [markdown]
# ## 5.1 Algoritmo Monte Carlo
#
# Monte Carlo es un método **sin modelo** que estima $Q(s,a)$ a partir de episodios completos. El agente genera un episodio entero con la política $\varepsilon$-greedy y después lo recorre hacia atrás. Así calcula la ganancia descontada de cada paso:
#
# $$G_t = r_{t+1} + \gamma\, G_{t+1}$$
#
# Se usa la variante de **todas las visitas** (*every-visit*). En cada par $(s,a)$ visitado se promedian las ganancias obtenidas dentro del episodio. Luego, $Q$ se actualiza de forma incremental con la tasa de aprendizaje $\alpha$:
#
# $$Q(s_t,a_t) \leftarrow Q(s_t,a_t) + \alpha\left[\bar{G}(s_t,a_t) - Q(s_t,a_t)\right]$$
#
# En teoría, $Q(s,a)$ es la media de todos los retornos guardados. Aquí se usa $\alpha$ constante, que da más peso a los episodios recientes: los retornos antiguos proceden de políticas peores. A cambio, el ruido de cada episodio no se llega a promediar del todo.
#
# A diferencia de SARSA y Q-Learning, Monte Carlo no aplica *bootstrapping*: no usa estimaciones de otros estados, sino el retorno real. Su estimación no tiene sesgo, pero sí **mucha varianza**, sobre todo en un entorno resbaladizo y con episodios largos. Cada caída al acantilado (−100) altera mucho el retorno de todos los pasos anteriores. Además, solo aprende cuando acaba el episodio. Por eso se espera que converja más despacio y de forma menos estable que los métodos de diferencias temporales.

# %%
n_actions = env.action_space.n  # type: ignore
Q_mc = defaultdict(lambda: np.zeros(n_actions, dtype=np.float64))

rewards_mc = []
lengths_mc = []

epsilon = epsilon_ini   # reiniciar epsilon para este algoritmo

t0 = time.time()

for ep in range(n_episodes):
    episode = []
    state_t, _ = env.reset(seed=SEED + ep)
    done, truncated = False, False
    steps = 0
    graph_total_reward = 0.0

    # 1. Generar s0, a0, r1, s1, a1, ..., rT, sT
    while not (done or truncated) and steps < max_steps:
        if np.random.rand() < epsilon:
            action_t = env.action_space.sample()  # Random policy
        else:
            action_t = int(np.argmax(Q_mc[state_t]))   # Greedy policy
            
        state_t1, reward_t1, done, truncated, _ = env.step(action_t)
        episode.append((state_t, action_t, float(reward_t1)))
        state_t = state_t1
        steps += 1
        graph_total_reward += float(reward_t1)

    rewards_mc.append(graph_total_reward)
    lengths_mc.append(steps)

    # 2. Recorrer el episodio en dirección inversa
    G = 0.0
    tuplas = []                      # (s_t, a_t, G_t) de TODAS las visitas
    for t in range(len(episode) - 1, -1, -1):
        s_t, a_t, r_t1 = episode[t]
        # Acumular la ganancia descontada
        G = gamma * G + r_t1
        # Almacenar la tupla (s_t, a_t, G_t)
        tuplas.append((s_t, a_t, G))

    # Promediar las ganancias almacenadas para cada (s_t, a_t)
    suma_G = defaultdict(float)
    n_visitas = defaultdict(int)
    for s_t, a_t, G_t in tuplas:
        suma_G[(s_t, a_t)] += G_t
        n_visitas[(s_t, a_t)] += 1

    # Actualizar Q(s,a) <- Q(s,a) + alpha * (G_medio - Q(s,a)), una vez por par
    for (s_t, a_t), suma in suma_G.items():
        G_medio = suma / n_visitas[(s_t, a_t)]
        Q_mc[s_t][a_t] += alpha * (G_medio - Q_mc[s_t][a_t])

    if (ep + 1) % 1000 == 0:
        print(f"Episodio {ep + 1}/{n_episodes} | "
            f"Recompensa media: {np.mean(rewards_mc[-1000:]):.3f} | "
            f"Longitud media: {np.mean(lengths_mc[-1000:]):.1f} | "
            f"Epsilon: {epsilon:.4f} | "
            f"Tiempo: {time.time() - t0:.1f}s")

    epsilon = max(epsilon_min, epsilon * delta)

# %%
# Llamada a las funciones de validación para Monte Carlo
evaluar_episodio(env, Q_mc, seed=SEED + n_episodes - 1, max_steps=max_steps, titulo_algoritmo="Monte Carlo")
graficar_entrenamiento(rewards_mc, lengths_mc, window=50, titulo_algoritmo="Monte Carlo")
mostrar_politica(Q_mc, titulo_algoritmo="Monte Carlo")


# %% [markdown]
# **Observaciones.** La recompensa media pasa de −77 (episodios 44 001 a 45 000) a −1448 (45 001 a 46 000), con ε ya en el mínimo. La política final no ha convergido: hay flechas sin sentido en las filas 0 y 1. La causa se estudia en la sección 11.

# %% [markdown]
# ## 5.2 Algoritmo SARSA
#
# SARSA (*State-Action-Reward-State-Action*) es un método de diferencias temporales **on-policy**: actualiza $Q(s,a)$ tras cada transición usando la acción $a_{t+1}$ que realmente elige la política $\varepsilon$-greedy en el siguiente estado:
#
# $$Q(s_t,a_t) \leftarrow Q(s_t,a_t) + \alpha\left[r_{t+1} + \gamma\, Q(s_{t+1},a_{t+1}) - Q(s_t,a_t)\right]$$
#
# Como la acción $a_{t+1}$ se necesita para la actualización, se elige un paso antes de ejecutarla; por eso la primera acción del episodio se elige justo después de reiniciar el entorno. Al incluir en su estimación el riesgo de las acciones exploratorias, SARSA tiende a aprender un camino más conservador, alejado del acantilado.

# %%
n_actions = env.action_space.n  # type: ignore
Q_sarsa = defaultdict(lambda: np.zeros(n_actions, dtype=np.float64))

rewards_sarsa = []
lengths_sarsa = []

epsilon = epsilon_ini   # reiniciar epsilon para este algoritmo
t0 = time.time()

for ep in range(n_episodes):
    state_t, _ = env.reset(seed=SEED + ep)
    # Elegir a_t <- pi_Q(s_t)
    if np.random.rand() < epsilon:
        action_t = env.action_space.sample()      # Random policy
    else:
        action_t = int(np.argmax(Q_sarsa[state_t])) # Greedy policy
    done, truncated = False, False
    steps = 0
    total_reward = 0.0

    while not (done or truncated) and steps < max_steps:
        # 1. Ejecutar a_t y observar r_{t+1}, s_{t+1}
        state_t1, reward_t1, done, truncated, _ = env.step(action_t)

        # 2. Elegir a_{t+1} con la MISMA política (on-policy)
        if np.random.rand() < epsilon:
            action_t1 = env.action_space.sample()         # Random policy
        else:
            action_t1 = int(np.argmax(Q_sarsa[state_t1])) # Greedy policy

        # 3. Actualizar Q(s_t, a_t) con Q(s_{t+1}, a_{t+1})
        Q_sarsa[state_t][action_t] += alpha * (float(reward_t1) + gamma*Q_sarsa[state_t1][action_t1] - Q_sarsa[state_t][action_t])

        # 4. s_t <- s_{t+1}, a_t <- a_{t+1}
        state_t, action_t = state_t1, action_t1
        steps += 1
        total_reward += float(reward_t1)

    rewards_sarsa.append(total_reward)
    lengths_sarsa.append(steps)

    if (ep + 1) % 1000 == 0:
        print(f"Episodio {ep + 1}/{n_episodes} | "
              f"Recompensa media: {np.mean(rewards_sarsa[-1000:]):.3f} | "
              f"Longitud media: {np.mean(lengths_sarsa[-1000:]):.1f} | "
              f"Epsilon: {epsilon:.4f} | "
              f"Tiempo: {time.time() - t0:.1f}s")

    epsilon = max(epsilon_min, epsilon * delta)

# %%
# Llamada a las funciones de validación para SARSA
evaluar_episodio(env, Q_sarsa, seed=SEED + n_episodes - 1, max_steps=max_steps, titulo_algoritmo="SARSA")
graficar_entrenamiento(rewards_sarsa, lengths_sarsa, window=50, titulo_algoritmo="SARSA")
mostrar_politica(Q_sarsa, titulo_algoritmo="SARSA")

# %% [markdown]
# ## 5.3 Algoritmo Q-Learning
#
# Q-Learning es un método de diferencias temporales **off-policy**: el agente actúa con la política $\varepsilon$-greedy (política de comportamiento), pero actualiza $Q(s,a)$ suponiendo que en el siguiente estado tomará siempre la mejor acción (política de actualización greedy):
#
# $$Q(s_t,a_t) \leftarrow Q(s_t,a_t) + \alpha\left[r_{t+1} + \gamma\, \max_a Q(s_{t+1},a) - Q(s_t,a_t)\right]$$
#
# Al no tener en cuenta las acciones exploratorias en la actualización, Q-Learning estima directamente la política óptima, aunque mientras explora se comporte de otra forma.
#
# En el CliffWalking clásico (sin deslizamiento) esto lo lleva a caminar pegado al borde, mientras que SARSA da un rodeo. **Aquí la diferencia es más sutil.** Las dos políticas impresas eligen ↑ en casi toda la fila 2 y ← en la salida, porque son las acciones que hacen imposible caer. Se distinguen en la **fila 1**: Q-Learning avanza casi siempre con → y SARSA prefiere ↑, es decir, alejarse todavía más del acantilado. La sección 7 mide cuánto cuesta esa prudencia.

# %%
n_actions = env.action_space.n  # type: ignore
Q_ql = defaultdict(lambda: np.zeros(n_actions, dtype=np.float64))

rewards_ql = []
lengths_ql = []

epsilon = epsilon_ini   # reiniciar epsilon para este algoritmo
t0 = time.time()

for ep in range(n_episodes):
    state_t, _ = env.reset(seed=SEED + ep)
    done, truncated = False, False
    steps = 0
    total_reward = 0.0

    while not (done or truncated) and steps < max_steps:
        # 1. Elegir a_t con la política de comportamiento (epsilon-greedy)
        if np.random.rand() < epsilon:
            action_t = env.action_space.sample()   # Random policy
        else:
            action_t = int(np.argmax(Q_ql[state_t])) # Greedy policy

        # 2. Ejecutar a_t y observar r_{t+1}, s_{t+1}
        state_t1, reward_t1, done, truncated, _ = env.step(action_t)

        # 3. Actualizar Q(s_t, a_t) con max_a Q(s_{t+1}, a) (off-policy)
        Q_ql[state_t][action_t] += alpha * (float(reward_t1) + gamma*np.max(Q_ql[state_t1]) - Q_ql[state_t][action_t])

        # 4. s_t <- s_{t+1}
        state_t = state_t1
        steps += 1
        total_reward += float(reward_t1)

    rewards_ql.append(total_reward)
    lengths_ql.append(steps)

    if (ep + 1) % 1000 == 0:
        print(f"Episodio {ep + 1}/{n_episodes} | "
              f"Recompensa media: {np.mean(rewards_ql[-1000:]):.3f} | "
              f"Longitud media: {np.mean(lengths_ql[-1000:]):.1f} | "
              f"Epsilon: {epsilon:.4f} | "
              f"Tiempo: {time.time() - t0:.1f}s")

    epsilon = max(epsilon_min, epsilon * delta)

# %%
# Llamada a las funciones de validación para Q-Learning
evaluar_episodio(env, Q_ql, seed=SEED + n_episodes - 1, max_steps=max_steps, titulo_algoritmo="Q-Learning")
graficar_entrenamiento(rewards_ql, lengths_ql, window=50, titulo_algoritmo="Q-Learning")
mostrar_politica(Q_ql, titulo_algoritmo="Q-Learning")

# %% [markdown]
# ## 5.4 Algoritmo Deep Q-Learning (DQN)
#
# DQN [Mnih et al., 2015] extiende Q-Learning sustituyendo la tabla por una **red neuronal** $Q(s,a;\theta)$. Sigue el esquema de teoría, con tres piezas:
#
# - **Q-Network ("estudiante")**, con pesos $\theta$. Recibe el estado y predice los cuatro valores Q. Con ella se elige la acción ($\varepsilon$-greedy, softmax...) y es la que se entrena.
# - **Experience Replay ("la voz de la experiencia")**. Guarda las transiciones $(s_t, a_t, r_{t+1}, s_{t+1})$. Se entrena con *mini-batches* aleatorios, lo que rompe la correlación entre muestras consecutivas.
# - **Target Q-Network ("profesor")**, con pesos $\theta^-$. Es una copia de la red principal que solo se actualiza cada $N$ pasos. Calcula el objetivo:
#
# $$y = r_{t+1} + \gamma \max_{a} Q(s_{t+1}, a;\, \theta^-) \qquad (y = r_{t+1} \text{ si } s_{t+1} \text{ es terminal})$$
#
# La red minimiza el error cuadrático medio con *backpropagation*:
#
# $$\mathcal{L}(\theta) = \mathbb{E}\left[\left(y - Q(s_t,a_t;\theta)\right)^2\right]$$
#
# **Flujo en cada iteración:** (1) *muestreo*: actuar y guardar la experiencia; (2) *entrenamiento*: extraer un mini-batch, calcular $y$ con la red objetivo y actualizar $\theta$; (3) cada $N$ pasos, $\theta^- \leftarrow \theta$.
#
# **Decisiones de implementación:**
#
# - La red está escrita en NumPy, con la retropropagación explícita y el optimizador Adam. Es muy pequeña (48 entradas → 64 ReLU → 4 salidas), así que no necesita GPU ni otra librería.
# - El estado entra en *one-hot*. Es un índice sin significado numérico: el 36 no es "el triple" que el 12.
# - Las recompensas se escalan por 0.01 dentro de la red para que los objetivos queden cerca de [−1, 0]. Al leer Q se deshace la escala, por lo que el problema es el mismo.
# - Se entrena una vez cada 4 pasos del entorno, como en el artículo original.
# - Cortar un episodio por `max_steps` no se trata como estado terminal: solo lo es la meta.

# %%
class RedQ:
    """Perceptrón multicapa con ReLU y salida lineal, entrenado con MSE y Adam."""

    def __init__(self, capas, lr, rng):
        self.W = [(rng.standard_normal((i, o)) * np.sqrt(2 / i)).astype(np.float32)
                  for i, o in zip(capas[:-1], capas[1:])]
        self.W[-1] *= 0.1                           # Q inicial cercana a 0
        self.b = [np.zeros(o, np.float32) for o in capas[1:]]
        self.lr, self.t = lr, 0
        self.m = [np.zeros_like(x) for x in self.W + self.b]
        self.v = [np.zeros_like(x) for x in self.W + self.b]

    def predecir(self, X):
        for W, b in zip(self.W[:-1], self.b[:-1]):
            X = np.maximum(X @ W + b, 0)
        return X @ self.W[-1] + self.b[-1]

    def gradientes(self, X, acciones, y):
        """Pérdida L = media[(y - Q(s,a;θ))²] y su gradiente por retropropagación."""
        acts = [X]
        for W, b in zip(self.W[:-1], self.b[:-1]):
            acts.append(np.maximum(acts[-1] @ W + b, 0))
        q = acts[-1] @ self.W[-1] + self.b[-1]
        n, fila = len(X), np.arange(len(X))
        err = q[fila, acciones] - y
        d = np.zeros_like(q)
        d[fila, acciones] = 2 * err / n             # solo la acción ejecutada recibe gradiente
        gW, gb = [], []
        for l in range(len(self.W) - 1, -1, -1):
            gW.insert(0, acts[l].T @ d)
            gb.insert(0, d.sum(axis=0))
            if l:
                d = (d @ self.W[l].T) * (acts[l] > 0)
        return float(np.mean(err ** 2)), gW + gb

    def paso_adam(self, grads, clip=10.0):
        norma = np.sqrt(sum(float((g * g).sum()) for g in grads))
        esc = min(1.0, clip / (norma + 1e-8))
        self.t += 1
        lr = self.lr * np.sqrt(1 - 0.999 ** self.t) / (1 - 0.9 ** self.t)
        for x, g, m, v in zip(self.W + self.b, grads, self.m, self.v):
            g = g * esc
            m += 0.1 * (g - m)
            v += 0.001 * (g * g - v)
            x -= lr * m / (np.sqrt(v) + 1e-8)

    def copiar_de(self, otra):
        self.W = [w.copy() for w in otra.W]
        self.b = [b.copy() for b in otra.b]

# %% [markdown]
# **Comprobación del gradiente.** Comparamos la retropropagación con diferencias finitas. Un error muy pequeño confirma que está bien implementada.

# %%
rng_g = np.random.default_rng(0)
red_g = RedQ([N_S, 16, N_A], 1e-3, rng_g)
red_g.W, red_g.b = [w.astype(float) for w in red_g.W], [b + 0.01 for b in (b.astype(float) for b in red_g.b)]
X_g, a_g, y_g = np.eye(N_S)[rng_g.integers(0, N_S, 32)], rng_g.integers(0, N_A, 32), rng_g.normal(size=32)
_, grads = red_g.gradientes(X_g, a_g, y_g)
error_max, h = 0.0, 1e-6
for x, g in zip(red_g.W + red_g.b, grads):
    for _ in range(50):
        i = tuple(rng_g.integers(0, d) for d in x.shape)
        x0 = x[i]
        x[i] = x0 + h
        L1 = red_g.gradientes(X_g, a_g, y_g)[0]
        x[i] = x0 - h
        L2 = red_g.gradientes(X_g, a_g, y_g)[0]
        x[i] = x0
        error_max = max(error_max, abs((L1 - L2) / (2 * h) - g[i]))
print(f"Error máximo entre retropropagación y diferencias finitas: {error_max:.1e}")
assert error_max < 1e-6

# %% [markdown]
# Las funciones `nuevo_registro`, `medir` y `empaquetar` guardan las métricas de cada entrenamiento. Las comparten la DQN y los algoritmos tabulares de la sección 6.

# %%
def nuevo_registro(n_ep):
    return {k: np.zeros(n_ep) for k in ("recompensa", "pasos", "caidas", "exito", "param", "dQ", "V0")}


def medir(Q, Vopt, ep):
    J, exito, caidas, pasos = evaluar_exacto(Q.argmax(axis=1))
    V = Q.max(axis=1)[VALIDOS]
    return ep, J, exito, caidas, pasos, np.abs(V - Vopt).mean()


def empaquetar(Q, reg, visitas, evals, t):
    claves = ("ep", "J", "exito", "caidas", "pasos", "errV")
    return {"Q": Q, "reg": reg, "visitas": visitas, "tiempo": t,
            "eval": dict(zip(claves, np.array(evals).T))}

# %%
ONE_HOT = np.eye(N_S, dtype=np.float32)
COORD = np.array([[f / 3, c / 11] for f in range(4) for c in range(12)], np.float32)


def entrenar_dqn(politica="egreedy", lr=1e-3, gamma=0.99, p_ini=0.5, delta=0.999, p_min=0.01, n_ep=3000,
                 seed=0, max_steps=2000, cada=100, ocultas=(64,), batch=64, buffer=20000, calentar=1000,
                 N_target=500, entrenar_cada=4, escala=0.01, entrada="onehot", replay=True, target=True):
    rng, nprng = random.Random(seed), np.random.default_rng(seed)
    PHI = ONE_HOT if entrada == "onehot" else COORD
    # --- Inicialización: Q-Network θ, Target Q-Network θ⁻ = θ y memoria vacía
    red = RedQ([PHI.shape[1], *ocultas, N_A], lr, nprng)
    red_t = RedQ([PHI.shape[1], *ocultas, N_A], lr, nprng)
    red_t.copiar_de(red)
    if not replay:
        buffer = calentar = batch = 1               # ablación: solo la última transición
    S, A, R = np.zeros(buffer, int), np.zeros(buffer, int), np.zeros(buffer, np.float32)
    S1, FIN = np.zeros(buffer, int), np.zeros(buffer, np.float32)
    reg, p, visitas = nuevo_registro(n_ep), p_ini, np.zeros(N_S)
    reg["perdida"] = np.zeros(n_ep)
    Vopt = value_iteration(gamma)[0][VALIDOS]
    evals, t_total, n_mem, paso = [], 0.0, 0, 0
    Q_prev = red.predecir(PHI) / escala

    for ep in range(n_ep):
        t0 = time.perf_counter()
        s, fin, pasos, total, caidas, perd, n_perd = INICIO, False, 0, 0.0, 0, 0.0, 0
        while not fin and pasos < max_steps:
            # --- Muestreo: actuar según la Q-Network y guardar (s, a, r, s')
            visitas[s] += 1
            q = (red.predecir(PHI[s]) / escala).tolist()
            a = elegir_accion(q, politica, p, rng)
            s1, r, fin = TRANS[s][a][int(rng.random() * 3)]
            i = n_mem % buffer
            S[i], A[i], R[i], S1[i], FIN[i] = s, a, r * escala, s1, fin
            n_mem += 1
            paso += 1
            # --- Entrenamiento: mini-batch aleatorio y descenso por gradiente
            if n_mem >= calentar and paso % entrenar_cada == 0:
                idx = nprng.integers(0, min(n_mem, buffer), batch)
                q1 = (red_t if target else red).predecir(PHI[S1[idx]]).max(axis=1)
                y = R[idx] + gamma * (1 - FIN[idx]) * q1
                L, g = red.gradientes(PHI[S[idx]], A[idx], y)
                red.paso_adam(g)
                perd += L
                n_perd += 1
            if target and paso % N_target == 0:     # cada N pasos: θ⁻ <- θ
                red_t.copiar_de(red)
            s = s1
            pasos += 1
            total += r
            caidas += r == -100
        t_total += time.perf_counter() - t0
        Q = red.predecir(PHI) / escala
        dq = np.abs(Q - Q_prev)[VALIDOS].mean()
        Q_prev = Q
        for k, v in zip(reg, (total, pasos, caidas, fin, p, dq, Q[INICIO].max(), perd / max(n_perd, 1))):
            reg[k][ep] = v
        if (ep + 1) % cada == 0:
            evals.append(medir(Q.astype(float), Vopt, ep + 1))
        p = max(p_min, p * delta)
    return empaquetar(Q.astype(float), reg, visitas, evals, t_total)

# %%
r_dqn = entrenar_dqn("egreedy", n_ep=esc(3000), delta=0.998, seed=SEED, cada=50)
print(f"Entrenada en {r_dqn['tiempo']:.1f} s y {int(r_dqn['reg']['pasos'].sum())} pasos")

# Mismas funciones de validación que en los otros algoritmos
Q_dqn = {s: r_dqn["Q"][s] for s in range(N_S)}
evaluar_episodio(env, Q_dqn, seed=SEED, max_steps=max_steps, titulo_algoritmo="DQN")
graficar_entrenamiento(r_dqn["reg"]["recompensa"], r_dqn["reg"]["pasos"], window=50, titulo_algoritmo="DQN")
mostrar_politica({s: Q_dqn[s] for s in VALIDOS}, titulo_algoritmo="DQN")

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
ax[0].plot(r_dqn["reg"]["perdida"], color=COLOR["DQN"], lw=1)
ax[0].set(title="Pérdida MSE media por episodio", xlabel="Episodio", ylabel="Pérdida (recompensa × 0.01)", yscale="log")
ax[1].plot(r_dqn["eval"]["ep"], r_dqn["eval"]["errV"], color=COLOR["DQN"], lw=2)
ax[1].set(title="Error medio |V aprendida − V óptima|", xlabel="Episodio", ylabel="Error", ylim=(0, None))
plt.tight_layout(); plt.show()

# %% [markdown]
# La DQN aprende la estructura correcta: ↑ en la fila 2, ← en la salida y → en las filas superiores. El error de V baja de más de 14 a alrededor de 1. La pérdida no llega a cero, y es normal: el entorno es aleatorio, así que desde el mismo $(s,a)$ el objetivo $y$ cambia de una vez a otra.

# %% [markdown]
# # 6. Metodología experimental
#
# Las secciones 5.1 a 5.3 entrenan cada algoritmo una sola vez. Eso no basta para decir cuál es mejor: el entorno es aleatorio y el orden cambia según la semilla y la ventana que se mire. A partir de aquí:
#
# - **Mismo código para todos.** `entrenar_tabular` reúne las actualizaciones de Monte Carlo, SARSA y Q-Learning de la sección 5, y permite cambiar la política. La DQN usa `entrenar_dqn`.
# - **8 semillas por configuración.** Las curvas muestran la media (o la mediana, si se indica) y una banda entre semillas.
# - **Evaluación separada del entrenamiento.** Cada 100 episodios se congela Q y se calcula la recompensa esperada exacta de su política greedy. No influye ni el ruido de la exploración ni la suerte de un episodio.
# - **Evaluación final simulada.** Se ejecutan además 500 episodios greedy por semilla.
#
# | Métrica | Definición |
# |---|---|
# | Éxito | % de episodios que llegan a la meta antes de `max_steps` = 2000 |
# | Episodio de convergencia | Primer episodio desde el que la política greedy se mantiene **a menos de un 10 % del óptimo** durante 5 evaluaciones seguidas |
# | Estabilidad | Desviación típica de la recompensa de evaluación en el último 20 % del entrenamiento |
# | Caídas | Pasos con recompensa −100 (vuelta a la salida). **No es un estado terminal** |
# | Truncado | Episodio cortado por `max_steps` sin llegar a la meta, que es el **único estado terminal** |
# | Error de V | Media en los 37 estados de \|max Q(s,·) − V*(s)\| |

# %%
def entrenar_tabular(algoritmo, politica="egreedy", alpha=0.05, gamma=0.99, p_ini=0.5, delta=0.9999,
                     p_min=0.01, n_ep=10000, seed=0, max_steps=2000, cada=250, visita="todas", r_caida=-100.0,
                     delta_alpha=1.0, alpha_min=0.0):
    rng = random.Random(seed)
    Q = [[0.0] * N_A for _ in range(N_S)]
    reg, p = nuevo_registro(n_ep), p_ini
    visitas = np.zeros(N_S)
    Vopt = value_iteration(gamma)[0][VALIDOS]
    evals, t_total = [], 0.0

    for ep in range(n_ep):
        t0 = time.perf_counter()
        s, fin, pasos, total, caidas, dq = INICIO, False, 0, 0.0, 0, 0.0
        a = elegir_accion(Q[s], politica, p, rng)
        trayectoria, vis = [], [0] * N_S
        while not fin and pasos < max_steps:
            vis[s] += 1
            s1, r, fin = TRANS[s][a][int(rng.random() * 3)]
            r_ent = r_caida if r == -100 else r    # recompensa con la que aprende (reward wrapper)
            if algoritmo == "Q-Learning":
                d = alpha * (r_ent + (0.0 if fin else gamma * max(Q[s1])) - Q[s][a])
                Q[s][a] += d
                dq += abs(d)
                a1 = elegir_accion(Q[s1], politica, p, rng)
            elif algoritmo == "SARSA":
                a1 = elegir_accion(Q[s1], politica, p, rng)
                d = alpha * (r_ent + (0.0 if fin else gamma * Q[s1][a1]) - Q[s][a])
                Q[s][a] += d
                dq += abs(d)
            else:
                trayectoria.append((s, a, r_ent))
                a1 = elegir_accion(Q[s1], politica, p, rng)
            s, a = s1, a1
            pasos += 1
            total += r
            caidas += r == -100
        if algoritmo == "Monte Carlo":
            G, suma, n = 0.0, {}, {}
            for s_t, a_t, r in reversed(trayectoria):
                G = r + gamma * G
                k = (s_t, a_t)
                if visita == "primera":            # hacia atrás, la última escritura es la 1ª visita
                    suma[k], n[k] = G, 1
                else:
                    suma[k], n[k] = suma.get(k, 0.0) + G, n.get(k, 0) + 1
            for (s_t, a_t), g in suma.items():
                d = alpha * (g / n[(s_t, a_t)] - Q[s_t][a_t])
                Q[s_t][a_t] += d
                dq += abs(d)
        t_total += time.perf_counter() - t0
        visitas += vis
        for k, v in zip(reg, (total, pasos, caidas, fin, p, dq / pasos, max(Q[INICIO]))):
            reg[k][ep] = v
        if (ep + 1) % cada == 0:
            evals.append(medir(np.array(Q), Vopt, ep + 1))
        p = max(p_min, p * delta)
        alpha = max(alpha_min, alpha * delta_alpha)
    return empaquetar(np.array(Q), reg, visitas, evals, t_total)

# %%
def ejecutar(tarea):
    """Entrena una configuración con una semilla (se lanza en un proceso aparte)."""
    algoritmo, kw, semilla, ligero = tarea
    if algoritmo == "DQN":
        r = entrenar_dqn(seed=semilla, **kw)
    else:
        r = entrenar_tabular(algoritmo, seed=semilla, **kw)
    if ligero:
        r["reg"] = {"recompensa": r["reg"]["recompensa"]}
    return r


def correr(configs, n_semillas=N_SEMILLAS, ligero=False):
    """configs: {nombre: (algoritmo, parámetros)} -> {nombre: [resultado por semilla]}"""
    t0 = time.time()
    tareas = [(alg, kw, s, ligero) for alg, kw in configs.values() for s in range(n_semillas)]
    orden = sorted(range(len(tareas)), key=lambda i: tareas[i][0] != "DQN")   # primero las más lentas
    if "fork" in multiprocessing.get_all_start_methods():
        with multiprocessing.get_context("fork").Pool(N_PROCESOS) as pool:
            res = pool.map(ejecutar, [tareas[i] for i in orden], chunksize=1)
    else:                                          # Windows: sin paralelizar
        res = [ejecutar(tareas[i]) for i in orden]
    por_tarea = dict(zip(orden, res))
    print(f"{len(tareas)} entrenamientos en {time.time() - t0:.0f} s")
    return {n: [por_tarea[i * n_semillas + s] for s in range(n_semillas)] for i, n in enumerate(configs)}


def episodio_convergencia(ev, margen=0.10, k=5):
    ok = ev["J"] >= J_OPT * (1 + margen)
    for i in range(len(ok) - k + 1):
        if ok[i:i + k].all():
            return ev["ep"][i]
    return np.nan


def simular(Q, n=500, seed=10_000, horizonte=2000):
    """Ejecuta n episodios greedy con Q congelada. Devuelve (recompensa, éxito, caídas, pasos) de cada uno."""
    rng, pi = random.Random(seed), Q.argmax(axis=1).tolist()
    filas = []
    for _ in range(n):
        s, fin, G, c, k = INICIO, False, 0.0, 0, 0
        while not fin and k < horizonte:
            s, r, fin = TRANS[s][pi[s]][int(rng.random() * 3)]
            G, c, k = G + r, c + (r == -100), k + 1
        filas.append((G, fin, c, k))
    return np.array(filas, float)


def media_final(ev):
    """Recompensa de evaluación media en el último 20 % del entrenamiento."""
    return ev["J"][-max(1, len(ev["J"]) // 5):].mean()


def texto_convergencia(runs):
    c = np.array([episodio_convergencia(r["eval"]) for r in runs])
    n = int(np.isfinite(c).sum())
    return f"{np.nanmedian(c):.0f} ({n}/{len(c)})" if n else f"— (0/{len(c)})"


def resumen(runs):
    """Fila de tabla para barridos (a partir de la evaluación exacta)."""
    finales = np.array([media_final(r["eval"]) for r in runs])
    return {"Recompensa eval.": f"{finales.mean():.1f} ± {finales.std():.1f}",
            "Éxito %": round(100 * np.mean([r["eval"]["exito"][-1] for r in runs]), 1),
            "Estabilidad": round(np.mean([r["eval"]["J"][-max(1, len(r["eval"]["J"]) // 5):].std() for r in runs]), 1),
            "Ep. convergencia": texto_convergencia(runs),
            "Error V": round(np.mean([r["eval"]["errV"][-1] for r in runs]), 1),
            "Tiempo (s)": round(np.mean([r["tiempo"] for r in runs]), 1)}


def banda(ax, x, Y, color, label, estilo="-"):
    """Mediana y rango intercuartílico entre semillas (robusto frente a una semilla que se atasca)."""
    Y = np.asarray(Y)
    ax.plot(x, np.median(Y, axis=0), estilo, color=color, lw=2, label=label)
    ax.fill_between(x, *np.percentile(Y, [25, 75], axis=0), color=color, alpha=0.15, lw=0)


def suavizar(y, w):
    return np.convolve(y, np.ones(w) / w, mode="valid")


def eje_recompensa(ax, titulo, ylabel="Recompensa"):
    ax.axhline(J_OPT, color="0.35", ls=":", lw=1.2)
    ax.set_yscale("symlog", linthresh=100)
    ax.set_ylim(-4000, -50)
    ax.set_yticks([-3000, -1000, -300, -100, round(J_OPT)], ["−3000", "−1000", "−300", "−100", "óptimo"])
    ax.minorticks_off()
    ax.set(title=titulo, xlabel="Episodio", ylabel=ylabel)

# %% [markdown]
# # 7. Comparación de algoritmos y políticas
#
# Se cruzan los cuatro algoritmos con las tres políticas: 12 combinaciones y 8 semillas. Todas tienen el mismo presupuesto (5000 episodios) y el mismo decaimiento (δ = 0.999). Los métodos tabulares usan α = 0.05 y γ = 0.99, como en la sección 5. La DQN usa la misma γ y una tasa de aprendizaje de 10⁻³.

# %%
N_EP = esc(5000)
PARAMS_POL = {"greedy": {},
              "egreedy": dict(p_ini=0.5, delta=0.999, p_min=0.01),
              "softmax": dict(p_ini=5.0, delta=0.999, p_min=0.1)}
configs = {}
for alg in ALGORITMOS:
    for pol in POLITICAS:
        kw = dict(politica=pol, n_ep=N_EP, cada=N_EP // 50, gamma=0.99, **PARAMS_POL[pol])
        if alg != "DQN":
            kw["alpha"] = 0.05
        configs[(alg, pol)] = (alg, kw)
res = correr(configs)

# %% [markdown]
# ## 7.1 Tabla resumen
#
# Recompensa, éxito, caídas y pasos se miden en 500 episodios greedy por semilla, con Q congelada al final del entrenamiento. La desviación es entre episodios. En *Ep. convergencia* se da la mediana y, entre paréntesis, cuántas semillas convergen.

# %%
filas = []
for (alg, pol), runs in res.items():
    sim = np.concatenate([simular(r["Q"], esc(500), seed=10_000 + i) for i, r in enumerate(runs)])
    por_semilla = [evaluar_exacto(r["Q"].argmax(axis=1))[0] for r in runs]
    filas.append({"Algoritmo": alg, "Política": NOMBRE_POL[pol],
                  "Recompensa eval.": f"{sim[:, 0].mean():.1f} ± {sim[:, 0].std():.1f}",
                  "Peor semilla": round(min(por_semilla), 1),
                  "Éxito %": round(100 * sim[:, 1].mean(), 1),
                  "Caídas/ep.": round(sim[:, 2].mean(), 3),
                  "Pasos": round(sim[:, 3].mean(), 1),
                  "Estabilidad": resumen(runs)["Estabilidad"],
                  "Ep. convergencia": texto_convergencia(runs),
                  "Tiempo (s)": round(np.mean([r["tiempo"] for r in runs]), 1)})
tabla = pd.DataFrame(filas)
print(f"Referencia óptima: {J_OPT:.1f}")
print((tabla).to_string())

# %% [markdown]
# **Lectura de la tabla**
#
# - **Q-Learning es el más fiable.** Converge en las 8 semillas con las tres políticas y se queda a menos de 2 puntos del óptimo (−66.0 a −66.5).
# - **SARSA depende de la política.** Con greedy o softmax iguala a Q-Learning (−67.1 y −66.1). Con ε-greedy se queda en −85.3 y ninguna semilla converge. Es *on-policy*: aprende el valor de una política que a veces actúa al azar, y por eso se vuelve demasiado prudente. No cae nunca, pero da más rodeo. Además, α = 0.05 favorece a Q-Learning: con α = 0.01, SARSA con ε-greedy sube a −71.6 (sección 9), aunque sigue por detrás.
# - **Monte Carlo es el peor** y no converge en ningún caso. Con ε-greedy llega a −100. Con greedy y softmax se queda en torno a −800 y entre el 13 y el 15 % de los episodios no llega a la meta.
# - **La DQN resuelve la tarea (100 % de éxito), pero no mejora a la tabla.** Queda entre −70 y −78, oscila más y tarda más de 100 veces más que Q-Learning con ε-greedy. Con 48 estados, la tabla representa Q exactamente y la red no tiene nada que generalizar.
#
# **Dos matices.** La desviación de la recompensa (±26 en las mejores) es casi toda del entorno, no del algoritmo: la política óptima también la tiene. Y una estabilidad de 0.0, como la de Monte Carlo con greedy, no es buena señal: significa que se ha quedado atascado.

# %% [markdown]
# ## 7.2 Curvas de aprendizaje por algoritmo
#
# Cada panel fija una política y compara los algoritmos. Arriba, la recompensa **durante el entrenamiento**, con exploración incluida (media móvil de 200 episodios). Abajo, la de la **política greedy** en ese momento. El eje vertical es logarítmico por debajo de −100.

# %%
def curvas(grupo, eje, paneles, titulo_panel, colores, etiquetas):
    """grupo(panel, serie) -> clave de `res`."""
    fig, axes = plt.subplots(2, len(paneles), figsize=(4.4 * len(paneles), 7.2), sharey=True, squeeze=False)
    w = max(2, N_EP // 25)
    for j, panel in enumerate(paneles):
        for serie in eje:
            runs = res[grupo(panel, serie)]
            banda(axes[0, j], np.arange(w, N_EP + 1), [suavizar(r["reg"]["recompensa"], w) for r in runs],
                  colores[serie], etiquetas[serie])
            banda(axes[1, j], runs[0]["eval"]["ep"], [r["eval"]["J"] for r in runs], colores[serie], etiquetas[serie])
        eje_recompensa(axes[0, j], titulo_panel(panel), "Recompensa en entrenamiento" if j == 0 else "")
        eje_recompensa(axes[1, j], "", "Recompensa de la política greedy" if j == 0 else "")
    axes[0, -1].legend(loc="lower right", fontsize=9)
    fig.suptitle(f"Mediana y rango intercuartílico de {N_SEMILLAS} semillas", fontsize=10, color="0.35")
    plt.tight_layout(); plt.show()


curvas(lambda pol, alg: (alg, pol), ALGORITMOS, POLITICAS, lambda p: f"Política {NOMBRE_POL[p]}",
       COLOR, {a: a for a in ALGORITMOS})

# %% [markdown]
# - Con **ε-greedy**, SARSA obtiene más recompensa que Q-Learning **mientras entrena**, hasta el episodio 2500 aproximadamente. Después, con ε pequeña, Q-Learning lo supera. En la fila inferior se ve que la política greedy de Q-Learning es mejor desde mucho antes. Es la diferencia clásica entre *on-policy* y *off-policy*, y por eso hay que medir las dos cosas por separado.
# - Con **greedy** y **softmax**, SARSA y Q-Learning casi coinciden. Es lógico: si apenas hay acciones exploratorias, la acción que elige SARSA es casi siempre la del máximo y las dos actualizaciones son casi iguales.
# - La **DQN** arranca tan rápido como los métodos tabulares, pero su política oscila. Al cambiar un peso cambian los valores de muchos estados a la vez.

# %% [markdown]
# ## 7.3 Curvas de aprendizaje por política
#
# Los mismos datos, ahora con un panel por algoritmo, para ver el efecto de la política.

# %%
curvas(lambda alg, pol: (alg, pol), POLITICAS, ALGORITMOS, lambda a: a, COLOR_POL, NOMBRE_POL)

# %% [markdown]
# **¿Greedy pura se atasca?** Se esperaba que sí, y los datos dicen que **depende del algoritmo**:
#
# - **Con SARSA y Q-Learning funciona muy bien** (−67.1 y −66.0, 8/8 semillas). Q empieza en 0 y todas las recompensas son negativas, así que 0 es un valor **optimista**. Cada acción probada empeora su valor, y el máximo pasa a ser una acción que aún no se ha probado. El agente explora sin necesidad de azar.
# - **Con Monte Carlo sí se atasca**, como avisa la teoría, que le exige una política ε-voraz para converger. Solo actualiza al final del episodio, con el retorno completo. Un mal episodio hunde de golpe las acciones probadas y la política se queda fija en la primera que parece aceptable: la recompensa no cambia desde el episodio 1000, aproximadamente.
#
# **Softmax frente a ε-greedy.** En los métodos TD y en la DQN, softmax aprende con mucho menos coste. Cuando ε-greedy explora, elige igual una acción mediocre que una que tira al agente por el acantilado. Softmax usa los valores Q y descarta casi siempre las desastrosas. En Monte Carlo ocurre lo contrario: las diferencias entre sus valores Q son tan grandes respecto a τ que softmax actúa casi como greedy y también se atasca.

# %% [markdown]
# ## 7.4 Coste de explorar: caídas, truncados y decaimiento

# %%
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
w = max(2, N_EP // 25)
for alg in ALGORITMOS:
    runs = res[(alg, "egreedy")]
    banda(ax[0], np.arange(w, N_EP + 1), [suavizar(r["reg"]["caidas"], w) for r in runs], COLOR[alg], alg)
ax[0].set(title="Caídas por episodio (ε-greedy)", xlabel="Episodio", ylabel="Caídas (media móvil)", yscale="symlog")
ax[0].set_yscale("symlog", linthresh=0.1); ax[0].set_ylim(0, None); ax[0].legend()
for k, (pol, nombre) in enumerate((("egreedy", "ε"), ("softmax", "τ"))):
    ax[1 + k].plot(res[("Q-Learning", pol)][0]["reg"]["param"], color=COLOR_POL[pol], lw=2)
    ax[1 + k].set(title=f"Evolución de {nombre}", xlabel="Episodio", ylabel=nombre, ylim=(0, None))
plt.tight_layout(); plt.show()

print((pd.DataFrame([{"Algoritmo": a, "Política": NOMBRE_POL[p],
               "Recompensa media por episodio": round(np.mean([r["reg"]["recompensa"].mean() for r in runs]), 1),
               "Recompensa media por paso": round(np.mean([r["reg"]["recompensa"].sum() / r["reg"]["pasos"].sum() for r in runs]), 2),
               "Caídas totales": int(np.mean([r["reg"]["caidas"].sum() for r in runs])),
               "Episodios truncados": round(np.mean([(1 - r["reg"]["exito"]).sum() for r in runs]), 1),
               "Pasos totales (miles)": round(np.mean([r["reg"]["pasos"].sum() for r in runs]) / 1000)}
              for (a, p), runs in res.items()])).to_string())

# %% [markdown]
# **Cuánto cuesta explorar** (media por semilla, 5000 episodios):
#
# - Con ε-greedy, Q-Learning cae **6952** veces y SARSA **3232**, menos de la mitad. En un robot real, donde cada caída cuesta dinero, sería un argumento a favor de SARSA. Con softmax ocurre al revés, aunque la diferencia es pequeña (691 frente a 555).
# - Con softmax, Q-Learning baja a **555** caídas, unas 12 veces menos, y acaba con la misma calidad.
# - La recompensa media por paso es −1 si no hay caídas. Con ε-greedy baja hasta −2.3 por las penalizaciones.
# - Casi todos los episodios truncados son de Monte Carlo con greedy o softmax (unos 700 de 5000) y, en menor medida, de la DQN con greedy (83). En el resto son menos de 10, salvo Monte Carlo con ε-greedy (50).

# %% [markdown]
# ## 7.5 Por dónde explora cada combinación
#
# Porcentaje de pasos del entrenamiento que pasa en cada celda (escala logarítmica).

# %%
from matplotlib.colors import LogNorm

ACANTILADO = np.zeros((4, 12), bool)
ACANTILADO[3, 1:11] = True


def celda(ax, datos, titulo, politica=None, **kw):
    """Mapa de calor 4x12 con el acantilado en gris y, opcionalmente, las flechas de la política."""
    m = np.ma.array(np.asarray(datos, float).reshape(4, 12), mask=ACANTILADO)
    ax.set_facecolor("0.82")
    im = ax.imshow(m, **kw)
    if politica is not None:
        for s in VALIDOS:
            ax.text(s % 12, s // 12, "↑→↓←"[politica[s]], ha="center", va="center", fontsize=11,
                    color="white" if im.norm(m.data[s // 12, s % 12]) > 0.55 else "0.1")
    ax.text(11, 3, "G", ha="center", va="center", fontweight="bold")
    ax.set_title(titulo, fontsize=10)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    return im


fig, axes = plt.subplots(4, 3, figsize=(13, 7.2), layout="constrained")
for i, alg in enumerate(ALGORITMOS):
    for j, pol in enumerate(POLITICAS):
        v = np.mean([100 * r["visitas"] / r["visitas"].sum() for r in res[(alg, pol)]], axis=0)
        im = celda(axes[i, j], np.maximum(v, 0.01), f"{alg} · {NOMBRE_POL[pol]}", cmap="Blues", norm=LogNorm(0.01, 60))
fig.colorbar(im, ax=axes, shrink=0.6, label="% de los pasos")
plt.show()

# %% [markdown]
# - **SARSA con ε-greedy evita la fila 2**: es la zona más clara de su mapa. Prefiere las filas 0 y 1, y eso explica que sus recorridos sean más largos.
# - **Q-Learning y la DQN** reparten las visitas entre las tres filas.
# - **Monte Carlo con greedy o softmax** se concentra en las columnas de la izquierda: pasa gran parte del tiempo cerca de la salida, sin avanzar hacia la meta.

# %% [markdown]
# # 8. Esquemas de decaimiento de ε y τ
#
# ¿Cuánto hay que explorar y durante cuánto tiempo? Se comparan un parámetro fijo, un decaimiento lento y uno rápido.

# %%
N_EP8 = esc(5000)
ESQUEMAS = {("egreedy", "ε = 0.1 fijo"): dict(p_ini=0.1, delta=1.0), ("egreedy", "lento, δ = 0.9995"): dict(p_ini=0.5, delta=0.9995),
            ("egreedy", "medio, δ = 0.999"): dict(p_ini=0.5, delta=0.999), ("egreedy", "rápido, δ = 0.99"): dict(p_ini=0.5, delta=0.99),
            ("softmax", "τ = 5 fijo"): dict(p_ini=5.0, delta=1.0), ("softmax", "lento, δ = 0.9995"): dict(p_ini=5.0, delta=0.9995),
            ("softmax", "medio, δ = 0.999"): dict(p_ini=5.0, delta=0.999), ("softmax", "rápido, δ = 0.99"): dict(p_ini=5.0, delta=0.99)}
TABULARES = ALGORITMOS[:3]
configs = {(alg, pol, nom): (alg, dict(politica=pol, n_ep=N_EP8, cada=N_EP8 // 50, p_min=0.01 if pol == "egreedy" else 0.1, **kw))
           for alg in TABULARES for (pol, nom), kw in ESQUEMAS.items()}
res_dec = correr(configs)

tabla_dec = pd.DataFrame([{"Algoritmo": a, "Política": NOMBRE_POL[p], "Esquema": n, **resumen(r),
                           "Recompensa entrenando": round(np.mean([x["reg"]["recompensa"].mean() for x in r]), 1)}
                          for (a, p, n), r in res_dec.items()]).drop(columns=["Tiempo (s)", "Éxito %"])
print((tabla_dec).to_string())

# %%
fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharey=True)
w = max(2, N_EP8 // 25)
tonos = ["0.45", "#86b6ef", "#2a78d6", "#0d366b"]     # gris: fijo; azules: de lento a rápido
for i, pol in enumerate(("egreedy", "softmax")):
    esquemas = [n for p, n in ESQUEMAS if p == pol]
    for j, alg in enumerate(TABULARES):
        for n, c in zip(esquemas, tonos):
            banda(axes[i, j], np.arange(w, N_EP8 + 1), [suavizar(r["reg"]["recompensa"], w) for r in res_dec[(alg, pol, n)]], c, n)
        eje_recompensa(axes[i, j], f"{alg} · {NOMBRE_POL[pol]}", "Recompensa en entrenamiento" if j == 0 else "")
    axes[i, 2].legend(fontsize=9, loc="lower right")
plt.tight_layout(); plt.show()

# %% [markdown]
# - **Q-Learning converge con casi cualquier esquema**, porque lo que aprende no depende de cuánto explora. Lo que cambia es el coste: con ε-greedy, la recompensa media entrenando va de −375 (lento) a −118 (rápido).
# - **SARSA necesita que ε baje pronto.** Con δ = 0.99 llega a −74.0 y convergen 6 de 8 semillas. Con los demás esquemas se queda entre −83 y −85, porque sigue aprendiendo el valor de una política que explora.
# - **Mantener fijo el parámetro es peor.** Con τ = 5 fija, la política final empeora unos 5 puntos en SARSA y Q-Learning, y la recompensa entrenando no pasa de −280. Nunca deja de explorar.
# - **Monte Carlo necesita un punto intermedio.** Con ε-greedy, el mejor es δ = 0.999 (−98.9). Si ε baja rápido se atasca (−176.6); si baja despacio, el ruido dura más (−124.2).

# %% [markdown]
# # 9. Gridsearch de parámetros
#
# Partimos de la configuración base (ε-greedy, α = 0.05, γ = 0.99, ε₀ = 0.5, δ = 0.999) y variamos **un parámetro cada vez**. Para ε se usa un grid reducido ε₀ × δ, y para softmax otro de τ₀ × τ mínima. Los mapas muestran la recompensa de la política greedy en el último 20 % del entrenamiento, así que se comparan siempre con la recompensa original, sin descuento.

# %%
N_EP9 = esc(5000)
base = dict(politica="egreedy", alpha=0.05, gamma=0.99, p_ini=0.5, delta=0.999, p_min=0.01, n_ep=N_EP9, cada=N_EP9 // 50)
ALFAS, GAMMAS = (0.01, 0.05, 0.1, 0.5), (0.9, 0.95, 0.99, 1.0)
EPS0, DELTAS = (0.1, 0.5, 1.0), (0.99, 0.999, 0.9995)
TAUS, TAU_MIN = (1.0, 5.0, 20.0), (0.1, 1.0)
configs = {}
for alg in TABULARES:
    configs |= {(alg, "α", v): (alg, base | dict(alpha=v)) for v in ALFAS}
    configs |= {(alg, "γ", v): (alg, base | dict(gamma=v)) for v in GAMMAS}
    configs |= {(alg, "ε₀, δ", (e, d)): (alg, base | dict(p_ini=e, delta=d)) for e in EPS0 for d in DELTAS}
    configs |= {(alg, "τ₀, τ mín", (t, m)): (alg, base | dict(politica="softmax", p_ini=t, p_min=m)) for t in TAUS for m in TAU_MIN}
res_grid = correr(configs, ligero=True)

tabla_grid = pd.DataFrame([{"Algoritmo": a, "Parámetro": p, "Valor": str(v), **resumen(r)}
                           for (a, p, v), r in res_grid.items()])
with pd.option_context("display.max_rows", None):
    print(tabla_grid[tabla_grid["Parámetro"].isin(["α", "γ"])])

# %%
def mapa(ax, M, filas, cols, titulo, fmt="{:.0f}"):
    im = ax.imshow(-M, cmap="Blues", norm=LogNorm(-J_OPT, 1000), aspect="auto")
    for (i, j), v in np.ndenumerate(M):
        ax.text(j, i, fmt.format(v), ha="center", va="center", color="white" if im.norm(-v) > 0.55 else "0.1")
    ax.set_xticks(range(len(cols)), cols); ax.set_yticks(range(len(filas)), filas)
    ax.set_title(titulo, fontsize=11); ax.grid(False)


J9 = {k: np.mean([media_final(r["eval"]) for r in v]) for k, v in res_grid.items()}
fig, ax = plt.subplots(1, 2, figsize=(12, 2.8), layout="constrained")
for a, (p, vals) in zip(ax, (("α", ALFAS), ("γ", GAMMAS))):
    mapa(a, np.array([[J9[(alg, p, v)] for v in vals] for alg in TABULARES]), TABULARES, vals, f"Efecto de {p}")
plt.show()
fig, ax = plt.subplots(2, 3, figsize=(13, 5), layout="constrained")
for j, alg in enumerate(TABULARES):
    mapa(ax[0, j], np.array([[J9[(alg, "ε₀, δ", (e, d))] for d in DELTAS] for e in EPS0]),
         [f"ε₀={e}" for e in EPS0], [f"δ={d}" for d in DELTAS], f"{alg} · ε-greedy")
    mapa(ax[1, j], np.array([[J9[(alg, "τ₀, τ mín", (t, m))] for m in TAU_MIN] for t in TAUS]),
         [f"τ₀={t:g}" for t in TAUS], [f"τ mín={m}" for m in TAU_MIN], f"{alg} · softmax")
fig.suptitle(f"Recompensa final de la política greedy (óptimo: {J_OPT:.0f}; más oscuro = peor)", fontsize=11)
plt.show()
print((tabla_grid[tabla_grid["Parámetro"].isin(["ε₀, δ", "τ₀, τ mín"])].pivot(index=["Parámetro", "Valor"], columns="Algoritmo", values="Ep. convergencia")).to_string())

# %% [markdown]
# **Tasa de aprendizaje α.** Es el parámetro con más efecto en Q-Learning y Monte Carlo.
# - Con **α = 0.5** todos empeoran: cada actualización pesa tanto que Q sigue al último resultado aleatorio. Monte Carlo diverge (−5745), SARSA baja a −136 y Q-Learning a −83.
# - Con **α = 0.01** Q-Learning es lento: converge hacia el episodio 4300 y solo en 3 de 8 semillas. En SARSA, en cambio, es el mejor valor (−71.6).
# - **α = 0.05** es el mejor equilibrio para Q-Learning (−65.9, 1000 episodios) y para Monte Carlo (−98.9).
#
# **Factor de descuento γ.**
# - **Q-Learning casi no lo nota** (−65.9 a −67.7), porque la política óptima es la misma con las cuatro γ.
# - **SARSA empeora mucho con γ baja** (−153 con 0.9). Es el parámetro que más le afecta. La meta está a unos 65 pasos y $0.9^{65} \approx 0.001$: apenas influye en el valor de la salida. Pesa más el riesgo inmediato de caer al explorar, y el agente se aleja del borde sin prisa por llegar.
# - **Monte Carlo empeora en los dos extremos.** Con γ = 1 el retorno suma todo el episodio sin atenuar nada y su varianza crece (−515).
#
# **Parámetros de las políticas.**
# - **ε₀ y δ:** Q-Learning se mantiene entre −66 y −68 en todo el grid. SARSA prefiere explorar poco: −69 a −75 con ε₀ = 0.1, frente a −89 a −120 con ε₀ = 1.
# - **τ₀:** apenas cambia el resultado final en SARSA y Q-Learning, pero con τ₀ = 20 se tarda más en converger (unos 3000 episodios en Q-Learning). Monte Carlo es la excepción: solo con τ₀ = 20 explora lo suficiente (−143 frente a unas −800).
# - **τ mínima:** 0.1 es algo mejor que 1.0 en Q-Learning, porque al final conviene una política casi greedy.

# %% [markdown]
# # 10. Análisis de la función de valor
#
# El enunciado pide comparar cómo de rápido aprende cada algoritmo a **estimar la función de valor**. Se compara $V(s)=\max_a Q(s,a)$ con la $V^*$ de *value iteration*, usando los entrenamientos con ε-greedy de la sección 7.

# %%
Qs = {alg: np.mean([r["Q"] for r in res[(alg, "egreedy")]], axis=0) for alg in ALGORITMOS}
fig, axes = plt.subplots(5, 2, figsize=(13, 9.5), layout="constrained")
im = celda(axes[0, 0], -V_OPT, "V* óptima (value iteration)", PI_OPT, cmap="Blues", vmin=0, vmax=80)
axes[0, 1].axis("off")
for i, alg in enumerate(ALGORITMOS, 1):
    V = Qs[alg].max(axis=1)
    V[META] = 0
    celda(axes[i, 0], -V, f"{alg}: V aprendida y política", Qs[alg].argmax(axis=1), cmap="Blues", vmin=0, vmax=80)
    im2 = celda(axes[i, 1], V - V_OPT, f"{alg}: V aprendida − V*", cmap="RdBu", vmin=-25, vmax=25)
fig.colorbar(im, ax=axes[:, 0], shrink=0.5, label="−V(s): coste esperado hasta la meta")
fig.colorbar(im2, ax=axes[:, 1], shrink=0.5, label="Diferencia con V* (rojo: pesimista)")
fig.suptitle(f"Media de Q en {N_SEMILLAS} semillas, ε-greedy", fontsize=11)
plt.show()

# %%
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
w = max(2, N_EP // 25)
for alg in ALGORITMOS:
    runs = res[(alg, "egreedy")]
    banda(ax[0], runs[0]["eval"]["ep"], [r["eval"]["errV"] for r in runs], COLOR[alg], alg)
    banda(ax[1], np.arange(N_EP), [r["reg"]["V0"] for r in runs], COLOR[alg], alg)
    banda(ax[2], np.arange(w, N_EP + 1), [suavizar(r["reg"]["dQ"], w) for r in runs], COLOR[alg], alg)
ax[0].set(title="Error medio |V − V*|", xlabel="Episodio", ylabel="Error", yscale="log")
ax[1].axhline(V_OPT[INICIO], color="0.35", ls=":", label="V* de la salida")
ax[1].set(title="Valor estimado del estado inicial", xlabel="Episodio", ylabel="V(36)", ylim=(-250, 0))
ax[2].set(title="Cambio medio de Q por episodio", xlabel="Episodio", ylabel="|ΔQ| medio", yscale="log")
ax[0].legend()
plt.tight_layout(); plt.show()

print((pd.DataFrame([{"Algoritmo": a, "Política": NOMBRE_POL[p],
               **{f"Error V, ep. {int(runs[0]['eval']['ep'][i])}": round(np.mean([r["eval"]["errV"][i] for r in runs]), 1) for i in (0, 4, 9, 24, 49)}}
              for (a, p), runs in res.items()])).to_string())

# %% [markdown]
# **Cómo de rápido aprende cada uno la función de valor (con ε-greedy)**
#
# 1. **Q-Learning** es el más rápido: en 1000 episodios su error medio es 0.7 y ya no mejora. Con α constante queda siempre un ruido residual.
# 2. **DQN** baja rápido a un error de 2.2 en 1000 episodios y se queda alrededor de 1.5. Es ligeramente optimista (azul en el mapa), algo coherente con el sesgo conocido de tomar el máximo de valores con ruido.
# 3. **SARSA** empeora al principio (error 44 en el episodio 500) y luego baja a 8.6. **No es un fallo:** SARSA no estima V*, sino el valor de su propia política con exploración, que es peor. Al bajar ε, las dos se acercan. Con softmax, que acaba casi en greedy, su error final es 1.0.
# 4. **Monte Carlo** parte de un error de 237, porque los primeros retornos acumulan muchas caídas. Llega a 6.4, con errores repartidos de forma irregular por el mapa.
#
# **Un error pequeño en V no garantiza una política óptima.** Muchas acciones tienen valores casi iguales. En la esquina superior izquierda, por ejemplo, las tres mejores se diferencian en menos de 0.1. Por eso la DQN, con un error de 1.6, todavía elige mal algunas flechas y pierde unos 10 puntos de recompensa.

# %% [markdown]
# ## 10.1 Tablas Q aprendidas
#
# La tabla Q guarda un valor por cada par (estado, acción): 48 × 4. Cada celda del mapa se divide en cuatro triángulos, uno por acción, con su $Q(s,a)$. **En negrita, la acción que elegiría la política greedy.** Se omiten el acantilado, donde el agente nunca llega a estar, y la meta, que es terminal.
#
# Son los entrenamientos con ε-greedy de la sección 7, con la media de las 8 semillas. La **DQN no tiene tabla**: se muestran los valores que predice la red para los 48 estados.

# %%
from matplotlib.collections import PolyCollection

# Vértices del triángulo de cada acción dentro de la celda (↑, →, ↓, ←) y posición de su número
ESQ = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])
TRIANG = [np.array([ESQ[a], ESQ[(a + 1) % 4], [0, 0]]) for a in range(N_A)]
POS = [(0, -.34), (.30, 0), (0, .34), (-.30, 0)]


def dibujar_tabla_q(ax, Q, titulo):
    """Cada celda muestra Q(s,↑), Q(s,→), Q(s,↓) y Q(s,←); en negrita, la mejor acción."""
    centros = {s: np.array([s % 12, s // 12]) for s in VALIDOS}
    pol = PolyCollection([centros[s] + TRIANG[a] for s in VALIDOS for a in range(N_A)], array=-Q[VALIDOS].ravel(),
                         cmap="Blues", edgecolors="white", linewidths=0.6)
    pol.set_clim(0, 120)
    ax.add_collection(pol)
    for s in VALIDOS:
        for a in range(N_A):
            x, y = centros[s] + POS[a]
            ax.text(x, y, f"{Q[s, a]:.0f}", ha="center", va="center", fontsize=8,
                    color="white" if -Q[s, a] > 65 else "0.1", fontweight="bold" if a == Q[s].argmax() else "normal")
    ax.add_patch(plt.Rectangle((.5, 2.5), 10, 1, color="0.82"))
    ax.text(5.5, 3, "acantilado", ha="center", va="center", color="0.35")
    ax.text(11, 3, "G", ha="center", va="center", fontweight="bold")
    ax.set(xlim=(-.5, 11.5), ylim=(3.5, -.5), xticks=[], yticks=[], title=titulo, aspect=0.75)
    ax.grid(False)
    return pol


TABLAS_Q = {"Óptima (value iteration)": Q_OPT, **Qs}
fig, axes = plt.subplots(5, 1, figsize=(12, 15.5), layout="constrained")
for ax, (nombre, Q) in zip(axes, TABLAS_Q.items()):
    pol = dibujar_tabla_q(ax, Q, f"Tabla Q: {nombre}" if nombre != "DQN" else "DQN: valores Q que predice la red")
fig.colorbar(pol, ax=axes, shrink=0.3, label="−Q(s,a): coste esperado", extend="max")
plt.show()

# %%
# Las mismas tablas en formato numérico: una fila por estado y una columna por acción
tabla_q = pd.concat({n: pd.DataFrame(Q[VALIDOS], columns=list("↑→↓←")) for n, Q in TABLAS_Q.items()}, axis=1)
tabla_q.index = pd.Index([f"{s} ({s // 12}, {s % 12})" for s in VALIDOS], name="Estado (fila, col.)")
with pd.option_context("display.max_rows", None, "display.max_columns", None):
    display(tabla_q.round(1))

print((pd.DataFrame([{"Algoritmo": n, "Error medio |Q − Q*|": round(np.abs(Q - Q_OPT)[VALIDOS].mean(), 1),
               "Error medio en la mejor acción": round(np.abs(Q.max(axis=1) - Q_OPT.max(axis=1))[VALIDOS].mean(), 1),
               "Estados con acción óptima": f"{sum(Q_OPT[s].max() - Q_OPT[s, Q[s].argmax()] < 1e-6 for s in VALIDOS)}/{len(VALIDOS)}"}
              for n, Q in Qs.items()])).to_string())

# %% [markdown]
# - **El peligro se ve en la fila 2.** ↑ cuesta parecido a las celdas vecinas (−44 a −16 en la óptima), mientras que →, ↓ y ← cuestan entre 33 y 46 puntos más. Es un tercio de probabilidad de caer, que son 100 puntos más el coste de volver a empezar. En la salida pasa lo mismo: solo ← evita el riesgo.
# - **Q-Learning** es casi igual a la tabla óptima (error medio de 1.3). Acierta más en la mejor acción (0.3) que en las demás, porque es la que más prueba.
# - **SARSA** valora mucho peor las acciones peligrosas: hasta −145, cuando la óptima no baja de −80. Incluye en su estimación las caídas que provoca su propia exploración. Por eso en la fila 1 prefiere ↑ a →, y solo coincide con la acción óptima en 25 de 37 estados.
# - **Monte Carlo** tiene un error parecido al de SARSA (19.1), pero irregular: celdas vecinas con valores muy distintos, por la varianza de los retornos. Promediar 8 semillas le favorece. Cada tabla por separado es más ruidosa, y por eso acierta aquí en 32 estados aunque sus políticas individuales sean peores.
# - **La DQN** se aproxima bien (error de 2.5) y es algo optimista. Falla más en las acciones peligrosas de la fila 2, que casi nunca ejecuta y de las que tiene pocos datos.

# %% [markdown]
# # 11. ¿Por qué falla Monte Carlo?
#
# En la sección 5.1, la recompensa media de Monte Carlo pasa de −77 a −1448 alrededor del episodio 46 000, con ε ya en el mínimo. ¿Fue mala suerte de esa semilla o algo propio del método? Se repite el entrenamiento largo (50 000 episodios, δ = 0.9999) con 8 semillas, variando α y el tipo de visita:
#
# - **Todas las visitas** (la versión de 5.1): se promedian los retornos de todas las veces que aparece $(s,a)$ en el episodio.
# - **Primera visita:** solo cuenta el retorno desde la primera aparición.
#
# Llamamos **colapso** a un bloque de 500 episodios con recompensa media peor que −300 en la segunda mitad del entrenamiento, cuando ε ya es menor que 0.05.

# %%
N_EP11 = esc(50000)
configs = {(v, a): ("Monte Carlo", dict(alpha=a, gamma=0.99, p_ini=0.5, delta=0.9999 if not RAPIDO else 0.999, p_min=0.01,
                                        n_ep=N_EP11, cada=N_EP11 // 50, visita=v))
           for v in ("todas", "primera") for a in (0.005, 0.02, 0.05)}
configs[("Q-Learning", 0.05)] = ("Q-Learning", {k: x for k, x in configs[("todas", 0.05)][1].items() if k != "visita"})
res_mc = correr(configs, ligero=True)

BLOQUE = N_EP11 // 100
bloques = {k: np.array([r["reg"]["recompensa"].reshape(-1, BLOQUE).mean(axis=1) for r in v]) for k, v in res_mc.items()}
print((pd.DataFrame([{"Visita": v if v != "Q-Learning" else "(Q-Learning, referencia)", "α": a, **resumen(res_mc[(v, a)]),
               "Semillas con colapso": f"{int((b[:, 50:] < -300).any(axis=1).sum())}/{len(b)}",
               "Peor bloque": round(b[:, 50:].min())} for (v, a), b in bloques.items()])).to_string())

# %%
fig, ax = plt.subplots(2, 3, figsize=(15, 6.5), sharey=True, sharex=True)
x = np.arange(1, 101) * BLOQUE
for i, v in enumerate(("todas", "primera")):
    for j, a in enumerate((0.005, 0.02, 0.05)):
        for y in bloques[(v, a)]:
            ax[i, j].plot(x, y, color=COLOR["Monte Carlo"], lw=1, alpha=0.6)
        ax[i, j].plot(x, np.median(bloques[("Q-Learning", 0.05)], axis=0), color=COLOR["Q-Learning"], lw=2, label="Q-Learning (mediana)")
        eje_recompensa(ax[i, j], f"MC, {v if v == 'todas' else 'primera'}{' las visitas' if v == 'todas' else ' visita'}, α = {a}",
                       "Recompensa por bloque" if j == 0 else "")
ax[0, 0].legend(loc="lower right")
fig.suptitle("Cada línea azul es una semilla", fontsize=10, color="0.35")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Varianza del objetivo.** Se fija la política óptima y se miden, desde el mismo par $(s,a)$, los objetivos que usaría cada método para actualizar Q. Así se aísla la varianza propia de cada uno. La política mejorada es la óptima con un 1 % de acciones al azar (ε mínimo del entrenamiento).

# %%
rng_v = random.Random(0)
pi = PI_OPT.tolist()


def objetivos(s0, eps, n=20000):
    mc, td = [], []
    for _ in range(n):
        s, fin, G, desc, primero = s0, False, 0.0, 1.0, True
        a = pi[s]
        while not fin:
            s, r, fin = TRANS[s][a][int(rng_v.random() * 3)]
            if primero:
                td.append(r + (0 if fin else 0.99 * V_OPT[s]))
                primero = False
            G += desc * r
            desc *= 0.99
            a = int(rng_v.random() * 4) if rng_v.random() < eps else pi[s]
        mc.append(G)
    return np.std(mc), np.std(td)


print((pd.DataFrame([{"Estado": nombre, "ε": eps, "Desv. objetivo MC (G)": round(m, 1), "Desv. objetivo TD (r + γV)": round(t_, 1)}
              for nombre, s0 in (("Salida (36)", 36), ("Centro, fila 2 (30)", 30)) for eps in (0.01, 0.1)
              for m, t_ in [objetivos(s0, eps, esc(20000))]])).to_string())

# %% [markdown]
# **Conclusión: el colapso es propio del método con una α alta, no mala suerte.**
#
# - **Se repite.** Con la configuración de 5.1 (todas las visitas, α = 0.05) aparece en 2 de 8 semillas. Q-Learning, con los mismos parámetros, no colapsa en ninguna.
# - **Depende de α.** Con α = 0.005 no hay colapsos. Con primera visita pasa de 0/8 (α = 0.005) a 4/8 (0.02) y 8/8 (0.05).
# - **La causa probable es la varianza.** El objetivo de Monte Carlo desde la salida tiene una desviación de 21 con ε = 0.01 y de 66 con ε = 0.1. El de TD es menor que 1. Un solo episodio con varias caídas puede bajar el valor de la mejor acción y cambiar la política. La nueva política es peor, genera episodios aún más largos y negativos, y el error se realimenta hasta que Q se recupera.
#
# **Primera visita o todas las visitas.** Con α alta es mucho más estable **todas las visitas**: promediar los retornos dentro del episodio reduce el ruido de cada actualización. Con α baja ocurre lo contrario, y la mejor configuración de Monte Carlo es **primera visita con α = 0.005** (−78.4, sin colapsos). Promediar todas las visitas mezcla el retorno de la primera con los de las posteriores, y en episodios con bucles eso sesga la estimación.
#
# Aun así, en 50 000 episodios ninguna variante de Monte Carlo llega a estar a menos de un 10 % del óptimo de forma sostenida, y Q-Learning lo consigue en unos 6000 con ese mismo decaimiento lento.

# %% [markdown]
# # 12. DQN: qué aporta cada pieza
#
# La teoría justifica el *Experience Replay* y la *Target Network* como mecanismos de estabilidad. Se comprueba quitándolos (estudio de **ablación**) y se prueban otros parámetros de la red. Sin replay solo se puede entrenar con la última transición (batch = 1). Para no confundir los dos efectos, se incluye también la variante con replay y batch = 1.

# %%
N_EP12 = esc(2500)
base_dqn = dict(politica="egreedy", n_ep=N_EP12, cada=N_EP12 // 50, p_ini=0.5, delta=0.998, p_min=0.01)
VARIANTES = {"DQN completa": {}, "Sin replay": dict(replay=False), "Sin target": dict(target=False),
             "Sin replay ni target": dict(replay=False, target=False),
             "Entrada (fila, columna)": dict(entrada="coord", ocultas=(64, 64)),
             "lr = 3·10⁻⁴": dict(lr=3e-4), "lr = 3·10⁻³": dict(lr=3e-3),
             "N target = 100": dict(N_target=100), "N target = 2000": dict(N_target=2000),
             "Buffer = 1000": dict(buffer=1000), "Con replay, batch = 1": dict(batch=1)}
configs = {n: ("DQN", base_dqn | kw) for n, kw in VARIANTES.items()}
configs["Q-Learning tabular"] = ("Q-Learning", base_dqn | dict(alpha=0.05))
res_abl = correr(configs)
print((pd.DataFrame([{"Variante": n, **resumen(r)} for n, r in res_abl.items()])).to_string())

# %%
fig, axes = plt.subplots(1, 4, figsize=(17, 4), sharey=True)
for ax, n in zip(axes, list(VARIANTES)[:4]):
    for r in res_abl[n]:
        ax.plot(r["eval"]["ep"], r["eval"]["J"], color=COLOR["DQN"], lw=1, alpha=0.35)
    ax.plot(r["eval"]["ep"], np.median([r["eval"]["J"] for r in res_abl[n]], axis=0), color=COLOR["DQN"], lw=2.5, label="Mediana")
    eje_recompensa(ax, n, "Recompensa de la política greedy" if n == "DQN completa" else "")
axes[0].legend(loc="lower right")
plt.tight_layout(); plt.show()

# %% [markdown]
# **Target Network: ayuda, como dice la teoría.** Sin ella, o copiándola cada 100 pasos, la recompensa cae a unos −110 y la oscilación se multiplica por más de 4 (estabilidad de 20 a 93-95). Solo se nota cuando hay replay: sin él, quitarla apenas cambia el resultado (−72.4 y −73.1). Con $N = 2000$ se obtiene el resultado más estable de las variantes con replay y buffer de 20 000.
#
# **Experience Replay: aquí no mejora el resultado final, en contra de lo esperado.** Sin replay se llega a −72.4, mejor que con la DQN completa (−81.7).
#
# - No se debe al tamaño del batch. Con replay y batch = 1 el resultado es mucho peor (−153.8), así que el batch grande es necesario para que el replay funcione.
# - **Posible explicación.** En teoría, el replay rompe la correlación entre muestras consecutivas, que desajusta la red. Aquí esa correlación puede hacer poco daño: con entrada *one-hot*, cada estado tiene sus propios pesos en la primera capa y entrenar uno apenas altera los demás. En cambio, la memoria conserva transiciones antiguas de cuando se exploraba mucho. Apunta en esa dirección que un buffer de 1000, con experiencia más reciente, mejore al de 20 000 (−74.9 frente a −81.7).
# - **Sí acelera el principio.** En las gráficas, la DQN completa mejora antes durante los primeros 500 episodios.
#
# **Entrada (fila, columna).** Permite generalizar entre celdas vecinas, pero el resultado es muy inestable (−116 ± 66). La acción correcta cambia de golpe entre la fila 1 y la 2, y una función suave representa mal ese salto.
#
# **Tasa de aprendizaje.** Con 3·10⁻³ empeora (−110.5). Con 3·10⁻⁴ queda parecida a la base.
#
# Con solo 8 semillas y desviaciones de 4 a 73 puntos, conviene fiarse de las diferencias grandes y no de las de pocos puntos. Ninguna variante alcanza al Q-Learning tabular (−66.1).

# %% [markdown]
# # 13. Configuración final
#
# Con lo anterior se prueban las dos últimas decisiones del apartado 4.3 del enunciado:
#
# - **Optimización: decaimiento de α.** Con α constante, Q sigue oscilando aunque ya haya aprendido, porque cada transición aleatoria la desplaza. Se prueba a reducirla de 0.2 a 0.002.
# - **Reward wrapper.** Se prueba a suavizar la penalización por caída (−100 → −10) solo durante el aprendizaje. La evaluación usa siempre la recompensa original.

# %%
N_EP13 = esc(10000)
fin = dict(n_ep=N_EP13, cada=N_EP13 // 100, gamma=0.99)
EG, SM = dict(politica="egreedy", p_ini=0.5, delta=0.999, p_min=0.01), dict(politica="softmax", p_ini=5.0, delta=0.999, p_min=0.1)
DEC = dict(alpha=0.2, delta_alpha=0.9993 if not RAPIDO else 0.993, alpha_min=0.002)
FINALES = {"Q-Learning, ε-greedy, α fija": ("Q-Learning", fin | EG), "Q-Learning, ε-greedy, α decreciente": ("Q-Learning", fin | EG | DEC),
           "Q-Learning, softmax, α decreciente": ("Q-Learning", fin | SM | DEC), "Q-Learning, greedy, α decreciente": ("Q-Learning", fin | DEC | dict(politica="greedy")),
           "SARSA, softmax, α decreciente": ("SARSA", fin | SM | DEC), "SARSA, ε-greedy, α decreciente": ("SARSA", fin | EG | DEC),
           "Q-Learning, ε-greedy, wrapper −10": ("Q-Learning", fin | EG | dict(r_caida=-10.0)),
           "SARSA, ε-greedy, wrapper −10": ("SARSA", fin | EG | dict(r_caida=-10.0)),
           "SARSA, ε-greedy, sin wrapper": ("SARSA", fin | EG),
           "Monte Carlo, ε-greedy, wrapper −10": ("Monte Carlo", fin | EG | dict(r_caida=-10.0)),
           "Monte Carlo, ε-greedy, sin wrapper": ("Monte Carlo", fin | EG)}
res_fin = correr(FINALES, n_semillas=2 if RAPIDO else 10)
print((pd.DataFrame([{"Configuración": n, **resumen(r), "Caídas/ep.": round(np.mean([x["eval"]["caidas"][-1] for x in r]), 3),
               "Recompensa entrenando": round(np.mean([x["reg"]["recompensa"].mean() for x in r]), 1)} for n, r in res_fin.items()])).to_string())

# %%
fig, ax = plt.subplots(figsize=(9, 4.2))
for n, c in (("Q-Learning, ε-greedy, α fija", "0.5"), ("Q-Learning, ε-greedy, α decreciente", "#eb6834"), ("Q-Learning, softmax, α decreciente", "#1baf7a")):
    banda(ax, res_fin[n][0]["eval"]["ep"], [r["eval"]["J"] for r in res_fin[n]], c, n)
ax.axhline(J_OPT, color="0.35", ls=":", label=f"Óptimo ({J_OPT:.1f})")
ax.set(title="Efecto del decaimiento de α en la política greedy", xlabel="Episodio", ylabel="Recompensa esperada", ylim=(-90, -62))
ax.legend(loc="lower right"); plt.tight_layout(); plt.show()

# %%
# Evaluación del agente final: 1000 episodios por semilla, con el entorno real de Gymnasium para la primera
ELEGIDA = "Q-Learning, softmax, α decreciente"
sim = np.concatenate([simular(r["Q"], esc(1000), seed=20_000 + i) for i, r in enumerate(res_fin[ELEGIDA])])
print(f"{ELEGIDA} ({len(sim)} episodios simulados)")
print(f"  Recompensa {sim[:, 0].mean():.2f} ± {sim[:, 0].std():.2f} | éxito {100 * sim[:, 1].mean():.2f} % | "
      f"caídas {int(sim[:, 2].sum())} | pasos {sim[:, 3].mean():.1f}")

Q_final, env_test = res_fin[ELEGIDA][0]["Q"], gym.make("CliffWalking-v1", is_slippery=True)
rec = []
for ep in range(esc(500)):
    s, _ = env_test.reset(seed=ep)
    G, fin_ep, k = 0.0, False, 0
    while not fin_ep and k < 2000:
        s, r, fin_ep, _, _ = env_test.step(int(Q_final[s].argmax()))
        G, k = G + r, k + 1
    rec.append(G)
print(f"  Semilla 0 en Gymnasium: {np.mean(rec):.2f} ± {np.std(rec):.2f} ({len(rec)} episodios) | óptimo teórico {J_OPT:.2f}")
evaluar_episodio(env, {s: Q_final[s] for s in range(N_S)}, seed=SEED, max_steps=max_steps, titulo_algoritmo="Agente final")
mostrar_politica({s: Q_final[s] for s in VALIDOS}, titulo_algoritmo="Agente final")
print(f"Estados donde la acción elegida es óptima: {sum(Q_OPT[s].max() - Q_OPT[s, Q_final[s].argmax()] < 1e-6 for s in VALIDOS)}/{len(VALIDOS)}")

# %% [markdown]
# **Decaimiento de α.** Mejora a Q-Learning de −66.6 a **−65.0 con ε-greedy y −64.9 con softmax**, prácticamente el óptimo (−64.7), y elimina la oscilación. Cuesta algo de velocidad al principio: converge hacia el episodio 1650 o 2050, en lugar de 1000. En **SARSA con ε-greedy es contraproducente** (−95.6): α se reduce antes de que ε haya bajado del todo, y Q se queda congelada con los valores de cuando aún exploraba mucho.
#
# **Q-Learning frente a SARSA.** Con softmax y α decreciente quedan muy cerca. Q-Learning acaba algo mejor (−64.9 frente a −65.4), pero SARSA converge antes (episodio 1550 frente a 2050) y obtiene más recompensa mientras entrena (−82.9 frente a −95.8). Se elige Q-Learning porque aquí importa la calidad de la política final y porque depende menos de la política de exploración y de los parámetros. Si contara el coste de entrenar, como en un robot real, SARSA con softmax sería igual de razonable.
#
# **Reward wrapper (−100 → −10).** No hace falta:
# - **Q-Learning** queda igual (−66.4 frente a −66.6).
# - **SARSA con ε-greedy** mejora (−68.2 frente a −79.3), porque el riesgo de explorar pesa menos. Aun así, no alcanza a Q-Learning.
# - **Monte Carlo** empeora (−180.5 frente a −98.5) y vuelve a caerse: casi una vez por episodio. Es el riesgo de cambiar la recompensa: el agente aprende que caer no es tan grave.
#
# **Agente final.** En 10 000 episodios simulados obtiene −65.05, llega siempre a la meta y **no cae ninguna vez**. La semilla 0 se ha comprobado también en el entorno original de Gymnasium (−65.65 en 500 episodios). Elige la acción óptima en 36 de 37 estados; la excepción es la esquina superior izquierda, donde las acciones son casi equivalentes.

# %% [markdown]
# ## 13.1 Ajuste del decaimiento de α y de la DQN
#
# Se justifica el decaimiento elegido con un barrido de α inicial (α₀) y de su factor por episodio, con softmax y 10 000 episodios. También se prueba una DQN con los dos cambios que apuntaba la sección 12: menor tasa de aprendizaje (3·10⁻⁴) y *target* cada 2000 pasos, en 5000 episodios como la base.

# %%
ALFA0, DELTA_ALFA = (0.1, 0.2, 0.5), (0.999, 0.9993, 0.9997)
configs = {("Q-Learning", a, d): ("Q-Learning", fin | SM | dict(alpha=a, alpha_min=0.002, delta_alpha=d if not RAPIDO else d ** 10))
           for a in ALFA0 for d in DELTA_ALFA}
configs["DQN ajustada"] = ("DQN", dict(politica="softmax", n_ep=N_EP, cada=N_EP // 50, gamma=0.99, lr=3e-4, N_target=2000,
                                       **PARAMS_POL["softmax"]))
res_ajuste = correr(configs, n_semillas=2 if RAPIDO else 10)
res_ajuste["DQN base (sección 7)"] = res[("DQN", "softmax")]

tabla_ajuste = pd.DataFrame([{"Configuración": n if isinstance(n, str) else f"Q-Learning, α₀ = {n[1]}, ×{n[2]}", **resumen(r),
                              "Recompensa entrenando": round(np.mean([x["reg"]["recompensa"].mean() for x in r]), 1),
                              "Caídas entrenando": round(np.mean([x["reg"]["caidas"].sum() for x in r]))}
                             for n, r in res_ajuste.items()]).drop(columns=["Tiempo (s)", "Éxito %"])
print((tabla_ajuste).to_string())

# %% [markdown]
# - **La configuración elegida (α₀ = 0.2, ×0.9993) está en la zona buena, no en un punto afinado.** Cinco de las otras ocho combinaciones quedan igual o mejor, todas entre −64.7 y −64.9: a menos de 0.3 puntos del óptimo.
# - **Lo que empeora es que α baje tarde.** Con α₀ = 0.5 y ×0.9997, α todavía vale 0.025 al final y la recompensa se queda en −67.8.
# - **Sí se puede converger antes.** Con α₀ = 0.1 y ×0.999 basta con 1150 episodios en lugar de 2050, pero con el doble de caídas (325 frente a 162). Con α₀ = 0.2 y ×0.999 se baja a 1650 sin más caídas. Se mantiene la configuración inicial porque la calidad final es casi la misma.
# - **La DQN ajustada mejora un poco** (−69.0 frente a −70.6) y oscila menos (3.3 frente a 5.9), pero sigue lejos de Q-Learning. La conclusión no cambia.

# %% [markdown]
# # 14. Dificultades del entorno
#
# **Estocasticidad.** La acción elegida solo se ejecuta 1 de cada 3 veces. Tiene tres efectos:
# - El camino más corto son 13 pasos, pero la mejor política necesita 65 de media.
# - Obliga a políticas poco intuitivas: ↑ junto al acantilado y ← en la salida, para que ningún resbalón acabe en caída. Los cuatro algoritmos lo acaban aprendiendo (mapas de la sección 10).
# - Un episodio suelto no dice casi nada: la recompensa varía ±25 con la misma política. Por eso se evalúa con muchos episodios y varias semillas.
#
# **Exploración costosa.** Cada caída cuesta lo mismo que 100 pasos y además devuelve a la salida. Los primeros episodios son muy largos y muy negativos. Penaliza sobre todo a ε-greedy, que explora sin mirar el valor de las acciones, y a Monte Carlo, que no corrige nada hasta que acaba el episodio.
#
# **Recompensa densa, no escasa.** Hay un −1 en cada paso, así que el agente recibe información desde el principio. En FrozenLake, en cambio, la recompensa es 0 hasta llegar a la meta. Con Q inicial a 0, esta recompensa negativa hace además que el agente explore por sí solo (sección 7.3). En un entorno con recompensa escasa, la política greedy no tendría esa ventaja.
#
# **Episodios sin límite.** El entorno no trae `max_steps`. Sin él, una política que da vueltas no terminaría nunca: Monte Carlo con greedy agota los 2000 pasos en unos 660 de sus 5000 episodios.

# %% [markdown]
# # 15. Justificación de las decisiones (apartado 4.3)
#
# | Decisión | Elección | Justificación con resultados |
# |---|---|---|
# | **Algoritmo** | Q-Learning | Único que converge en todas las semillas con las tres políticas (7.1). Es el que antes estima V* (10) y el menos sensible a los parámetros (9). SARSA con softmax queda a medio punto y aprende antes (13) |
# | **Política** | Softmax | Misma calidad final que ε-greedy con α decreciente (−64.9 y −65.0), pero con mejor recompensa al entrenar: −96 frente a −152 (13) y unas 12 veces menos caídas (7.4) |
# | **α** | 0.2 → 0.002, ×0.9993 por episodio | Con α fija el mejor valor es 0.05, pero oscila. Al reducirla pasa de −66.6 a −64.9 (13). El barrido la sitúa entre las mejores (13.1) |
# | **γ** | 0.99 | Mejor resultado en Q-Learning y en Monte Carlo. La meta está a unos 65 pasos y con γ baja casi no influye (9) |
# | **τ** | 5 → 0.1, ×0.999 por episodio | Con τ₀ = 20 tarda más en converger y con τ mínima = 1 acaba algo peor (9) |
# | **Episodios** | 10 000 | Converge en unos 2000. El resto consolida el resultado mientras baja α |
# | **Discretizar** | No | El entorno ya es discreto: 48 estados y 4 acciones |
# | **Reward wrapper** | No | No mejora a Q-Learning y empeora a Monte Carlo (13) |
# | **Optimizaciones** | Decaimiento de α y τ, `max_steps` = 2000 | El decaimiento está justificado arriba. El límite evita episodios sin fin |
#
# **¿Por qué no greedy, si es la que menos cuesta al entrenar (−69.7)?** Porque acaba peor (−66.7). Deja de explorar en cuanto encuentra una buena ruta, y funciona gracias a que Q = 0 es optimista en este entorno concreto.
#
# **¿Por qué no DQN?** Está pensada para espacios de estados grandes o continuos, donde una tabla no es viable. Aquí da un resultado algo peor, es menos estable y tarda más de 100 veces más. Tendría sentido en LunarLander o MountainCar, sin discretizar el estado.

# %% [markdown]
# # 16. Conclusiones
#
# 1. **Q-Learning es el mejor algoritmo para este problema.** Con softmax y α decreciente alcanza −64.9 ± 0.4, frente a un óptimo de −64.7, con un 100 % de éxito y sin caídas.
# 2. **Con ε-greedy, SARSA cae menos al entrenar, pero da más rodeo.** Con softmax queda a medio punto de Q-Learning y aprende antes.
# 3. **Monte Carlo es el menos adecuado.** Sus objetivos tienen una varianza muy superior a la de los métodos TD y con α alta la política llega a colapsar.
# 4. **La DQN funciona, pero aquí no compensa.** Además, el replay no aportó la mejora esperada: con estados *one-hot*, las ventajas que describe la teoría casi no se notan.
# 5. **La política de exploración también es decisiva.** Con Q-Learning, softmax reduce mucho el coste de explorar, y greedy solo funciona por la inicialización optimista de Q.
#
# **Limitaciones.** Se usan entre 8 y 10 semillas. Las diferencias pequeñas solo son fiables cuando la desviación entre semillas también lo es: es el caso del decaimiento de α en Q-Learning (1.7 puntos, con desviaciones de 0.4 a 0.7), pero no el de las variantes de la DQN. La ventaja de medio punto sobre SARSA es pequeña y debe tomarse con cautela. La DQN se ha ajustado con un barrido pequeño, así que podría mejorar. Los tiempos se midieron con 12 procesos a la vez: sirven para comparar algoritmos, no como valores absolutos.
