import numpy as np
import scipy.signal as signal
import scipy.linalg as linalg
import matplotlib.pyplot as plt
import do_mpc
import casadi as ca

# Definición de matrices del sistema original
A = np.array([[0, 0, 1, 0],
              [0, 0, 0, 1],
              [0.503, 0, 0, 0],
              [0, -18.73, -29.02, 0]])

B = np.array([[0, 0],
              [0, 0],
              [0.0067, 0],
              [0, 0.548]])

C = np.array([[1, 0, 0, 0],
              [0, 1, 0, 0],
              [0, 0, 1, 0],
              [0, 0, 0, 1]])

D = np.zeros((4,2))

# Verificación de estabilidad antes del control
eig_A = np.linalg.eigvals(A)
print("Eigenvalores de A (antes de control):", eig_A)

# Aplicación de control por realimentación de estado (LQR)
Q = np.eye(4)  # Matriz de ponderación de estados
R = np.eye(2)  # Matriz de ponderación de control
X = linalg.solve_continuous_are(A, B, Q, R)  # Resolver ecuación de Ricatti
K = np.linalg.inv(R) @ B.T @ X  # Ganancia óptima LQR

# Aplicamos la realimentación para estabilizar el sistema
A_ctrl = A - B @ K
print("Eigenvalores de A (después de control):", np.linalg.eigvals(A_ctrl))

# Discretización del sistema estabilizado
Ts = 0.2  # Tiempo de muestreo
sys_discrete = signal.cont2discrete((A_ctrl, B, C, D), Ts, method='zoh')
Ad, Bd, Cd, Dd, _ = sys_discrete  # Matrices discretizadas

# Definir modelo en do-mpc
model = do_mpc.model.Model('discrete')

# Estados
x1 = model.set_variable(var_type='_x', var_name='x1', shape=(1,1))
x2 = model.set_variable(var_type='_x', var_name='x2', shape=(1,1))
x3 = model.set_variable(var_type='_x', var_name='x3', shape=(1,1))
x4 = model.set_variable(var_type='_x', var_name='x4', shape=(1,1))

# Variables de control
u1 = model.set_variable(var_type='_u', var_name='u1', shape=(1,1))
u2 = model.set_variable(var_type='_u', var_name='u2', shape=(1,1))

# Convertir las ecuaciones a expresiones CasADi
x_next = Ad @ ca.vertcat(x1, x2, x3, x4) + Bd @ ca.vertcat(u1, u2)

# Establecer las ecuaciones de estado usando CasADi en `set_rhs()`
model.set_rhs('x1', x_next[0])
model.set_rhs('x2', x_next[1])
model.set_rhs('x3', x_next[2])
model.set_rhs('x4', x_next[3])

# Configurar el modelo
model.setup()

# Configuración del controlador MPC
mpc = do_mpc.controller.MPC(model)
mpc.settings.n_horizon = 5  # Horizonte de predicción
mpc.settings.t_step = Ts  # Tiempo de muestreo
mpc.settings.state_discretization = 'discrete'
mpc.settings.nl_cons = 'soft'

# Configuración de función de costo (optimización)
mpc.set_objective(mterm=(x1**2 + x2**2), lterm=(x1**2 + x2**2))
mpc.set_rterm(u1=0.1, u2=0.1)  # Penalización en la variación de entrada

# Establecer restricciones en las entradas
mpc.bounds['lower', '_u', 'u1'] = -3
mpc.bounds['upper', '_u', 'u1'] = 3
mpc.bounds['lower', '_u', 'u2'] = -3
mpc.bounds['upper', '_u', 'u2'] = 3

# Configurar el controlador
mpc.setup()

# Simulación del sistema con MPC
simulator = do_mpc.simulator.Simulator(model)
simulator.settings.t_step = Ts
simulator.setup()

# Estado inicial asegurando dimensiones correctas
x0 = np.zeros((4,1))  # Estado inicial con forma (4,1)

simulator.x0 = x0
mpc.x0 = x0


# Variables para almacenar los datos de la simulación
T_sim = 20
N_steps = int(T_sim / Ts)
u_log = []
x_log = [x0]  # Estado inicial correctamente dimensionado

# Bucle de simulación en lazo cerrado
for _ in range(N_steps):
    u_mpc = mpc.make_step(x_log[-1])  # Obtener acción de control
    simulator.u0 = u_mpc  # Aplicar acción al simulador
    x_next = simulator.make_step(u_mpc)  # Obtener nuevo estado

    # Asegurar dimensiones correctas en cada iteración
    x_log.append(np.array(x_next).reshape(4,1))  # Estado como (4,1)
    u_log.append(np.array(u_mpc).reshape(2,1))  # Entrada como (2,1)

# Convertir listas en matrices numpy para visualización
x_log = np.hstack(x_log)  # Concatenar estados en matriz
u_log = np.vstack(u_log)  # Concatenar entradas en matriz

# Graficar resultados
t_out = np.arange(0, T_sim, Ts)


# Transponer x_log para que coincida con t_out
x_log_correcto = x_log.T  # Ahora su forma es (101, 4)

# Recortar para igualar dimensiones con t_out
x_log_correcto = x_log_correcto[:len(t_out), :]  # Asegurar que tenga (100, 4)

# Graficar resultados
plt.figure(figsize=(10, 6))

plt.subplot(2, 1, 1)
plt.plot(t_out, x_log_correcto[:, 0], 'b', linewidth=2, label="Salida k1")
plt.xlabel("Tiempo (s)")
plt.ylabel("Salida k1")
plt.title("MPC - Respuesta de k1 (Sistema Estabilizado)")
plt.legend()
plt.grid()

plt.subplot(2, 1, 2)
plt.plot(t_out, x_log_correcto[:, 1], 'r', linewidth=2, label="Salida k2")
plt.xlabel("Tiempo (s)")
plt.ylabel("Salida k2")
plt.title("MPC - Respuesta de k2 (Sistema Estabilizado)")
plt.legend()
plt.grid()

plt.show()
