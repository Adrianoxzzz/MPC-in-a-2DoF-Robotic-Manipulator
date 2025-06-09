import numpy as np
import scipy.signal as signal
import scipy.linalg as linalg
import matplotlib.pyplot as plt
import matplotlib as mpl
import do_mpc
import casadi as ca

# ==============================================
# 1. PARÁMETROS DEL SISTEMA Y DEL MOTOR
# ==============================================
V_supply = 48.0  # Voltaje de alimentación [V]
k_t = 0.1        # Constante de torque [Nm/A]
R = 0.5          # Resistencia [Ω]
max_current = 20  # Corriente máxima [A]
max_torque = max_current * k_t  # Torque máximo [Nm]

# ==============================================
# 2. MODELO DEL SISTEMA
# ==============================================
A = np.array([[0, 0, 1, 0],
              [0, 0, 0, 1],
              [0.503, 0, 0, 0],
              [0, -18.73, -2.902, 0]])

B = np.array([[0, 0],
              [0, 0],
              [0.0067, 0],
              [0, 0.548]])

C = np.eye(4)
D = np.zeros((4,2))

# Verificación de estabilidad
eig_A = np.linalg.eigvals(A)
print("Eigenvalores de A (antes de control):", eig_A)

# ==============================================
# 3. DISEÑO DEL CONTROLADOR LQR
# ==============================================
Q = np.array([[10, 0, 0, 0],
              [0, 10, 0, 0],
              [0, 0, 1, 0],
              [0, 0, 0, 1]])

R_lqr = np.array([[0.1, 0],
                 [0, 0.1]])

X = linalg.solve_continuous_are(A, B, Q, R_lqr)
K = np.linalg.inv(R_lqr) @ B.T @ X
A_ctrl = A - B @ K

print("Eigenvalores de A (después de control LQR):", np.linalg.eigvals(A_ctrl))

# ==============================================
# 4. DISCRETIZACIÓN
# ==============================================
Ts = 0.4  # Tiempo de muestreo [s]
sys_discrete = signal.cont2discrete((A_ctrl, B, C, D), Ts, method='zoh')
Ad, Bd, Cd, Dd, _ = sys_discrete

# ==============================================
# 5. MODELO DO-MPC
# ==============================================
model = do_mpc.model.Model('discrete')

# Estados
x1 = model.set_variable(var_type='_x', var_name='x1', shape=(1,1))
x2 = model.set_variable(var_type='_x', var_name='x2', shape=(1,1))
x3 = model.set_variable(var_type='_x', var_name='x3', shape=(1,1))
x4 = model.set_variable(var_type='_x', var_name='x4', shape=(1,1))

# Variables de control
u1 = model.set_variable(var_type='_u', var_name='u1', shape=(1,1))
u2 = model.set_variable(var_type='_u', var_name='u2', shape=(1,1))

# Ecuaciones de estado
x_next = ca.mtimes(Ad, ca.vertcat(x1, x2, x3, x4)) + ca.mtimes(Bd, ca.vertcat(u1, u2))
model.set_rhs('x1', x_next[0])
model.set_rhs('x2', x_next[1])
model.set_rhs('x3', x_next[2])
model.set_rhs('x4', x_next[3])

# Cálculo de potencia (variables auxiliares)
I1 = u1/k_t
I2 = u2/k_t
P1 = V_supply*I1 + (I1**2)*R
P2 = V_supply*I2 + (I2**2)*R
P_total = P1 + P2

# Crear función para calcular la potencia
P_total_func = ca.Function('P_total_func', [x1, x2, x3, x4, u1, u2], [P_total])

model.set_expression('P_total', P_total)
model.setup()

# ==============================================
# 6. CONFIGURACIÓN MPC
# ==============================================
mpc = do_mpc.controller.MPC(model)
mpc.settings.n_horizon = 30
mpc.settings.t_step = Ts
mpc.settings.state_discretization = 'discrete'
mpc.settings.store_full_solution = True

# Setpoints
target = np.array([[1.57], [1.57], [0], [0]])  # x1, x2, x3, x4

# Función de costo
mpc.set_objective(
    mterm=100*(x1-target[0])**2 + 100*(x2-target[1])**2 + 1*(x3-target[2])**2 + 1*(x4-target[3])**2,
    lterm=(10*(x1-target[0])**2 + 10*(x2-target[1])**2 + 
          0.1*(x3-target[2])**2 + 0.1*(x4-target[3])**2 + 
          0.05*(V_supply*(u1/k_t) + (u1/k_t)**2*R + 0.05*(V_supply*(u2/k_t) + (u2/k_t)**2*R))  # Peso reducido para potencia
))

mpc.set_rterm(u1=0.0001, u2=0.0001)

# Restricciones
mpc.bounds['lower','_u','u1'] = 0
mpc.bounds['upper','_u','u1'] = max_torque
mpc.bounds['lower','_u','u2'] = 0
mpc.bounds['upper','_u','u2'] = max_torque

mpc.bounds['lower','_x','x1'] = 0
mpc.bounds['upper','_x','x1'] = 3.14
mpc.bounds['lower','_x','x2'] = 0
mpc.bounds['upper','_x','x2'] = 3.14
mpc.bounds['lower','_x','x3'] = -5.0
mpc.bounds['upper','_x','x3'] = 5.0
mpc.bounds['lower','_x','x4'] = -5.0
mpc.bounds['upper','_x','x4'] = 5.0

mpc.setup()

# ==============================================
# 7. CONFIGURACIÓN DEL SIMULADOR
# ==============================================
simulator = do_mpc.simulator.Simulator(model)
simulator.settings.t_step = Ts
simulator.setup()

# Condiciones iniciales
x0 = np.array([[0.1], [0.1], [0], [0]])  # Pequeño offset inicial
u0 = np.zeros((2,1))
simulator.x0 = x0
simulator.u0 = u0
mpc.x0 = x0
mpc.u0 = u0
mpc.set_initial_guess()

# ==============================================
# 8. CONFIGURACIÓN DE GRÁFICOS
# ==============================================
plt.ion()
fig, ax = plt.subplots(4, 1, figsize=(12, 14))
fig.align_ylabels()

# Configuración de gráficos
sim_graphics = do_mpc.graphics.Graphics(simulator.data)
mpc_graphics = do_mpc.graphics.Graphics(mpc.data)

# Configurar gráficos de estados y controles
sim_graphics.add_line(var_type='_x', var_name='x1', axis=ax[0], color='red', label='Posición x1')
sim_graphics.add_line(var_type='_x', var_name='x2', axis=ax[0], color='blue', label='Posición x2')
sim_graphics.add_line(var_type='_x', var_name='x3', axis=ax[1], color='green', label='Velocidad x3')
sim_graphics.add_line(var_type='_x', var_name='x4', axis=ax[1], color='purple', label='Velocidad x4')
sim_graphics.add_line(var_type='_u', var_name='u1', axis=ax[2], color='orange', label='Torque u1')
sim_graphics.add_line(var_type='_u', var_name='u2', axis=ax[2], color='brown', label='Torque u2')

# Gráfico de potencia
power_line = ax[3].plot([], [], color='black', label='Potencia total')[0]
ax[3].set_ylabel('Potencia [W]')
ax[3].set_xlabel('Tiempo [s]')
ax[3].legend(loc='upper right')

# Líneas de setpoint
ax[0].axhline(y=target[0], color='red', linestyle='--', alpha=0.7, label='Setpoint x1')
ax[0].axhline(y=target[1], color='blue', linestyle='--', alpha=0.7, label='Setpoint x2')
ax[1].axhline(y=target[2], color='green', linestyle='--', alpha=0.7, label='Setpoint x3')
ax[1].axhline(y=target[3], color='purple', linestyle='--', alpha=0.7, label='Setpoint x4')

# Etiquetas y leyendas
ax[0].set_ylabel('Posición [rad]')
ax[1].set_ylabel('Velocidad [rad/s]')
ax[2].set_ylabel('Torque [Nm]')
ax[0].legend(loc='upper right')
ax[1].legend(loc='upper right')
ax[2].legend(loc='upper right')

# ==============================================
# 9. SIMULACIÓN
# ==============================================
power_data = []
time_data = []

for i in range(200):  # Aumentamos el número de iteraciones
    u = mpc.make_step(simulator.x0)
    simulator.make_step(u)
    
    # Calcular potencia usando la función creada
    current_x = simulator.x0
    current_u = u
    current_power = float(P_total_func(
        current_x[0], current_x[1], current_x[2], current_x[3],
        current_u[0], current_u[1]
    ))
    power_data.append(current_power)
    time_data.append(i*Ts)
    
    # Actualizar gráficos cada 5 iteraciones para mejor rendimiento
    if i % 5 == 0:
        sim_graphics.plot_results()
        
        # Actualizar gráfico de potencia
        power_line.set_data(time_data, power_data)
        ax[3].relim()
        ax[3].autoscale_view()
        
        # Dibujar
        fig.canvas.draw()
        plt.pause(0.01)

# ==============================================
# 10. RESULTADOS FINALES
# ==============================================
plt.ioff()
plt.tight_layout()

# Métricas de desempeño
print("\nResultados finales:")
print(f"Posición x1 final: {float(simulator.data['_x',-1][0]):.4f} rad (Setpoint: {target[0][0]} rad)")
print(f"Posición x2 final: {float(simulator.data['_x',-1][1]):.4f} rad (Setpoint: {target[1][0]} rad)")
print(f"Potencia máxima: {max(power_data):.2f} W")
print(f"Potencia promedio: {np.mean(power_data):.2f} W")
print(f"Energía total: {np.trapz(power_data, time_data)/3600:.4f} Wh")

# Mostrar todos los gráficos
plt.show()