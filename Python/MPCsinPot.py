import numpy as np
import scipy.signal as signal
import scipy.linalg as linalg
import matplotlib.pyplot as plt
import matplotlib as mpl
import do_mpc
import casadi as ca

k_t = 10
R = 0.5
V_supply = 0.5

# Definición de matrices del sistema original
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

# Verificación de estabilidad antes del control
eig_A = np.linalg.eigvals(A)
print("Eigenvalores de A (antes de control):", eig_A)

# Aplicación de control por realimentación de estado (LQR)
Q = np.array([[10, 0, 0, 0],
              [0, 10, 0, 0],
              [0, 0, 1, 0],
              [0, 0, 0, 1]])

R_lqr = np.array([[0.1, 0],
                 [0, 0.1]])

X = linalg.solve_continuous_are(A, B, Q, R_lqr)
K = np.linalg.inv(R_lqr) @ B.T @ X

# Sistema estabilizado
A_ctrl = A - B @ K
print("Eigenvalores de A (después de control):", np.linalg.eigvals(A_ctrl))

# Discretización del sistema
Ts = 0.4
sys_discrete = signal.cont2discrete((A_ctrl, B, C, D), Ts, method='zoh')
Ad, Bd, Cd, Dd, _ = sys_discrete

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

# Ecuaciones de estado
x_next = ca.mtimes(Ad, ca.vertcat(x1, x2, x3, x4)) + ca.mtimes(Bd, ca.vertcat(u1, u2))
model.set_rhs('x1', x_next[0])
model.set_rhs('x2', x_next[1])
model.set_rhs('x3', x_next[2])
model.set_rhs('x4', x_next[3])
model.setup()

# Configuración del MPC
mpc = do_mpc.controller.MPC(model)
mpc.settings.n_horizon = 15
mpc.settings.t_step = Ts
mpc.settings.state_discretization = 'discrete'
mpc.settings.store_full_solution = True

# Setpoints
target = np.array([[1.57], [1.57], [0], [0]])

# Función de costo
mpc.set_objective(
    mterm=300*(x1-target[0])**2 + 300*(x2-target[1])**2 + 1*(x3-target[2])**2 + 1*(x4-target[3])**2,
    lterm=10*(x1-target[0])**2 + 10*(x2-target[1])**2 + 0.1*(x3-target[2])**2 + 0.1*(x4-target[3])**2 + 0.005*u1**2+0.005*u2**2
)

mpc.set_rterm(u1=0.01, u2=0.01)

# Restricciones
mpc.bounds['lower', '_u', 'u1'] = 0
mpc.bounds['upper', '_u', 'u1'] = 100
mpc.bounds['lower', '_u', 'u2'] = 0
mpc.bounds['upper', '_u', 'u2'] = 100

mpc.bounds['lower', '_x', 'x1'] = 0
mpc.bounds['upper', '_x', 'x1'] = 3.14
mpc.bounds['lower', '_x', 'x2'] = 0
mpc.bounds['upper', '_x', 'x2'] = 3.14
mpc.bounds['lower', '_x', 'x3'] = -2.0
mpc.bounds['upper', '_x', 'x3'] = 2.0
mpc.bounds['lower', '_x', 'x4'] = -2.0
mpc.bounds['upper', '_x', 'x4'] = 2.0

mpc.setup()

# Simulador
simulator = do_mpc.simulator.Simulator(model)
simulator.settings.t_step = Ts
simulator.setup()

# Condiciones iniciales
x0 = np.array([[0.1], [0.1], [0], [0]])
u0 = np.zeros((2,1))
simulator.x0 = x0
simulator.u0 = u0
mpc.x0 = x0
mpc.u0 = u0
mpc.set_initial_guess()

# Configuración de gráficos
mpl.rcParams['font.size'] = 12
mpl.rcParams['lines.linewidth'] = 2
mpl.rcParams['axes.grid'] = True

fig, ax = plt.subplots(4, 1, figsize=(12, 16))
fig.align_ylabels()

sim_graphics = do_mpc.graphics.Graphics(simulator.data)
mpc_graphics = do_mpc.graphics.Graphics(mpc.data)

for g in [sim_graphics, mpc_graphics]:
    g.add_line(var_type='_x', var_name='x1', axis=ax[0], color='red', label='Posición x1')
    g.add_line(var_type='_x', var_name='x2', axis=ax[0], color='blue', label='Posición x2')
    g.add_line(var_type='_x', var_name='x3', axis=ax[1], color='green', label='Velocidad x3')
    g.add_line(var_type='_x', var_name='x4', axis=ax[1], color='purple', label='Velocidad x4')
    g.add_line(var_type='_u', var_name='u1', axis=ax[2], color='orange', label='Control u1')
    g.add_line(var_type='_u', var_name='u2', axis=ax[2], color='brown', label='Control u2')

# Configurar gráfico de potencia
power_data = np.zeros(50)
time_points = np.arange(0, 50*Ts, Ts)
power_line, = ax[3].plot(time_points, power_data, 'k-', label='Potencia total')
ax[3].set_ylabel('Potencia [W]')
ax[3].set_xlabel('Tiempo [s]')
ax[3].grid(True)

# Líneas de setpoint
ax[0].axhline(y=target[0], color='red', linestyle='--', alpha=0.7)
ax[0].axhline(y=target[1], color='blue', linestyle='--', alpha=0.7)
ax[1].axhline(y=target[2], color='green', linestyle='--', alpha=0.7)
ax[1].axhline(y=target[3], color='purple', linestyle='--', alpha=0.7)

ax[0].set_ylabel('Posición [rad]')
ax[1].set_ylabel('Velocidad [rad/s]')
ax[2].set_ylabel('Torque [Nm]')

# Simulación
for i in range(30):
    u = mpc.make_step(simulator.x0)
    simulator.make_step(u)
    
    # Cálculo de potencia - extraemos los valores escalares de u
    u1_val = float(u[0][0])  # Accedemos al elemento [0,0] del array
    u2_val = float(u[1][0])  # Accedemos al elemento [0,0] del array
    
    I1 = u1_val/k_t
    I2 = u2_val/k_t
    P1 = V_supply*abs(I1) + (I1**2)*R
    P2 = V_supply*abs(I2) + (I2**2)*R
    P_total = P1 + P2
    
    # Actualizar array de potencia
    power_data[i] = P_total
    
    # Actualizar gráficos
    sim_graphics.plot_results()
    mpc_graphics.plot_predictions()
    mpc_graphics.reset_axes()
    
    power_line.set_ydata(power_data)
    
    if P_total > ax[3].get_ylim()[1] or P_total < ax[3].get_ylim()[0]:
        ax[3].set_ylim(0, max(power_data)*1.1)
    
    fig.canvas.draw()
    plt.pause(0.01)
    
    mpc_graphics.clear()

# Resultados finales
print("\nResumen de potencia:")
print(f"Potencia máxima: {max(power_data):.2f} W")
print(f"Potencia promedio: {np.mean(power_data):.2f} W")

plt.ioff()
plt.tight_layout()
plt.show()