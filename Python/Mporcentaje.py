import numpy as np
import scipy.signal as signal
import scipy.linalg as linalg
import matplotlib.pyplot as plt
import matplotlib as mpl
import do_mpc
import casadi as ca

k_t = 10
R = 0.5
V_supply = 5

# Definición de matrices del sistema original
A = np.array([[0, 0, 1, 0],
              [0, 0, 0, 1],
              [0.503, 0, 0, 0],
              [0, -18.73, -2.902, 0]])

B = np.array([[0, 0],
              [0, 0],
              [0.067, 0],
              [0, 0.948]])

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
    lterm=10*(x1-target[0])**2 + 10*(x2-target[1])**2 + 0.1*(x3-target[2])**2 + 0.1*(x4-target[3])**2+0.001 * u1 **2 + 0.001 * u2**2
)

mpc.set_rterm(u1=0.005, u2=0.005)

# Restricciones
mpc.bounds['lower', '_u', 'u1'] = 0
mpc.bounds['upper', '_u', 'u1'] = 100
mpc.bounds['lower', '_u', 'u2'] = 0
mpc.bounds['upper', '_u', 'u2'] = 100

mpc.bounds['lower', '_x', 'x1'] = 0
mpc.bounds['upper', '_x', 'x1'] = 3.14
mpc.bounds['lower', '_x', 'x2'] = 0
mpc.bounds['upper', '_x', 'x2'] = 3.14
mpc.bounds['lower', '_x', 'x3'] = -0.5
mpc.bounds['upper', '_x', 'x3'] = 0.5
mpc.bounds['lower', '_x', 'x4'] = -0.5
mpc.bounds['upper', '_x', 'x4'] = 0.5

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

# Solo 2 gráficos ahora (posición y torque)
fig, ax = plt.subplots(2, 1, figsize=(12, 8))
fig.align_ylabels()

sim_graphics = do_mpc.graphics.Graphics(simulator.data)
mpc_graphics = do_mpc.graphics.Graphics(mpc.data)

# Configurar las líneas para posición (% setpoint)
for g in [sim_graphics, mpc_graphics]:
    g.add_line(var_type='_x', var_name='x1', axis=ax[0], color='red', label='ϴ1 (%)')
    g.add_line(var_type='_x', var_name='x2', axis=ax[0], color='blue', label='ϴ2 (%)')
    # Configurar torque (% máximo)
    g.add_line(var_type='_u', var_name='u1', axis=ax[1], color='orange', label='τ1 (%)')
    g.add_line(var_type='_u', var_name='u2', axis=ax[1], color='brown', label='τ2 (%)')

# Configurar límites del eje Y para posición (0-200%)
ax[0].set_ylim(0, 200)
ax[0].axhline(y=100, color='red', linestyle='--', alpha=0.7)  # Setpoint ϴ1
ax[0].axhline(y=100, color='blue', linestyle='--', alpha=0.7) # Setpoint ϴ2

# Configurar etiquetas
ax[0].set_ylabel('Posición [% setpoint]')
ax[1].set_ylabel('Torque [% máximo]')
ax[1].set_xlabel('Tiempo [s]')

# Configurar leyenda
lines = sim_graphics.result_lines['_x', 'x1'] + sim_graphics.result_lines['_x', 'x2']
ax[0].legend(lines, ['ϴ1','ϴ2'], loc='upper right')

lines = sim_graphics.result_lines['_u', 'u1'] + sim_graphics.result_lines['_u', 'u2']
ax[1].legend(lines, ['τ1','τ2'], loc='upper right')

plt.tight_layout()

# Simulación con perturbación
rampa_duracion = 3  # segundos
rampa_pasos = int(rampa_duracion / Ts)  # Número de pasos de simulación para la rampa
perturbacion_max = 0.75 # Valor máximo de la perturbación

rampa_activa = False
paso_inicio_rampa = 0

for i in range(50):
    # 1. Perturbación en POSICIONES (x1, x2) - Tipo rampa
 #   if i == 15:
#        target = np.array([[1], [1], [0], [0]])
#        rampa_activa = True
 #       paso_inicio_rampa = i
 #       perturbation_pos = 0
 #   elif rampa_activa and (i - paso_inicio_rampa) < rampa_pasos:
 #       perturbation_pos = perturbacion_max * (i - paso_inicio_rampa) / rampa_pasos
 #   else:
 #       rampa_activa = False
 #       perturbation_pos = 0
    
 #   x0_np = simulator.x0.cat.full()
 #   x0_np[0] += perturbation_pos
  #  x0_np[1] += perturbation_pos
  #  simulator.x0 = x0_np

    # 2. Perturbación en TORQUE (u1, u2)
    if i == 30 or i == 42:
        perturbation_u = 25
    else:
        perturbation_u = 0

    u = mpc.make_step(simulator.x0)
    u[0] += perturbation_u
    u[1] += perturbation_u
    
    simulator.make_step(u)

    # Convertir datos a porcentaje para graficar
    time = simulator.data['_time']
    x1_data = simulator.data['_x', 'x1']
    x2_data = simulator.data['_x', 'x2']
    u1_data = simulator.data['_u', 'u1']
    u2_data = simulator.data['_u', 'u2']
    
    # Convertir a porcentajes
    x1_percent = (x1_data / target[0,0]) * 100
    x2_percent = (x2_data / target[1,0]) * 100
    u1_percent = (u1_data / 100) * 100  # 100% = 100 Nm
    u2_percent = (u2_data / 100) * 100  # 100% = 100 Nm
    
    # Actualizar gráficos directamente
    for line in sim_graphics.result_lines['_x', 'x1']:
        line.set_data(time, x1_percent)
    for line in sim_graphics.result_lines['_x', 'x2']:
        line.set_data(time, x2_percent)
    for line in sim_graphics.result_lines['_u', 'u1']:
        line.set_data(time, u1_percent)
    for line in sim_graphics.result_lines['_u', 'u2']:
        line.set_data(time, u2_percent)
    
    # Actualizar predicciones
    mpc_graphics.plot_predictions()
    mpc_graphics.reset_axes()
    
    fig.canvas.draw()
    plt.pause(0.01)

plt.show()