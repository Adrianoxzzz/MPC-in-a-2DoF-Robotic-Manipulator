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
rad = 0.09
Et = 0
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

nlpsol_opts = {
        'ipopt.print_level': 0,       # Nivel de verbosidad de IPOPT (0 = silencioso)
        'ipopt.sb': 'yes',            # Suprime el banner de inicio de IPOPT
        'print_time': 0,              # No mostrar tiempo de ejecución
        'ipopt.max_iter': 200,
        'ipopt.acceptable_constr_viol_tol': 1e-6,  # Tolerancia más estricta
         'ipopt.acceptable_tol': 1e-6,

    }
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
mpc.settings.n_robust=1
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

fig, ax = plt.subplots(4, 1, figsize=(12, 16))
fig.align_ylabels()

sim_graphics = do_mpc.graphics.Graphics(simulator.data)
mpc_graphics = do_mpc.graphics.Graphics(mpc.data)

# Configurar las líneas con sus etiquetas
for g in [sim_graphics, mpc_graphics]:
    g.add_line(var_type='_x', var_name='x1', axis=ax[0], color='red', label='ϴ1')
    g.add_line(var_type='_x', var_name='x2', axis=ax[0], color='blue', label='ϴ2')
    g.add_line(var_type='_x', var_name='x3', axis=ax[1], color='green', label='V1')
    g.add_line(var_type='_x', var_name='x4', axis=ax[1], color='purple', label='V2')
    g.add_line(var_type='_u', var_name='u1', axis=ax[2], color='orange', label='τ1')
    g.add_line(var_type='_u', var_name='u2', axis=ax[2], color='brown', label='τ2')

# Configurar gráfico de potencia
power_data = np.zeros(50)
Energy = np.zeros(50)
time_points = np.arange(0, 50*Ts, Ts)

# Configurar líneas de setpoint (sin aparecer en leyenda)
ax[0].axhline(y=target[0], color='red', linestyle='--', alpha=0.7)
ax[0].axhline(y=target[1], color='blue', linestyle='--', alpha=0.7)
ax[1].axhline(y=target[2], color='green', linestyle='--', alpha=0.7)
ax[1].axhline(y=target[3], color='purple', linestyle='--', alpha=0.7)

lines = sim_graphics.result_lines['_x', 'x1'] + sim_graphics.result_lines['_x', 'x2'] + \
        sim_graphics.result_lines['_x', 'x3'] + sim_graphics.result_lines['_x', 'x4']
labels_position = ['x1', 'x2', 'v1', 'v2']


# Posicionar la leyenda FUERA de la gráfica para el primer subplot
ax[0].legend(lines, ['ϴ1','ϴ2'], title='Inputs', loc='upper left', bbox_to_anchor=(1.05, 1))

lines = sim_graphics.result_lines['_x', 'x3'] + sim_graphics.result_lines['_x', 'x4']
# Posicionar la leyenda FUERA de la gráfica para el segundo subplot
ax[1].legend(lines, ['V1', 'V2'], title='Velocities', loc='upper left', bbox_to_anchor=(1.05, 1))

# Obtener los objetos de línea para el segundo subplot
lines = sim_graphics.result_lines['_u', 'u1'] + sim_graphics.result_lines['_u', 'u2']
ax[2].legend(lines, ['τ1', 'τ2'], title='Torques', loc='upper left', bbox_to_anchor=(1.05, 1))

ax[3].legend('Energía Consumida', title='Potencia', loc='upper left', bbox_to_anchor=(1.05, 1))
# Configurar etiquetas de ejes
ax[0].set_ylabel('Posición [rad]')
ax[1].set_ylabel('Velocidad [rad/s]')
ax[2].set_ylabel('Torque [kgf/mm]')

# Crear leyendas unificadas fuera del gráfico
handles1, labels1 = ax[0].get_legend_handles_labels()
handles2, labels2 = ax[1].get_legend_handles_labels()
handles3, labels3 = ax[2].get_legend_handles_labels()
handles4, labels4 = ax[3].get_legend_handles_labels()

# Posicionar todas las leyendas a la derecha
fig.legend(handles1 + handles2 + handles3 + handles4,
           labels1 + labels2 + labels3 + labels4,
           loc='center right',
           bbox_to_anchor=(1.15, 0.5),
           title="Leyenda")

# Ajustar el layout para hacer espacio para la leyenda
plt.tight_layout(rect=[0, 0, 0.85, 1])

# ... (resto de tu código de simulación permanece igual)



for i in range(50):

    # Extraer y modificar el estado actual
    x0_np = simulator.x0.cat.full()

    simulator.x0 = x0_np

    # Calcular acción de control (u ya es NumPy)
    u = mpc.make_step(simulator.x0)
    
    # Aplicar perturbación (u es NumPy, no necesita conversión)

    
    # Simular el sistema
    simulator.make_step(u)

    # Cálculo de potencia
    u1_val = float(u[0])
    u2_val = float(u[1])
    v1_val = float(x0_np[2])
    v2_val = float(x0_np[3])
    I1 = u1_val / k_t
    I2 = u2_val / k_t
    E1 = u1_val * abs(v1_val) + R * (u1_val/k_t)**2
    E2 = u2_val * abs(v2_val) + R * (u2_val/k_t)**2
    E_total = E1 + E2
    power_data[i] = E_total
    Et += E_total
    Energy[i] = Et

    # Actualizar gráficos
    sim_graphics.plot_results()
    mpc_graphics.plot_predictions()
    mpc_graphics.reset_axes()
    
    # Ajustar límites dinámicos
    current_max_power = max(Energy[:i+1])
    ax[3].set_ylim(0, current_max_power * 1.1)


import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import matplotlib as mpl
from matplotlib.patches import Patch
import time

# Configuración de gráficos
mpl.rcParams['font.size'] = 12
mpl.rcParams['lines.linewidth'] = 2
mpl.rcParams['axes.grid'] = True
Et =0
# Función para calcular tiempo de establecimiento
def calcular_tiempo_establecimiento(tiempo, señal, setpoint, margen=0.1):
    """Calcula el tiempo de establecimiento para una señal"""
    dentro_limite = np.where(np.abs(señal - setpoint) < margen)[0]
    if len(dentro_limite) > 0:
        return tiempo[dentro_limite[0]]
    return tiempo[-1]

# Clase para implementar el protected setpoint
class ProtectedSetpoint:
    def __init__(self, initial_value=0, max_rate=0.1, smooth_factor=0.2):
        self.value = initial_value
        self.target = initial_value
        self.max_rate = max_rate  # Tasa máxima de cambio (rad/s)
        self.smooth_factor = smooth_factor  # Factor de suavizado
        
    def update(self, new_target, dt):
        # Suavizado del cambio de setpoint
        self.target = new_target
        
        # Limitar la tasa de cambio
        desired_change = self.target - self.value
        max_allowed_change = self.max_rate * dt
        limited_change = np.clip(desired_change, -max_allowed_change, max_allowed_change)
        
        # Aplicar cambio con suavizado adicional
        self.value += limited_change * self.smooth_factor
        
        return self.value

# Definición del sistema controlado con límites de torque
def sistema_linealizado(t, x, setpoint1, setpoint2):
    # Parámetros PD originales
    Kp1 = 180
    Kd1 = 100
    Kp2 = 280
    Kd2 = 100
    
    # Términos de feedforward mejorados
    ff1 = (0.503*setpoint1)/0.067 + 0.1*np.sign(setpoint1 - x[0])  # Término de compensación
    ff2 = (18.73*setpoint2)/0.948 + 0.1*np.sign(setpoint2 - x[1])  # Término de compensación
    
    # Ley de control PD con feedforward mejorado
    u1 = ff1 - Kp1*(x[0]-setpoint1) - Kd1*x[2]
    u2 = ff2 - Kp2*(x[1]-setpoint2) - Kd2*x[3]
    
    # Aplicar límites de torque
    u1 = np.clip(u1, -50, 50)
    u2 = np.clip(u2, -50, 50)
    
    # Resto de la dinámica del sistema
    dx1 = x[2]
    dx2 = x[3]
    dx3 = 0.503*x[0] + 0.067*u1
    dx4 = -18.73*x[1] - 2.902*x[2] + 0.584*u2
    
    return [dx1, dx2, dx3, dx4]

# Parámetros de simulación
num_trayectorias = 1
duracion_trayectoria = 20  # Duración de cada trayectoria en segundos
t_span_total = (0, num_trayectorias * duracion_trayectoria)
t_eval = np.linspace(*t_span_total, 50 * num_trayectorias)  # Puntos de evaluación

# Generar setpoints para cada trayectoria
setpoints_theta1 = [1.57]
setpoints_theta2 = [1.57]

# Condición inicial
x0 = [0.1, 0.1, 0, 0]  # Condiciones iniciales [θ1, θ2, ω1, ω2]

# Inicializar protected setpoints
protected_sp1 = ProtectedSetpoint(initial_value=x0[0], max_rate=0.5, smooth_factor=0.3)
protected_sp2 = ProtectedSetpoint(initial_value=x0[1], max_rate=0.5, smooth_factor=0.3)

# Función para manejar los setpoints según el tiempo
def get_setpoints(t):
    idx = int(t // duracion_trayectoria)
    idx = min(idx, num_trayectorias-1)
    return setpoints_theta1[idx], setpoints_theta2[idx]

# Función wrapper para solve_ivp con protected setpoints
def sistema_wrapper(t, x):
    raw_sp1, raw_sp2 = get_setpoints(t)
    
    # Actualizar protected setpoints
    dt = t_eval[1] - t_eval[0] if t > 0 else 0.001
    protected_sp1_value = protected_sp1.update(raw_sp1, dt)
    protected_sp2_value = protected_sp2.update(raw_sp2, dt)
    
    return sistema_linealizado(t, x, protected_sp1_value, protected_sp2_value)
start_time = time.time()
# Simular el sistema con múltiples trayectorias
sol = solve_ivp(sistema_wrapper, t_span_total, x0, t_eval=t_eval)

# También necesitamos registrar los protected setpoints para graficar
protected_sp1_history = []
protected_sp2_history = []
raw_sp1_history = []
raw_sp2_history = []

for t in sol.t:
    raw_sp1, raw_sp2 = get_setpoints(t)
    dt = t_eval[1] - t_eval[0] if t > 0 else 0.001
    protected_sp1_history.append(protected_sp1.update(raw_sp1, dt))
    protected_sp2_history.append(protected_sp2.update(raw_sp2, dt))
    raw_sp1_history.append(raw_sp1)
    raw_sp2_history.append(raw_sp2)

# Parámetros para cálculo de potencia
k_t = 10  # Constante de torque (N.m/A)
R = 0.5   # Resistencia (Ω)
V_supply = 5  # Voltaje de alimentación (V)

# Calcular señales de control y potencia
u1_vals = []
u2_vals = []
power_vals = []
prev_u1, prev_u2 = 0, 0

for i, t in enumerate(sol.t):
    x = sol.y[:,i]
    protected_sp1_value = protected_sp1_history[i]
    protected_sp2_value = protected_sp2_history[i]
    # Control PD con suavizado progresivo
    if i == 0:
        u1, u2 = 0, 0
    else:
        u1 = np.clip(-200* (x[0] - protected_sp1_value) - 180 * x[2], -50, 50)
        u2 = np.clip(-200 * (x[1] - protected_sp2_value) - 120 * x[3], -50, 50)
        
        # Suavizado adaptativo (más suave al inicio)
        factor = 0.8 if i < 10 else 0.5
        u1 = factor*prev_u1 + (1-factor)*u1
        u2 = factor*prev_u2 + (1-factor)*u2
    
    prev_u1, prev_u2 = u1, u2
    
    # Cálculo de potencia

    E1 = abs(u1) * abs(sol.y[2,i]) + R * (abs(u1) /k_t)**2
    E2 = abs(u2)* abs(sol.y[3,i]) + R * (abs(u2)/k_t)**2
    E_total = E1 + E2
    Et += E_total
    print(u1,"--",u2,"--",sol.y[2,i])
    u1_vals.append(u1)
    u2_vals.append(u2)
    power_vals.append(Et)

plt.figure(figsize=(10, 6))
plt.plot(time_points, Energy, 'r-', label='Controlador PID')
plt.plot(time_points, power_vals, 'b--', label='Controlador MPC')
plt.title('Energía Consumida por el sistema durante una trayectoria', fontsize=14)
plt.xlabel('Tiempo (s)', fontsize=12)
plt.ylabel('Energía (J)', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(fontsize=10, loc='upper left')
plt.show()