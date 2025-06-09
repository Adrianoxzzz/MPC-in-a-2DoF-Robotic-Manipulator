import numpy as np
import scipy.linalg as linalg
import matplotlib.pyplot as plt
import do_mpc
import casadi as ca
import scipy.signal as signal
from matplotlib.patches import Patch
import time

def change_setpoint_smoothly(new_target, transition_steps=10):
    """Transición progresiva entre setpoints"""
    current_target = np.array([mpc.x0['x1'], mpc.x0['x2'], 0, 0])
    for alpha in np.linspace(0, 1, transition_steps):
        intermediate_target = current_target + alpha * (new_target - current_target)
        mpc.set_setpoint(x=intermediate_target)
        
marker_art1 = 'o'  # Círculo para articulación 1
marker_art2 = 's'  # Cuadrado para articulación 2
marker_size = 5    # Tamaño de los marcadores
marker_freq = 3    # Cada cuántos puntos mostrar marcador
# --- Parámetros del manipulador ---
L1, L2, L3 = 16.5, 5, 9
num_simulations = 4  # 10 simulaciones independientes
num_steps = 50
Ts = 0.2  # Tiempo de muestreo
horizon = 10  # Horizonte del MPC

k_t = 10
R = 0.5
V_supply = 5

initial_conditions_list = [
    np.array([[0.0], [0.0], [-0.5], [-0.5]]),      # 1: Desde reposo en origen
    np.array([[1.57], [1.57], [0.0], [0.0]]),      # 2: Desde posición intermedia
    np.array([[0.0], [0.0], [0.5], [0.5]]),      # 3: Desde origen con velocidad
    np.array([[1.2], [0.6], [-0.5], [0.5]])      # 4: Posición y velocidad inicial
]

# --- Matrices del sistema ---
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

# Control LQR
Q = np.array([[10, 0, 0, 0],
              [0, 10, 0, 0],
              [0, 0, 1, 0],
              [0, 0, 0, 1]])

R_lqr = np.array([[0.1, 0],
                 [0, 0.1]])

X = linalg.solve_continuous_are(A, B, Q, R_lqr)
K = np.linalg.inv(R_lqr) @ B.T @ X
A_ctrl = A - B @ K

# Discretización
sys_discrete = signal.cont2discrete((A_ctrl, B, C, D), Ts, method='zoh')
Ad, Bd, Cd, Dd, _ = sys_discrete

# --- Modelo y MPC ---
def create_model():
    model = do_mpc.model.Model('discrete')
    x1 = model.set_variable(var_type='_x', var_name='x1', shape=(1,1))
    x2 = model.set_variable(var_type='_x', var_name='x2', shape=(1,1))
    x3 = model.set_variable(var_type='_x', var_name='x3', shape=(1,1))
    x4 = model.set_variable(var_type='_x', var_name='x4', shape=(1,1))
    u1 = model.set_variable(var_type='_u', var_name='u1', shape=(1,1))
    u2 = model.set_variable(var_type='_u', var_name='u2', shape=(1,1))
    
    # Define previous torques as time-varying parameters
    model.set_variable(var_type='_tvp', var_name='u1_prev', shape=(1,1))
    model.set_variable(var_type='_tvp', var_name='u2_prev', shape=(1,1))
    
    x_next = ca.mtimes(Ad, ca.vertcat(x1, x2, x3, x4)) + ca.mtimes(Bd, ca.vertcat(u1, u2))
    model.set_rhs('x1', x_next[0])
    model.set_rhs('x2', x_next[1])
    model.set_rhs('x3', x_next[2])
    model.set_rhs('x4', x_next[3])
    model.setup()
    return model

def create_mpc(model, target):
    mpc = do_mpc.controller.MPC(model)
    mpc.settings.n_horizon = horizon
    mpc.settings.t_step = Ts
    mpc.settings.state_discretization = 'discrete'
    mpc.settings.store_full_solution = True


    nlpsol_opts = {
        'ipopt.print_level': 0,       # Nivel de verbosidad de IPOPT (0 = silencioso)
        'ipopt.sb': 'yes',            # Suprime el banner de inicio de IPOPT
        'print_time': 0,              # No mostrar tiempo de ejecución
        'ipopt.max_iter': 200,
        'ipopt.acceptable_constr_viol_tol': 1e-6,  # Tolerancia más estricta
         'ipopt.acceptable_tol': 1e-6,

    }
    mpc.set_param(nlpsol_opts=nlpsol_opts)
    # Get TVP template and define TVP function
    tvp_template = mpc.get_tvp_template()
    
    def tvp_fun(t_now):
        tvp_template['_tvp', :, 'u1_prev'] = 0.0  # Will be updated in simulation
        tvp_template['_tvp', :, 'u2_prev'] = 0.0  # Will be updated in simulation
        return tvp_template
    
    mpc.set_tvp_fun(tvp_fun)

    
    # Resto de la configuración...
    mpc.set_objective(
        mterm=300*(model.x['x1']-target[0])**2 + 300*(model.x['x2']-target[1])**2 + 
              10*(model.x['x3']-target[2])**2 + 10*(model.x['x4']-target[3])**2,
        lterm=10*(model.x['x1']-target[0])**2 + 10*(model.x['x2']-target[1])**2 +
              1*(model.x['x3']-target[2])**2 + 1*(model.x['x4']-target[3])**2 +
              0.001 * model.u['u1']**2 + 0.0001 * model.u['u2']**2
    )
    # Configurar límites absolutos de torque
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
    return mpc

# Inicialización de variables para almacenar resultados
simulations = []
mpc_controllers = []
targets = []
initial_conditions = []

# Condición inicial aleatoria
#x0 = np.array([[np.random.uniform(0, 0.5)], [np.random.uniform(0, 0.5)],[0.0],[0.0]])
x0 = np.array([[0.0], [0.0],[0.0],[0.0]])
start_time = time.time()
# Bucle principal de simulación
for i in range(num_simulations):
    # Definir nuevo target
    #target = np.array([[np.random.uniform(0.5, 1.5)], [np.random.uniform(0.5, 1.5)], [0.0], [0.0]])
    target = np.array([[0.785], [0.785], [0.0], [0.0]])
    # Crear modelo y controlador
    model = create_model()
    mpc = create_mpc(model, target)
    
    # Configurar simulador
    simulator = do_mpc.simulator.Simulator(model)
    simulator.settings.t_step = Ts
    if i == 0 :
    # Variable para almacenar el torque anterior
        u_prev = np.array([[0.0], [0.0]])
    
    # Función para actualizar TVP
    def tvp_fun(t_now):
        tvp_template = simulator.get_tvp_template()
        tvp_template['u1_prev'] = u_prev[0,0]
        tvp_template['u2_prev'] = u_prev[1,0]
        return tvp_template
    
    simulator.set_tvp_fun(tvp_fun)
    simulator.setup()
    simulator.x0 = initial_conditions_list[i]
    mpc.x0 = x0
    mpc.set_initial_guess()

    # Bucle de control para esta simulación
    for j in range(num_steps):
        # Obtener acción de control
        u = mpc.make_step(simulator.x0)

        # Aplicar restricción de variación de torque (±10)
        delta_u1 = u[0,0] - u_prev[0,0]
        delta_u2 = u[1,0] - u_prev[1,0]

        # Para el motor 1
        if delta_u1 > 5:  # Limitar aumento excesivo
            u[0,0] = u_prev[0,0] + 5
        elif delta_u1 < -5:  # Limitar disminución excesiva
            u[0,0] = u_prev[0,0] -5

        # Para el motor 2
        if delta_u2 > 5:  # Limitar aumento excesivo
            u[1,0] = u_prev[1,0] + 5
        elif delta_u2 < -5:  # Limitar disminución excesiva
            u[1,0] = u_prev[1,0] - 5

        # Simular el sistema
        x0 = simulator.make_step(u)
        
        # Actualizar torque anterior
        u_prev = u.copy()
    
    # Almacenar resultados
    simulations.append(simulator)
    mpc_controllers.append(mpc)
    targets.append(target)
    initial_conditions.append(x0.copy())
    
    # Usar estado final como inicial para la próxima simulación
    x0 = simulator.data['_x'][-1, :].reshape(-1, 1)
execution_time = time.time() - start_time

plt.figure(figsize=(14, 12))
for sim_num in range(num_simulations):
    plt.subplot(2, 2, sim_num+1)
    sim = simulations[sim_num]
    time = sim.data['_time'].flatten()
    theta1 = sim.data['_x', 'x1'].flatten()
    theta2 = sim.data['_x', 'x2'].flatten()
    
    # Graficar ambas articulaciones
    plt.plot(time, theta1, 'r-', marker=marker_art1, markevery=marker_freq, 
             markersize=marker_size, label='θ₁ (rad)')
    plt.plot(time, theta2, 'b-', marker=marker_art2, markevery=marker_freq, 
             markersize=marker_size, label='θ₂ (rad)')
    
    # Líneas de setpoint
    plt.axhline(y=targets[sim_num][0,0], color='r', linestyle='--', alpha=0.5)
    plt.axhline(y=targets[sim_num][1,0], color='b', linestyle='--', alpha=0.5)
    
    # Configuración del subplot
    cond_init = initial_conditions_list[sim_num]
    plt.title(f'Simulación {sim_num+1} Cond. inicial: θ₁={cond_init[0,0]:.1f}, θ₂={cond_init[1,0]:.1f}, ω₁={cond_init[2,0]:.1f}, ω₂={cond_init[3,0]:.1f}', pad = 10, fontsize = 11)


    plt.ylabel('Torque (Nm)', labelpad=5)  # Añadir espacio junto al eje Y
    
    # Ajustar márgenes del subplot
    plt.subplots_adjust(hspace=0.5, wspace=0.3)  # Aumentar espacio horizontal/vertical

    plt.xlabel('Tiempo (s)')
    plt.ylabel('Posición (rad)')
    plt.grid(True)
    plt.legend()
    plt.ylim(-0.1, 1.6)

plt.suptitle('Trayectorias de posición para las 4 simulaciones (θ₁ y θ₂)', y=1.02, fontsize=14)
plt.tight_layout(pad=3.0)  # Aumentar padding general
# 2. Figura para torques (2x2 subplots) - VERSIÓN DISCRETA SIN PUNTOS
plt.figure(figsize=(14, 12))
for sim_num in range(num_simulations):
    plt.subplot(2, 2, sim_num+1)
    sim = simulations[sim_num]
    time = sim.data['_time'].flatten()
    u1 = sim.data['_u', 'u1'].flatten() * 0.00980665  # Convertir a Nm
    u2 = sim.data['_u', 'u2'].flatten() * 0.00980665  # Convertir a Nm
    
    # Graficar ambos torques como señales escalonadas puras
    plt.step(time, u1, 'b-', where='post', label='τ₁ (Nm)')
    plt.step(time, u2, 'r-', where='post', label='τ₂ (Nm)')
    
    # Configuración del subplot
    cond_init = initial_conditions_list[sim_num]
    
    # Ajustar posición del título para evitar solapamiento
    title = plt.title(f'Torques Simulación {sim_num+1} Cond. inicial: θ₁={cond_init[0,0]:.1f}, θ₂={cond_init[1,0]:.1f}',
                     pad=10, fontsize = 11)  # Aumentar padding
    
    plt.xlabel('Tiempo (s)', labelpad=5)  # Añadir espacio bajo el eje X
    plt.ylabel('Torque (Nm)', labelpad=5)  # Añadir espacio junto al eje Y
    
    # Ajustar márgenes del subplot
    plt.subplots_adjust(hspace=0.5, wspace=0.3)  # Aumentar espacio horizontal/vertical
    
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend()  # Mover leyenda fuera
    

plt.suptitle('Torques aplicados en las 4 simulaciones (τ₁ y τ₂) ', 
             y=1.02, fontsize=14)
plt.tight_layout(pad=3.0)  # Aumentar padding general
plt.show()

# --- Procesamiento de datos concatenados ---
full_time = []
full_power = []
full_u1 = []
full_u2 = []
full_theta1 = []
full_theta2 = []

current_time = 0
for i, sim in enumerate(simulations):
    time = sim.data['_time'].flatten() + current_time
    power = np.zeros_like(time)
    u1 = sim.data['_u', 'u1'].flatten()
    u2 = sim.data['_u', 'u2'].flatten()
    theta1 = sim.data['_x', 'x1'].flatten()
    theta2 = sim.data['_x', 'x2'].flatten()
    
    for j in range(len(time)):
        I1 = u1[j] / k_t
        I2 = u2[j] / k_t
        power[j] = V_supply*(abs(I1) + abs(I2)) + R*(I1**2 + I2**2)
    
    full_time.extend(time)
    full_power.extend(power)
    full_u1.extend(u1)
    full_u2.extend(u2)
    full_theta1.extend(theta1)
    full_theta2.extend(theta2)
    
    current_time = time[-1] + Ts

full_time = np.array(full_time)
full_power = np.array(full_power)
full_u1 = np.array(full_u1)
full_u2 = np.array(full_u2)
full_theta1 = np.array(full_theta1)
full_theta2 = np.array(full_theta2)

# --- Visualización concatenada con porcentajes ---
plt.figure(figsize=(14, 10))

# 1. Gráfico de posición (% del setpoint)
plt.subplot(2, 1, 1)
theta1_percent = np.zeros_like(full_theta1)
theta2_percent = np.zeros_like(full_theta2)

current_target_idx = 0
for i in range(len(full_time)):
    if current_target_idx < num_simulations-1 and i >= (current_target_idx+1)*num_steps:
        current_target_idx += 1
    theta1_percent[i] = (full_theta1[i] / targets[current_target_idx][0,0]) * 100
    theta2_percent[i] = (full_theta2[i] / targets[current_target_idx][1,0]) * 100

plt.plot(full_time, theta1_percent, 'r-', label='ϴ1 (% setpoint)')
plt.plot(full_time, theta2_percent, 'b-', label='ϴ2 (% setpoint)')
plt.ylabel('Posición (% del setpoint)')
plt.axhline(y=100, color='gray', linestyle='--', alpha=0.5)
plt.legend()
plt.grid(True)

# 2. Gráfico de torque (% del máximo)
plt.subplot(2, 1, 2)
max_torque = 50
u1_percent = (full_u1 / max_torque) * 100
u2_percent = (full_u2 / max_torque) * 100

plt.plot(full_time, u1_percent, 'orange', label='τ1 (% máximo)')
plt.plot(full_time, u2_percent, 'brown', label='τ2 (% máximo)')
plt.ylabel('Torque (% del máximo)')
plt.axhline(y=100, color='gray', linestyle='--', alpha=0.5)
plt.xlabel('Tiempo (s)')
plt.legend()
plt.grid(True)

plt.suptitle('Simulación Concatenada - Porcentajes del Setpoint y Torque Máximo', fontsize=16)
plt.tight_layout()

# --- Gráfico de Acciones de Control con Variación Limitada ---
plt.figure(figsize=(14, 6))

# Preparar datos para representación escalonada
time_steps = np.empty(2*len(full_time)-1)
u1_steps = np.empty(2*len(full_u1)-1)
u2_steps = np.empty(2*len(full_u2)-1)

for i in range(len(full_time)):
    time_steps[2*i] = full_time[i]
    u1_steps[2*i] = full_u1[i]
    u2_steps[2*i] = full_u2[i]
    if i < len(full_time)-1:
        time_steps[2*i+1] = full_time[i+1]
        u1_steps[2*i+1] = full_u1[i]
        u2_steps[2*i+1] = full_u2[i]

plt.plot(time_steps, u1_steps * 0.00980665, 'b-', label='τ1 (Torque motor 1)')
# Marcadores de tiempo de muestreo
for t in full_time[::5]:
    plt.axvline(x=t, color='gray', linestyle=':', alpha=0.2, linewidth=0.5)

# Separación entre simulaciones
current_time = 0
for i in range(num_simulations):
    duration = num_steps * Ts
    if i > 0:
        plt.axvline(x=current_time, color='black', linestyle='-', alpha=0.5, linewidth=1)
    plt.text(current_time + duration/2, -45, f'Sim {i+1}', 
             ha='center', va='center', 
             bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
    current_time += duration

plt.xlabel('Tiempo (s)')
plt.ylabel('Torque (Nm)')
plt.title('Acciones de Control con Restricción de Variación de Torque.')
plt.legend()
plt.grid(True, which='both', linestyle='--', alpha=0.5)
plt.ylim(0, 0.55)
plt.tight_layout()

# --- Gráfico de Acciones de Control con Variación Limitada ---
plt.figure(figsize=(14, 6))

# Preparar datos para representación escalonada
time_steps = np.empty(2*len(full_time)-1)
u1_steps = np.empty(2*len(full_u1)-1)
u2_steps = np.empty(2*len(full_u2)-1)

for i in range(len(full_time)):
    time_steps[2*i] = full_time[i]
    u1_steps[2*i] = full_u1[i]
    u2_steps[2*i] = full_u2[i]
    if i < len(full_time)-1:
        time_steps[2*i+1] = full_time[i+1]
        u1_steps[2*i+1] = full_u1[i]
        u2_steps[2*i+1] = full_u2[i]

plt.plot(time_steps, u2_steps * 0.00980665, 'r-', label='τ2 (Torque motor 2)')


# Marcadores de tiempo de muestreo
for t in full_time[::5]:
    plt.axvline(x=t, color='gray', linestyle=':', alpha=0.2, linewidth=0.5)

# Separación entre simulaciones
current_time = 0
for i in range(num_simulations):
    duration = num_steps * Ts
    if i > 0:
        plt.axvline(x=current_time, color='black', linestyle='-', alpha=0.5, linewidth=1)
    plt.text(current_time + duration/2, -45, f'Sim {i+1}', 
             ha='center', va='center', 
             bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
    current_time += duration

plt.xlabel('Tiempo (s)')
plt.ylabel('Torque (Nm)')
plt.title('Acciones de Control con Restricción de Variación de Torque.')
plt.legend()
plt.grid(True, which='both', linestyle='--', alpha=0.5)
plt.ylim(0, 0.55)
plt.tight_layout()
# --- Visualización de potencia ---
plt.figure(figsize=(14, 5))
plt.plot(full_time, full_power, 'k-', label='Potencia consumida')
plt.fill_between(full_time, 0, full_power, color='skyblue', alpha=0.3)
plt.ylabel('Potencia (W)')
plt.xlabel('Tiempo (s)')
plt.title('Consumo de Potencia', fontsize=14)
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()

# Cálculo de variaciones reales
delta_u1_actual = np.diff(full_u1)
delta_u2_actual = np.diff(full_u2)

# Gráfico de cumplimiento
plt.figure(figsize=(12, 6))
plt.plot(full_time[1:], delta_u1_actual * 0.00980665, 'b', label='Δτ1')
plt.plot(full_time[1:], delta_u2_actual * 0.00980665, 'r', label='Δτ2')
plt.axhline(y=0.05, color='k', linestyle='--', linewidth = 1, alpha = 0.5, label='Límite superior')
plt.axhline(y=-0.05, color='k', linestyle='--', linewidth = 1, alpha = 0.5, label='Límite inferior')
plt.ylabel('Variación de Torque (Nm)')
plt.xlabel('Tiempo (s)')
plt.title('Verificación de Restricciones de Torque')
plt.legend()
plt.grid(True)
plt.ylim(-0.1, 0.1)  # Margen para visualización
plt.tight_layout()

# --- Gráfico de Trayectorias y Setpoints ---
plt.figure(figsize=(14, 6))
plt.plot(full_time, full_theta1, color='red', linestyle='-', linewidth=1.5, 
               marker=marker_art1, markevery=marker_freq, markersize=marker_size,
               label='θ1 (rad)')
plt.plot(full_time, full_theta2, 
        color='blue', linestyle='-', linewidth=1.5, 
        marker=marker_art2, markevery=marker_freq, markersize=marker_size,
        label='θ2 (rad)')

current_time = 0
for i in range(num_simulations):
    duration = num_steps * Ts
    plt.hlines(targets[i][0,0], current_time, current_time + duration, 
               colors='red', linestyles='--', alpha=0.5, linewidth=1, )
    plt.hlines(targets[i][1,0], current_time, current_time + duration, 
               colors='blue', linestyles='--', alpha=0.5, linewidth=1, )
    if i > 0:
        plt.axvline(x=current_time, color='gray', linestyle=':', alpha=0.3)
    plt.text(current_time + duration/2, max(targets[i][0,0], targets[i][1,0]) + 0.2, 
             f'Sim {i+1}', ha='center', va='center', 
             bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
    current_time += duration

plt.xlabel('Tiempo (s)')
plt.ylabel('Posición (rad)')
plt.title('Posición articular')
plt.legend()
plt.grid(True)
plt.ylim(min(np.min(full_theta1), np.min(full_theta2)) - 0.2, 
        max(np.max(full_theta1), np.max(full_theta2)) + 0.2)
plt.tight_layout()

# --- Cálculo de métricas ---
final_errors_theta1 = []
final_errors_theta2 = []
for i, sim in enumerate(simulations):
    final_theta1 = sim.data['_x', 'x1'][-1,0]
    final_theta2 = sim.data['_x', 'x2'][-1,0]
    final_errors_theta1.append(abs(final_theta1 - targets[i][0,0]))
    final_errors_theta2.append(abs(final_theta2 - targets[i][1,0]))

mean_error_theta1 = np.mean(final_errors_theta1)
mean_error_theta2 = np.mean(final_errors_theta2)

def calculate_settling_time(time, response, target):
    target_window = 0.02 * target
    settled_indices = np.where(np.abs(response - target) <= target_window)[0]
    if len(settled_indices) > 0:
        first_settled = settled_indices[0]
        for i in range(first_settled, len(response)):
            if np.abs(response[i] - target) > target_window:
                first_settled = i
        return time[first_settled]
    return time[-1]

settling_times_theta1 = []
settling_times_theta2 = []
for sim, target in zip(simulations, targets):
    time = sim.data['_time'].flatten()
    theta1 = sim.data['_x', 'x1'].flatten()
    theta2 = sim.data['_x', 'x2'].flatten()
    settling_times_theta1.append(calculate_settling_time(time, theta1, target[0,0]))
    settling_times_theta2.append(calculate_settling_time(time, theta2, target[1,0]))

mean_settling_theta1 = np.mean(settling_times_theta1)
mean_settling_theta2 = np.mean(settling_times_theta2)

segment_energies = []
segment_movements = []
for i in range(num_simulations):
    start_idx = i * num_steps
    end_idx = (i+1) * num_steps
    segment_power = full_power[start_idx:end_idx]
    segment_time = full_time[start_idx:end_idx]
    energy = np.trapz(segment_power, segment_time)
    initial_pos = np.array([full_theta1[start_idx], full_theta2[start_idx]])
    final_pos = np.array([full_theta1[end_idx-1], full_theta2[end_idx-1]])
    movement = np.linalg.norm(final_pos - initial_pos)
    segment_energies.append(energy)
    segment_movements.append(movement)

efficiencies = [mov/energy if energy > 0 else 0 for mov, energy in zip(segment_movements, segment_energies)]
mean_efficiency = np.mean(efficiencies)

energy_bins = [0, 300, 450, float('inf')]
energy_labels = ['blue', 'green', 'red']
energy_colors = []
for energy in segment_energies:
    if energy < 300:
        energy_colors.append('blue')
    elif energy < 450:
        energy_colors.append('green')
    else:
        energy_colors.append('red')

max_powers = []
for i in range(num_simulations):
    start_idx = i * num_steps
    end_idx = (i+1) * num_steps
    max_powers.append(np.max(full_power[start_idx:end_idx]))

max_power_global = np.max(max_powers)
min_max_power = np.min(max_powers)
mean_max_power = np.mean(max_powers)
total_energy = np.trapz(full_power, full_time)


# --- Cálculo de métricas extendidas ---
# 1. Cálculo de estadísticas de torque
tau1_stats = {
    'max': np.max(full_u1),
    'min': np.min(full_u1),
    'mean': np.mean(full_u1),
    'std': np.std(full_u1),
    'var': np.var(full_u1)
}

tau2_stats = {
    'max': np.max(full_u2),
    'min': np.min(full_u2),
    'mean': np.mean(full_u2),
    'std': np.std(full_u2),
    'var': np.var(full_u2)
}

# 2. Cálculo por segmentos (cada trayectoria)
segment_tau1_stats = []
segment_tau2_stats = []
for i in range(num_simulations):
    start_idx = i * num_steps
    end_idx = (i+1) * num_steps
    
    tau1_segment = full_u1[start_idx:end_idx]
    tau2_segment = full_u2[start_idx:end_idx]
    
    segment_tau1_stats.append({
        'max': np.max(tau1_segment),
        'mean': np.mean(tau1_segment),
        'std': np.std(tau1_segment)
    })
    
    segment_tau2_stats.append({
        'max': np.max(tau2_segment),
        'mean': np.mean(tau2_segment),
        'std': np.std(tau2_segment)
    })
# --- Gráfico de Velocidades (x3 y x4) ---
plt.figure(figsize=(14, 6))

# Preparar datos de velocidad
full_x3 = []
full_x4 = []
for sim in simulations:
    full_x3.extend(sim.data['_x', 'x3'].flatten())
    full_x4.extend(sim.data['_x', 'x4'].flatten())

plt.plot(full_time, full_x3,
          color='red', linestyle='-', linewidth=1.5, 
         marker=marker_art1, markevery=marker_freq+1, markersize=marker_size,
         label='Velocidad w1')
plt.plot(full_time, full_x4,
         color='blue', linestyle='-', linewidth=1.5, 
         marker=marker_art2, markevery=marker_freq+1, markersize=marker_size,
         label='Velocidad w2')

# Separación entre simulaciones
current_time = 0
for i in range(num_simulations):
    duration = num_steps * Ts
    if i > 0:
        plt.axvline(x=current_time, color='gray', linestyle=':', alpha=0.3)
    plt.text(current_time + duration/2, max(np.max(full_x3), np.max(full_x4)) + 0.5, 
             f'Sim {i+1}', ha='center', va='center', 
             bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
    current_time += duration

plt.xlabel('Tiempo (s)')
plt.ylabel('Velocidad (rad/s)')
plt.title('Evolución Temporal de las Velocidades Articulares')
plt.legend()
plt.grid(True)
plt.ylim(min(np.min(full_x3), np.min(full_x4)) - 0.5, 
        max(np.max(full_x3), np.max(full_x4)) + 0.5)
plt.tight_layout()
plt.show()
# --- Impresión de estadísticas extendidas ---
print("\n📊 ESTADÍSTICAS DE TORQUE")
print("="*65)
print("Torque Motor 1 (τ1):")
print(f"- Máximo absoluto: {tau1_stats['max']:.2f} kgf·cm")
print(f"- Mínimo absoluto: {tau1_stats['min']:.2f} kgf·cm")
print(f"- Promedio global: {tau1_stats['mean']:.2f} kgf·cm")
print(f"- Desviación estándar: {tau1_stats['std']:.2f} kgf·cm")
print(f"- Varianza: {tau1_stats['var']:.2f} (kgf·cm)²")

print("\nTorque Motor 2 (τ2):")
print(f"- Máximo absoluto: {tau2_stats['max']:.2f} kgf·cm")
print(f"- Mínimo absoluto: {tau2_stats['min']:.2f} kgf·cm")
print(f"- Promedio global: {tau2_stats['mean']:.2f} kgf·cm")
print(f"- Desviación estándar: {tau2_stats['std']:.2f} kgf·cm")
print(f"- Varianza: {tau2_stats['var']:.2f} (kgf·cm)²")
print("="*65)

# Estadísticas por segmento
print("\n📈 ESTADÍSTICAS POR TRAYECTORIA")
print("="*65)
for i in range(num_simulations):
    print(f"\nTrayectoria {i+1}:")
    print(f"τ1 - Max: {segment_tau1_stats[i]['max']:.2f} | Mean: {segment_tau1_stats[i]['mean']:.2f} | Std: {segment_tau1_stats[i]['std']:.2f}")
    print(f"τ2 - Max: {segment_tau2_stats[i]['max']:.2f} | Mean: {segment_tau2_stats[i]['mean']:.2f} | Std: {segment_tau2_stats[i]['std']:.2f}")
print("="*65)


# Gráfico de torques máximos por trayectoria
plt.figure(figsize=(10, 6))
tau1_maxes = [s['max'] for s in segment_tau1_stats]
tau2_maxes = [s['max'] for s in segment_tau2_stats]

plt.plot(range(1, num_simulations+1), tau1_maxes , 'bo-', label='τ1 Máximo')
plt.plot(range(1, num_simulations+1), tau2_maxes , 'ro-', label='τ2 Máximo')
plt.axhline(y=50, color='k', linestyle='--', alpha=0.5, label='Límite superior')
plt.xlabel('Número de Trayectoria')
plt.ylabel('Torque Máximo (kgf·cm)')
plt.title('Torques Máximos por Trayectoria')
plt.legend()
plt.grid(True)
plt.xticks(range(1, num_simulations+1))
plt.tight_layout()
# --- Impresión de estadísticas ---
print("\n📊 ANÁLISIS ESTADÍSTICO COMPLETO")
print("="*65)
print(f"⚡ Energía total combinada: {total_energy:.2f} J")
print(f"🌱 Eficiencia energética promedio: {mean_efficiency:.6f} rad/J")
print(f"🎯 Error final promedio θ1: {mean_error_theta1:.4f} rad (Objetivo: <0.05 rad)")
print(f"🎯 Error final promedio θ2: {mean_error_theta2:.4f} rad (Objetivo: <0.05 rad)")
print(f"⏱ Tiempo establecimiento promedio θ1: {mean_settling_theta1:.2f} s")
print(f"⏱ Tiempo establecimiento promedio θ2: {mean_settling_theta2:.2f} s")
print("="*65)
print("Distribución de consumo energético:")
print(f"- Bajo (<300 J): {energy_colors.count('blue')} trayectorias")
print(f"- Medio (300-450 J): {energy_colors.count('green')} trayectorias")
print(f"- Alto (>450 J): {energy_colors.count('red')} trayectorias")
print("="*65)
print("Distribución de potencias máximas:")
print(f"- Máxima potencia registrada: {max_power_global:.2f} W")
print(f"- Mínima potencia máxima: {min_max_power:.2f} W")
print(f"- Promedio de potencias máximas: {mean_max_power:.2f} W")
print("="*65)
print(f"\nTiempo total de ejecución: {execution_time:.2f} segundos")



plt.tight_layout()
plt.show()