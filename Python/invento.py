import numpy as np
import scipy.linalg as linalg
import matplotlib.pyplot as plt
import do_mpc
import casadi as ca
import scipy.signal as signal
from matplotlib.patches import Patch

# --- Parámetros del manipulador ---
L1, L2, L3 = 16.5, 5, 9
num_simulations = 5  # 10 simulaciones independientes
num_steps = 50
Ts = 0.4  # Tiempo de muestreo
horizon = 10  # Horizonte del MPC

k_t = 10
R = 0.5
V_supply = 5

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

    # Get TVP template and define TVP function
    tvp_template = mpc.get_tvp_template()
    
    def tvp_fun(t_now):
        tvp_template['_tvp', :, 'u1_prev'] = 0.0  # Will be updated in simulation
        tvp_template['_tvp', :, 'u2_prev'] = 0.0  # Will be updated in simulation
        return tvp_template
    
    mpc.set_tvp_fun(tvp_fun)

    # Define delta_u expressions using TVP variables
    delta_u1 = model.u['u1'] - model.tvp['u1_prev']
    delta_u2 = model.u['u2'] - model.tvp['u2_prev']
    
    # Configure constraints
    mpc.set_nl_cons(
        'delta_u1_constraint',
        delta_u1,
        ub=5,
        soft_constraint=True,
    )
    
    mpc.set_nl_cons(
        'delta_u2_constraint',
        delta_u2,
        ub=5,
        soft_constraint=True,
    )

    # Configure objective function
    mpc.set_objective(
        mterm=300*(model.x['x1']-target[0])**2 + 300*(model.x['x2']-target[1])**2 + 
              10*(model.x['x3']-target[2])**2 + 10*(model.x['x4']-target[3])**2,
        lterm=10*(model.x['x1']-target[0])**2 + 10*(model.x['x2']-target[1])**2 +
              1*(model.x['x3']-target[2])**2 + 1*(model.x['x4']-target[3])**2 +
              0.0001 * model.u['u1']**2 + 0.0001 * model.u['u2']**2
    )
    
    # Configure bounds
    mpc.bounds['lower', '_u', 'u1'] = 0
    mpc.bounds['upper', '_u', 'u1'] = 100
    mpc.bounds['lower', '_u', 'u2'] = 0
    mpc.bounds['upper', '_u', 'u2'] = 100
    
    mpc.setup()
    return mpc

# Inicialización de variables para almacenar resultados
simulations = []
mpc_controllers = []
targets = []
initial_conditions = []

# Condición inicial aleatoria
x0 = np.array([[np.random.uniform(0, 0.5)], 
               [np.random.uniform(0, 0.5)], 
               [0.0], 
               [0.0]])

# Bucle principal de simulación
for i in range(num_simulations):
    # Definir nuevo target
    target = np.array([[np.random.uniform(0.5, 1.5)], 
                      [np.random.uniform(0.5, 1.5)], 
                      [0.0], 
                      [0.0]])
    
    # Crear modelo y controlador
    model = create_model()
    mpc = create_mpc(model, target)
    
    # Configurar simulador
    simulator = do_mpc.simulator.Simulator(model)
    simulator.settings.t_step = Ts
    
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
    simulator.x0 = x0
    mpc.x0 = x0
    mpc.set_initial_guess()

    # Bucle de control para esta simulación
    for j in range(num_steps):
        # Obtener acción de control
        u = mpc.make_step(simulator.x0)
        
        # Aplicar restricción de variación de torque
        delta_u1 = u[0,0] - u_prev[0,0]
        delta_u2 = u[1,0] - u_prev[1,0]
        
        if abs(delta_u1) > 5:
            u[0,0] = u_prev[0,0] + np.sign(delta_u1)*5
        if abs(delta_u2) > 5:
            u[1,0] = u_prev[1,0] + np.sign(delta_u2)*5
        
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
# Gráfico para Torque 1
plt.subplot(2, 1, 1)
plt.plot(time_steps, u1_steps, 'b-', label='τ1 (Torque motor 1)')
plt.axhline(y=50, color='blue', linestyle='--', alpha=0.3, label='Límite superior')
plt.axhline(y=-50, color='red', linestyle='--', alpha=0.3, label='Límite inferior')
plt.axhline(y=5, color='green', linestyle=':', alpha=0.3, label='Límite variación (+5)')
plt.axhline(y=-5, color='green', linestyle=':', alpha=0.3, label='Límite variación (-5)')
plt.fill_between(full_time, -5, 5, color='gray', alpha=0.1)

# Marcadores y separación
current_time = 0
for i in range(num_simulations):
    duration = num_steps * Ts
    if i > 0:
        plt.axvline(x=current_time, color='black', linestyle='-', alpha=0.5, linewidth=1)
    plt.text(current_time + duration/2, -45, f'Sim {i+1}', 
             ha='center', va='center', 
             bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
    current_time += duration

plt.ylabel('Torque 1 (kgf/cm)')
plt.title('Acciones de Control para Torque 1 con Restricciones')
plt.legend()
plt.grid(True)
plt.ylim(-55, 55)

# Gráfico para Torque 2
plt.subplot(2, 1, 2)
plt.plot(time_steps, u2_steps, 'r-', label='τ2 (Torque motor 2)')
plt.axhline(y=50, color='blue', linestyle='--', alpha=0.3, label='Límite superior')
plt.axhline(y=-50, color='red', linestyle='--', alpha=0.3, label='Límite inferior')
plt.axhline(y=5, color='green', linestyle=':', alpha=0.3, label='Límite variación (+5)')
plt.axhline(y=-5, color='green', linestyle=':', alpha=0.3, label='Límite variación (-5)')
plt.fill_between(full_time, -5, 5, color='gray', alpha=0.1)

# Marcadores y separación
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
plt.ylabel('Torque 2 (kgf/cm)')
plt.title('Acciones de Control para Torque 2 con Restricciones')
plt.legend()
plt.grid(True)
plt.ylim(-55, 55)
plt.tight_layout()

# --- Gráfico de Trayectorias y Setpoints ---
plt.figure(figsize=(14, 6))
plt.plot(full_time, full_theta1, 'r-', label='θ1 (rad)')
plt.plot(full_time, full_theta2, 'b-', label='θ2 (rad)')

current_time = 0
for i in range(num_simulations):
    duration = num_steps * Ts
    plt.hlines(targets[i][0,0], current_time, current_time + duration, 
               colors='red', linestyles='--', alpha=0.5)
    plt.hlines(targets[i][1,0], current_time, current_time + duration, 
               colors='blue', linestyles='--', alpha=0.5)
    if i > 0:
        plt.axvline(x=current_time, color='gray', linestyle=':', alpha=0.3)
    plt.text(current_time + duration/2, max(targets[i][0,0], targets[i][1,0]) + 0.2, 
             f'Sim {i+1}', ha='center', va='center', 
             bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
    current_time += duration

plt.xlabel('Tiempo (s)')
plt.ylabel('Posición (rad)')
plt.title('Trayectorias de θ1 y θ2 con Setpoints')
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

# --- Visualización de distribución de energías ---
plt.figure(figsize=(10, 6))
plt.bar(range(num_simulations), segment_energies, color=energy_colors)
plt.axhline(y=300, color='blue', linestyle='--', alpha=0.5)
plt.axhline(y=450, color='green', linestyle='--', alpha=0.5)
plt.title('Distribución de Consumo Energético por Trayectoria')
plt.xlabel('Número de Trayectoria')
plt.ylabel('Energía (J)')
plt.grid(True, axis='y', alpha=0.3)

legend_elements = [
    Patch(facecolor='blue', label='Bajo consumo (<300 J)'),
    Patch(facecolor='green', label='Medio consumo (300-450 J)'),
    Patch(facecolor='red', label='Alto consumo (>450 J)')
]
plt.legend(handles=legend_elements)
plt.tight_layout()
plt.show()