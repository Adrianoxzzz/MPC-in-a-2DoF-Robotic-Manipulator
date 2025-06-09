import numpy as np
import scipy.linalg as linalg
import matplotlib.pyplot as plt
import do_mpc
import casadi as ca
import scipy.signal as signal
from matplotlib.patches import Patch
import time

# --- Timing ---
start_time = time.time()

# --- Parámetros del manipulador ---
L1, L2, L3 = 16.5, 5, 9
num_simulations = 5  # 10 simulaciones independientes
num_steps = 50
Ts = 0.4  # Tiempo de muestreo
horizon = 10  # Horizonte del MPC

k_t = 10
R = 0.5
V_supply = 3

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
    
    # Perturbaciones como variables externas
    d1 = model.set_variable(var_type='_tvp', var_name='d1', shape=(1,1))
    d2 = model.set_variable(var_type='_tvp', var_name='d2', shape=(1,1))
    
    x_next = ca.mtimes(Ad, ca.vertcat(x1, x2, x3, x4)) + ca.mtimes(Bd, ca.vertcat(u1 + d1, u2 + d2))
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

    mpc.set_objective(
        mterm=100*(model.x['x1']-target[0])**2 + 350*(model.x['x2']-target[1])**2 + 
              10*(model.x['x3']-target[2])**2 + 10*(model.x['x4']-target[3])**2,
        lterm=10*(model.x['x1']-target[0])**2 + 10*(model.x['x2']-target[1])**2 +
              1*(model.x['x3']-target[2])**2 + 1*(model.x['x4']-target[3])**2 +
              0.001 * model.u['u1']**2 + 0.0005 * model.u['u2']**2
    )
    mpc.set_rterm(u1=0.05, u2=0.001)
    
    # Restricciones
    mpc.bounds['lower', '_u', 'u1'] = -50
    mpc.bounds['upper', '_u', 'u1'] = 50
    mpc.bounds['lower', '_u', 'u2'] = -50
    mpc.bounds['upper', '_u', 'u2'] = 50
    
    # Configuración de perturbaciones (valor por defecto 0)
    tvp_template = mpc.get_tvp_template()
    def tvp_fun(t_now):
        tvp_template['_tvp'] = np.array([[0], [0]])  # Valores por defecto
        return tvp_template
    mpc.set_tvp_fun(tvp_fun)
    
    mpc.setup()
    return mpc

# --- Generación de perturbaciones ---
def generate_perturbations(length):
    perturbations = np.zeros((length, 2))
    
    # Paso escalón aleatorio (entre 5-15 kgf·cm)
    step_time = np.random.randint(5, length-5)
    step_magnitude = np.random.uniform(5, 15) * np.random.choice([-1, 1])
    
    # Duración del step (1-2 segundos en pasos de simulación)
    step_duration_seconds = np.random.uniform(1, 2)  # Duración aleatoria entre 1 y 2 segundos
    step_duration_steps = int(step_duration_seconds / Ts)  # Convertir a pasos
    
    # Aplicar step solo durante step_duration_steps
    end_step = min(step_time + step_duration_steps, length)  # Evita salirse del array
    perturbations[step_time:end_step, 0] = step_magnitude
    # Rampa aleatoria (3 segundos, pendiente 2-8 kgf·cm/s)
    ramp_start = np.random.randint(10, length-20)
    ramp_duration = 10  # 3 segundos (10 pasos)
    ramp_slope = np.random.uniform(2, 8) * np.random.choice([-1, 1])
    for i in range(ramp_duration):
        if ramp_start + i < length:
            perturbations[ramp_start + i, 1] = ramp_slope * (i+1) * Ts
    
    return perturbations

np.random.seed(40)
simulations = []
mpc_controllers = []
targets = []
initial_conditions = []
perturbation_data = []

# Primera simulación con condiciones iniciales aleatorias
x0 = np.array([[np.random.uniform(0, 0.5)], 
               [np.random.uniform(0, 0.5)], 
               [0.0], 
               [0.0]])

for i in range(num_simulations):
    # Definir nuevo target para cada iteración
    target = np.array([[np.random.uniform(0.5, 1.5)], 
                      [np.random.uniform(0.5, 1.5)], 
                      [0.0], 
                      [0.0]])

    model = create_model()
    mpc = create_mpc(model, target)
      
    simulator = do_mpc.simulator.Simulator(model)
    simulator.settings.t_step = Ts
    
    # Add this TVP function for the simulator:
    def simulator_tvp_fun(t_now):
        tvp_template = simulator.get_tvp_template()
        tvp_template['d1'] = 0  # Default value (no perturbation unless updated)
        tvp_template['d2'] = 0
        return tvp_template
    
    simulator.set_tvp_fun(simulator_tvp_fun)  # <-- This is critical
    simulator.setup()
    simulator.x0 = x0  # Usar el estado final de la simulación anterior
    mpc.x0 = x0
    mpc.set_initial_guess()

    # Generar perturbaciones para esta simulación
    perturbations = generate_perturbations(num_steps)
    perturbation_data.append(perturbations)
    
    # Función de perturbaciones para el MPC
    def tvp_fun(t_now):
        step = int(t_now // Ts)
        if step < num_steps:
            tvp_template = mpc.get_tvp_template()
            tvp_template['_tvp'] = perturbations[step].reshape(2,1)
            return tvp_template
        return mpc.get_tvp_template()
    
    mpc.set_tvp_fun(tvp_fun)
    
    simulations.append(simulator)
    mpc_controllers.append(mpc)
    targets.append(target)
    initial_conditions.append(x0.copy())  # Guardar condición inicial
    
    # Simular esta trayectoria
    for j in range(num_steps):
        u = mpc.make_step(simulator.x0)
        simulator.make_step(u)
    
    # El estado final de esta simulación será el inicial de la próxima
    x0 = simulator.data['_x'][-1, :].reshape(-1, 1)

# --- Procesamiento de datos concatenados ---
full_time = []
full_power = []
full_u1 = []
full_u2 = []
full_theta1 = []
full_theta2 = []
full_perturbations = []

current_time = 0
for i, sim in enumerate(simulations):
    # Obtener datos de esta simulación
    time = sim.data['_time'].flatten() + current_time
    power = np.zeros_like(time)
    u1 = sim.data['_u', 'u1'].flatten()
    u2 = sim.data['_u', 'u2'].flatten()
    theta1 = sim.data['_x', 'x1'].flatten()
    theta2 = sim.data['_x', 'x2'].flatten()
    pert = perturbation_data[i]
    
    # Calcular potencia para cada paso
    for j in range(len(time)):
        I1 = u1[j] / k_t
        I2 = u2[j] / k_t
        power[j] = V_supply*(abs(I1) + abs(I2)) + R*(I1**2 + I2**2)
    
    # Concatenar datos
    full_time.extend(time)
    full_power.extend(power)
    full_u1.extend(u1)
    full_u2.extend(u2)
    full_theta1.extend(theta1)
    full_theta2.extend(theta2)
    full_perturbations.extend(pert)
    
    current_time = time[-1] + Ts  # Añadir un paso de separación

# Convertir a arrays numpy
full_time = np.array(full_time)
full_power = np.array(full_power)
full_u1 = np.array(full_u1)
full_u2 = np.array(full_u2)
full_theta1 = np.array(full_theta1)
full_theta2 = np.array(full_theta2)
full_perturbations = np.array(full_perturbations)

# --- Cálculo de métricas extendidas ---
# 1. Cálculo de errores finales
final_errors_theta1 = []
final_errors_theta2 = []
for i, sim in enumerate(simulations):
    final_theta1 = sim.data['_x', 'x1'][-1,0]
    final_theta2 = sim.data['_x', 'x2'][-1,0]
    final_errors_theta1.append(abs(final_theta1 - targets[i][0,0]))
    final_errors_theta2.append(abs(final_theta2 - targets[i][1,0]))

mean_error_theta1 = np.mean(final_errors_theta1)
mean_error_theta2 = np.mean(final_errors_theta2)

# 2. Tiempos de establecimiento (2% del setpoint)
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

# 3. Eficiencia energética por segmento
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

# 4. Distribución de consumo energético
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

# 5. Estadísticas de potencia máxima por segmento
max_powers = []
for i in range(num_simulations):
    start_idx = i * num_steps
    end_idx = (i+1) * num_steps
    max_powers.append(np.max(full_power[start_idx:end_idx]))

max_power_global = np.max(max_powers)
min_max_power = np.min(max_powers)
mean_max_power = np.mean(max_powers)

total_energy = np.trapz(full_power, full_time)

# 6. Estadísticas de torque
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

# 7. Estadísticas de torque por segmento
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

# 8. Estadísticas de perturbaciones
perturbation_stats = {
    'max_step': np.max(np.abs(full_perturbations[:,0])),
    'max_ramp': np.max(np.abs(full_perturbations[:,1])),
    'mean_step': np.mean(np.abs(full_perturbations[:,0])),
    'mean_ramp': np.mean(np.abs(full_perturbations[:,1]))
}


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
print("\n📈 ESTADÍSTICAS DE PERTURBACIONES")
print("="*65)
print(f"- Máxima perturbación escalón: {perturbation_stats['max_step']:.2f} kgf·cm")
print(f"- Máxima perturbación rampa: {perturbation_stats['max_ramp']:.2f} kgf·cm/s")
print(f"- Promedio perturbaciones escalón: {perturbation_stats['mean_step']:.2f} kgf·cm")
print(f"- Promedio perturbaciones rampa: {perturbation_stats['mean_ramp']:.2f} kgf·cm/s")
print("="*65)

# --- Visualización de resultados ---
plt.figure(figsize=(14, 10))

# 1. Trayectorias y setpoints
plt.subplot(2, 1, 1)
plt.plot(full_time, full_theta1, 'r-', label='θ1 (rad)')
plt.plot(full_time, full_theta2, 'b-', label='θ2 (rad)')

# Dibujar setpoints
current_time = 0
for i, target in enumerate(targets):
    duration = num_steps * Ts
    plt.hlines(target[0], current_time, current_time + duration, colors='red', linestyles='--', alpha=0.5)
    plt.hlines(target[1], current_time, current_time + duration, colors='blue', linestyles='--', alpha=0.5)
    if i > 0:
        plt.axvline(x=current_time, color='gray', linestyle=':', alpha=0.3)
    current_time += duration

plt.ylabel('Posición (rad)')
plt.title('Trayectorias y Setpoints')
plt.legend()
plt.grid(True)

# 2. Torques y perturbaciones
plt.subplot(2, 1, 2)
plt.plot(full_time, full_u1, 'orange', label='τ1 (kgf·cm)')
plt.plot(full_time, full_u2, 'brown', label='τ2 (kgf·cm)')
plt.plot(full_time, full_perturbations[:,0], 'g--', label='Pert. escalón', alpha=0.7)
plt.plot(full_time, full_perturbations[:,1], 'm--', label='Pert. rampa', alpha=0.7)
plt.axhline(y=-50, color='k', linestyle='--', alpha=0.3)
plt.ylabel('Torque (kgf·cm)')
plt.xlabel('Tiempo (s)')
plt.title('Torques Aplicados y Perturbaciones')
plt.legend()
plt.grid(True)

plt.tight_layout()

# 3. Distribución de consumo energético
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

# 4. Histograma de torques
plt.figure(figsize=(14, 6))
plt.subplot(1, 2, 1)
plt.hist(full_u1, bins=20, color='blue', alpha=0.7)
plt.axvline(tau1_stats['mean'], color='k', linestyle='dashed', linewidth=1, label=f'Media: {tau1_stats["mean"]:.2f}')
plt.title('Distribución de Torque τ1')
plt.xlabel('Torque (kgf·cm)')
plt.ylabel('Frecuencia')
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.hist(full_u2, bins=20, color='red', alpha=0.7)
plt.axvline(tau2_stats['mean'], color='k', linestyle='dashed', linewidth=1, label=f'Media: {tau2_stats["mean"]:.2f}')
plt.title('Distribución de Torque τ2')
plt.xlabel('Torque (kgf·cm)')
plt.ylabel('Frecuencia')
plt.legend()
plt.grid(True, alpha=0.3)

plt.suptitle('Distribución de Valores de Torque', fontsize=14)
plt.tight_layout()

plt.show()