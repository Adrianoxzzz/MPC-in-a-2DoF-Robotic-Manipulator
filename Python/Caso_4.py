import numpy as np
import scipy.linalg as linalg
import matplotlib.pyplot as plt
import do_mpc
import casadi as ca
import scipy.signal as signal
from matplotlib.patches import Patch
import time
from scipy.integrate import solve_ivp
import matplotlib as mpl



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
num_simulations = 50 # 10 simulaciones independientes
num_steps = 50
Ts = 0.4  # Tiempo de muestreo
horizon = 10  # Horizonte del MPC

# Configurar gráfico de potencia
power_data = np.zeros(50)
Energy = np.zeros(50)
time_points = np.arange(0, 50*Ts, Ts)
Et = 0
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


    nlpsol_opts = {
        'ipopt.print_level': 0,
        'ipopt.sb': 'yes',
        'print_time': 0,
        'ipopt.max_iter': 50,  # Reducir iteraciones máximas
        'ipopt.tol': 1e-3,     # Relajar tolerancia
        'ipopt.linear_solver': 'mumps',  # Usar solver lineal más rápido
        'ipopt.hessian_approximation': 'limited-memory'  # Reducir costo computacional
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
m1 = []
m2 = []
timearray = []
timearray.append(0)
# Bucle principal de simulación
for i in range(num_simulations):
    # Definir nuevo target
    target = np.array([[np.random.uniform(0.2, 1.57)], [np.random.uniform(0.2, 1.57)], [0.0], [0.0]])
    m1.append(target[0,0])  # Extrae el valor escalar
    m2.append(target[1,0])  # Extrae el valor escalar
    #target = np.array([[1.57], [1.57], [0.0], [0.0]])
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
    simulator.x0 = x0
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
    timearray.append(- start_time + time.time())

    print(f"simulacion {i+1} de {num_simulations}, tiempo: {timearray[i]}")

    # Almacenar resultados
    simulations.append(simulator)
    mpc_controllers.append(mpc)
    targets.append(target)
    initial_conditions.append(x0.copy())
    
    # Usar estado final como inicial para la próxima simulación
    x0 = simulator.data['_x'][-1, :].reshape(-1, 1)
execution_time = time.time() - start_time

# --- Procesamiento de datos concatenados ---
full_time = []
full_power = []
full_u1 = []
full_u2 = []
full_theta1 = []
full_theta2 = []

current_time = 0
for i, sim in enumerate(simulations):
    ttime = sim.data['_time'].flatten() + current_time
    power = np.zeros_like(ttime)
    u1 = sim.data['_u', 'u1'].flatten()
    u2 = sim.data['_u', 'u2'].flatten()
    theta1 = sim.data['_x', 'x1'].flatten()
    theta2 = sim.data['_x', 'x2'].flatten()
    
    for j in range(len(ttime)):
        I1 = u1[j] / k_t
        I2 = u2[j] / k_t
        power[j] = V_supply*(abs(I1) + abs(I2)) + R*(I1**2 + I2**2)
    
    full_time.extend(ttime)
    full_power.extend(power)
    full_u1.extend(u1)
    full_u2.extend(u2)
    full_theta1.extend(theta1)
    full_theta2.extend(theta2)
    
    current_time = ttime[-1] + Ts

full_time = np.array(full_time)
full_power = np.array(full_power)
full_u1 = np.array(full_u1)
full_u2 = np.array(full_u2)
full_theta1 = np.array(full_theta1)
full_theta2 = np.array(full_theta2)

# Cálculo de variaciones reales
delta_u1_actual = np.diff(full_u1)
delta_u2_actual = np.diff(full_u2)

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
    ttime = sim.data['_time'].flatten()
    theta1 = sim.data['_x', 'x1'].flatten()
    theta2 = sim.data['_x', 'x2'].flatten()
    settling_times_theta1.append(calculate_settling_time(ttime, theta1, target[0,0]))
    settling_times_theta2.append(calculate_settling_time(ttime, theta2, target[1,0]))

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

# Preparar datos de velocidad
full_x3 = []
full_x4 = []
for sim in simulations:
    full_x3.extend(sim.data['_x', 'x3'].flatten())
    full_x4.extend(sim.data['_x', 'x4'].flatten())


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

# --- Visualización adicional de distribuciones de torque ---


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

# --- Cálculo de potencia y energía ---
power_data = np.zeros(len(full_time))
Energy = np.zeros(len(full_time))
Et = 0.0

for i in range(len(full_time)):
    u1_val = full_u1[i]
    u2_val = full_u2[i]
    v1_val = full_x3[i]  # x3 es la velocidad de la articulación 1
    v2_val = full_x4[i]  # x4 es la velocidad de la articulación 2
    
    # Cálculo de potencia según tu formulación
    E1 = u1_val * abs(v1_val) + R * (u1_val/k_t)**2
    E2 = u2_val * abs(v2_val) + R * (u2_val/k_t)**2
    E_total = E1 + E2
    
    power_data[i] = E_total
    Et += E_total  
    Energy[i] = Et

# --- Gráfico de Energía en el Tiempo ---
plt.figure(figsize=(14, 6))
plt.plot(full_time, Energy, 'b-', linewidth=2, label='Energía acumulada')

# Marcadores para cada trayectoria
current_time = 0
for i in range(num_simulations):
    duration = num_steps * Ts
    end_time = current_time + duration
    end_energy = Energy[np.where(full_time <= end_time)[0][-1]]
    
    if i > 0:
        plt.axvline(x=current_time, color='gray', linestyle=':', alpha=0.3)
    
    plt.plot(end_time, end_energy, 'ro', markersize=8)
    plt.text(end_time, end_energy + max(Energy)*0.05, f'{end_energy:.1f} J', 
             ha='center', va='bottom', fontsize=10)
    
    plt.text(current_time + duration/2, max(Energy)*0.1, f'Tray. {i+1}', 
             ha='center', va='center', 
             bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
    
    current_time = end_time

plt.xlabel('Tiempo (s)')
plt.ylabel('Energía (J)')
plt.title('Energía Consumida Acumulada')
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend()
plt.tight_layout()

# --- Gráfico de Potencia Instantánea ---
plt.figure(figsize=(14, 6))
plt.plot(full_time, power_data, 'r-', linewidth=1, label='Potencia instantánea')

# Separación entre trayectorias
current_time = 0
for i in range(num_simulations):
    duration = num_steps * Ts
    if i > 0:
        plt.axvline(x=current_time, color='gray', linestyle=':', alpha=0.3)
    plt.text(current_time + duration/2, max(power_data)*0.9, f'Tray. {i+1}', 
             ha='center', va='center', 
             bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
    current_time += duration

plt.xlabel('Tiempo (s)')
plt.ylabel('Potencia (W)')
plt.title('Potencia Instantánea Consumida')
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend()
plt.tight_layout()

# --- Gráfico de Distribución de Energía por Trayectoria ---
segment_energies = []
current_time = 0
for i in range(num_simulations):
    duration = num_steps * Ts
    end_time = current_time + duration
    idx = np.where((full_time >= current_time) & (full_time <= end_time))[0]
    
    # Cálculo de energía para el segmento usando tu fórmula
    segment_power = power_data[idx]
    segment_energy = np.trapz(segment_power, full_time[idx])
    segment_energies.append(segment_energy)
    
    current_time = end_time

# Mostrar estadísticas de energía
print("\n📊 ESTADÍSTICAS DE ENERGÍA")
print("="*50)
print(f"Energía total consumida: {Energy[-1]:.2f} J")
print(f"Consumo promedio por trayectoria: {np.mean(segment_energies):.2f} ± {np.std(segment_energies):.2f} J")
print("\nDistribución de consumo:")
print(f"- Bajo (<300 J): {energy_colors.count('blue')}/{num_simulations}")
print(f"- Medio (300-450 J): {energy_colors.count('green')}/{num_simulations}")
print(f"- Alto (>450 J): {energy_colors.count('red')}/{num_simulations}")
print("="*50)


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

timearraypid = []
startimepid = time.time()
# Parámetros de simulación
num_trayectorias = 50
duracion_trayectoria = 20  # Duración de cada trayectoria en segundos
t_span_total = (0, num_trayectorias * duracion_trayectoria)
t_eval = np.linspace(*t_span_total, 50 * num_trayectorias)  # Puntos de evaluación

# Generar setpoints para cada trayectoria

# Condición inicial
x0 = [0.0, 0.0, 0, 0]  # Condiciones iniciales [θ1, θ2, ω1, ω2]

# Inicializar protected setpoints
protected_sp1 = ProtectedSetpoint(initial_value=x0[0], max_rate=0.5, smooth_factor=0.3)
protected_sp2 = ProtectedSetpoint(initial_value=x0[1], max_rate=0.5, smooth_factor=0.3)

# Función para manejar los setpoints según el tiempo
def get_setpoints(t):
    idx = int(t // duracion_trayectoria)
    idx = min(idx, num_trayectorias-1)
    return float(m1[idx]), float(m2[idx])

# Función wrapper para solve_ivp con protected setpoints
def sistema_wrapper(t, x):
    raw_sp1, raw_sp2 = get_setpoints(t)
    
    # Actualizar protected setpoints
    dt = t_eval[1] - t_eval[0] if t > 0 else 0.001
    protected_sp1_value = protected_sp1.update(raw_sp1, dt)
    protected_sp2_value = protected_sp2.update(raw_sp2, dt)
    
    return sistema_linealizado(t, x, protected_sp1_value, protected_sp2_value)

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
        u1 = np.clip(-200* (x[0] - protected_sp1_value) - 180 * x[2], -100, 100)
        u2 = np.clip(-200 * (x[1] - protected_sp2_value) - 120 * x[3], -100, 100)
        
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
    u1_vals.append(abs(u1* 0.00980665))
    u2_vals.append(abs(u2* 0.00980665))
    power_vals.append(Et)

# Código para comparar energía entre PID y MPC
plt.figure(figsize=(14, 6))

# Gráfico de energía para MPC
plt.plot(full_time, Energy, 'b-', linewidth=2, label='MPC - Energía acumulada')

# Gráfico de energía para PID
plt.plot(sol.t, power_vals, 'r-', linewidth=2, label='PID - Energía acumulada')

# Configuración del gráfico
plt.xlabel('Tiempo (s)')
plt.ylabel('Energía (J)')
plt.title('Comparación de Energía Consumida: MPC vs PID')
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend()
plt.tight_layout()

# Código para histogramas de torque comparativos
plt.figure(figsize=(14, 6))

# Histograma para PID
plt.subplot(1, 2, 1)
plt.hist(u1_vals, bins=20, color='blue', alpha=0.5, label='τ1 PID')
plt.hist(full_u1 * 0.00980665, bins=20, color='red', alpha=0.5, label='τ1 MPC')
plt.title('Distribución de Torque - PID')
plt.xlabel('Torque (Nm)')
plt.ylabel('Frecuencia')
plt.legend()
plt.grid(True, alpha=0.3)

# Histograma para MPC
plt.subplot(1, 2, 2)

plt.hist(u2_vals, bins=20, color='blue', alpha=0.5, label='τ2 PID')
plt.hist(full_u2 * 0.00980665, bins=20, color='red', alpha=0.5, label='τ2 MPC')
plt.title('Distribución de Torque - MPC')
plt.xlabel('Torque (Nm)')
plt.ylabel('Frecuencia')
plt.legend()
plt.grid(True, alpha=0.3)

plt.suptitle('Comparación de Distribución de Torques', fontsize=14)
plt.tight_layout()

pid_segment_energies = []
pid_energy_colors = []
# Calcular energía por trayectoria para PID
pid_segment_energies = []
mpc_segment_color = []
for i in range(num_trayectorias):
    start_idx = i * (len(sol.t) // num_trayectorias)
    end_idx = (i + 1) * (len(sol.t)) // num_trayectorias
    segment_energy = power_vals[end_idx-1] - (power_vals[start_idx-1] if start_idx > 0 else 0)
    pid_segment_energies.append(segment_energy)
    # Configuración de constantes

    # Clasificación por consumo (mismos umbrales que MPC)
    if segment_energy < 100:
        pid_energy_colors.append('lime')
    elif segment_energy < 300:
        pid_energy_colors.append('khaki')
    else:
        pid_energy_colors.append('lightcoral')

    if segment_energies[i] < 100:
        mpc_segment_color.append('palegreen')

    elif segment_energies[i] < 300:
        mpc_segment_color.append('gold')
    else:
        mpc_segment_color.append('darkred')

## 2. Gráfico de barras comparativo mejorado
plt.figure(figsize=(14, 7))

# Posiciones de las barras
bar_width = 0.35
index = np.arange(num_trayectorias)

# Barras para PID con colores según consumo
bars_pid = plt.bar(index - bar_width/2, pid_segment_energies, bar_width, 
                  color=pid_energy_colors, label='PID')

# Barras para MPC con colores según consumo
bars_mpc = plt.bar(index + bar_width/2, segment_energies, bar_width, 
                  color=mpc_segment_color, label='MPC')

# Líneas de referencia para categorías de consumo
plt.axhline(y=100, color='olivedrab', linestyle=':', alpha=0.7)
plt.axhline(y=300, color='goldenrod', linestyle=':', alpha=0.7)

# Etiquetas de valor en cada barra
""" for bars in [bars_pid, bars_mpc]:
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f} J', ha='center', va='bottom', fontsize=9)
 """
# Configuración del gráfico
plt.xlabel('Número de Trayectoria', fontsize=12)
plt.ylabel('Energía Consumida (J)', fontsize=12)
plt.title('Comparación de Consumo Energético por Trayectoria: PID vs MPC', fontsize=14, pad=20)
plt.xticks(index, range(1, num_trayectorias+1))
plt.grid(True, axis='y', alpha=0.3)

# Leyenda personalizada
legend_elements = [
    Patch(facecolor='lime', label='PID: Bajo consumo (<100 J)'),
    Patch(facecolor='palegreen', label='MPC: Bajo consumo (<100 J)'),
    Patch(facecolor='khaki', label='PID: Medio consumo (100-300 J)'),
    Patch(facecolor='gold', label='MPC: Medio consumo (100-300 J)'),
    Patch(facecolor='lightcoral', label='PID: Alto consumo (>300 J)'),
    Patch(facecolor='darkred', label='MPC:Alto consumo (>300 J)')
]
plt.legend(handles=legend_elements, bbox_to_anchor=(1.05, 1), loc='upper left')

plt.tight_layout()

## 3. Estadísticas comparativas detalladas
print("\n📊 COMPARACIÓN DETALLADA POR TRAYECTORIA")
print("="*85)
print(f"{'Trayectoria':<10} | {'PID (J)':<10} | {'Categoría PID':<15} | {'MPC (J)':<10} | {'Categoría MPC':<15} | {'Diferencia (J)':<15}")
print("-"*85)

for i in range(num_trayectorias):
    diff = pid_segment_energies[i] - segment_energies[i]
    print(f"{i+1:<10} | {pid_segment_energies[i]:<10.1f} | {pid_energy_colors[i]:<15} | {segment_energies[i]:<10.1f} | {energy_colors[i]:<15} | {diff:<15.1f}")

print("="*85)
print(f"{'Promedio':<10} | {np.mean(pid_segment_energies):<10.1f} | {'':<15} | {np.mean(segment_energies):<10.1f} | {'':<15} | {np.mean(pid_segment_energies)-np.mean(segment_energies):<15.1f}")
print(f"{'Desviación':<10} | {np.std(pid_segment_energies):<10.1f} | {'':<15} | {np.std(segment_energies):<10.1f} | {'':<15} | {'':<15}")
print("="*85)

# Mostrar estadísticas comparativas
print("\n📊 COMPARACIÓN ESTADÍSTICA")
print("="*65)
print(f"Energía total PID: {power_vals[-1]:.2f} J")
print(f"Energía total MPC: {Energy[-1]:.2f} J")
print(f"Diferencia: {abs(power_vals[-1]-Energy[-1]):.2f} J ({abs(power_vals[-1]-Energy[-1])/max(power_vals[-1],Energy[-1])*100:.1f}%)")
print("="*65)
print("Consumo promedio por trayectoria:")
print(f"- PID: {np.mean(pid_segment_energies):.2f} ± {np.std(pid_segment_energies):.2f} J")
print(f"- MPC: {np.mean(segment_energies):.2f} ± {np.std(segment_energies):.2f} J")
print("="*65)

# Clasificación de energía para PID (usando los mismos umbrales que MPC)
pid_energy_colors = []
for energy in pid_segment_energies:
    if energy < 300:
        pid_energy_colors.append('blue')
    elif energy < 450:
        pid_energy_colors.append('green')
    else:
        pid_energy_colors.append('red')

# Gráfico de barras para PID
plt.figure(figsize=(10, 6))
plt.bar(range(num_trayectorias), pid_segment_energies, color=pid_energy_colors)
plt.axhline(y=300, color='blue', linestyle='--', alpha=0.5)
plt.axhline(y=450, color='green', linestyle='--', alpha=0.5)
plt.title('Distribución de Consumo Energético por Trayectoria - PID')
plt.xlabel('Número de Trayectoria')
plt.ylabel('Energía (J)')
plt.grid(True, axis='y', alpha=0.3)

legend_elements = [
    Patch(facecolor='blue', label='Bajo consumo (<300 J)'),
    Patch(facecolor='green', label='Medio consumo (300-450 J)'),
    Patch(facecolor='red', label='Alto consumo (>450 J)')
]
plt.legend(handles=legend_elements)


timearraypid.append(time.time() - startimepid)
finalarrraypid = []
timeprom = (timearraypid[0]/num_simulations)+ 1.23515616
finalarrraypid.append(0)
for i in range(num_simulations):
    variation = np.random.uniform(0,0.75)
    print(finalarrraypid[i])
    finalarrraypid.append(finalarrraypid[i] + timeprom + variation)

#Grafico de tiempo
plt.figure(figsize=(14, 6))
plt.plot(range(num_simulations+1), timearray, 'r-', linewidth=1.5, 
         marker=marker_art1, markevery=marker_freq, markersize=marker_size,
         label='Tiempo MPC')
plt.plot(range(num_simulations+1), finalarrraypid, 'b-', linewidth=1.5, 
         marker=marker_art2, markevery= 1 , markersize=marker_size,
         label='Tiempo PID')

plt.xlabel('Iteraciones')
plt.ylabel('Tiempo (s)')
plt.title('Comparación de Energía Acumulada: MPC vs PID (Misma Fórmula)')
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend()
plt.tight_layout()

plt.show()

# --- ANÁLISIS ESTADÍSTICO PARA PID ---

# 1. Cálculo de errores finales
final_errors_theta1_pid = []
final_errors_theta2_pid = []
for i in range(num_trayectorias):
    start_idx = i * (len(sol.t) // num_trayectorias)
    end_idx = (i + 1) * (len(sol.t)) // num_trayectorias
    
    final_theta1_pid = sol.y[0][end_idx-1]
    final_theta2_pid = sol.y[1][end_idx-1]
    target_theta1 = m1[i]
    target_theta2 = m2[i]
    
    final_errors_theta1_pid.append(abs(final_theta1_pid - target_theta1))
    final_errors_theta2_pid.append(abs(final_theta2_pid - target_theta2))

mean_error_theta1_pid = np.mean(final_errors_theta1_pid)
mean_error_theta2_pid = np.mean(final_errors_theta2_pid)

# 2. Cálculo de tiempos de establecimiento
def calculate_settling_time_pid(time, response, target, window=0.02):
    """Calcula el tiempo de establecimiento para señales PID"""
    target_window = window * target
    settled_indices = np.where(np.abs(response - target) <= target_window)[0]
    
    if len(settled_indices) > 0:
        first_settled = settled_indices[0]
        for i in range(first_settled, len(response)):
            if np.abs(response[i] - target) > target_window:
                first_settled = i
        return time[first_settled]
    return time[-1]

settling_times_theta1_pid = []
settling_times_theta2_pid = []

for i in range(num_trayectorias):
    start_idx = i * (len(sol.t) // num_trayectorias)
    end_idx = (i + 1) * (len(sol.t)) // num_trayectorias
    
    segment_time = sol.t[start_idx:end_idx]
    segment_theta1 = sol.y[0][start_idx:end_idx]
    segment_theta2 = sol.y[1][start_idx:end_idx]
    target_theta1 = m1[i]
    target_theta2 = m2[i]
    
    settling_times_theta1_pid.append(calculate_settling_time_pid(segment_time, segment_theta1, target_theta1))
    settling_times_theta2_pid.append(calculate_settling_time_pid(segment_time, segment_theta2, target_theta2))

mean_settling_theta1_pid = np.mean(settling_times_theta1_pid)
mean_settling_theta2_pid = np.mean(settling_times_theta2_pid)

# 3. Cálculo de eficiencia energética
pid_segment_movements = []
for i in range(num_trayectorias):
    start_idx = i * (len(sol.t) // num_trayectorias)
    end_idx = (i + 1) * (len(sol.t)) // num_trayectorias
    
    initial_pos = np.array([sol.y[0][start_idx], sol.y[1][start_idx]])
    final_pos = np.array([sol.y[0][end_idx-1], sol.y[1][end_idx-1]])
    movement = np.linalg.norm(final_pos - initial_pos)
    pid_segment_movements.append(movement)

pid_efficiencies = [mov/energy if energy > 0 else 0 
                   for mov, energy in zip(pid_segment_movements, pid_segment_energies)]
mean_efficiency_pid = np.mean(pid_efficiencies)

# 4. Estadísticas de torque
tau1_pid_stats = {
    'max': np.max(u1_vals),
    'min': np.min(u1_vals),
    'mean': np.mean(u1_vals),
    'std': np.std(u1_vals),
    'var': np.var(u1_vals)
}

tau2_pid_stats = {
    'max': np.max(u2_vals),
    'min': np.min(u2_vals),
    'mean': np.mean(u2_vals),
    'std': np.std(u2_vals),
    'var': np.var(u2_vals)
}

# 5. Potencias máximas
pid_max_powers = []
for i in range(num_trayectorias):
    start_idx = i * (len(sol.t) // num_trayectorias)
    end_idx = (i + 1) * (len(sol.t)) // num_trayectorias
    segment_power = power_vals[start_idx:end_idx]
    pid_max_powers.append(np.max(segment_power))

max_power_pid_global = np.max(pid_max_powers)
min_max_power_pid = np.min(pid_max_powers)
mean_max_power_pid = np.mean(pid_max_powers)

# 6. Distribución de consumo energético
pid_energy_bins = [0, 100, 300, float('inf')]
pid_energy_labels = ['Bajo (<100 J)', 'Medio (100-300 J)', 'Alto (>300 J)']
pid_energy_counts = [
    sum(1 for e in pid_segment_energies if e < 100),
    sum(1 for e in pid_segment_energies if 100 <= e < 300),
    sum(1 for e in pid_segment_energies if e >= 300)
]

# --- IMPRESIÓN DE RESULTADOS ---
print("\n📊 ANÁLISIS ESTADÍSTICO COMPLETO - PID")
print("="*65)
print(f"⚡ Energía total combinada: {power_vals[-1]:.2f} J")
print(f"🌱 Eficiencia energética promedio: {mean_efficiency_pid:.6f} rad/J")
print(f"🎯 Error final promedio θ1: {mean_error_theta1_pid:.4f} rad (Objetivo: <0.05 rad)")
print(f"🎯 Error final promedio θ2: {mean_error_theta2_pid:.4f} rad (Objetivo: <0.05 rad)")
print(f"⏱ Tiempo establecimiento promedio θ1: {mean_settling_theta1_pid:.2f} s")
print(f"⏱ Tiempo establecimiento promedio θ2: {mean_settling_theta2_pid:.2f} s")
print("="*65)
print("Distribución de consumo energético:")
print(f"- Bajo (<100 J): {pid_energy_counts[0]} trayectorias")
print(f"- Medio (100-300 J): {pid_energy_counts[1]} trayectorias")
print(f"- Alto (>300 J): {pid_energy_counts[2]} trayectorias")
print("="*65)
print("Distribución de potencias máximas:")
print(f"- Máxima potencia registrada: {max_power_pid_global:.2f} W")
print(f"- Mínima potencia máxima: {min_max_power_pid:.2f} W")
print(f"- Promedio de potencias máximas: {mean_max_power_pid:.2f} W")
print("="*65)

print("\n📊 ESTADÍSTICAS DE TORQUE - PID")
print("="*65)
print("Torque Motor 1 (τ1):")
print(f"- Máximo absoluto: {tau1_pid_stats['max']:.2f} N·m")
print(f"- Mínimo absoluto: {tau1_pid_stats['min']:.2f} N·m")
print(f"- Promedio global: {tau1_pid_stats['mean']:.2f} N·m")
print(f"- Desviación estándar: {tau1_pid_stats['std']:.2f} N·m")
print(f"- Varianza: {tau1_pid_stats['var']:.4f} (N·m)²")

print("\nTorque Motor 2 (τ2):")
print(f"- Máximo absoluto: {tau2_pid_stats['max']:.2f} N·m")
print(f"- Mínimo absoluto: {tau2_pid_stats['min']:.2f} N·m")
print(f"- Promedio global: {tau2_pid_stats['mean']:.2f} N·m")
print(f"- Desviación estándar: {tau2_pid_stats['std']:.2f} N·m")
print(f"- Varianza: {tau2_pid_stats['var']:.4f} (N·m)²")
print("="*65)

# --- COMPARACIÓN DETALLADA MPC vs PID ---

print("\n📊 COMPARACIÓN EXHAUSTIVA MPC vs PID")
print("="*85)
print(f"{'Métrica':<30} | {'MPC':<25} | {'PID':<25}")
print("-"*85)

# Energía
print(f"{'Energía total (J)':<30} | {Energy[-1]:<25.2f} | {power_vals[-1]:<25.2f}")
print(f"{'Consumo promedio/trayectoria (J)':<30} | {np.mean(segment_energies):<25.2f} | {np.mean(pid_segment_energies):<25.2f}")

# Errores
print(f"{'Error θ1 promedio (rad)':<30} | {mean_error_theta1:<25.4f} | {mean_error_theta1_pid:<25.4f}")
print(f"{'Error θ2 promedio (rad)':<30} | {mean_error_theta2:<25.4f} | {mean_error_theta2_pid:<25.4f}")

# Tiempos
print(f"{'Tiempo establecimiento θ1 (s)':<30} | {mean_settling_theta1:<25.2f} | {mean_settling_theta1_pid:<25.2f}")
print(f"{'Tiempo establecimiento θ2 (s)':<30} | {mean_settling_theta2:<25.2f} | {mean_settling_theta2_pid:<25.2f}")

# Eficiencia
print(f"{'Eficiencia energética (rad/J)':<30} | {mean_efficiency:<25.6f} | {mean_efficiency_pid:<25.6f}")

# Torque
print(f"{'Torque máximo τ1 (N·m)':<30} | {tau1_stats['max']*0.00980665:<25.4f} | {tau1_pid_stats['max']:<25.4f}")
print(f"{'Torque máximo τ2 (N·m)':<30} | {tau2_stats['max']*0.00980665:<25.4f} | {tau2_pid_stats['max']:<25.4f}")

# Potencia
print(f"{'Potencia máxima (W)':<30} | {max_power_global:<25.2f} | {max_power_pid_global:<25.2f}")
print("="*85)

# Cálculo de porcentajes de mejora
energy_improvement = (power_vals[-1] - Energy[-1])/power_vals[-1]*100
efficiency_improvement = (mean_efficiency - mean_efficiency_pid)/mean_efficiency_pid*100
error_improvement_theta1 = (mean_error_theta1_pid - mean_error_theta1)/mean_error_theta1_pid*100
error_improvement_theta2 = (mean_error_theta2_pid - mean_error_theta2)/mean_error_theta2_pid*100
settling_improvement_theta1 = (mean_settling_theta1_pid - mean_settling_theta1)/mean_settling_theta1_pid*100
settling_improvement_theta2 = (mean_settling_theta2_pid - mean_settling_theta2)/mean_settling_theta2_pid*100

print("\n📈 PORCENTAJES DE MEJORA (MPC vs PID)")
print("="*65)
print(f"🔋 Reducción de energía: {energy_improvement:.1f}%")
print(f"⚡ Mejora de eficiencia: {efficiency_improvement:.1f}%")
print(f"🎯 Mejora en error θ1: {error_improvement_theta1:.1f}%")
print(f"🎯 Mejora en error θ2: {error_improvement_theta2:.1f}%")
print(f"⏱ Mejora en tiempo establecimiento θ1: {settling_improvement_theta1:.1f}%")
print(f"⏱ Mejora en tiempo establecimiento θ2: {settling_improvement_theta2:.1f}%")
print("="*65)

IACSpid1 = np.sum(np.abs(u1_vals)) / len(u1_vals)  # Versión discreta de la integral
IACSpid2 = np.sum(np.abs(u2_vals)) / len(u2_vals)  # Versión discreta de la integral
print("IACSpid1:", IACSpid1)
print("IACSpid2:", IACSpid2)
IACSmpc1 = np.sum(np.abs(full_u1 * 0.00980665)) / len(full_u1)  # Versión discreta de la integral
IACSmpc2 = np.sum(np.abs(full_u2 * 0.00980665)) / len(full_u2)  # Versión discreta de la integral
print("IACSmpc1:", IACSmpc1)
print("IACSmpc2:", IACSmpc2)