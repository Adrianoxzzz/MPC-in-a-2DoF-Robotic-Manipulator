import numpy as np
import scipy.linalg as linalg
import matplotlib.pyplot as plt
import do_mpc
import casadi as ca
import scipy.signal as signal

# --- Parámetros del manipulador ---
L1, L2, L3 = 16.5, 5, 9
num_simulations = 1  # 50 simulaciones independientes

Ts = 0.4  # Tiempo de muestreo
horizon = 15  # Horizonte del MPC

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

    mpc.set_objective(
        mterm=300*(model.x['x1']-target[0])**2 + 300*(model.x['x2']-target[1])**2 + 
              10*(model.x['x3']-target[2])**2 + 10*(model.x['x4']-target[3])**2,
        lterm=10*(model.x['x1']-target[0])**2 + 10*(model.x['x2']-target[1])**2 +
              1*(model.x['x3']-target[2])**2 + 1*(model.x['x4']-target[3])**2 +
              0.001 * model.u['u1']**2 + 0.001 * model.u['u2']**2
    )
    mpc.set_rterm(u1=0.005, u2=0.005)
    mpc.bounds['lower', '_u', 'u1'] = 0
    mpc.bounds['upper', '_u', 'u1'] = 50
    mpc.bounds['lower', '_u', 'u2'] = 0
    mpc.bounds['upper', '_u', 'u2'] = 50
    mpc.setup()
    return mpc

# --- Simulación ---
np.random.seed(42)
simulations = []
mpc_controllers = []
targets = []
initial_conditions = []

for i in range(num_simulations):
    x0 = np.array([[np.random.uniform(0, 0.5)], 
                   [np.random.uniform(0, 0.5)], 
                   [0.0], 
                   [0.0]])
    target = np.array([[np.random.uniform(0.5, 1.5)], 
                      [np.random.uniform(0.5, 1.5)], 
                      [0.0], 
                      [0.0]])

    model = create_model()
    mpc = create_mpc(model, target)
    simulator = do_mpc.simulator.Simulator(model)
    simulator.settings.t_step = Ts
    simulator.setup()
    simulator.x0 = x0
    mpc.x0 = x0
    mpc.set_initial_guess()

    simulations.append(simulator)
    mpc_controllers.append(mpc)
    targets.append(target)
    initial_conditions.append(x0)

# --- Simulación y cálculo de métricas ---
num_steps = 50
time_points = np.arange(0, num_steps*Ts, Ts)

# Variables para análisis
powers = []
torques = [[], []]  # u1 y u2
errors_theta1 = []
errors_theta2 = []
settling_times_theta1 = []
settling_times_theta2 = []
efficiencies = []
colors = []

def calculate_settling_time(time, signal, setpoint, margin=0.05):
    within_margin = np.where(np.abs(signal - setpoint) < margin)[0]
    if len(within_margin) > 0:
        return time[within_margin[0]]
    return time[-1]
# --- Código corregido para el cálculo de eficiencia energética ---

max_powers = []
mean_powers = []
efficiencies = []


for i in range(num_simulations):
    simulator = simulations[i]
    mpc = mpc_controllers[i]
    target = targets[i]
    
    power_data = np.zeros(num_steps)
    u1_data = np.zeros(num_steps)
    u2_data = np.zeros(num_steps)
    
    for j in range(num_steps):
        u = mpc.make_step(simulator.x0)
        simulator.make_step(u)
        
        u1_val = float(u[0])
        u2_val = float(u[1])
        I1 = u1_val / k_t
        I2 = u2_val / k_t
        P_total = V_supply*(abs(I1) + abs(I2)) + R*(I1**2 + I2**2)
        
        power_data[j] = P_total
        u1_data[j] = u1_val
        u2_data[j] = u2_val
    
    # Almacenar datos
    powers.append(power_data)
    torques[0].append(u1_data)
    torques[1].append(u2_data)
    
     # Calcular métricas de potencia
    max_power = np.max(power_data)
    mean_power = np.mean(power_data)
    max_powers.append(max_power)
    mean_powers.append(mean_power)

    # Obtener condiciones iniciales y finales CORREGIDO
    initial_theta1 = float(simulator.x0['x1'])  # Acceso correcto a x0
    initial_theta2 = float(simulator.x0['x2'])
    final_theta1 = float(simulator.data['_x', 'x1'][-1,0])
    final_theta2 = float(simulator.data['_x', 'x2'][-1,0])
    
    # Calcular métricas
    error_theta1 = np.abs(final_theta1 - target[0,0])
    error_theta2 = np.abs(final_theta2 - target[1,0])
    errors_theta1.append(error_theta1)
    errors_theta2.append(error_theta2)
    
    # Tiempo de establecimiento
    theta1_traj = simulator.data['_x', 'x1'][:,0]
    theta2_traj = simulator.data['_x', 'x2'][:,0]
    
    settling_time_theta1 = calculate_settling_time(time_points, theta1_traj, target[0,0])
    settling_time_theta2 = calculate_settling_time(time_points, theta2_traj, target[1,0])
    settling_times_theta1.append(settling_time_theta1)
    settling_times_theta2.append(settling_time_theta2)
    
    # Eficiencia energética CORREGIDA
    energy = np.trapz(power_data, time_points)
    angular_distance = np.sqrt((final_theta1 - initial_theta1)**2 + 
                         (final_theta2 - initial_theta2)**2)
    efficiency = angular_distance / energy if energy > 0 else 0
    efficiencies.append(efficiency)
    
    # Color basado en energía
    if energy < 300:
        colors.append('blue')
    elif energy < 450:
        colors.append('green')
    else:
        colors.append('red')

# --- Visualización mejorada ---
plt.figure(figsize=(14, 8))
for i, power_vals in enumerate(powers):
    plt.plot(time_points, power_vals, color=colors[i], alpha=0.7, linewidth=0.7)

plt.title('Consumo de Potencia en 50 Trayectorias', fontsize=16, pad=20)
plt.xlabel('Tiempo (s)', fontsize=14)
plt.ylabel('Potencia (W)', fontsize=14)
plt.grid(True, linestyle='--', alpha=0.6)

# Añadir leyenda de colores
import matplotlib.patches as mpatches
blue_patch = mpatches.Patch(color='blue', label='Bajo consumo (<300 J)')
green_patch = mpatches.Patch(color='green', label='Medio consumo (300-450 J)')
red_patch = mpatches.Patch(color='red', label='Alto consumo (>450 J)')
plt.legend(handles=[blue_patch, green_patch, red_patch], fontsize=12)

plt.tight_layout()

# --- Resultados estadísticos ---
total_energy = sum(np.trapz(p, time_points) for p in powers)
mean_efficiency = np.mean(efficiencies)
mean_error_theta1 = np.mean(errors_theta1)
mean_error_theta2 = np.mean(errors_theta2)
mean_settling_theta1 = np.mean(settling_times_theta1)
mean_settling_theta2 = np.mean(settling_times_theta2)
max_power_global = np.max(max_powers)
mean_power_global = np.mean(mean_powers)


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
print(f"- Bajo (<300 J): {colors.count('blue')} trayectorias")
print(f"- Medio (300-450 J): {colors.count('green')} trayectorias")
print(f"- Alto (>450 J): {colors.count('red')} trayectorias")
print("="*65)
print("Distribución de potencias máximas:")
print(f"- Máxima potencia: {max_power_global:.2f} W")
print(f"- Mínima potencia máxima: {np.min(max_powers):.2f} W")
print(f"- Promedio de potencias máximas: {np.mean(max_powers):.2f} W")
print("="*65)
plt.show()