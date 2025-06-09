import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d

# Configuración de gráficos
plt.rcParams['font.size'] = 12
plt.rcParams['lines.linewidth'] = 2
plt.rcParams['axes.grid'] = True

# --- PARÁMETROS DEL MANIPULADOR ---
L1, L2, L3 = 16.5, 5, 9
num_trajectories = 50  # Simularemos 50 trayectorias
k_t, R, V_supply = 10, 0.5, 5  # Parámetros eléctricos

# --- GENERAR MÚLTIPLES TRAYECTORIAS ANGULARES ---
theta1_range = (0, np.pi)
theta2_range = (0, np.pi)
trajectories = []
time_trajectories = np.linspace(0, 50, 100)  # Tiempo simulado

for _ in range(num_trajectories):
    initial_angles = np.random.uniform(theta1_range[0], theta1_range[1], size=2)
    target_angles = np.random.uniform(theta1_range[0], theta1_range[1], size=2)
    qt = np.linspace(initial_angles, target_angles, 100)  # Trayectoria angular
    trajectories.append(qt)

# --- INTERPOLAR PARA SIMULACIÓN ---
interpolated_trajectories = []
for qt in trajectories:
    theta1_interp = interp1d(time_trajectories, qt[:, 0], kind='cubic', fill_value="extrapolate")
    theta2_interp = interp1d(time_trajectories, qt[:, 1], kind='cubic', fill_value="extrapolate")
    interpolated_trajectories.append((theta1_interp, theta2_interp))

# --- SISTEMA CONTROLADO ---
def sistema_linealizado(t, x, theta1_interp, theta2_interp):
    Kp1, Kp2 = 250, 75
    Kd1, Kd2 = 180, 100
    
    setpoint1 = theta1_interp(t)
    setpoint2 = theta2_interp(t)
    
    u1 = -Kp1 * (x[0] - setpoint1) - Kd1 * x[2]
    u2 = -Kp2 * (x[1] - setpoint2) - Kd2 * x[3]
    
    dx1, dx2 = x[2], x[3]
    dx3 = 0.503*x[0] + 0.0067*u1
    dx4 = -18.73*x[1] - 2.902*x[2] + 0.584*u2
    
    return [dx1, dx2, dx3, dx4]

# Simular cada trayectoria
simulations = []
t_span = (0, 20)
t_eval = np.linspace(*t_span, 1000)

for theta1_interp, theta2_interp in interpolated_trajectories:
    x0 = [theta1_interp(0), theta2_interp(0), 0, 0]
    sol = solve_ivp(sistema_linealizado, t_span, x0, t_eval=t_eval, 
                   args=(theta1_interp, theta2_interp))
    simulations.append(sol)

# --- CÁLCULO DE ESTADÍSTICAS COMPLETAS ---
torques = []
powers = []
max_powers = []
mean_powers = []
errors_theta1 = []
errors_theta2 = []
tiempos_establecimiento_theta1 = []
tiempos_establecimiento_theta2 = []
eficiencias = []
colores = []
energia_total_global = 0

def calcular_tiempo_establecimiento(tiempo, señal, setpoint, margen=0.05):
    """Calcula el tiempo de establecimiento para una señal dentro del margen especificado"""
    dentro_limite = np.where(np.abs(señal - setpoint) < margen)[0]
    if len(dentro_limite) > 0:
        return tiempo[dentro_limite[0]]
    return tiempo[-1]

for sol, (theta1_interp, theta2_interp) in zip(simulations, interpolated_trajectories):
    u1_vals, u2_vals, power_vals = [], [], []
    
    for i, t in enumerate(sol.t):
        x = sol.y[:, i]
        u1 = np.clip(-200*(x[0] - theta1_interp(t)) - 150*x[2], 0, 100)
        u2 = np.clip(-100*(x[1] - theta2_interp(t)) - 80*x[3], 0, 100)
        
        I1, I2 = u1/k_t, u2/k_t
        P_total = V_supply*(abs(I1) + abs(I2)) + R*(I1**2 + I2**2)
        
        power_vals.append(P_total)
        u1_vals.append(u1)
        u2_vals.append(u2)
    
    # Almacenar datos de potencia
    powers.append(power_vals)
    max_powers.append(np.max(power_vals))
    mean_powers.append(np.mean(power_vals))
    
    # Calcular energía y eficiencia
    energia_total = np.trapz(power_vals, sol.t)
    energia_total_global += energia_total
    
    dist_angular = np.sqrt((sol.y[0][-1] - sol.y[0][0])**2 + 
                   (sol.y[1][-1] - sol.y[1][0])**2)
    eficiencia = dist_angular / (energia_total + 1e-10)  # Evitar división por cero
    
    # Almacenar métricas
    errors_theta1.append(np.abs(sol.y[0][-1] - theta1_interp(50)))
    errors_theta2.append(np.abs(sol.y[1][-1] - theta2_interp(50)))
    
    tiempos_establecimiento_theta1.append(
        calcular_tiempo_establecimiento(sol.t, sol.y[0], theta1_interp(50)))
    tiempos_establecimiento_theta2.append(
        calcular_tiempo_establecimiento(sol.t, sol.y[1], theta2_interp(50)))
    
    eficiencias.append(eficiencia)
    
    # Clasificar por consumo energético
    if energia_total < 300:
        colores.append('blue')
    elif energia_total < 450:
        colores.append('green')
    else:
        colores.append('red')

# --- PLOTEAR EVOLUCIÓN DE POTENCIA ---
plt.figure(figsize=(12, 8))
for i, power_vals in enumerate(powers):
    plt.plot(simulations[i].t, power_vals, color=colores[i], alpha=0.7, linewidth=0.7)

plt.xlabel('Tiempo [s]')
plt.ylabel('Potencia [W]')
plt.title('Evolución de la Potencia en Cada Trayectoria')
plt.tight_layout()

# --- RESULTADOS ESTADÍSTICOS COMPLETOS ---
print("\n📊 ANÁLISIS ESTADÍSTICO COMPLETO")
print("="*65)
print(f"⚡ Energía total combinada: {energia_total_global:.2f} J")
print(f"🌱 Eficiencia energética promedio: {np.mean(eficiencias):.6f} rad/J")
print(f"💥 Potencia máxima global: {np.max(max_powers):.2f} W")
print(f"🔋 Potencia mínima máxima: {np.min(max_powers):.2f} W")
print(f"🔌 Potencia máxima promedio: {np.mean(max_powers):.2f} W")
print(f"⚡ Potencia media global: {np.mean(mean_powers):.2f} W")
print(f"🎯 Error final promedio θ1: {np.mean(errors_theta1):.4f} rad (Objetivo: <0.05 rad)")
print(f"🎯 Error final promedio θ2: {np.mean(errors_theta2):.4f} rad (Objetivo: <0.05 rad)")
print(f"⏱ Tiempo establecimiento promedio θ1: {np.mean(tiempos_establecimiento_theta1):.2f} s")
print(f"⏱ Tiempo establecimiento promedio θ2: {np.mean(tiempos_establecimiento_theta2):.2f} s")
print("="*65)
print("Distribución de consumo energético:")
print(f"- Bajo (<300 J): {colores.count('blue')} trayectorias")
print(f"- Medio (300-450 J): {colores.count('green')} trayectorias")
print(f"- Alto (>450 J): {colores.count('red')} trayectorias")
print("="*65)
print("Distribución de potencias máximas:")
print(f"- Máxima potencia registrada: {np.max(max_powers):.2f} W")
print(f"- Mínima potencia máxima: {np.min(max_powers):.2f} W")
print(f"- Promedio de potencias máximas: {np.mean(max_powers):.2f} W")
print("="*65)

plt.show()