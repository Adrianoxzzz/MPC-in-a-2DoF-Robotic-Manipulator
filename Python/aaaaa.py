import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
import matplotlib as mpl

# Configuración de gráficos
mpl.rcParams['font.size'] = 12
mpl.rcParams['lines.linewidth'] = 2
mpl.rcParams['axes.grid'] = True

# Función para calcular tiempo de establecimiento
def calcular_tiempo_establecimiento(tiempo, señal, setpoint, margen=0.05):
    """Calcula el tiempo de establecimiento para una señal"""
    dentro_limite = np.where(np.abs(señal - setpoint) < margen)[0]
    if len(dentro_limite) > 0:
        return tiempo[dentro_limite[0]]
    return tiempo[-1]

# Definición del sistema controlado con límites de torque
def sistema_linealizado(t, x, setpoint1, setpoint2):
    # Parámetros del controlador
    Kp1 = 200    # Ganancia proporcional para θ1
    Kp2 = 100    # Ganancia proporcional para θ2
    Kd1 = 50    # Ganancia derivativa para θ1
    Kd2 = 70     # Ganancia derivativa para θ2
    
    # Ley de control PD con límites
    u1 = -Kp1 * (x[0] - setpoint1) - Kd1 * x[2]
    u2 = -Kp2 * (x[1] - setpoint2) - Kd2 * x[3]
    
    # Aplicar perturbaciones en torque (pasos en t=30 y t=42)
    if np.isclose(t, 30, atol=0.1) or np.isclose(t, 42, atol=0.1):
        u1 += 25
        u2 += 25
    
    # Dinámica del sistema
    dx1 = x[2]  # Velocidad θ1
    dx2 = x[3]  # Velocidad θ2
    dx3 = 0.503*x[0] + 0.0067*u1
    dx4 = -18.73*x[1] - 2.902*x[2] + 0.584*u2
    
    return [dx1, dx2, dx3, dx4]

# Parámetros de simulación
num_trayectorias = 5
duracion_trayectoria = 10  # Duración de cada trayectoria en segundos
t_span_total = (0, num_trayectorias * duracion_trayectoria)
t_eval = np.linspace(*t_span_total, 1000 * num_trayectorias)  # Puntos de evaluación

# Generar setpoints para cada trayectoria
setpoints_theta1 = np.random.uniform(0, np.pi/2, num_trayectorias)
setpoints_theta2 = np.random.uniform(0, np.pi/2, num_trayectorias)

# Condición inicial
x0 = [0.1, 0.1, 0, 0]  # Condiciones iniciales [θ1, θ2, ω1, ω2]

# Función para manejar los setpoints según el tiempo
def get_setpoints(t):
    idx = int(t // duracion_trayectoria)
    idx = min(idx, num_trayectorias-1)
    return setpoints_theta1[idx], setpoints_theta2[idx]

# Función wrapper para solve_ivp
def sistema_wrapper(t, x):
    setpoint1, setpoint2 = get_setpoints(t)
    return sistema_linealizado(t, x, setpoint1, setpoint2)

# Simular el sistema con múltiples trayectorias
sol = solve_ivp(sistema_wrapper, t_span_total, x0, t_eval=t_eval)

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
    setpoint1, setpoint2 = get_setpoints(t)
    
    # Control PD con suavizado progresivo
    if i == 0:
        u1, u2 = 0, 0
    else:
        u1 = np.clip(-200*(x[0]-setpoint1) - 150*x[2], 0, 100)
        u2 = np.clip(-100*(x[1]-setpoint2) - 80*x[3], 0, 100)
        
        # Suavizado adaptativo (más suave al inicio)
        factor = 0.8 if i < 10 else 0.5
        u1 = factor*prev_u1 + (1-factor)*u1
        u2 = factor*prev_u2 + (1-factor)*u2
    
    prev_u1, prev_u2 = u1, u2
    
    # Cálculo de potencia
    I1, I2 = u1/k_t, u2/k_t
    P_total = V_supply*(abs(I1) + abs(I2)) + R*(I1**2 + I2**2)
    
    u1_vals.append(u1)
    u2_vals.append(u2)
    power_vals.append(P_total)

# Configuración de gráficos
fig, ax = plt.subplots(4, 1, figsize=(12, 16))
fig.align_ylabels()

# Gráfico de posiciones
ax[0].plot(sol.t, sol.y[0], 'r-', label='θ1')
ax[0].plot(sol.t, sol.y[1], 'b-', label='θ2')

# Dibujar líneas de setpoints para cada trayectoria
for i in range(num_trayectorias):
    t_start = i * duracion_trayectoria
    t_end = (i+1) * duracion_trayectoria
    ax[0].axhline(y=setpoints_theta1[i], xmin=t_start/t_span_total[1], xmax=t_end/t_span_total[1], 
                 color='red', linestyle='--', alpha=0.7)
    ax[0].axhline(y=setpoints_theta2[i], xmin=t_start/t_span_total[1], xmax=t_end/t_span_total[1], 
                 color='blue', linestyle='--', alpha=0.7)

ax[0].set_ylabel('Posición [rad]')
ax[0].set_ylim(0, 2.5)
ax[0].legend(loc='upper right')

# Marcar transiciones entre trayectorias
for i in range(1, num_trayectorias):
    t_trans = i * duracion_trayectoria
    ax[0].axvline(x=t_trans, color='gray', linestyle=':', alpha=0.5)
    ax[0].text(t_trans, 2.4, f'Tray {i+1}', ha='center', va='center', backgroundcolor='white')

# Resto de gráficos (velocidades, torques, potencia) permanecen igual
ax[1].plot(sol.t, sol.y[2], 'g-', label='ω1')
ax[1].plot(sol.t, sol.y[3], 'm-', label='ω2')
ax[1].axhline(y=0, color='black', linestyle='--', alpha=0.5)
ax[1].set_ylabel('Velocidad [rad/s]')
ax[1].legend(loc='upper right')

ax[2].plot(sol.t, u1_vals, 'orange', label='τ1')
ax[2].plot(sol.t, u2_vals, 'brown', label='τ2')
ax[2].axhline(y=100, color='red', linestyle=':', alpha=0.5, label='Límite')
ax[2].set_ylabel('Torque [N.m]')
ax[2].set_ylim(-5, 105)
ax[2].legend(loc='upper right')

ax[3].plot(sol.t, power_vals, 'k-', label='Potencia total')
ax[3].set_ylabel('Potencia [W]')
ax[3].set_xlabel('Tiempo [s]')
ax[3].legend(loc='upper right')

plt.tight_layout()

# Análisis de resultados por trayectoria
print("\n" + "="*60)
print("📊 ANÁLISIS COMPLETO DEL SISTEMA CONTROLADO CON 5 TRAYECTORIAS")
print("="*60)

energia_total = np.trapz(power_vals, sol.t)
print(f"\n⚡ Energía total: {energia_total:.2f} J")

for i in range(num_trayectorias):
    t_start = i * duracion_trayectoria
    t_end = (i+1) * duracion_trayectoria
    mask = (sol.t >= t_start) & (sol.t <= t_end)
    
    # Resultados por trayectoria
    energia = np.trapz(np.array(power_vals)[mask], sol.t[mask])
    error_final_theta1 = np.abs(sol.y[0][mask][-1] - setpoints_theta1[i])
    error_final_theta2 = np.abs(sol.y[1][mask][-1] - setpoints_theta2[i])
    
    print(f"\n🔵 Trayectoria {i+1} (Setpoints: θ1={setpoints_theta1[i]:.2f} rad, θ2={setpoints_theta2[i]:.2f} rad)")
    print(f"⚡ Energía: {energia:.2f} J")
    print(f"🎯 Error final θ1: {error_final_theta1:.4f} rad")
    print(f"🎯 Error final θ2: {error_final_theta2:.4f} rad")

plt.show()