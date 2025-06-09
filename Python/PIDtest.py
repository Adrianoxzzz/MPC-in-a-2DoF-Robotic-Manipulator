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
def sistema_linealizado(t, x):
    # Parámetros del controlador
    Kp1 = 200    # Ganancia proporcional para θ1
    Kp2 = 100    # Ganancia proporcional para θ2
    Kd1 = 50    # Ganancia derivativa para θ1
    Kd2 = 70     # Ganancia derivativa para θ2
    
    setpoint1 = 1.57  # Ángulo deseado para θ1 (55.6°)
    setpoint2 = 1.57  # Ángulo deseado para θ2 (120.3°)
    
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
t_span = (0, 50)  # Extendemos el tiempo de simulación para ver las perturbaciones
t_eval = np.linspace(*t_span, 1000)  # Puntos de evaluación
x0 = [0.1, 0.1, 0, 0]  # Condiciones iniciales [θ1, θ2, ω1, ω2]

# Parámetros para la perturbación en rampa
rampa_activa = False
rampa_pasos = 5  # Duración de la rampa en segundos
paso_inicio_rampa = 0
perturbacion_max = -0.75  # Máxima perturbación en radianes

# Simular el sistema con perturbaciones
sol = solve_ivp(sistema_linealizado, t_span, x0, t_eval=t_eval)

# Aplicar perturbación en rampa a las posiciones
for i, t in enumerate(sol.t):
    # 1. Perturbación en POSICIONES (x1, x2) - Tipo rampa
    if np.isclose(t, 15, atol=0.1):  # Iniciar rampa en t=15s
        rampa_activa = True
        paso_inicio_rampa = t
        perturbation_pos = 0
    elif rampa_activa and (t - paso_inicio_rampa) < rampa_pasos:
        # Durante la rampa: aumento lineal
        perturbation_pos = perturbacion_max * (t - paso_inicio_rampa) / rampa_pasos
    else:
        rampa_activa = False
        perturbation_pos = 0
    
    # Aplicar perturbación a las posiciones
    sol.y[0,i] += perturbation_pos  # Perturba x1
    sol.y[1,i] += perturbation_pos  # Perturba x2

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
    
    # Control PD con suavizado progresivo
    if i == 0:
        u1, u2 = 0, 0
    else:
        u1 = np.clip(-200*(x[0]-0.97) - 150*x[2], 0, 100)
        u2 = np.clip(-100*(x[1]-2.10) - 80*x[3], 0, 100)
        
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
ax[0].axhline(y=1.57, color='red', linestyle='--', alpha=0.7, label='Setpoint')
ax[0].set_ylabel('Posición [rad]')
ax[0].set_ylim(0, 2.5)
ax[0].legend(loc='upper right')

# Marcar perturbaciones
ax[0].axvline(x=15, color='gray', linestyle=':', alpha=0.5)
ax[0].axvline(x=30, color='gray', linestyle=':', alpha=0.5)
ax[0].axvline(x=42, color='gray', linestyle=':', alpha=0.5)
ax[0].text(15, 2.4, 'Rampa pos.', ha='center', va='center', backgroundcolor='white')
ax[0].text(30, 2.4, 'Escalón torque', ha='center', va='center', backgroundcolor='white')
ax[0].text(42, 2.4, 'Escalón torque', ha='center', va='center', backgroundcolor='white')

# Gráfico de velocidades
ax[1].plot(sol.t, sol.y[2], 'g-', label='ω1')
ax[1].plot(sol.t, sol.y[3], 'm-', label='ω2')
ax[1].axhline(y=0, color='black', linestyle='--', alpha=0.5)
ax[1].set_ylabel('Velocidad [rad/s]')
ax[1].legend(loc='upper right')

# Gráfico de torques
ax[2].plot(sol.t, u1_vals, 'orange', label='τ1')
ax[2].plot(sol.t, u2_vals, 'brown', label='τ2')
ax[2].axhline(y=100, color='red', linestyle=':', alpha=0.5, label='Límite')
ax[2].set_ylabel('Torque [N.m]')
ax[2].set_ylim(-5, 105)
ax[2].legend(loc='upper right')

# Gráfico de potencia
ax[3].plot(sol.t, power_vals, 'k-', label='Potencia total')
ax[3].set_ylabel('Potencia [W]')
ax[3].set_xlabel('Tiempo [s]')
ax[3].legend(loc='upper right')

plt.tight_layout()

# Análisis de resultados
print("\n" + "="*60)
print("📊 ANÁLISIS COMPLETO DEL SISTEMA CONTROLADO")
print("="*60)

# Resultados energéticos
energia_total = np.trapz(power_vals, sol.t)
print(f"\n⚡ Potencia máxima: {max(power_vals):.2f} W")
print(f"⚡ Energía total: {energia_total:.2f} J")
print(f"⚡ Potencia promedio: {energia_total/(t_span[1]-t_span[0]):.2f} W")

# Desempeño del control
print(f"\n🎯 Error final θ1: {np.abs(sol.y[0][-1]-0.97):.4f} rad")
print(f"🎯 Error final θ2: {np.abs(sol.y[1][-1]-2.10):.4f} rad")
print(f"🎯 Tiempo establecimiento θ1: {calcular_tiempo_establecimiento(sol.t, sol.y[0], 0.97):.2f} s")
print(f"🎯 Tiempo establecimiento θ2: {calcular_tiempo_establecimiento(sol.t, sol.y[1], 2.10):.2f} s")

# Análisis de torque
print(f"\n🔧 Torque máximo τ1: {max(u1_vals):.2f} N.m")
print(f"🔧 Torque máximo τ2: {max(u2_vals):.2f} N.m")
print(f"🔧 Torque promedio τ1: {np.mean(u1_vals):.2f} N.m")
print(f"🔧 Torque promedio τ2: {np.mean(u2_vals):.2f} N.m")

# Eficiencia energética
dist_angular = np.sqrt((sol.y[0][-1]-x0[0])**2 + (sol.y[1][-1]-x0[1])**2)
print(f"\n🌱 Eficiencia energética: {dist_angular/energia_total:.6f} rad/J")

plt.show()