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
    Kp2 = 180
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
setpoints_theta1 = np.array([1.57])  # 90 grados en radianes
setpoints_theta2 = np.array([1.57])  # 45 grados en radianes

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
        u2 = np.clip(-200 * (x[1] - protected_sp2_value) - 180 * x[3], -50, 50)
        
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

execution_time = time.time() - start_time
# --- CÁLCULO DE ESTADÍSTICAS ---
# 1. Porcentaje de error posicional
theta1_error_pct = np.zeros(len(sol.t))
theta2_error_pct = np.zeros(len(sol.t))

for i, t in enumerate(sol.t):
    protected_sp1_value = protected_sp1_history[i]
    protected_sp2_value = protected_sp2_history[i]
    theta1_error_pct[i] = 100 * np.abs(sol.y[0,i] - protected_sp1_value) / (protected_sp1_value + 1e-10)
    theta2_error_pct[i] = 100 * np.abs(sol.y[1,i] - protected_sp2_value) / (protected_sp2_value + 1e-10)

# 2. Porcentaje de torque utilizado
u1_pct = 100 * np.array(u1_vals) / 50  # 50 Nm es el máximo
u2_pct = 100 * np.array(u2_vals) / 50

# 3. Energía total
total_energy = np.trapz(power_vals, sol.t)

# 4. Tiempos de establecimiento
settling_times_theta1 = []
settling_times_theta2 = []
for i in range(num_trayectorias):
    t_start = i * duracion_trayectoria
    t_end = (i+1) * duracion_trayectoria
    mask = (sol.t >= t_start) & (sol.t <= t_end)
    
    protected_sp1_value = protected_sp1_history[int(t_start * len(sol.t) / t_span_total[1])]
    protected_sp2_value = protected_sp2_history[int(t_start * len(sol.t) / t_span_total[1])]
    
    settling_times_theta1.append(
        calcular_tiempo_establecimiento(
            sol.t[mask], 
            sol.y[0][mask], 
            protected_sp1_value))
    
    settling_times_theta2.append(
        calcular_tiempo_establecimiento(
            sol.t[mask], 
            sol.y[1][mask], 
            protected_sp2_value))

# 5. Eficiencia energética
segment_energies = []
segment_movements = []
for i in range(num_trayectorias):
    t_start = i * duracion_trayectoria
    t_end = (i+1) * duracion_trayectoria
    mask = (sol.t >= t_start) & (sol.t <= t_end)
    
    energy = np.trapz(np.array(power_vals)[mask], sol.t[mask])
    movement = np.sqrt(
        (sol.y[0][mask][-1] - sol.y[0][mask][0])**2 + 
        (sol.y[1][mask][-1] - sol.y[1][mask][0])**2)
    
    segment_energies.append(energy)
    segment_movements.append(movement)

efficiencies = [mov/(energy + 1e-10) for mov, energy in zip(segment_movements, segment_energies)]

# 6. Clasificación por consumo energético
energy_colors = []
for energy in segment_energies:
    if energy < 300:
        energy_colors.append('blue')
    elif energy < 450:
        energy_colors.append('green')
    else:
        energy_colors.append('red')

# --- VISUALIZACIÓN ---
plt.figure(figsize=(14, 10))

# 1. Gráfico de error posicional (%)
plt.subplot(2, 1, 1)
plt.plot(sol.t, theta1_error_pct, 'r-', label='Error ϴ1 (%)')
plt.plot(sol.t, theta2_error_pct, 'b-', label='Error ϴ2 (%)')
plt.ylabel('Error de posición (% del setpoint)')
plt.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
plt.legend()
plt.grid(True)

# 2. Gráfico de torque (% del máximo)
plt.subplot(2, 1, 2)
plt.plot(sol.t, u1_pct, 'orange', label='τ1 (% máximo)')
plt.plot(sol.t, u2_pct, 'brown', label='τ2 (% máximo)')
plt.ylabel('Torque (% del máximo)')
plt.axhline(y=100, color='red', linestyle='--', alpha=0.3)
plt.xlabel('Tiempo (s)')
plt.legend()
plt.grid(True)

plt.suptitle('Control PID  - Error Posicional y Uso de Torque', fontsize=16)
plt.tight_layout()

# Crear una nueva figura para las posiciones
plt.figure(figsize=(14, 6))

# Graficar las posiciones θ1 y θ2
plt.plot(sol.t, sol.y[0], 'r-', label='θ1 (rad)')
plt.plot(sol.t, sol.y[1], 'b-', label='θ2 (rad)')

# Graficar los setpoints originales (raw)
plt.plot(sol.t, raw_sp1_history, 'm:', alpha=0.7, label='Setpoint θ1')
plt.plot(sol.t, raw_sp2_history, 'c:', alpha=0.7, label='Setpoint θ2')

# Marcar las transiciones
for i in range(num_trayectorias):
    t_start = i * duracion_trayectoria
    if i > 0:
        plt.axvline(x=t_start, color='gray', linestyle=':', alpha=0.3)

# Configuración del gráfico
plt.xlabel('Tiempo (s)')
plt.ylabel('Posición (rad)')
plt.title('Evolución de las Posiciones θ1 y θ2')
plt.legend()
plt.grid(True)

# Ajustar límites del eje y para mejor visualización
plt.ylim(0, max(np.max(sol.y[0]), np.max(sol.y[1])) * 1.1)

plt.tight_layout()

# Gráfico de potencia
plt.figure(figsize=(14, 5))
plt.plot(sol.t, power_vals, 'b*')
plt.ylabel('Energía (J)')
plt.xlabel('Tiempo (s)')
plt.title(f'Consumo Energético Total: {total_energy:.2f} J', fontsize=14)
plt.grid(True)

# Gráfico de distribución de energía por segmento
plt.figure(figsize=(10, 6))
plt.bar(range(num_trayectorias), segment_energies, color=energy_colors)
plt.axhline(y=300, color='blue', linestyle='--', alpha=0.5)
plt.axhline(y=450, color='green', linestyle='--', alpha=0.5)
plt.title('Distribución de Consumo Energético por Trayectoria')
plt.xlabel('Número de Trayectoria')
plt.ylabel('Energía (J)')
plt.grid(True, axis='y', alpha=0.3)

# Leyenda
legend_elements = [
    Patch(facecolor='blue', label='Bajo consumo (<300 J)'),
    Patch(facecolor='green', label='Medio consumo (300-450 J)'),
    Patch(facecolor='red', label='Alto consumo (>450 J)')
]
plt.legend(handles=legend_elements)
plt.tight_layout()

## [Todo el código anterior permanece igual hasta la sección de cálculo de métricas]

# 5. Estadísticas de potencia máxima por segmento
max_powers = []
for i in range(num_trayectorias):
    t_start = i * duracion_trayectoria
    t_end = (i+1) * duracion_trayectoria
    mask = (sol.t >= t_start) & (sol.t <= t_end)
    max_powers.append(np.max(np.array(power_vals)[mask]))

# --- ESTADÍSTICAS COMPLETAS ---
print("\n📊 ANÁLISIS ESTADÍSTICO COMPLETO - CONTROL PD")
print("="*65)
print(f"⚡ Energía total combinada: {total_energy:.2f} J")
print(f"🌱 Eficiencia energética promedio: {np.mean(efficiencies):.6f} rad/J")
print(f"🎯 Error final promedio θ1: {np.mean(theta1_error_pct[-len(sol.t)//num_trayectorias:]):.2f}%")
print(f"🎯 Error final promedio θ2: {np.mean(theta2_error_pct[-len(sol.t)//num_trayectorias:]):.2f}%")
print(f"⏱ Tiempo establecimiento promedio θ1: {np.mean(settling_times_theta1):.2f} s")
print(f"⏱ Tiempo establecimiento promedio θ2: {np.mean(settling_times_theta2):.2f} s")
print("="*65)
print("Distribución de consumo energético:")
print(f"- Bajo (<300 J): {energy_colors.count('blue')} trayectorias")
print(f"- Medio (300-450 J): {energy_colors.count('green')} trayectorias")
print(f"- Alto (>450 J): {energy_colors.count('red')} trayectorias")
print("="*65)
print("Distribución de potencias máximas:")
print(f"- Máxima potencia registrada: {np.max(max_powers):.2f} W")
print(f"- Mínima potencia máxima: {np.min(max_powers):.2f} W")
print(f"- Promedio de potencias máximas: {np.mean(max_powers):.2f} W")
print("="*65)
print(f"\nTiempo total de ejecución: {execution_time:.2f} segundos")

# [El resto del código para gráficos permanece igual]
plt.show()