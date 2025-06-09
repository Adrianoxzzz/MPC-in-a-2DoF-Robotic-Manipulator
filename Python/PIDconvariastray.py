import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from matplotlib.patches import Patch

# Configuración de gráficos
plt.rcParams['font.size'] = 12
plt.rcParams['lines.linewidth'] = 2
plt.rcParams['axes.grid'] = True

class AdaptivePIDController:
    def __init__(self, Kp, Ki, Kd, setpoint=0, output_limits=(None, None)):
        self.base_Kp = Kp
        self.base_Ki = Ki
        self.base_Kd = Kd
        self.setpoint = setpoint
        self.output_limits = output_limits
        
        self._integral = 0
        self._prev_error = 0
        self._prev_time = None
    
    def __call__(self, measurement, dt):
        error = self.setpoint - measurement
        
        # Adaptación de ganancias basada en el error
        error_ratio = min(abs(error)/(np.pi/2), 2.0)
        
        Kp = self.base_Kp * (1 + 0.5*error_ratio)
        Ki = self.base_Ki * (1 + 0.3*error_ratio)
        Kd = self.base_Kd * (1 + 0.2*error_ratio)
        
        # Término proporcional
        P = Kp * error
        
        # Término integral con anti-windup
        self._integral += error * dt
        if self.output_limits[0] is not None and self.output_limits[1] is not None:
            output_no_I = P + Kd * (error - self._prev_error)/dt if dt > 0 else P
            if (output_no_I + Ki*self._integral) > self.output_limits[1]:
                self._integral = (self.output_limits[1] - output_no_I)/Ki
            elif (output_no_I + Ki*self._integral) < self.output_limits[0]:
                self._integral = (self.output_limits[0] - output_no_I)/Ki
        I = Ki * self._integral
        
        # Término derivativo
        if self._prev_time is not None and dt > 0:
            derivative = (error - self._prev_error) / dt
        else:
            derivative = 0
        D = Kd * derivative
        
        output = P + I + D
        
        # Aplicar límites de salida
        if self.output_limits[0] is not None:
            output = max(output, self.output_limits[0])
        if self.output_limits[1] is not None:
            output = min(output, self.output_limits[1])
        
        self._prev_error = error
        self._prev_time = (self._prev_time or 0) + dt
        
        return output

def sistema(t, x, pid1, pid2):
    # Obtener señales de control
    u1 = pid1(x[0], dt=0.01)
    u2 = pid2(x[1], dt=0.01)
    
    # Aplicar límites de torque
    u1 = np.clip(u1, -50, 50)
    u2 = np.clip(u2, -50, 50)
    
    # Sistema de EDOs
    dx1 = x[2]
    dx2 = x[3]
    dx3 = 0.503*np.sin(x[0]) + 0.067*u1
    dx4 = -18.73*np.sin(x[1]) - 2.902*x[2] + 0.584*u2
    
    return [dx1, dx2, dx3, dx4], [u1, u2]

# Parámetros de simulación
num_trayectorias = 5
duracion_trayectoria = 20.0
t_span = (0, num_trayectorias * duracion_trayectoria)
t_eval = np.linspace(*t_span, 1000 * num_trayectorias)

# Setpoints entre π/2 y π
setpoints_theta1 = np.random.uniform(np.pi/2, np.pi, num_trayectorias)
setpoints_theta2 = np.random.uniform(np.pi/2, np.pi, num_trayectorias)

# Controladores adaptativos
pid1 = AdaptivePIDController(Kp=500, Ki=12, Kd=30, output_limits=(-50, 50))
pid2 = AdaptivePIDController(Kp=100, Ki=15, Kd=2000, output_limits=(-50, 50))

# Función para manejar cambios de setpoint
def get_setpoints(t):
    idx = min(int(t // duracion_trayectoria), num_trayectorias - 1)
    return setpoints_theta1[idx], setpoints_theta2[idx]

# Parámetros para cálculo de energía
k_t = 10.0  # Constante de torque (N.m/A)
R = 0.5     # Resistencia (Ω)

# Arrays para almacenar datos de energía
power_data = np.zeros_like(t_eval)
Energy = np.zeros_like(t_eval)
Et = 0.0

# Función wrapper para solve_ivp con cálculo de energía
def sistema_wrapper(t, x):
    global Et
    
    sp1, sp2 = get_setpoints(t)
    pid1.setpoint = sp1
    pid2.setpoint = sp2
    
    dx, u = sistema(t, x, pid1, pid2)
    
    # Cálculo de energía en cada paso
    idx = np.searchsorted(t_eval, t)
    if idx < len(t_eval):
        u1_val = float(u[0])
        u2_val = float(u[1])
        v1_val = float(x[2])
        v2_val = float(x[3])
        
        I1 = u1_val / k_t
        I2 = u2_val / k_t
        E1 = u1_val * abs(v1_val) + R * (u1_val/k_t)**2
        E2 = u2_val * abs(v2_val) + R * (u2_val/k_t)**2
        E_total = E1 + E2
        print(u1_val)
        power_data[idx] = E_total
        Et += E_total
        Energy[idx] = Et
    
    return dx

# Condiciones iniciales
x0 = [0, 0, 0, 0]

# Simular
sol = solve_ivp(sistema_wrapper, t_span, x0, t_eval=t_eval, method='RK45')

# Obtener historia de setpoints
sp1_history = [get_setpoints(t)[0] for t in sol.t]
sp2_history = [get_setpoints(t)[1] for t in sol.t]

# Calcular energía por segmento
segment_energies = []
for i in range(num_trayectorias):
    start_idx = i * (len(t_eval) // num_trayectorias)
    end_idx = (i + 1) * (len(t_eval)) // num_trayectorias
    segment_energy = np.trapz(power_data[start_idx:end_idx], t_eval[start_idx:end_idx])
    segment_energies.append(segment_energy)

# Clasificar por consumo energético
energy_colors = []
for energy in segment_energies:
    if energy < 300:
        energy_colors.append('blue')
    elif energy < 450:
        energy_colors.append('green')
    else:
        energy_colors.append('red')

# Gráfico 1: Posiciones y velocidades
plt.figure(figsize=(14, 8))
plt.subplot(2, 1, 1)
plt.plot(sol.t, sol.y[0], 'r-', label='θ1 (rad)')
plt.plot(sol.t, sol.y[1], 'b-', label='θ2 (rad)')
plt.plot(sol.t, sp1_history, 'r--', alpha=0.5, label='Setpoint θ1')
plt.plot(sol.t, sp2_history, 'b--', alpha=0.5, label='Setpoint θ2')
plt.ylabel('Posición (rad)')
plt.legend()
plt.title('Control PID Adaptativo - Seguimiento de Trayectorias')
plt.grid(True)

plt.subplot(2, 1, 2)
plt.plot(sol.t, sol.y[2], 'g-', label='ω1 (rad/s)')
plt.plot(sol.t, sol.y[3], 'm-', label='ω2 (rad/s)')
plt.ylabel('Velocidad (rad/s)')
plt.xlabel('Tiempo (s)')
plt.legend()
plt.grid(True)
plt.tight_layout()

# Gráfico 2: Distribución de energía por segmento
plt.figure(figsize=(10, 6))
plt.bar(range(num_trayectorias), segment_energies, color=energy_colors)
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

# Gráfico 3: Energía acumulada
plt.figure(figsize=(10, 5))
plt.plot(sol.t, Energy, 'k-')
plt.fill_between(sol.t, 0, Energy, color='skyblue', alpha=0.3)
plt.ylabel('Energía Acumulada (J)')
plt.xlabel('Tiempo (s)')
plt.title(f'Energía Total Consumida: {Energy[-1]:.2f} J')
plt.grid(True)

plt.show()

# Mostrar estadísticas
print("\nEstadísticas de Energía:")
print("="*40)
print(f"Energía total: {Energy[-1]:.2f} J")
print(f"Energía por trayectoria: {np.mean(segment_energies):.2f} ± {np.std(segment_energies):.2f} J")
print("\nDistribución de consumo:")
print(f"- Bajo (<300 J): {energy_colors.count('blue')}/{num_trayectorias}")
print(f"- Medio (300-450 J): {energy_colors.count('green')}/{num_trayectorias}")
print(f"- Alto (>450 J): {energy_colors.count('red')}/{num_trayectorias}")
print("="*40)
