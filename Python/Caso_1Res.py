import numpy as np
import scipy.signal as signal
import scipy.linalg as linalg
import matplotlib.pyplot as plt
import matplotlib as mpl
import do_mpc
import casadi as ca

k_t = 10
R = 0.5
V_supply = 5
rad = 0.09
Et = 0
# Definición de matrices del sistema original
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

# Verificación de estabilidad antes del control
eig_A = np.linalg.eigvals(A)
print("Eigenvalores de A (antes de control):", eig_A)

# Aplicación de control por realimentación de estado (LQR)
Q = np.array([[10, 0, 0, 0],
              [0, 10, 0, 0],
              [0, 0, 1, 0],
              [0, 0, 0, 1]])

R_lqr = np.array([[0.1, 0],
                 [0, 0.1]])

X = linalg.solve_continuous_are(A, B, Q, R_lqr)
K = np.linalg.inv(R_lqr) @ B.T @ X

# Sistema estabilizado
A_ctrl = A - B @ K
print("Eigenvalores de A (después de control):", np.linalg.eigvals(A_ctrl))

# Discretización del sistema
Ts = 0.4
sys_discrete = signal.cont2discrete((A_ctrl, B, C, D), Ts, method='zoh')
Ad, Bd, Cd, Dd, _ = sys_discrete

# Definir modelo en do-mpc
model = do_mpc.model.Model('discrete')

# Estados
x1 = model.set_variable(var_type='_x', var_name='x1', shape=(1,1))
x2 = model.set_variable(var_type='_x', var_name='x2', shape=(1,1))
x3 = model.set_variable(var_type='_x', var_name='x3', shape=(1,1))
x4 = model.set_variable(var_type='_x', var_name='x4', shape=(1,1))

# Variables de control
u1 = model.set_variable(var_type='_u', var_name='u1', shape=(1,1))
u2 = model.set_variable(var_type='_u', var_name='u2', shape=(1,1))
# Ecuaciones de estado
x_next = ca.mtimes(Ad, ca.vertcat(x1, x2, x3, x4)) + ca.mtimes(Bd, ca.vertcat(u1, u2))
model.set_rhs('x1', x_next[0])
model.set_rhs('x2', x_next[1])
model.set_rhs('x3', x_next[2])
model.set_rhs('x4', x_next[3])
model.setup()

# Configuración del MPC
mpc = do_mpc.controller.MPC(model)
mpc.settings.n_horizon = 5
mpc.settings.t_step = Ts
mpc.settings.state_discretization = 'discrete'
mpc.settings.store_full_solution = True
mpc.settings.n_robust=1
# Setpoints
target = np.array([[1.57], [1.57], [0], [0]])

# Función de costo
mpc.set_objective(
    mterm=300*(x1-target[0])**2 + 300*(x2-target[1])**2 + 1*(x3-target[2])**2 + 1*(x4-target[3])**2,
    lterm=10*(x1-target[0])**2 + 10*(x2-target[1])**2 + 0.1*(x3-target[2])**2 + 0.1*(x4-target[3])**2
)

# Restricciones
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

# Simulador
simulator = do_mpc.simulator.Simulator(model)
simulator.settings.t_step = Ts
simulator.setup()

# Condiciones iniciales
x0 = np.array([[0.1], [0.1], [0], [0]])
u0 = np.zeros((2,1))
simulator.x0 = x0
simulator.u0 = u0
mpc.x0 = x0
mpc.u0 = u0
mpc.set_initial_guess()

# Configuración de gráficos (reemplaza la sección original)
mpl.rcParams['font.size'] = 10
mpl.rcParams['lines.linewidth'] = 2
mpl.rcParams['axes.grid'] = True
# Configurar estilos de marcadores
marker_art1 = 'o'  # Círculo para articulación 1
marker_art2 = 's'  # Cuadrado para articulación 2
marker_size = 5    # Tamaño de los marcadores
marker_freq = 3    # Cada cuántos puntos mostrar marcador
# Crear 4 figuras independientes
fig1, ax1 = plt.subplots(figsize=(10, 4))
fig2, ax2 = plt.subplots(figsize=(10, 4))
fig3, ax3 = plt.subplots(figsize=(10, 4))
fig4, ax4 = plt.subplots(figsize=(10, 4))

# Configurar gráficos para cada figura
sim_graphics = do_mpc.graphics.Graphics(simulator.data)
mpc_graphics = do_mpc.graphics.Graphics(mpc.data)
lines = sim_graphics.result_lines['_x', 'x1'] + sim_graphics.result_lines['_x', 'x2'] + \
        sim_graphics.result_lines['_x', 'x3'] + sim_graphics.result_lines['_x', 'x4']
labels_position = ['x1', 'x2', 'v1', 'v2']
# 1. Gráfico de Posiciones (θ1 y θ2)
for g in [sim_graphics, mpc_graphics]:
    g.add_line(var_type='_x', var_name='x1', 
               axis=ax1, color='red', linestyle='-', linewidth=1.5, 
               marker=marker_art1, markevery=marker_freq, markersize=marker_size,
               label='Art. 1 (θ1)')
    g.add_line(var_type='_x', var_name='x2', axis=ax1,
                color='blue', linestyle='-', linewidth=1.5, 
                marker=marker_art2, markevery=marker_freq, markersize=marker_size,
                label='Art. 2 (θ2)')
ax1.axhline(y=target[0], color='red', linestyle='--', linewidth = 1 ,alpha=0.5, label='Setpoint')
ax1.set_ylabel('Posición [rad]')
ax1.set_xlabel('Tiempo [s]')
ax1.set_title('Posiciones Articulares')
lines = sim_graphics.result_lines['_x', 'x1'] + sim_graphics.result_lines['_x', 'x2']
labels_position = ['x1', 'x2', 'v1', 'v2']
ax1.legend(lines, ['ϴ1','ϴ2'], title='Posiciones', loc='upper left', bbox_to_anchor=(1.05, 1))

# 2. Gráfico de Velocidades (V1 y V2)
for g in [sim_graphics, mpc_graphics]:
    g.add_line(var_type='_x', var_name='x3', 
               axis=ax2, color='red', linestyle='-', linewidth=1.5, 
               marker=marker_art1, markevery=marker_freq, markersize=marker_size,
               label='Art. 1 (θ1)')
    g.add_line(var_type='_x', var_name='x4', axis=ax2,
                color='blue', linestyle='-', linewidth=1.5, 
                marker=marker_art2, markevery=marker_freq, markersize=marker_size,
                label='Art. 2 (θ2)')
ax2.set_ylabel('Velocidad [rad/s]')
ax2.set_xlabel('Tiempo [s]')
ax2.set_title('Velocidades Articulares')
lines = sim_graphics.result_lines['_x', 'x3'] + sim_graphics.result_lines['_x', 'x4']
# Posicionar la leyenda FUERA de la gráfica para el segundo subplot
ax2.legend(lines, ['V1', 'V2'], title='Velocities', loc='upper left', bbox_to_anchor=(1.05, 1))


# 3. Gráfico de Torques (τ1 y τ2)
for g in [sim_graphics, mpc_graphics]:
    g.add_line(var_type='_u', var_name='u1', 
               axis=ax3, color='red', linestyle='-', linewidth=1.5, 
               marker=marker_art1, markevery=marker_freq, markersize=marker_size,
               label='Art. 1 (θ1)')
    g.add_line(var_type='_u', var_name='u2', axis=ax3,
                color='blue', linestyle='-', linewidth=1.5, 
                marker=marker_art2, markevery=marker_freq+1, markersize=marker_size,
                label='Art. 2 (θ2)')
ax3.set_ylabel('Torque [N·m]')  # Cambiado de kgf/mm a N·m
ax3.set_xlabel('Tiempo [s]')
ax3.set_title('Torques sin restricciones')
lines = sim_graphics.result_lines['_u', 'u1'] + sim_graphics.result_lines['_u', 'u2']
ax3.legend(lines, ['τ1', 'τ2'], title='Torques', loc='upper left', bbox_to_anchor=(1.05, 1))

# 4. Gráfico de Energía
time_points = np.arange(0, 16*Ts, Ts)
power_data = np.zeros(16)
Energy = np.zeros(16)
power_line, = ax4.plot(time_points, Energy, 'r-', label='Energía acumulada')
ax4.set_ylabel('Energía [J]')
ax4.set_xlabel('Tiempo [s]')
ax4.set_title('Consumo de Energía')
ax4.legend()

# Ajustar el layout de cada figura
fig1.tight_layout()
fig2.tight_layout()
fig3.tight_layout()
fig4.tight_layout()

# Modificación del bucle de simulación (solo la parte de actualización de gráficos)
for i in range(16):
    # [Código de simulación anterior permanece igual...]
    
    # Extraer y modificar el estado actual
    x0_np = simulator.x0.cat.full()

    simulator.x0 = x0_np

    # Calcular acción de control (u ya es NumPy)
    u = mpc.make_step(simulator.x0)
    
    # Aplicar perturbación (u es NumPy, no necesita conversión)

    
    # Simular el sistema
    simulator.make_step(u)

    # Cálculo de potencia
    u1_val = float(u[0])
    u2_val = float(u[1])
    v1_val = float(x0_np[2])
    v2_val = float(x0_np[3])
    I1 = u1_val / k_t
    I2 = u2_val / k_t
    E1 = u1_val * v1_val + R * (u1_val/k_t)**2
    E2 = u2_val * v2_val + R * (u2_val/k_t)**2
    E_total = E1 + E2
    power_data[i] = E_total
    Et += E_total
    print(E_total)
    Energy[i] = Et

    # Actualizar gráficos
    sim_graphics.plot_results()
    mpc_graphics.plot_predictions()
    mpc_graphics.reset_axes()
    power_line.set_ydata(Energy)
    
    # Ajustar límites dinámicos solo para energía
    current_max_power = max(Energy[:i+1])
    ax4.set_ylim(0, current_max_power * 1.1)
    
    # Actualizar todas las figuras
    fig1.canvas.draw()
    fig2.canvas.draw()
    fig3.canvas.draw()
    fig4.canvas.draw()
    
    plt.pause(0.01)

# [El resto del código (métricas, etc.) permanece igual...]


# Después del bucle de simulación, antes de plt.show():

print("\n" + "="*50)
print("⚡ RESULTADOS ENERGÉTICOS DEL CONTROL MPC")
print("="*50)

# Obtener tiempos correctamente (usando el índice de pasos)
tiempo_simulacion = 16 * Ts  # 50 pasos * 0.4 s/step = 20s
t_eval = np.linspace(0, tiempo_simulacion, 16)  # Crear array de tiempos

# Cálculos mejorados
energia_total = np.trapz(power_data, t_eval)  # Integrar potencia sobre tiempo real
potencia_promedio = energia_total / tiempo_simulacion

print(f"\n• Potencia MÁXIMA instantánea: {max(power_data):.2f} W")
print(f"• Energía TOTAL consumida: {energia_total:.2f} J")
print(f"• Potencia PROMEDIO: {potencia_promedio:.2f} W")
print(f"• Tiempo de simulación: {tiempo_simulacion:.2f} s")

# Análisis de torque CORREGIDO (acceso a datos del simulador)
u1_vals = simulator.data['_u', 'u1'].flatten()
u2_vals = simulator.data['_u', 'u2'].flatten()

# Después del bucle de simulación, antes de plt.show():
# Después del bucle de simulación, antes de plt.show():

print("\n" + "="*50)
print("⚡ RESULTADOS ENERGÉTICOS DEL CONTROL MPC")
print("="*50)

# Obtener tiempos correctamente (usando el índice de pasos)
tiempo_simulacion = 16 * Ts  # 50 pasos * 0.4 s/step = 20s
t_eval = np.linspace(0, tiempo_simulacion, 16)  # Crear array de tiempos

# Cálculos mejorados
energia_total = np.trapz(power_data, t_eval)  # Integrar potencia sobre tiempo real
potencia_promedio = energia_total / tiempo_simulacion

print(f"\n• Potencia MÁXIMA instantánea: {max(power_data):.2f} W")
print(f"• Energía TOTAL consumida: {energia_total:.2f} J")
print(f"• Potencia PROMEDIO: {potencia_promedio:.2f} W")
print(f"• Tiempo de simulación: {tiempo_simulacion:.2f} s")

# Análisis de torque CORREGIDO (acceso a datos del simulador)
u1_vals = simulator.data['_u', 'u1'].flatten()
u2_vals = simulator.data['_u', 'u2'].flatten()

print("\n🔧 ANÁLISIS DE TORQUE:")
print(f"- Torque τ1 máximo: {max(u1_vals):.2f} (Límite: 100)")
print(f"- Torque τ2 máximo: {max(u2_vals):.2f} (Límite: 100)")
print(f"- Torque τ1 promedio: {np.mean(u1_vals):.2f}")
print(f"- Torque τ2 promedio: {np.mean(u2_vals):.2f}")

# Eficiencia energética CORREGIDA
x1_final = simulator.data['_x', 'x1'][-1,0]
x1_inicial = simulator.data['_x', 'x1'][0,0]
x2_final = simulator.data['_x', 'x2'][-1,0]
x2_inicial = simulator.data['_x', 'x2'][0,0]

distancia_angular = np.sqrt((x1_final - x1_inicial)**2 + (x2_final - x2_inicial)**2)
eficiencia = distancia_angular / energia_total if energia_total > 0 else 0
print(f"\n🌱 EFICIENCIA ENERGÉTICA: {eficiencia:.4f} rad/J")


# =============================================
# ANÁLISIS DE RESPUESTA TEMPORAL
# =============================================

# Configurar figura para métricas temporales
fig_metrics, ax_metrics = plt.subplots(2, 1, figsize=(12, 8))
fig_metrics.suptitle('Métricas de Respuesta Temporal')

# Obtener datos de simulación
time_data = np.arange(0, 16*Ts, Ts)
x1_data = simulator.data['_x', 'x1'].flatten()
x2_data = simulator.data['_x', 'x2'].flatten()

# Función para calcular métricas
def calculate_metrics(time, response, target):
    # Encontrar índice del pico
    peak_idx = np.argmax(np.abs(response - target))
    peak_time = time[peak_idx]
    peak_value = response[peak_idx]
    
    # Sobreelevación (overshoot)
    overshoot = (peak_value - target)/target * 100 if target != 0 else 0
    
    # Tiempo de subida (rise time) - de 10% a 90%
    idx_10 = np.where(response >= 0.1*target)[0][0]
    idx_90 = np.where(response >= 0.9*target)[0][0]
    rise_time = time[idx_90] - time[idx_10]
    
    # Tiempo de retardo (delay time) - alcanza 50%
    idx_50 = np.where(response >= 0.5*target)[0][0]
    delay_time = time[idx_50]
    
    # Tiempo de establecimiento (settling time) - dentro del 2%
    settling_threshold = 0.02*target
    settling_idx = np.where(np.abs(response - target) <= settling_threshold)[0]
    if len(settling_idx) > 0:
        settling_time = time[settling_idx[0]]
    else:
        settling_time = time[-1]
    
    # Error en estado estacionario
    steady_state_error = (response[-1] - target)/target * 100 if target != 0 else 0
    
    return {
        'peak_time': peak_time,
        'peak_value': peak_value,
        'overshoot': overshoot,
        'rise_time': rise_time,
        'delay_time': delay_time,
        'settling_time': settling_time,
        'steady_state_error': steady_state_error
    }

# Calcular métricas para ambas articulaciones
metrics_art1 = calculate_metrics(time_data, x1_data, target[0][0])
metrics_art2 = calculate_metrics(time_data, x2_data, target[1][0])

# =============================================
# TABLA RESUMEN DE MÉTRICAS
# =============================================

print("\n" + "="*50)
print("📊 MÉTRICAS DE RESPUESTA TEMPORAL")
print("="*50)

print("\nArticulación 1 (θ1):")
print(f"- Máxima sobreelevación: {metrics_art1['overshoot']:.2f}%")
print(f"- Tiempo de pico: {metrics_art1['peak_time']:.2f} s")
print(f"- Tiempo de subida: {metrics_art1['rise_time']:.2f} s")
print(f"- Tiempo de retardo: {metrics_art1['delay_time']:.2f} s")
print(f"- Tiempo de establecimiento: {metrics_art1['settling_time']:.2f} s")
print(f"- Error en estado estacionario: {metrics_art1['steady_state_error']:.2f}%")

print("\nArticulación 2 (θ2):")
print(f"- Máxima sobreelevación: {metrics_art2['overshoot']:.2f}%")
print(f"- Tiempo de pico: {metrics_art2['peak_time']:.2f} s")
print(f"- Tiempo de subida: {metrics_art2['rise_time']:.2f} s")
print(f"- Tiempo de retardo: {metrics_art2['delay_time']:.2f} s")
print(f"- Tiempo de establecimiento: {metrics_art2['settling_time']:.2f} s")
print(f"- Error en estado estacionario: {metrics_art2['steady_state_error']:.2f}%")


plt.ioff()
plt.show()
