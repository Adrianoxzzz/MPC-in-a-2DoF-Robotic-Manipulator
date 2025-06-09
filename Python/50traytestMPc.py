import numpy as np
import scipy.linalg as linalg
import matplotlib.pyplot as plt
import do_mpc
import casadi as ca
from scipy.interpolate import interp1d
import pandas as pd

# --- PARÁMETROS DEL MANIPULADOR ---
L1, L2, L3 = 16.5, 5, 9
num_trajectories = 50  # Número de trayectorias a generar
simulation_steps = 50  # Pasos de simulación por trayectoria
Ts = 0.4  # Tiempo de muestreo

# --- CONFIGURACIÓN DEL MODELO ---
def setup_model():
    model = do_mpc.model.Model('discrete')
    
    # Estados
    x1 = model.set_variable(var_type='_x', var_name='x1', shape=(1,1))  # theta1
    x2 = model.set_variable(var_type='_x', var_name='x2', shape=(1,1))  # theta2
    x3 = model.set_variable(var_type='_x', var_name='x3', shape=(1,1))  # omega1
    x4 = model.set_variable(var_type='_x', var_name='x4', shape=(1,1))  # omega2
    
    # Variables de control
    u1 = model.set_variable(var_type='_u', var_name='u1', shape=(1,1))  # tau1
    u2 = model.set_variable(var_type='_u', var_name='u2', shape=(1,1))  # tau2
    
    # Matrices del sistema (modelo linealizado)
    A = np.array([[0, 0, 1, 0], [0, 0, 0, 1], [0.503, 0, 0, 0], [0, -18.73, -2.902, 0]])
    B = np.array([[0, 0], [0, 0], [0.067, 0], [0, 0.948]])
    
    # Discretización
    Ad = linalg.expm(A * Ts)
    Bd = np.linalg.inv(A) @ (Ad - np.eye(4)) @ B
    
    # Ecuación de estado
    x_next = ca.mtimes(Ad, ca.vertcat(x1, x2, x3, x4)) + ca.mtimes(Bd, ca.vertcat(u1, u2))
    model.set_rhs('x1', x_next[0])
    model.set_rhs('x2', x_next[1])
    model.set_rhs('x3', x_next[2])
    model.set_rhs('x4', x_next[3])
    
    model.setup()
    return model

# --- CONFIGURACIÓN DEL MPC ---
def setup_mpc(model, theta1_ref, theta2_ref):
    mpc = do_mpc.controller.MPC(model)
    mpc.settings.n_horizon = 15
    mpc.settings.t_step = Ts
    mpc.settings.state_discretization = 'discrete'
    mpc.settings.store_full_solution = True
    
    # Función de costo con penalización de potencia
    mpc.set_objective(
        mterm=300*(model.x['x1']-theta1_ref)**2 + 300*(model.x['x2']-theta2_ref)**2 + 1*model.x['x3']**2 + 1*model.x['x4']**2,
        lterm=10*(model.x['x1']-theta1_ref)**2 + 10*(model.x['x2']-theta2_ref)**2 + 0.1*model.x['x3']**2 + 0.1*model.x['x4']**2
    )
    
    # Términos de regularización
    mpc.set_rterm(u1=0.005, u2=0.005)
    
    # Restricciones
    mpc.bounds['lower', '_u', 'u1'] = 0
    mpc.bounds['upper', '_u', 'u1'] = 100
    mpc.bounds['lower', '_u', 'u2'] = 0
    mpc.bounds['upper', '_u', 'u2'] = 100
    
    mpc.setup()
    return mpc

# --- CÁLCULO DE POTENCIA ---
def calculate_power(u1, u2):
    k_t = 10  # Constante de torque (N.m/A)
    R = 0.5   # Resistencia (Ω)
    V_supply = 5  # Voltaje de alimentación (V)
    
    I1 = u1 / k_t
    I2 = u2 / k_t
    P_total = V_supply*(abs(I1) + abs(I2)) + R*(I1**2 + I2**2)
    return P_total

# --- GENERAR TRAYECTORIAS ALEATORIAS ---
def generate_random_trajectories(num_traj, time_steps):
    theta1_range = (0, np.pi)
    theta2_range = (0, np.pi)
    trajectories = []
    
    for _ in range(num_traj):
        # Puntos iniciales y finales aleatorios
        initial = np.random.uniform(low=[theta1_range[0], theta2_range[0]], 
                                  high=[theta1_range[1], theta2_range[1]])
        target = np.random.uniform(low=[theta1_range[0], theta2_range[0]], 
                                 high=[theta1_range[1], theta2_range[1]])
        
        # Trayectoria suave (interpolación cúbica)
        time_points = np.linspace(0, time_steps*Ts, time_steps)
        theta1_traj = np.linspace(initial[0], target[0], time_steps)
        theta2_traj = np.linspace(initial[1], target[1], time_steps)
        
        # Crear funciones de interpolación
        theta1_interp = interp1d(time_points, theta1_traj, kind='cubic', fill_value="extrapolate")
        theta2_interp = interp1d(time_points, theta2_traj, kind='cubic', fill_value="extrapolate")
        
        trajectories.append((theta1_interp, theta2_interp, initial, target))
    
    return trajectories

# --- SIMULACIÓN COMPLETA ---
def run_simulations(trajectories):
    # Almacenar resultados
    results = {
        'energy': [],
        'max_power': [],
        'avg_power': [],
        'settling_time_theta1': [],
        'settling_time_theta2': [],
        'final_error_theta1': [],
        'final_error_theta2': [],
        'max_torque1': [],
        'max_torque2': []
    }
    
    # Configurar figura para potencia
    plt.figure(figsize=(12, 8))
    plt.title("Evolución de Potencia en Todas las Trayectorias")
    plt.xlabel("Tiempo (s)")
    plt.ylabel("Potencia (W)")
    plt.grid(True)
    
    for idx, (theta1_interp, theta2_interp, initial, target) in enumerate(trajectories):
        print(f"\nSimulando trayectoria {idx+1}/{len(trajectories)}: θ_inicial={np.round(initial,2)}, θ_final={np.round(target,2)}")
        
        # Configurar modelo y controlador
        model = setup_model()
        mpc = setup_mpc(model, theta1_interp(0), theta2_interp(0))
        
        # Configurar simulador
        simulator = do_mpc.simulator.Simulator(model)
        simulator.settings.t_step = Ts
        simulator.setup()
        
        # Condiciones iniciales
        x0 = np.array([[initial[0]], [initial[1]], [0], [0]])
        simulator.x0 = x0
        mpc.x0 = x0
        mpc.set_initial_guess()
        
        # Arrays para almacenar datos
        power = np.zeros(simulation_steps)
        time_points = np.arange(0, simulation_steps*Ts, Ts)
        
        for i in range(simulation_steps):
            # Actualizar referencia en el MPC
            current_time = i * Ts
            
            # Paso de control
            u = mpc.make_step(simulator.x0)
            simulator.make_step(u)
            
            # Calcular potencia
            power[i] = calculate_power(float(u[0]), float(u[1]))
        
        # Graficar potencia para esta trayectoria
        plt.plot(time_points, power, alpha=0.5, label=f'Tray {idx+1}' if idx < 5 else None)
        
        # Calcular métricas de desempeño
        theta1 = simulator.data['_x', 'x1'].flatten()
        theta2 = simulator.data['_x', 'x2'].flatten()
        
        # Tiempo de establecimiento (5% del setpoint final)
        def settling_time(signal, setpoint):
            error = np.abs(signal - setpoint)
            within_tolerance = error < 0.05*setpoint
            if np.any(within_tolerance):
                return time_points[np.argmax(within_tolerance)]
            return time_points[-1]
        
        # Almacenar resultados
        results['energy'].append(np.trapz(power, time_points))
        results['max_power'].append(np.max(power))
        results['avg_power'].append(np.mean(power))
        results['settling_time_theta1'].append(settling_time(theta1, target[0]))
        results['settling_time_theta2'].append(settling_time(theta2, target[1]))
        results['final_error_theta1'].append(np.abs(theta1[-1] - target[0]))
        results['final_error_theta2'].append(np.abs(theta2[-1] - target[1]))
        results['max_torque1'].append(np.max(simulator.data['_u', 'u1']))
        results['max_torque2'].append(np.max(simulator.data['_u', 'u2']))
    
    # Configurar leyenda solo para las primeras 5 trayectorias
    if len(trajectories) > 5:
        plt.legend([f'Trayectoria {i+1}' for i in range(5)] + ['...'])
    else:
        plt.legend()
    
    plt.tight_layout()
    plt.show()
    
    return pd.DataFrame(results)

# --- EJECUCIÓN PRINCIPAL ---
if __name__ == "__main__":
    # Generar trayectorias aleatorias
    trajectories = generate_random_trajectories(num_trajectories, simulation_steps)
    
    # Ejecutar simulaciones
    results_df = run_simulations(trajectories)
    
    # Mostrar resultados estadísticos completos
    print("\n" + "="*80)
    print("📊 RESULTADOS ESTADÍSTICOS COMPLETOS (50 TRAYECTORIAS)")
    print("="*80)
    
    # Estadísticas descriptivas
    stats = results_df.describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9])
    print(stats.to_markdown(floatfmt=".2f"))
    
    # Resultados agregados
    print("\n" + "="*80)
    print("🔍 RESUMEN DE RESULTADOS")
    print("="*80)
    print(f"⚡ Energía total combinada: {results_df['energy'].sum():.2f} J")
    print(f"🔝 Potencia máxima registrada: {results_df['max_power'].max():.2f} W")
    print(f"⏱ Tiempo de establecimiento promedio θ1: {results_df['settling_time_theta1'].mean():.2f} s")
    print(f"⏱ Tiempo de establecimiento promedio θ2: {results_df['settling_time_theta2'].mean():.2f} s")
    print(f"🎯 Error final promedio θ1: {results_df['final_error_theta1'].mean():.4f} rad")
    print(f"🎯 Error final promedio θ2: {results_df['final_error_theta2'].mean():.4f} rad")
    print(f"💪 Torque máximo promedio τ1: {results_df['max_torque1'].mean():.2f} N·m")
    print(f"💪 Torque máximo promedio τ2: {results_df['max_torque2'].mean():.2f} N·m")
    
    # Guardar resultados en CSV
    results_df.to_csv('resultados_mpc_potencia.csv', index=False)
    print("\n💾 Resultados guardados en 'resultados_mpc_potencia.csv'")