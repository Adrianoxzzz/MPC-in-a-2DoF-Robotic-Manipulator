clc; clear; close all;

% Simulación del sistema no lineal
tic
[t, x] = ode15s(@sistema_no_lineal, [0 50], [0 0 0 0]);
toc

% Definición de matrices del sistema linealizado
A = [0       0      1    0;
     0       0      0    1;
     0.503   0      0    0;
     0     -18.73 -2.902 0];

B = [ 0        0;
      0        0;
      0.0067   0;
      0        0.548];

C = [1 0 0 0;  % Salida k1 depende de x1
     0 1 0 0]; % Salida k2 depende de x2

D = zeros(2,2);

% Aplicación de control por realimentación de estado (LQR)
% Ajustar la penalización en x2 dentro de Q
Q = diag([1, 1, 1, 70]);  % Aumentamos el peso de la estabilidad en x2
R = diag([5, 1]);  % Reducimos la acción de control en t2
K = lqr(A, B, Q, R); % Calculamos la ganancia óptima

% Aplicamos la realimentación para estabilizar el sistema
A_ctrl = A - B*K;

% Creación del sistema con el modelo linealizado y estabilizado
State_Space_Stabilized = ss(A_ctrl, B, C, D);

% Simulación del sistema linealizado en el mismo intervalo de tiempo
t_step = linspace(0, 50, 100);  % Generar un tiempo uniforme
[y_linear, t_linear] = step( 83 * State_Space_Stabilized, t_step);  % Simular sistema linealizado

% ? Interpolación para igualar los tiempos `t_linear` con `t`
y_linear_interp = interp1(t_linear, y_linear, t, 'linear', 'extrap');

% ? Graficar solo las relaciones "From t1 to k1" y "From t2 to k2"
figure;

% Graficar relación "From t1 to k1" junto con la respuesta no lineal
subplot(2,1,1);
plot(t, x(:,1), 'b', 'LineWidth', 2); hold on;
plot(t, y_linear_interp(:,1), '--k', 'LineWidth', 2);
xlabel('Tiempo (s)');
ylabel('k1');
title('Comparación angulo 1er servomotor: k1 (linealizado) vs k1 (no lineal)');
legend('No lineal k1', 'Linealizado k1');
grid on;

% Graficar relación "From t2 to k2" junto con la respuesta no lineal
subplot(2,1,2);
plot(t, x(:,2), 'r', 'LineWidth', 2); hold on;
plot(t, y_linear_interp(:,4), '--g', 'LineWidth', 2);
xlabel('Tiempo (s)');
ylabel('k2');
title('Comparación angulo 2do servomotor: k2 (linealizado) vs k2 (no lineal)');
legend('No lineal k2', 'Linealizado k2');
grid on;
