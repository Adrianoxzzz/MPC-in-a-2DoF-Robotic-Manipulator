clc; clear; close all;

% Definición de matrices del sistema corregido
A = [ 0       0      1     0;
      0       0      0     1;
      0.503   0      0     0;
      0    -18.73 -29.02   0];

B = [ 0        0;
      0        0;
      0.0067   0;
      0        0.548];

% Matriz C corregida para incluir posiciones y velocidades como salidas
C = [ 1  0  0  0;  % Posición de la primera articulación
      0  1  0  0;  % Posición de la segunda articulación
      0  0  1  0;  % Velocidad de la primera articulación
      0  0  0  1]; % Velocidad de la segunda articulación

D = zeros(4,2); % No hay relación directa entre entrada y salida

% Verificar estabilidad
eig_A = eig(A);
disp('Eigenvalores de A (antes de control):');
disp(eig_A);

% Diseño de control por realimentación de estado (LQR)
Q = diag([1, 1, 10, 10]); % Aumentamos el peso en las velocidades
R = eye(2);
K = lqr(A, B, Q, R);


% Aplicamos la realimentación de estado
A_ctrl = A - B*K;
State_Space = ss(A_ctrl, B, C, D);

% Discretización del modelo con un tiempo de muestreo adecuado
Ts = 0.2; % Tiempo de muestreo
SS_Discreto = c2d(State_Space, Ts);

% Verificar estabilidad después del control
eig_A_ctrl = eig(A_ctrl);
disp('Eigenvalores de A (después de control):');
disp(eig_A_ctrl);

% Tiempo de simulación
t = 0:Ts:20; % Simulación de 20 segundos

% Señal de entrada (escalón en ambas entradas)
u(:,1) = (t >= 2) * 10;  % Escalón en t1 a partir de t = 2s
u(:,2) = (t >= 5.5) * 15; % Escalón en t2 a partir de t = 5.5s

% Simulación de la respuesta del sistema discreto con control
[y, t_out] = lsim(SS_Discreto, u, t);

% Graficar el estímulo de entrada y la respuesta
figure;

% Subplot para la entrada
subplot(3,1,1);
plot(t_out, u(:,1), 'g', 'LineWidth', 2); hold on;
plot(t_out, u(:,2), 'm', 'LineWidth', 2);
xlabel('Tiempo (s)');
ylabel('Entrada u(t)');
title('Estimulación - Entrada de escalón discreto');
legend('Entrada t1', 'Entrada t2');
grid on;

% Subplot para la respuesta de la primera articulación
subplot(3,1,2);
plot(t_out, y(:,1), 'b', 'LineWidth', 2); hold on;
plot(t_out, y(:,3), '--b', 'LineWidth', 1.5);
xlabel('Tiempo (s)');
ylabel('Salida k1');
title('Respuesta escalón - Posición y Velocidad de k1 (Con Control)');
legend('Posición k1', 'Velocidad k1');
grid on;

% Subplot para la respuesta de la segunda articulación
subplot(3,1,3);
plot(t_out, y(:,2), 'r', 'LineWidth', 2); hold on;
plot(t_out, y(:,4), '--r', 'LineWidth', 1.5);
xlabel('Tiempo (s)');
ylabel('Salida k2');
title('Respuesta escalón - Posición y Velocidad de k2 (Con Control)');
legend('Posición k2', 'Velocidad k2');
grid on;

% Mostrar información del sistema discreto con control
disp('Sistema Discreto con Control:');
disp(SS_Discreto);
