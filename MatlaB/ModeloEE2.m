clc; clear; close all;

% Definición de matrices del sistema original
A = [0       0      1    0;
     0       0      0    1;
     0.503   0      0    0;
     0     -18.73 -29.02 0];

B = [ 0        0;
      0        0;
      0.0067   0;
      0        0.548];

C = [1 0 0 0;
     0 1 0 0;
     0 0 1 0;
     0 0 0 1];
D = zeros(4,2);
% Verificación de estabilidad antes del control
eig_A = eig(A);
disp('Eigenvalores de A (antes de control):');
disp(eig_A);

% Aplicación de control por realimentación de estado (LQR)
Q = eye(4); % Matriz de ponderación de estados
R = eye(2); % Matriz de ponderación de control
K = lqr(A, B, Q, R); % Calculamos la ganancia óptima

% Aplicamos la realimentación para estabilizar el sistema
A_ctrl = A - B*K;
disp('Eigenvalores de A (después de control):');
disp(eig(A_ctrl)); % Revisamos estabilidad

% Creación del sistema con el modelo linealizado y estabilizado
State_Space_Stabilized = ss(A_ctrl, B, C, D);

% Discretización del sistema corregido con un tiempo de muestreo óptimo
Ts = 0.2; % Tiempo de muestreo
SS_Discreto = c2d(State_Space_Stabilized, Ts);

% Creación del objeto MPC sobre el sistema estabilizado
mpcObj = mpc(SS_Discreto, Ts);

% Configuración de horizontes
mpcObj.PredictionHorizon = 5;  
mpcObj.ControlHorizon = 2;  

% Pesos en la función de costo
mpcObj.Weights.ManipulatedVariables = [0.1, 0.1];  
mpcObj.Weights.OutputVariables = [1, 1];  

% Restricciones en las entradas
mpcObj.MV(1).Min = -3;  
mpcObj.MV(1).Max = 3;   
mpcObj.MV(2).Min = -3;  
mpcObj.MV(2).Max = 3;

% Simulación del sistema estabilizado
t = 0:Ts:20;
r = [ones(length(t),1)*5, ones(length(t),1)*10]; % Referencias en k1 y k2

% Simulación en lazo cerrado con MPC
y = sim(mpcObj, length(t), r);

% Graficar la respuesta del sistema con control predictivo
figure;
subplot(2,1,1);
plot(t, r(:,1), 'g--', 'LineWidth', 1.5); hold on;
plot(t, y(:,1), 'b', 'LineWidth', 2);
xlabel('Tiempo (s)');
ylabel('Salida k1');
title('MPC - Respuesta de k1 (Sistema Estabilizado)');
legend('Referencia', 'Salida Controlada');
grid on;

subplot(2,1,2);
plot(t, r(:,2), 'm--', 'LineWidth', 1.5); hold on;
plot(t, y(:,2), 'r', 'LineWidth', 2);
xlabel('Tiempo (s)');
ylabel('Salida k2');
title('MPC - Respuesta de k2 (Sistema Estabilizado)');
legend('Referencia', 'Salida Controlada');
grid on;
