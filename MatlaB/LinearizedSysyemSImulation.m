tic
[t1, x1] = ode15s(@sistema_linealizado, [0 50], [3*pi/4 3*pi/4 0 0]);
toc

% Graficar resultados
% Graficar resultados
figure;

subplot(2,2,1);
plot(t1, x1(:,1), 'b', 'LineWidth', 2);
xlabel('Tiempo (s)');
ylabel('x_1');
title('Respuesta de x_1');
grid on

subplot(2,2,2);
plot(t1, x1(:,2), 'r', 'LineWidth', 2);
xlabel('Tiempo (s)');
ylabel('x_2');
title('Respuesta de x_2');
grid on
subplot(2,2,3);
plot(t1, x1(:,3), 'g', 'LineWidth', 2);
xlabel('Tiempo (s)');
ylabel('x_3');
title('Respuesta de x_3');
grid on
subplot(2,2,4);
plot(t1, x1(:,4), 'm', 'LineWidth', 2);
xlabel('Tiempo (s)');
ylabel('x_4');
title('Respuesta de x_4');

grid on;
