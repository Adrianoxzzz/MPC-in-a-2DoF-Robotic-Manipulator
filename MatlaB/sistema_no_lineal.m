% Archivo: sistema_no_lineal_controlado.m
function dx = sistema_no_lineal(t, x)


    % Parámetros del sistema
    Kp1 = 100;   % Ganancia proporcional para ?1
    Kp2 = 50;   % Ganancia proporcional para ?2
    Kd1 = 158;    % Ganancia derivativa para ?1
    Kd2 = 30;    % Ganancia derivativa para ?2
    
setpoint1 = 1.57;  % Ángulo deseado para ?1
setpoint2 = 2.57;     % Ángulo deseado para ?2

u1 = -Kp1 * (x(1) - setpoint1) - Kd1 * x(3)  % Compensa el error respecto al setpoint
u2 = -Kp2 * (x(2) - setpoint2) - Kd2 * x(4)


    % Dinámica del sistema
    dx1 = x(3);
    dx2 = x(4);
    dx3 = (62.55 * x(3) * x(4) * sin(x(2)) - 9.8 * cos(x(1)) * (1.35 * cos(x(2)) + 6.6)) / (53.55 * cos(x(2)) + 108.9);
    dx4 = -4.938 * x(2)^2 * (0.5 * sin(2.0 * x(3)) + 2.475) + 0.74 * 9.8 * sin(x(1));  

    % Aplicar control al sistema
    dx3 = dx3 + (1 / (53.55 * cos(x(2)) + 108.9)) * u1;
    dx4 = dx4 + 0.548 * u2;

    dx = [dx1; dx2; dx3; dx4];

end
