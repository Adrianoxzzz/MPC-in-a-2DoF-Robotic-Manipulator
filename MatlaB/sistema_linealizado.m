% Archivo: sistema_no_lineal_controlado.m
function dx = sistema_linealizado(t, x)


    % Parámetros del sistema
    Kp1 = 200;   % Ganancia proporcional para ?1
    Kp2 = 100;   % Ganancia proporcional para ?2
    Kd1 = 150;    % Ganancia derivativa para ?1
    Kd2 = 80;    % Ganancia derivativa para ?2
    
setpoint1 = 0.97;  % Ángulo deseado para ?1
setpoint2 = 2.10;     % Ángulo deseado para ?2
u1 = -Kp1 * (x(1) - setpoint1) - Kd1 * x(3)  % Compensa el error respecto al setpoint
u2 = -Kp2 * (x(2) - setpoint2) - Kd2 * x(4)


    % Dinámica del sistema
    dx1 = x(3);
    dx2 = x(4);
    dx3 = 0.503*x(1)+0.0067*u1;
    dx4 = -18.73*x(2)-2.902*x(3)+0.584*u2; 

    dx = [dx1; dx2; dx3; dx4];

end
