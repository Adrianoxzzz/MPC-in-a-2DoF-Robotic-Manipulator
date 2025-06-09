syms x1 x2 x3 x4 t1 t2 g
digits(7);

% Parámetros del sistema
l1 = 16.5;
l3 = 9;
m1 = 0.250;
m2 = 0.150;
g = 9.8;

% Definición de funciones
x1x = x3;
x2x = x4;
x3x = (62.55*x3*x4*sin(x2) - 1.0*g*cos(x1)*(1.35*cos(x2) + 6.6)) / (53.55*cos(x2) + 108.9);
x4x = - 4.938272*x2^2*(0.5*sin(2.0*x3) + 2.475) + 0.7407407*g*sin(x1);

% Cálculo de Jacobianos
J1 = vpa(jacobian(x1x, [x1 x2 x3 x4]))
J2 = vpa(jacobian(x2x, [x1 x2 x3 x4]))
J3 = vpa(jacobian(x3x, [x1 x2 x3 x4]))
J4 = vpa(jacobian(x4x, [x1 x2 x3 x4]))

% Evaluación en el punto x1 = pi/2, x2 = 7.666, x3 = 0, x4 = 0
punto_eval = [pi/2, 0.7666, 0, 0];

J1_eval = vpa(subs(J1, [x1 x2 x3 x4], punto_eval));
J2_eval = vpa(subs(J2, [x1 x2 x3 x4], punto_eval));
J3_eval = vpa(subs(J3, [x1 x2 x3 x4], punto_eval));
J4_eval = vpa(subs(J4, [x1 x2 x3 x4], punto_eval));

% Mostrar resultados
disp('Jacobiano Evaluado en el Punto:')
disp('J1 ='), disp(J1_eval)
disp('J2 ='), disp(J2_eval)
disp('J3 ='), disp(J3_eval)
disp('J4 ='), disp(J4_eval)
