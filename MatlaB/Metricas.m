% Calculo de Métricas y gráficos para las 4 señales
figure;

for i = 1:4
    % Interpolar x1(:,i) para que coincida con t
    x1_interp = interp1(t1, x1(:,i), t, 'linear', 'extrap');
    
    % Calcular residuos
    residuos = x(:,i) - x1_interp;
    
    % Crear subplot (2 filas x 2 columnas)
    subplot(2, 2, i);
    plot(t, residuos, 'r', 'LineWidth', 1.5);
    xlabel('Tiempo');
    ylabel('Residuo (Error)');
    grid on;
end

% Ajustar el espacio entre subplots
sgtitle('Comparación de Residuos entre Sistema No Lineal y Linealizado');  % Título general
set(gcf, 'Position', [100, 100, 1200, 800]);  % Ajustar tamaño de la figura