    subplot(2,2,1);
    plot(t1, x1(:,1), 'b', 'LineWidth', 2); hold on;
    plot(t, x(:,1), '--r', 'LineWidth', 2);
    
    xlabel('Tiempo (s)');
    ylabel('X1 [rad]');
    title(['Comparación variable X1: No lineal vs Linealizado']);
    legend('No lineal X1', 'Linealizado X1');
    grid on;
    
        subplot(2,2,2);
    plot(t1, x1(:,2), 'b', 'LineWidth', 2); hold on;
    plot(t, x(:,2), '--r', 'LineWidth', 2);
    
    xlabel('Tiempo (s)');
    ylabel('X2 [rad]');
    title(['Comparación variable X2: No lineal vs Linealizado']);
    legend('No lineal X2', 'Linealizado X2');
    grid on;
    
        subplot(2,2,3);
    plot(t1, x1(:,3), 'b', 'LineWidth', 2); hold on;
    plot(t, x(:,3), '--r', 'LineWidth', 2);
    
    xlabel('Tiempo (s)');
    ylabel('V1 [rad/s]');
    title(['Comparación variable V1: No lineal vs Linealizado']);
    legend('No lineal V1', 'Linealizado V1');
    grid on;
    
        subplot(2,2,4);
    plot(t1, x1(:,4), 'b', 'LineWidth', 2); hold on;
    plot(t, x(:,4), '--r', 'LineWidth', 2);
    
    xlabel('Tiempo (s)');
    ylabel('V2 [rad/s]');
    title(['Comparación variable V2: No lineal vs Linealizado']);
    legend('No lineal V2', 'Linealizado V2');
    grid on;
    
    
