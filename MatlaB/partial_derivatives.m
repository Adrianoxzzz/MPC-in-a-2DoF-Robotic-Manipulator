function partial_derivatives(func)
    % Verificar si la función es simbólica
    if ~isa(func, 'sym')
        error('La entrada debe ser una función simbólica.');
    end
    
    % Obtener las variables simbólicas de la función
    vars = symvar(func);
    
    % Calcular y mostrar las derivadas parciales
    fprintf('Derivadas parciales de la función %s:\n', char(func));
    for i = 1:length(vars)
        d = diff(func, vars(i));
        fprintf('?/?%s: %s\n', char(vars(i)), char(d));
    end
end
