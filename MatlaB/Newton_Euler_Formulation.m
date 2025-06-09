%Obtencion de los modelos dinamicos en EDOs
syms g k1 k2 k1p k2p k1pp k2pp l1 l3 m1 m2

% Asumptions

Pc1 = transpose([l1 0 0]);
Pc2 = transpose([l3 0 0]);
I1 = 0;
I2 = 0;
f33 = transpose([0 0 0]);
n33 = transpose([0 0 0]);
%Rotation Matrix

R10 = transpose([cos(k1) -sin(k1) 0 ;
    sin(k1) cos(k1) 0  ; 
    0 0 1;])
R21 = [cos(k2) 0 -sin(k2) ;
    -sin(k2) 0 -cos(k2)  ; 
    0 1 0;]
R23 = eye(3);
R12 = [cos(k2) -sin(k2) 0 ;
    0 0 1 ; 
    -sin(k2) -cos(k2) 0 ;]
%Ground Frame
W00 = transpose([0 0 0]);
V00 = transpose([0 0 0]);
Vp00 = transpose ([0 g 0]);
Wp00 = transpose([0 0 0]);

%Frame {1}
W11 = transpose([0 0 k1p])
V11 = V00
Vp11 = R10*(Vp00+cross(Wp00,Pc1)+cross(W00,cross(W00,Pc1)))
Wp11 = R10 * Wp00 + cross(R10 * W00,transpose([0 0 k1p]))+transpose([0 0 k1pp])
Vpc11 = Vp11 + cross(Wp11, Pc1) + cross(W11, cross(W11,Pc1))
F11 = m1* Vpc11
N11 = I1 * Wp11 + cross(W11,I1 * W11)

%Frame {2}

W22 = transpose([-sin(k2)*k1p -cos(k2)*k1p k2p])
V22 = V00
Vp22 = R21*(Vp11+cross(Wp11,Pc1)+cross(W11,cross(W11,Pc1)))
Wp22 = R21 * Wp11 + cross(R21 * W11,transpose([0 0 k2p]))+transpose([0 0 k2pp])
Vpc22 = simplify(Vp22 + cross(Wp22, Pc2) + cross(W22, cross(W22,Pc2)))
F22 = m2* Vpc22
N22 = I2 * Wp22 + cross(W22,I2 * W22)

%Inward Propagation of force and momentum
%Frame {2}
f22 = R23* f33 + F22;
n22 = R23 * n33 + cross(Pc2, R23 * f33 ) + cross(Pc2, F22) + N22;

%Frame {1}
f11 = R12* f22 + F11;
n11 = R12 * n22 + cross(Pc1, R12 * f22 ) + cross(Pc1, F11) + N11;

tau1 = simplify(transpose(n11)*transpose([0 0 1]))
tau2 = simplify(transpose(n22)*transpose([0 0 1]))
