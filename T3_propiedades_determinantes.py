import numpy as np

A = np.array([[2, 3, 1],
              [0, 1, -1],
              [4, 0, 2]], float)

print("Det(A) =", round(np.linalg.det(A), 4))

# Propiedad 2: Intercambiar dos filas cambia el signo
B = A.copy()
B[[0, 1]] = B[[1, 0]]
print("Det(B) tras intercambio filas 1↔2 =", round(np.linalg.det(B), 4))

# Propiedad 4: Multiplicar una fila por k multiplica el determinante por k
C = A.copy()
C[0] = 3 * C[0]
print("Det(C) con fila1*3 =", round(np.linalg.det(C), 4), " (esperado ≈ 3*Det(A))")

# Propiedad 7: det(A^T) = det(A)
print("Det(A^T) =", round(np.linalg.det(A.T), 4))

# Propiedad 8: det(AB) = det(A)*det(B)
B2 = np.array([[1, 0, 2],
               [0, 1, 1],
               [3, 0, 1]], float)
print("det(A*B2):", round(np.linalg.det(A @ B2), 4))
print("det(A)*det(B2):", round(np.linalg.det(A)*np.linalg.det(B2), 4))
