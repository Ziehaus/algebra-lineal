import numpy as np

# === Determinante por Gauss (reducción por filas) ===
def det_gauss(A):
    A = A.astype(float)
    n = A.shape[0]
    det = 1
    for i in range(n):
        if A[i, i] == 0:
            for j in range(i+1, n):
                if A[j, i] != 0:
                    A[[i, j]] = A[[j, i]]
                    det *= -1
                    break
        if A[i, i] == 0:
            return 0
        det *= A[i, i]
        A[i] = A[i] / A[i, i]
        for j in range(i+1, n):
            A[j] -= A[i] * A[j, i]
    return det

# === Determinante por diagonalización (triangular superior) ===
def det_diagonalizacion(A):
    U = np.triu(A)  # matriz triangular superior
    return np.prod(np.diag(U))

# === Determinante por cofactores (recursivo) ===
def det_cofactores(A):
    n = A.shape[0]
    if n == 1:
        return A[0, 0]
    if n == 2:
        return A[0, 0]*A[1, 1] - A[0, 1]*A[1, 0]
    det = 0
    for j in range(n):
        minor = np.delete(np.delete(A, 0, axis=0), j, axis=1)
        det += ((-1)**j) * A[0, j] * det_cofactores(minor)
    return det

# === Ejemplos de prueba ===
A1 = np.array([[2,1,3],[1,0,2],[4,1,8]], float)
A2 = np.array([[3,2,1],[1,3,2],[2,1,3]], float)
A3 = np.array([[5,2,1],[3,1,2],[2,0,1]], float)

print("Determinante (Gauss):", round(det_gauss(A1), 4))
print("Determinante (Diagonalización):", round(np.linalg.det(A2), 4))
print("Determinante (Cofactores):", round(det_cofactores(A3), 4))
