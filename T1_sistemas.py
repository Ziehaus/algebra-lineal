import numpy as np

# ===== Función auxiliar para hallar base del núcleo (espacio nulo) =====
def nullspace(A, tol=1e-10):
    """Devuelve una base del espacio nulo de A (vectores columna)."""
    u, s, vh = np.linalg.svd(A)
    null_mask = (s <= tol)
    if not np.any(null_mask):
        null_mask = (s <= (tol * max(A.shape)))
    null_space = vh.T[:, null_mask]
    if null_space.size == 0:
        rel_tol = 1e-12
        null_mask = s <= (rel_tol * s.max())
        null_space = vh.T[:, null_mask]
    return null_space

# ===== Lista de sistemas =====
systems = [
    # Solución única 1
    (np.array([[1,1,1],[2,-1,1],[1,2,-1]], float), np.array([6,3,3], float), "Única 1"),
    # Solución única 2
    (np.array([[3,1,2],[2,4,1],[1,0,5]], float), np.array([10,13,12], float), "Única 2"),
    # Infinitas 1
    (np.array([[1,2,3],[2,4,6],[3,6,9]], float), np.array([6,12,18], float), "Infinitas 1"),
    # Infinitas 2
    (np.array([[1,0,2],[0,1,3],[1,1,5]], float), np.array([5,7,12], float), "Infinitas 2"),
    # Inconsistente 1
    (np.array([[1,2,3],[2,4,6],[3,6,9]], float), np.array([6,12,19], float), "Inconsistente 1"),
    # Inconsistente 2
    (np.array([[1,0,2],[0,1,3],[1,1,5]], float), np.array([5,7,13], float), "Inconsistente 2"),
]

# ===== Análisis de cada sistema =====
for A, b, tag in systems:
    n = A.shape[1]
    rankA = np.linalg.matrix_rank(A)
    rankAb = np.linalg.matrix_rank(np.column_stack((A, b)))

    print(f"\n--- {tag} ---")
    print("Matriz A:\n", A)
    print("Vector b:", b)
    print("rank(A) =", rankA, "| rank(A|b) =", rankAb)

    if rankA == rankAb == n:
        sol = np.linalg.solve(A, b)
        print("→ Tipo: Solución única")
        print("Solución:", np.round(sol, 6))
        print("Verificación A@x == b ?", np.allclose(A @ sol, b))
    elif rankA == rankAb < n:
        sol_part, *_ = np.linalg.lstsq(A, b, rcond=None)
        ns = nullspace(A)
        print("→ Tipo: Infinitas soluciones")
        print("Solución particular:", np.round(sol_part, 6))
        print("Base del núcleo:\n", np.round(ns, 6))
        print("Sol general: x = x_particular + t1*v1 + ...")
    else:
        sol_ls, *_ = np.linalg.lstsq(A, b, rcond=None)
        resid = np.linalg.norm(A @ sol_ls - b)
        print("→ Tipo: Inconsistente (sin solución)")
        print("Solución por mínimos cuadrados:", np.round(sol_ls, 6))
        print("Residuo ||A@x - b|| =", round(resid, 6))
