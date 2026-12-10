# Descomposicion QR usando la transformación Householder
# Disclaimer: ver si cuando calculemos los autovalores y autovectores
# el hecho de que R no tenga ceros "perfectos" en el triángulo hace
# que nos de algún error. Además a veces los signos son opuestos en algunas
# columnas de Q obtenido con este algoritmo que con np.linalg.qr. Según
# lo que leí no debería haber problema (medio que da lo mismo). Igual

import numpy as np


def householder(a):
    u = a.copy()
    u[0] = u[0] + np.copysign(np.linalg.norm(a), a[0])
    norm2 = (u.transpose() @ u).item()
    if norm2 == 0:
        # The column is already zero: nothing to reflect
        return np.identity(len(u))
    return np.identity(len(u)) - 2 * (u @ u.transpose()) / norm2


def qr_decomp(A):
    """Reduced QR decomposition: for an m x n matrix, Q is m x min(m, n) with orthonormal columns and R is
    min(m, n) x n upper triangular."""
    m, n = A.shape
    Q = np.identity(m)
    R = np.array(A, dtype=float)

    min_dim = min(m, n)
    for k in range(0, min_dim):
        h = householder(R[k:, k, np.newaxis])
        H = np.identity(m)
        H[k:, k:] = h
        Q = Q @ H
        R = H @ R

    return Q[:, :min_dim], np.triu(R[:min_dim])
