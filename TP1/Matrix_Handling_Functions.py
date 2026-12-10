import numpy as np
import QR_Householder as qr


def get_eigen_from_qr(A, tol=1e-10, max_iter=100000):
    """Eigenvalues and eigenvectors (columns) of a symmetric matrix, largest eigenvalue first.

    QR iteration: each step replaces A by R Q = Q^T A Q, which converges to a diagonal matrix of eigenvalues,
    and the product of the Qs converges to the eigenvectors. It stops when the off-diagonal part of A is
    below tol times the norm of A.
    """
    A = np.array(A, dtype=float)
    eigvec = np.identity(len(A))
    limit = tol * np.linalg.norm(A)
    for _ in range(max_iter):
        if np.linalg.norm(A - np.diag(np.diag(A))) <= limit:
            break
        Q, R = qr.qr_decomp(A)
        A = R @ Q
        eigvec = eigvec @ Q
    else:
        raise RuntimeError('QR iteration did not converge in {} steps'.format(max_iter))

    eigval = np.diag(A)
    order = np.argsort(eigval)[::-1]
    return eigval[order], eigvec[:, order]
