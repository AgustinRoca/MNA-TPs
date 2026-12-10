# Fuentes:
#   https://eprints.lancs.ac.uk/id/eprint/69825/1/face.pdf
#   https://medium.com/@ODSC/implementing-a-kernel-principal-component-analysis-in-python-495f04a7f85f
"""Face recognition with kernel PCA and a polynomial kernel."""
import numpy as np

import faces
import Matrix_Handling_Functions as mhf

# Components used to classify a single image
EIGEN_N = 25

# Kernel (x . y / denom + ctx) ** degree
KERNEL_DENOM = 30
KERNEL_CTX = 1
KERNEL_DEGREE = 2


def kernel_polynomial_transformation(k1, k2, denom, ctx, degree):
    return (np.dot(k1, k2.T) / denom + ctx) ** degree


class KernelEigenFaces:
    def __init__(self, images, denom=KERNEL_DENOM, ctx=KERNEL_CTX, degree=KERNEL_DEGREE):
        self.params = (denom, ctx, degree)
        self.train = self.normalize(images)
        kernel_matrix = kernel_polynomial_transformation(self.train, self.train, *self.params)
        # Centering any kernel row in feature space needs the means of the *uncentered* training kernel
        self.column_means = kernel_matrix.mean(axis=0)
        self.mean = kernel_matrix.mean()

        w, alpha = mhf.get_eigen_from_qr(self.center(kernel_matrix))
        # The centered kernel matrix has at least one zero eigenvalue; those directions carry no information
        keep = w > 1e-10 * w[0]
        self.alpha = alpha[:, keep] / np.sqrt(w[keep])

    @staticmethod
    def normalize(images):
        return (images - 127.5) / 127.5

    def center(self, kernel_rows):
        """Centers rows k(x, training images) as if the training images had zero mean in feature space."""
        return kernel_rows - kernel_rows.mean(axis=1, keepdims=True) - self.column_means + self.mean

    def project(self, images):
        kernel_rows = kernel_polynomial_transformation(self.normalize(images), self.train, *self.params)
        return self.center(kernel_rows) @ self.alpha


def kpca(rootdir, train, test, kernel_denom=KERNEL_DENOM, kernel_ctx=KERNEL_CTX, kernel_degree=KERNEL_DEGREE):
    """Trains with photos 1..train of every person, tests with the next `test` ones and plots the error."""
    return faces.evaluate(rootdir, train, test,
                          lambda images: KernelEigenFaces(images, kernel_denom, kernel_ctx, kernel_degree))


def classify_face_by_kpca(rootdir, train, face_name, face_number, show=True):
    return faces.classify(rootdir, train, face_name, face_number, KernelEigenFaces, EIGEN_N, show)
