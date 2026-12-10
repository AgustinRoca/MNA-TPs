"""Face recognition with eigenfaces (PCA)."""
import faces
import Matrix_Handling_Functions as mhf

# Eigenfaces used to classify a single image
EIGEN_N = 25


class EigenFaces:
    def __init__(self, images):
        x = self.normalize(images)
        self.mean = x.mean(axis=0)
        centered = x - self.mean
        # As in Turk and Pentland's paper: the eigenvectors v of the small matrix A A^T give the eigenfaces A^T v
        _, alpha = mhf.get_eigen_from_qr(centered @ centered.T)
        self.eigenfaces = alpha.T @ centered

    @staticmethod
    def normalize(images):
        return images / 255

    def project(self, images):
        return (self.normalize(images) - self.mean) @ self.eigenfaces.T


def pca(rootdir, train, test):
    """Trains with photos 1..train of every person, tests with the next `test` ones and plots the error."""
    return faces.evaluate(rootdir, train, test, EigenFaces)


def classify_face_by_pca(rootdir, train, face_name, face_number, show=True):
    return faces.classify(rootdir, train, face_name, face_number, EigenFaces, EIGEN_N, show)
