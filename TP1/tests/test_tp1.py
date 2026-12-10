import builtins

import matplotlib.pyplot as plt
import numpy as np
import pytest

import faces
import kpca
import main
import Matrix_Handling_Functions as mhf
import pca
import QR_Householder as qr


@pytest.mark.parametrize('shape', [(6, 6), (8, 5), (4, 7)])
def test_qr_decomp(shape):
    A = np.random.default_rng(0).normal(size=shape)
    Q, R = qr.qr_decomp(A)
    k = min(shape)
    assert Q.shape == (shape[0], k) and R.shape == (k, shape[1])
    assert np.allclose(Q @ R, A)
    assert np.allclose(Q.T @ Q, np.identity(k))
    assert np.allclose(R, np.triu(R))


def test_qr_decomp_zero_column():
    A = np.array([[0.0, 1.0], [0.0, 2.0]])
    Q, R = qr.qr_decomp(A)
    assert np.all(np.isfinite(Q)) and np.allclose(Q @ R, A)


def check_eigen(M):
    w, V = mhf.get_eigen_from_qr(M)
    ref = np.linalg.eigvalsh(M)[::-1]
    assert np.all(np.diff(w) <= 0), 'eigenvalues must come largest first'
    assert np.allclose(w, ref, rtol=0, atol=1e-8 * ref[0])
    assert np.allclose(V.T @ V, np.identity(len(M)), atol=1e-8)
    assert np.allclose(M @ V, V * w, rtol=0, atol=1e-8 * ref[0])


def test_eigen_random_matrix():
    X = np.random.default_rng(1).normal(size=(12, 40))
    check_eigen(X @ X.T)


@pytest.mark.parametrize('per_person', [3, 6])
def test_eigen_faces_matrix(rootdir, per_person):
    images, _ = faces.get_images(rootdir, faces.people(rootdir), range(1, per_person + 1))
    A = images / 255 - (images / 255).mean(axis=0)
    check_eigen(A @ A.T)


def test_people_sorted(rootdir):
    assert faces.people(rootdir) == ['agustin', 'augusto', 'catalina', 'francisco', 'guido', 'nicolas']


@pytest.mark.parametrize('train, test', [(3, 7), (6, 4), (1, 1)])
def test_split_never_overlaps(train, test):
    train_numbers, test_numbers = faces.split(train, test)
    assert list(train_numbers) == list(range(1, train + 1))
    assert list(test_numbers) == list(range(train + 1, train + test + 1))


def test_split_rejects_too_many():
    with pytest.raises(ValueError):
        faces.split(6, 5)


def test_kpca_centers_new_images_like_training_ones(rootdir):
    images, _ = faces.get_images(rootdir, faces.people(rootdir), range(1, 7))
    model = kpca.KernelEigenFaces(images)
    x = model.normalize(images)
    K = kpca.kernel_polynomial_transformation(x, x, kpca.KERNEL_DENOM, kpca.KERNEL_CTX, kpca.KERNEL_DEGREE)
    one = np.ones_like(K) / len(K)
    K_centered = K - one @ K - K @ one + one @ K @ one
    projections = model.project(images)
    # Training images sent through the path for new images land where the centered training kernel puts them
    assert np.allclose(projections, K_centered @ model.alpha)
    # and are centered in feature space
    assert np.allclose(projections.mean(axis=0), 0, atol=1e-8 * np.abs(projections).max())


def last_plot():
    x, y = plt.gca().lines[-1].get_data()
    return list(x), list(y)


def test_pca_runs(rootdir):
    accuracies = pca.pca(rootdir, 3, 7)
    assert len(accuracies) == faces.MAX_COMPONENTS
    assert max(accuracies) >= 0.8
    x, y = last_plot()
    assert x[0] == 1 and y[0] == pytest.approx((1 - accuracies[0]) * 100)


def test_kpca_runs(rootdir):
    accuracies = kpca.kpca(rootdir, 6, 4)
    assert len(accuracies) == faces.MAX_COMPONENTS
    assert max(accuracies) >= 0.8


def test_classify_training_photo(rootdir):
    assert pca.classify_face_by_pca(rootdir, 6, 'catalina', 2) == 'catalina'
    assert kpca.classify_face_by_kpca(rootdir, 4, 'guido', 3) == 'guido'


def run_main(monkeypatch, answers):
    answers = iter(answers)
    monkeypatch.setattr(builtins, 'input', lambda prompt='': next(answers))
    main.main()


def test_main_classify(monkeypatch, capsys):
    run_main(monkeypatch, ['2', '2', 'nicolas', '1'])
    assert 'La cara es de nicolas' in capsys.readouterr().out


@pytest.mark.parametrize('answers', [['3', '1'], ['1', '3'], ['2', '1', 'nadie', '1'], ['2', '1', 'guido', '11']])
def test_main_rejects_bad_input(monkeypatch, answers):
    with pytest.raises(SystemExit):
        run_main(monkeypatch, answers)
