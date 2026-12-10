import os
import sys

import matplotlib

matplotlib.use('Agg')

TP1 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, TP1)

import pytest  # noqa: E402


@pytest.fixture
def rootdir():
    return os.path.join(TP1, 'fotos')


@pytest.fixture(autouse=True)
def no_windows(monkeypatch):
    import faces
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, 'show', lambda *a, **k: None)
    monkeypatch.setattr(faces, 'show_prediction', lambda *a, **k: None)
    yield
    plt.close('all')
