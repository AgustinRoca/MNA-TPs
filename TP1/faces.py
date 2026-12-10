"""What pca.py and kpca.py share: loading the photos, training the classifier, scoring and plotting."""
import os

import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np
from sklearn import svm

HEIGHT = 150
WIDTH = 113
SIZE = HEIGHT * WIDTH
IMAGES_PER_PERSON = 10
MAX_COMPONENTS = 29  # the accuracy plot goes from 1 to 29 eigenfaces


def people(rootdir):
    """One folder per person, sorted so that the labels don't depend on the file system's order."""
    return sorted(name for name in os.listdir(rootdir) if os.path.isdir(os.path.join(rootdir, name)))


def image_path(rootdir, name, number):
    return os.path.join(rootdir, name, '{}.pgm'.format(number))


def read_image(path):
    image = plt.imread(path)
    if image.shape != (HEIGHT, WIDTH):
        raise ValueError('{}: expected a {}x{} grayscale image, got shape {}'.format(path, WIDTH, HEIGHT, image.shape))
    return image.reshape(SIZE).astype(float)


def get_images(rootdir, names, numbers):
    """Photos `numbers` of every person in `names`, one per row, and the index in `names` of each row's person."""
    rows, labels = [], []
    for label, name in enumerate(names):
        for number in numbers:
            rows.append(read_image(image_path(rootdir, name, number)))
            labels.append(label)
    return np.array(rows), np.array(labels)


def split(train, test):
    """Photo numbers for training (1..train) and for testing (the next `test` ones); they never overlap."""
    if train < 1 or test < 1 or train + test > IMAGES_PER_PERSON:
        raise ValueError('need train >= 1, test >= 1 and train + test <= {}'.format(IMAGES_PER_PERSON))
    return range(1, train + 1), range(train + 1, train + test + 1)


def classifier():
    # A high max_iter avoids convergence warnings
    return svm.LinearSVC(max_iter=10**7)


def evaluate(rootdir, train, test, make_model):
    """Trains `make_model(training images)` and prints and plots the test accuracy for 1..MAX_COMPONENTS components.

    The model only needs a `project(images)` method that returns one row of components per image.
    """
    names = people(rootdir)
    train_numbers, test_numbers = split(train, test)
    train_images, train_labels = get_images(rootdir, names, train_numbers)
    test_images, test_labels = get_images(rootdir, names, test_numbers)
    model = make_model(train_images)
    train_proj = model.project(train_images)
    test_proj = model.project(test_images)

    accuracies = []
    for n in range(1, MAX_COMPONENTS + 1):
        clf = classifier().fit(train_proj[:, :n], train_labels)
        accuracies.append(clf.score(test_proj[:, :n], test_labels))
        print('#Autovalores: {0}   Precision: {1:.2f} %'.format(n, accuracies[-1] * 100))
    plot_error(accuracies)
    return accuracies


def plot_error(accuracies):
    x = range(1, len(accuracies) + 1)
    plt.plot(x, (1 - np.array(accuracies)) * 100, 'o--', color='red', linewidth=1, markersize=10)
    plt.xticks(range(0, MAX_COMPONENTS + 2, 3))
    plt.yticks(range(0, 101, 10))
    plt.xlabel('Cantidad de Autocaras')
    plt.ylabel('% Error')
    plt.grid(color='black', linestyle='-', linewidth=0.2)
    plt.show()


def classify(rootdir, train, face_name, face_number, make_model, n_components, show=True):
    """Trains on photos 1..train of every person and returns whose face photo `face_number` of `face_name` is."""
    names = people(rootdir)
    train_images, train_labels = get_images(rootdir, names, range(1, train + 1))
    model = make_model(train_images)
    path = image_path(rootdir, face_name, face_number)
    image = read_image(path)[np.newaxis, :]

    clf = classifier().fit(model.project(train_images)[:, :n_components], train_labels)
    predicted = names[int(clf.predict(model.project(image)[:, :n_components])[0])]
    print('La cara es de {0}'.format(predicted))
    if show:
        show_prediction(path, predicted)
    return predicted


def show_prediction(path, name):
    image = cv.imread(path)
    cv.putText(image, name, (10, 30), cv.FONT_HERSHEY_SIMPLEX, 0.6, (209, 80, 0, 255), 2)
    cv.imshow('input_image', image)
    cv.waitKey(0)
