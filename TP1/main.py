import os
import sys

import faces
import kpca
import pca

ROOTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fotos')

# Photos per person used to train and to test each method (the photos are numbered 1 to 10)
TRAIN_PCA, TEST_PCA = 3, 7
TRAIN_KPCA, TEST_KPCA = 6, 4
# Photos per person used to train before classifying a single photo
CLASSIFY_TRAIN_PCA = 6
CLASSIFY_TRAIN_KPCA = 4


def main():
    action_op = input('Elegi la accion que queres realizar:\n 1 -> Testear un metodo(pca o kpca) \n 2 -> Clasificar una imagen \n Eleccion(1 o 2): ')
    method_op = input('Elegi el metodo:\n 1 -> PCA \n 2 -> KPCA \n Eleccion(1 o 2): ')
    if action_op not in ('1', '2'):
        sys.exit('Invalid action')
    if method_op not in ('1', '2'):
        sys.exit('Invalid method')

    if action_op == '1':
        if method_op == '1':
            pca.pca(ROOTDIR, TRAIN_PCA, TEST_PCA)
        else:
            kpca.kpca(ROOTDIR, TRAIN_KPCA, TEST_KPCA)
        return

    names = faces.people(ROOTDIR)
    name_face = input('Introducir nombre de la persona.\nOpciones:\t' + '\n\t\t'.join(names) + '\nSu eleccion: ')
    number_face = input('Introducir numero de la foto[1-{}]: '.format(faces.IMAGES_PER_PERSON))
    if name_face not in names:
        sys.exit('Invalid person')
    if number_face not in [str(i) for i in range(1, faces.IMAGES_PER_PERSON + 1)]:
        sys.exit('Invalid photo number')

    if method_op == '1':
        pca.classify_face_by_pca(ROOTDIR, CLASSIFY_TRAIN_PCA, name_face, number_face)
    else:
        kpca.classify_face_by_kpca(ROOTDIR, CLASSIFY_TRAIN_KPCA, name_face, number_face)


if __name__ == '__main__':
    main()
