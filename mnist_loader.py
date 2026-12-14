'''
mnist_loader
~~~~~~~~~~~~
A library to load the MNIST image data. For details of the data
structures that are returned, see the doc strings for ``load_data``
and ``load_data_wrapper``. In practice, ``load_data_wrapper`` is the
function usually called by our neural network code.
'''

import numpy as np
import pickle
import gzip

def load_data():
    '''Return the MNIST data as a tuple containing the training data,
    the validation data, and the test data.
    The 'training_dat' is returned as a tuple with two entries.
    The first entry contains the actual training images. This is a
    numpy ndarray with 50,000 entries. Each entry is, in turn, a
    numpy ndarray with 784 values, representing the 28 * 28 = 784
    pixels in a single MNIST image.
    The second entry in the 'training_data' tuple is a numpy ndarray
    containing 50,000 entries. Those entries are just the digit
    values (0...9) for the corresponding images contained in the first
    entry of the tuple.
    The 'validation_data' and 'test_dat' are similar, except
    each contains only 10,000 images.
    This is a nice data format, but for use in neural networks it's
    helpful to modify the format of the 'training_data' a little.
    That's done in the wrapper function 'load_data_wrapper()', see
    below.
    '''

    with gzip.open('mnist_py3k.pkl.gz', 'rb') as f:
        training_data, validation_data, test_data= pickle.load(f, encoding= 'latin1')
    return training_data, validation_data, test_data


def load_data_wrapper():
    tr_d, va_d, te_d= load_data()
    
    # Training: (784x1 input vector, 10x1 one-hot label vector)
    training_inputs= [np.reshape(x, (784, 1)) for x in tr_d[0]]
    training_results= [vectorized_result(y) for y in tr_d[1]]
    training_data= list(zip(training_inputs, training_results))

    # Validation and test: (784x1 input vector, integer label)
    validation_inputs= [np.reshape(x,(784,1)) for x in va_d[0]]
    validation_data= list(zip(validation_inputs, va_d[1]))

    test_inputs= [np.reshape(x,(784,1)) for x in te_d[0]]
    test_data= list(zip(test_inputs, te_d[1]))

    return training_data, validation_data, test_data

def vectorized_result(j):
    e= np.zeros((10, 1))
    e[j]= 1.0
    return e
