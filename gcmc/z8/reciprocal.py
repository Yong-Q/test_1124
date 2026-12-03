"""Evaluate low-wave Fourier amplitudes on the GCMC reciprocal grid."""

import numpy as np
from numba import njit


@njit(cache=True)
def amplitudes(xyz, species, vectors, box):
    result = np.zeros((2, len(vectors)), dtype=np.complex128)
    factors = np.empty((3, 9), dtype=np.complex128)
    for i in range(len(xyz)):
        for axis in range(3):
            phase = 2*np.pi*xyz[i, axis]/box[axis]
            step = complex(np.cos(phase), np.sin(phase))
            factors[axis, 4] = 1.
            for p in range(1, 5):
                value = factors[axis, 3+p]*step
                factors[axis, 4+p] = value
                factors[axis, 4-p] = value.conjugate()
        a = species[i]
        for j in range(len(vectors)):
            u,v,w = vectors[j]
            result[a,j] += factors[0,u+4]*factors[1,v+4]*factors[2,w+4]
    return result
