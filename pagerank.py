import numpy as np
import numpy.typing as npt
from scipy.sparse import csr_array

vecf64 = npt.NDArray[np.float64]

def mult_G(P: csr_array, v: vecf64, alpha: float, x: vecf64) -> vecf64:
    y = alpha * (P @ x)
    return y + (1 - y.sum()) * v

def pagerank(P: csr_array, v: vecf64, alpha: float, tolerance: float) -> vecf64:
    shape = P.shape
    v = np.full(shape[0], 1 / shape[0])
    x = v.copy()
    
    while True:
        new_x = mult_G(P, v, alpha, x)
        
        # To ensure linear convergence under L1 norm
        # \|Gx_{k} - Gx_{k-1}\| \leq \alpha \|x_{k} - x_{k-1}\|
        if (np.linalg.norm(new_x - x, ord=1) <= tolerance):
            return new_x

        x = new_x

def main():
    P = csr_array([[0.25, 0, 0.66],
                   [0.25, 0, 0],
                   [0.5, 0, 0.34]], dtype=np.float64)
    alpha = 0.8
    epsilon = 10e-9
    v = np.full(P.shape[0], 1 / P.shape[0])
    x = pagerank(P, v, alpha, epsilon)
    print(f'eigenvector = {x}')
    print(f'Gx = {mult_G(P, v, alpha, x)}')

if __name__ == '__main__':
    main()
