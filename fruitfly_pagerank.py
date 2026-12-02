import numpy as np
from pagerank import pagerank
from fruitfly_csr_array import generate_fruitfly_csr_array

alpha = 0.85

def main():
    csr_array, index_table = generate_fruitfly_csr_array(savefile=True)

    rows = csr_array.shape[0]
    v = np.full(rows, 1 / rows)
    epsilon = 1e-10
    eigenvector = pagerank(csr_array, v, alpha, epsilon)

    print(f'Eigenvector is {eigenvector}')
    max_ = int(eigenvector.argmax())
    neuron_id = index_table['body_id'][max_].as_py()
    print(f'Max value is neuron {max_} with id {neuron_id} and value {eigenvector[max_]}')

if __name__ == '__main__':
    main()
