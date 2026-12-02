import numpy as np
import scipy.sparse as sp
from scipy.sparse import csr_array
import pyarrow.parquet as pq

from pagerank import pagerank

alpha = 0.85

csr_file_name = "connectome_neuron_csr_array.npz"
index_file_name = "connectome_neuron_index_table.parquet"

def main():
    print(f'Loading {csr_file_name}')
    csr_loaded = sp.load_npz(csr_file_name)
    assert(isinstance(csr_loaded, csr_array))
    csr_markov = csr_loaded

    print(f'Loading {index_file_name}')
    index_table = pq.read_table(index_file_name, columns=["neuron_index", "body_id"])

    rows = csr_markov.shape[0]
    v = np.full(rows, 1 / rows)
    epsilon = 1e-10
    eigenvector = pagerank(csr_markov, v, alpha, epsilon)

    print(f'Eigenvector is {eigenvector}')
    max_ = int(eigenvector.argmax())
    neuron_id = index_table['body_id'][max_].as_py()
    print(f'Max value is neuron {max_} with id {neuron_id} and value {eigenvector[max_]}')

if __name__ == '__main__':
    main()
