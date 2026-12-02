import numpy as np
import scipy.sparse as sp
from scipy.sparse import csr_array
import pyarrow as pa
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
    index_table: pa.Table = pq.read_table(index_file_name, columns=["neuron_index", "body_id"])

    print('Running pagerank')
    rows = csr_markov.shape[0]
    v = np.full(rows, 1 / rows)
    epsilon = 1e-10
    eigenvector = pagerank(csr_markov, v, alpha, epsilon)

    print(f'Eigenvector is {eigenvector}')
    sorted_neuron = np.argsort(eigenvector, descending=True)
    
    num = 1500
    print(f'Top {num} ranked neurons are:')
    for i, neuron in enumerate(sorted_neuron[:num]):
        print(f'Rank {i + 1}: neuron {neuron}, id {index_table['body_id'][neuron].as_py()}, value {eigenvector[neuron]}')

if __name__ == '__main__':
    main()
