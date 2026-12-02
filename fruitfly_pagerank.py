import numpy as np
import scipy.sparse as sp
from scipy.sparse import csr_array
import pyarrow as pa
import pyarrow.parquet as pq
from pyarrow import feather, ipc

from pagerank import pagerank

alpha = 0.85

annotations_file = "./body-annotations-male-cns-v1.0-minconf-0.5.feather"

csr_file_name = "connectome_neuron_csr_array.npz"

def main():
    print(f'Loading {csr_file_name}')
    csr_loaded = sp.load_npz(csr_file_name)
    assert(isinstance(csr_loaded, csr_array))
    csr_markov = csr_loaded

    print('Running pagerank')
    rows = csr_markov.shape[0]
    v = np.full(rows, 1 / rows)
    epsilon = 1e-10
    eigenvector = pagerank(csr_markov, v, alpha, epsilon)

    print(f'Eigenvector is {eigenvector}')
    sorted_neuron = np.argsort(eigenvector, descending=True)

    with ipc.open_file(annotations_file) as reader:
        columns = reader.schema.names
        print(f'Available annotaiton columns are {columns}')

    annotations = feather.read_table(annotations_file,
                                    columns=columns,
                                    memory_map=True)
    
    num = 1000
    top_annotations = annotations.take(pa.array(sorted_neuron[:num])).to_pylist()
    print(f'Top {num} ranked neurons are:')
    for i, neuron in enumerate(sorted_neuron[:num]):
        synonyms = top_annotations[i]['synonyms']
        if synonyms is not None:
            print(f'Rank {i + 1}: neuron {neuron}, id {annotations['bodyId'][neuron].as_py()}, value {eigenvector[neuron]}')
            print(f'Synonyms are: {synonyms}')
            #print(f'Annotations are: {top_annotations[i]}')

if __name__ == '__main__':
    main()
