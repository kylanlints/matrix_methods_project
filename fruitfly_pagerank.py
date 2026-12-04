import numpy as np
import scipy.sparse as sp
from scipy.sparse import csr, csr_array
import pyarrow as pa
import pyarrow.parquet as pq
from pyarrow import feather, ipc

from fruitfly_csr_array import csr_excitatory_file_name
from pagerank import pagerank

alpha = 0.85

annotations_file = "./body-annotations-male-cns-v1.0-minconf-0.5.feather"

csr_excitatory_file_name = "connectome_neuron_csr_array_exc.npz"
csr_inhibitory_file_name = "connectome_neuron_csr_array_inh.npz"

def main():
    selection = input('Excitatory or inhibitory? [e/i] ')
    csr_file_name = str()
    if selection == 'e':
        csr_file_name = csr_excitatory_file_name
    elif selection == 'i':
        csr_file_name = csr_inhibitory_file_name
    else:
        return

    print(f'Loading {csr_file_name}')
    csr_loaded = sp.load_npz(csr_file_name)
    assert(isinstance(csr_loaded, csr_array))
    csr_markov = csr_loaded

    print('Running pagerank')
    rows = csr_markov.shape[0]
    v = np.full(rows, 1 / rows)
    epsilon = 1e-16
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
