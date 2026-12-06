import numpy as np
import scipy.sparse as sp
from scipy.sparse import csr_array
import pyarrow as pa
from pyarrow import feather, ipc
from collections import Counter
import matplotlib.pyplot as plt

from fruitfly_csr_array import csr_excitatory_file_name
from pagerank import pagerank

alpha = 0.85

annotations_file = "./body-annotations-male-cns-v1.0-minconf-0.5.feather"
neurotransmitters_file = "./body-neurotransmitters-male-cns-v1.0.feather"

csr_excitatory_file_name = "connectome_neuron_csr_array_exc.npz"
csr_inhibitory_file_name = "connectome_neuron_csr_array_inh.npz"

test_neurons = ['DNp01(GF)_L', 'DNp01(GF)_R', 'MeVPMe2_L', 'MeVPMe2_R', 'DNp06_L', 'DNp06_R', 'DNp02_L', 'DNp02_R']

total_dn_neurons_in_graph = 1315

def main():
    selection = input('Forward or reverse? [f/r] ')
    num = int(input('Number of neurons to display: '))
    should_print = input('Print rankings for neurons with synoynms? [y/n] ') == 'y'

    csr_file_name = str()
    if selection == 'f':
        csr_file_name = csr_excitatory_file_name
    elif selection == 'r':
        csr_file_name = csr_inhibitory_file_name
    else:
        return

    print(f'Loading {csr_file_name}')
    csr_loaded = sp.load_npz(csr_file_name)
    assert(isinstance(csr_loaded, csr_array))
    csr_markov = csr_loaded
    csr_markov_col_counts = csr_markov.count_nonzero(axis=0)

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

    with ipc.open_file(neurotransmitters_file) as reader:
        transmitter_columns = reader.schema.names
        print(f'Available neurotransmitter columns are {transmitter_columns}')

    annotations = feather.read_table(annotations_file,
                                     columns=['bodyId', 'synonyms', 'instance'],
                                     memory_map=True)
    nt = feather.read_table(neurotransmitters_file,
                            columns=transmitter_columns,
                            memory_map=True)

    top_annotations = annotations.take(pa.array(sorted_neuron[:num], type=pa.int32()))
    top_annotations = top_annotations.append_column('__left_idx', pa.array(np.arange(len(top_annotations))))
    top_annotations = top_annotations.join(nt, keys='bodyId', right_keys='body', join_type='left outer')
    top_annotations = top_annotations.sort_by('__left_idx').to_pylist()
    nt_types = []
    test_neuron_ranks = np.zeros(len(test_neurons))
    num_dn_neurons = 0
    dn_neuron_percentages = np.zeros(num)
    print(f'Top {num} ranked neurons are:')
    for i, neuron in enumerate(sorted_neuron[:num]):
        rank = i + 1
        
        nt_type = top_annotations[i]['consensus_nt']
        if nt_type is not None and nt_type != 'unclear':
            nt_types.append(nt_type)

        instance = top_annotations[i]['instance']
        if instance is not None and 'DN' in instance:
            num_dn_neurons += 1
        dn_neuron_percentages[i] = num_dn_neurons / rank

        try:
            j = test_neurons.index(instance)
            if test_neuron_ranks[j] == 0:
                test_neuron_ranks[j] = rank
        except ValueError:
            pass

        synonyms = top_annotations[i]['synonyms']
        if should_print and synonyms is not None:
            print(f'Rank {rank}: neuron {neuron}, id {annotations['bodyId'][neuron].as_py()}, value {eigenvector[neuron]}')
            print(f'Synonyms are: {synonyms}, instance is {top_annotations[i]['instance']}, \n'
                  f'neurotransmitter is {top_annotations[i]['consensus_nt']}, '
                  f'total connected synapses: {csr_markov_col_counts[neuron]}')

    print(f'Num DN neurons: {num_dn_neurons}, total: {total_dn_neurons_in_graph}, '
          f'relative to expected: {num_dn_neurons / (total_dn_neurons_in_graph * num / rows)}')

    nt_counts = Counter(nt_types)
    labels, freq = zip(*nt_counts.most_common())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    # neurotransmitters
    bars = ax1.bar(labels, freq)
    ax1.bar_label(bars)
    ax1.set_xlabel('Neurotransmitter Type', fontsize=14)
    ax1.set_ylabel('Neuron Count', fontsize=14)
    ax1.set_title(f'Frequency of Neurotransmitter Types For ' + 
                  ('Forward Markov Chain' if selection == 'f' else 'Reverse Markov Chain'),
                  fontsize=15)

    # test neurons
    ax2.scatter(test_neurons, test_neuron_ranks)
    ax2.set_yscale('log')
    ax2.set_xlabel('Neuron Instance', fontsize=14)
    ax2.set_ylabel('PageRank Rank', fontsize=14)
    ax2.set_title(f'Rankings of Specific Test Neurons', fontsize=16)

    plt.tight_layout()
    plt.show()

    fig, ax = plt.subplots()
    ax.plot(range(10, num), dn_neuron_percentages[10:])
    ax.set_xlabel('Rank')
    ax.set_ylabel('Percentage of DN neurons Above Rank')
    ax.set_title('Percentage of DN neurons Above Each Rank ' +
                 ('(Forward Markov Chain)' if selection == 'f' else "(Reverse Markov Chain)"))

    plt.show()

if __name__ == '__main__':
    main()
