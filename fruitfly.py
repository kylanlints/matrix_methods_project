import numpy as np
from scipy.sparse import csr_array
import pyarrow.feather as feather 
import pyarrow.ipc as ipc

weights_file = "./connectome-weights-male-cns-v1.0-minconf-0.5.feather" 

def arrow_to_numpy(table, name):
    column = table[name]

    if column.num_chunks == 1:
        return column.chunk(0).to_numpy(zero_copy_only=True)

    return column.combine_chunks().to_numpy(zero_copy_only=True)

def main():
    with ipc.open_file(weights_file) as reader:
        columns = reader.schema.names

    table = feather.read_table(weights_file, columns=columns, memory_map=True)

    pre = arrow_to_numpy(table, columns[0])
    post = arrow_to_numpy(table, columns[1])
    weights = arrow_to_numpy(table, columns[2]) 
    del table
    print('here')

    nnz = len(weights)

    neuron_ids = np.union1d(np.unique(pre), np.unique(post))
    row_idx = np.searchsorted(neuron_ids, pre).astype(np.int32, copy=False)
    col_idx = np.searchsorted(neuron_ids, post).astype(np.int32, copy=False)
    num_neurons = len(neuron_ids)

    print(np.all(row_idx[1:] >= row_idx[:-1]))

    # adj = csr_array((weights, (row_idx, col_idx)), 
    #                 shape=(num_neurons, num_neurons), 
    #                 dtype=np.float32)
    # print(f"Nodes: {adj.shape[0]:,}, Directed Edges: {adj.nnz:,}")

if __name__ == '__main__':
    main()
