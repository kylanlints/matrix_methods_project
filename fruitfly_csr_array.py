import numpy as np
import scipy.sparse as sp
from scipy.sparse import csr_array
import pyarrow as pa
import pyarrow.parquet as pq
import pyarrow.compute as pc
from pyarrow import feather, ipc

annotations_file = "./body-annotations-male-cns-v1.0-minconf-0.5.feather" 
weights_file = "./connectome-weights-male-cns-v1.0-minconf-0.5.feather" 

csr_file_name = "./connectome_neuron_csr_array.npz"
index_file_name = "./connectome_neuron_index_table.parquet"

def arrow_to_numpy(column):
    return column.combine_chunks().to_numpy(zero_copy_only=True)

def index_segment_ids(values: np.ndarray, sorted_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    indices = np.searchsorted(sorted_ids, values)
    inside = indices < sorted_ids.size
    matched = np.zeros(values.size, dtype=bool)
    matched[inside] = sorted_ids[indices[inside]] == values[inside]
    return indices.astype(np.uint32, copy=False), matched

def generate_fruitfly_csr_array(*, savefile=False) -> tuple[csr_array, pa.Table]:
    annotations_table = feather.read_table(annotations_file,
                                           columns=["bodyId", "status"],
                                           memory_map=True)
    traced = annotations_table.filter(pc.equal(annotations_table["status"], pa.scalar("Traced")))
    body_ids = np.sort(arrow_to_numpy(traced["bodyId"]).astype(np.int32, copy=False))
    index_table = pa.table({
        "neuron_index": pa.array(np.arange(body_ids.size, dtype=np.uint32)),
        "body_id": pa.array(body_ids)
    })
    num_neurons = len(body_ids)

    print('Read annotations feather file')
    print(f'Number of neurons: {num_neurons:,}')

    with ipc.open_file(weights_file) as reader:
        columns = reader.schema.names

    table = feather.read_table(weights_file, 
                               columns=columns, 
                               memory_map=True)

    pre = arrow_to_numpy(table["body_pre"])
    post = arrow_to_numpy(table["body_post"])
    weights = arrow_to_numpy(table["weight"]) 

    print('Read weights feather file')
    for name in columns:
        col = table[name]
        print(f'{name}: type: {col.type}, chunks: {col.num_chunks}, null_count: {col.null_count}')

    print(f'Number of edges: {len(pre):,}')
    del table

    row_idx, pre_match = index_segment_ids(pre, body_ids)
    col_idx, post_match = index_segment_ids(post, body_ids)
    del pre, post
    keep = pre_match & post_match

    # transpose for markov chain
    col_idx_kept = row_idx[keep]
    row_idx_kept = col_idx[keep]
    weights_kept = weights[keep]
    del keep, row_idx, col_idx, weights

    counts = np.bincount(row_idx_kept, minlength=num_neurons)
    indptr = np.empty(num_neurons + 1, dtype=np.int32)
    indptr[0] = 0
    np.cumsum(counts, dtype=np.int32, out=indptr[1:])
    del counts

    print('Indexed neurons, sorting now')

    order = np.argsort(row_idx_kept, kind="stable")
    row_idx_kept = row_idx_kept[order].astype(np.int32, copy=False)
    col_idx_kept = col_idx_kept[order].astype(np.int32, copy=False)
    weights_kept = weights_kept[order].astype(np.float64, copy=False)
    del order
    
    adj = csr_array((weights_kept, col_idx_kept, indptr),
                    shape=(num_neurons, num_neurons),
                    dtype=np.float64,
                    copy=False)

    # normalize
    adj_col_sums = adj.sum(axis=0)
    adj_col_sums[adj_col_sums == 0] = 1.0
    adj.data /= adj_col_sums[adj.indices]

    print(f'Connectome loaded:')
    print(f'Shape: {adj.shape}')
    print(f'Connections: {adj.nnz}')
    print(f'Data dtype: {adj.dtype}')
    print(f"Index dtype: {adj.indices.dtype}")
    print(f"Indptr dtype: {adj.indptr.dtype}")

    if savefile:
        sp.save_npz(csr_file_name, adj)
        pq.write_table(index_table, index_file_name)
        print(f'Saved csr_arrow file as {csr_file_name}')
        print(f'Saved index table file as {index_file_name}')

    return adj, index_table

def main():
    if input(f'Generate fruit fly files and save as {csr_file_name} and {index_file_name}? [y/n] ') == 'y':
        generate_fruitfly_csr_array(savefile=True)

if __name__ == '__main__':
    main() 
