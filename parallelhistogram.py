from numba import cuda, float32
import numpy as np

blockpergrid = 128
threadperblock = 8
nbins = 6
global_hist = cuda.to_device(np.zeros(nbins, dtype=np.int32))

@cuda.jit
def parallel_hist(arr, global_hist):
    tile = cuda.shared.array(shape=8, dtype=np.int32)
    shared_hist = cuda.shared.array(shape=nbins, dtype=np.int32)
    x = cuda.blockDim.x * cuda.blockIdx.x + cuda.threadIdx.x
    tid = cuda.threadIdx.x
    tile[tid] = arr[x]

    
    for ele in range(tid, nbins, cuda.blockDim.x):
        shared_hist[ele] = 0
    cuda.syncthreads()

    bin_idx = int(tile[tid])
    cuda.atomic.add(shared_hist, bin_idx, 1)
    cuda.syncthreads()

    for i in range(tid, nbins, cuda.blockDim.x):
        cuda.atomic.add(global_hist, i, shared_hist[i])


arr = np.random.randint(0, 64, size=1024).astype(np.int32)
g_arr = cuda.to_device(arr)
parallel_hist[blockpergrid, threadperblock](g_arr, global_hist)
print(global_hist.copy_to_host())