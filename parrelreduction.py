from numba import cuda, float32
import numpy as np

blockpergrid = 8
threadperblock = 8
global_sum = cuda.to_device(np.zeros(1, dtype=np.float32))

@cuda.jit
def parallel_red(arr, global_sum):
    tile = cuda.shared.array(shape=8, dtype=float32)
    x = cuda.blockDim.x * cuda.blockIdx.x + cuda.threadIdx.x
    tid = cuda.threadIdx.x
    tile[tid] = arr[x]
    cuda.syncthreads()

    stride = 1
    while stride < cuda.blockDim.x:
        if tid % (2*stride) == 0 and tid + stride < cuda.blockDim.x:
            tile[tid] += tile[tid + stride]
        cuda.syncthreads()
        stride = 2*stride

    
    if tid == 0:
        cuda.atomic.add(global_sum, 0, tile[0])

arr = np.arange(64, dtype=np.float32)
g_arr = cuda.to_device(arr)
parallel_red[blockpergrid, threadperblock](g_arr, global_sum)
print(global_sum.copy_to_host())