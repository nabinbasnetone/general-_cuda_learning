from numba import cuda, float32
import numpy as np

blockpergrid = 4
threadperblock = 4

@cuda.jit
def prefixsum(arr, blocksumarr, blocksum):
    tile = cuda.shared.array(shape=8, dtype=float32)
    x = cuda.blockDim.x * cuda.blockIdx.x + cuda.threadIdx.x
    tid = cuda.threadIdx.x
    tile[tid] = arr[x]
    cuda.syncthreads()

    val = 0
    cur = tid
    while cur > 0:
        val += tile[cur - 1]
        cur -= 1
    blocksumarr[x] = val
    cuda.syncthreads()

    if tid == cuda.blockDim.x-1: 
        blocksum[cuda.blockIdx.x] = val + tile[tid]

    
arr = np.arange(16, dtype=np.float32)
blocksumarr = np.zeros_like(arr)
blocksum = np.zeros(blockpergrid, dtype=np.float32)
g_arr = cuda.to_device(arr)
g_blocksumarr = cuda.to_device(blocksumarr)
g_blocksum = cuda.to_device(blocksum)
prefixsum[blockpergrid, threadperblock](g_arr, g_blocksumarr, g_blocksum)
blocksumarr = g_blocksumarr.copy_to_host().tolist()
blocksum = g_blocksum.copy_to_host().tolist()
print(blocksum)

prefixsumval = []
sumval = 0
for ele in range(int(len(blocksumarr)/threadperblock)):
    subsum = blocksumarr[ele*threadperblock:ele*threadperblock+threadperblock]
    for i in subsum:
        prefixsumval.append(i+sumval)
    sumval += blocksum[ele]
print(arr)
print(blocksumarr)
print(prefixsumval)


