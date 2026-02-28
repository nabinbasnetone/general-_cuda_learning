from numba import cuda, float32
import numpy as np

tile_size = 2

@cuda.jit
def matrixmul(arr1, arr2, out):
    tile1 = cuda.shared.array(shape=(tile_size, tile_size), dtype=float32)
    tile2 = cuda.shared.array(shape=(tile_size, tile_size), dtype=float32)

    x = cuda.blockDim.x * cuda.blockIdx.x + cuda.threadIdx.x
    y = cuda.blockDim.y * cuda.blockIdx.y + cuda.threadIdx.y

    tidx = cuda.threadIdx.x
    tidy = cuda.threadIdx.y

    temp = 0
    for i in range((arr1.shape[1]+tile_size -1)//tile_size):   
        if x < arr1.shape[0] and (tile_size * i + tidy) < arr1.shape[1]:
            tile1[tidx, tidy] = arr1[x, tile_size * i + tidy]
        else:
            tile1[tidx, tidy] = 0.0
        if (tile_size * i + tidx) < arr2.shape[0] and y < arr2.shape[1]:
            tile2[tidx, tidy] = arr2[tile_size * i + tidx, y]
        else:
            tile2[tidx, tidy] = 0.0

        cuda.syncthreads()

        intval = 0.0
        for k in range(tile_size):
            intval += tile1[tidx,k] * tile2[k,tidy]
        temp += intval
        cuda.syncthreads()
        
    if x < out.shape[0] and y < out.shape[1]:
        out[x,y] = temp

mat1 = np.arange(81).reshape(9,9)
mat2 = np.arange(81).reshape(9,9)
out = np.zeros((mat1.shape[0], mat2.shape[1]), dtype=np.float32)

g_mat1 = cuda.to_device(mat1)
g_mat2 = cuda.to_device(mat2)
g_out = cuda.to_device(out)

blocks = (
    (mat1.shape[0] + tile_size - 1) // tile_size,
    (mat2.shape[1] + tile_size - 1) // tile_size
)
threads = 2,2
matrixmul[blocks, threads](g_mat1, g_mat2, g_out)
print(g_out.copy_to_host())

