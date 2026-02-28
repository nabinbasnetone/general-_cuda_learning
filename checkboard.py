from numba import cuda
import numpy as np
import matplotlib.pyplot as plt

@cuda.jit
def row(arr):
    x = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    y = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y

    if x < arr.shape[0] and y < arr.shape[1]:
        val =  y//8
        if val % 2 == 0:
            arr[x,y] = 255
        else:
            arr[x,y] = 0

@cuda.jit
def column(arr):
    x = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    y = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y

    if x < arr.shape[0] and y < arr.shape[1]:
        if x < arr.shape[0] and y < arr.shape[1]:
            val =  x//8
            if val % 2 == 0:
                arr[x,y] = 255
            else:
                arr[x,y] = 0

@cuda.jit
def mix(arr, arr1, arr2):
    x = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    y = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y

    if x < arr1.shape[0] and y < arr1.shape[1]:   
        if arr1[x,y] == arr2[x,y]:
            arr[x,y] = 255
        else:
            arr[x,y] = 0     

data = np.zeros((64, 64), dtype=np.int32)
threadperblock = 8,8
blockpergrid = 8,8

g_data_r = cuda.to_device(data)
g_data_c = cuda.to_device(data)
g_data = cuda.to_device(data)
row[blockpergrid, threadperblock](g_data_r)
column[blockpergrid, threadperblock](g_data_c)
mix[blockpergrid, threadperblock](g_data, g_data_r, g_data_c)
img = g_data.copy_to_host()
plt.imshow(img, cmap="grey")
plt.show()