from numba import cuda
import numpy as np
import matplotlib.pyplot as plt

@cuda.jit
def gradient_render(arr):
    x = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    y = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y
    z = cuda.blockIdx.z * cuda.blockDim.z + cuda.threadIdx.z

    if x < arr.shape[0] and y < arr.shape[1] and z < arr.shape[2]:
        if z == 2:
            arr[x,y,z] = y
        if z == 1:
            if y < (arr.shape[1]/2):
                arr[x,y,z] = 2.5 * y
            else:
                arr[x,y,z] = 2.5 * (arr.shape[1] - y)
        if z == 0:
            arr[x,y,z] = arr.shape[1] - y

data = np.zeros((100, 100, 3), dtype=np.int32)
threadperblock = 10,10,3
blockpergrid = 10,10,3

g_data = cuda.to_device(data)
gradient_render[blockpergrid, threadperblock](g_data)
img = g_data.copy_to_host()
plt.imshow(img)
plt.show()
