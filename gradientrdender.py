from numba import cuda
import numpy as np
import matplotlib.pyplot as plt

@cuda.jit
def gradient_render(arr):
    x = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    y = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y

    if x < arr.shape[0] and y < arr.shape[1]:
        arr[x,y] = y

data = np.zeros((64, 64), dtype=np.int32)
threadperblock = 8,8
blockpergrid = 8,8

g_data = cuda.to_device(data)
gradient_render[blockpergrid, threadperblock](g_data)
img = g_data.copy_to_host()
plt.imshow(img, cmap="grey")
plt.show()

