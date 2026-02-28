from numba import cuda
import numpy as np
import matplotlib.pyplot as plt

@cuda.jit
def gradient_render(arr):
    x = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    y = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y
    
    if x < arr.shape[0] and y < arr.shape[1]:
        pre1 = 16801134*x*(x>>13) or 45377297*y
        pre2 = 32374267*x and 56851514*y
        pre3 = 28683692*x ^ 67849207*y*(y<<22)
        noise = pre1* pre2 * pre3 *pre3
        arr[x,y] = noise

data = np.zeros((64, 64), dtype=np.int32)
threadperblock = 8,8
blockpergrid = 8,8

g_data = cuda.to_device(data)
gradient_render[blockpergrid, threadperblock](g_data)
img = g_data.copy_to_host()
plt.imshow(img, cmap="grey")
plt.show()