from numba import cuda
import numpy as np
import matplotlib.pyplot as plt

@cuda.jit
def circle(arr, g_x, g_y):
    x = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    y = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y

    if x < arr.shape[0] and y < arr.shape[1]:
        dx = g_x - x
        dy = g_y - y 
        dist = (dx*dx + dy*dy)**0.5
        if (dist < 120) and (dist > 118):
            arr[x,y] = 0
        else:
            arr[x,y] = 255

N = 256,256
data = np.zeros(N, dtype = np.uint8)
centx = 128
centy = 128
g_data = cuda.to_device(data)

threadperblock = 16,16
blockpergrid = 16,16

circle[blockpergrid, threadperblock](g_data, centx, centy)
img = g_data.copy_to_host()
plt.imshow(img, cmap="grey")
plt.show()
