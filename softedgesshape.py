from numba import cuda
import numpy as np
import matplotlib.pyplot as plt

class circle_shape:
    def __init__(self, x, y, r_max, r_min):
        self.x = x
        self.y = y
        self.r_max = r_max
        self.r_min = r_min

@cuda.jit
def circle(arr, g_x, g_y, r_max, r_min):
    x = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    y = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y

    if x < arr.shape[0] and y < arr.shape[1]:
        dx = g_x - x
        dy = g_y - y 
        dist = (dx*dx + dy*dy)**0.5
        if dist > r_max:
            arr[x,y] = 0
        elif dist > r_min:
            factor = 255/(r_max-r_min)
            arr[x,y] = factor * (r_max - dist)
        else:
            arr[x,y] = 255

@cuda.jit
def union(arr, arr1, arr2):
    x = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    y = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y

    if x < arr.shape[0] and y < arr.shape[1]:
        if arr1[x,y] > arr2[x,y]:
            arr[x,y] = arr1[x,y]
        else:
            arr[x,y] = arr2[x,y]

N = 512, 512
data = np.zeros(N, dtype = np.uint8)
shape1 = circle_shape(256,170,120,115)
shape2 = circle_shape(256,340,120,115)
shapelis = [shape1, shape2]

g_data = cuda.to_device(data)
g_data1 = cuda.to_device(data)
g_data2 = cuda.to_device(data)

threadperblock = 16,16
blockpergrid = 32, 32

circle[blockpergrid, threadperblock](g_data1, shape1.x, shape1.y, shape1.r_max, shape1.r_min)
circle[blockpergrid, threadperblock](g_data2, shape2.x, shape2.y, shape2.r_max, shape2.r_min)
union[blockpergrid, threadperblock](g_data, g_data1, g_data2)

img = g_data.copy_to_host()
plt.imshow(img, cmap="grey")
plt.show()
