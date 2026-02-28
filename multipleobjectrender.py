from numba import cuda
import numpy as np
import matplotlib.pyplot as plt

class circleobj:
    def __init__(self, x, y, r_max, r_min):
        self.x = x
        self.y = y
        self.r_max = r_max
        self.r_min = r_min

@cuda.jit
def circle(arr, c_x,c_y, r_max, r_min):
    x = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    y = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y

    if x < arr.shape[0] and y < arr.shape[1]:
        dx = c_x - x
        dy = c_y - y 
        dist = (dx*dx + dy*dy)**0.5
        if (dist < r_max) and (dist > r_min):
            arr[x,y] = 255

N = 1024,1024
data = np.zeros(N, dtype = np.uint8)
obj1 = circleobj(128,128,120,118)
obj2 = circleobj(344,867, 120,118)
obj3 = circleobj(844,267, 120,118)
obj4 = circleobj(544,467, 120,118)
obj5 = circleobj(744,667, 120,118)
listofobj = [obj1, obj2, obj3, obj4, obj5]
g_data = cuda.to_device(data)

threadperblock = 32,32
blockpergrid = 32,32

for ele in listofobj:
    circle[blockpergrid, threadperblock](g_data, ele.x, ele.y, ele.r_max, ele.r_min)

img = g_data.copy_to_host()
plt.imshow(img, cmap="grey")
plt.show()