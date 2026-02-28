from numba import cuda, float32
import numpy as np
from matplotlib import pyplot as plt
from matplotlib import image as mpimg

@cuda.jit
def conv(arr, out, h, w):
    tile = cuda.shared.array(shape=(18, 18), dtype= float32)
    x = cuda.blockIdx.x * cuda.blockDim.x + cuda.threadIdx.x
    y = cuda.blockIdx.y * cuda.blockDim.y + cuda.threadIdx.y

    lx = cuda.threadIdx.x
    ly = cuda.threadIdx.y

    sx = lx + 1
    sy = ly + 1


    if y < w and x < h:
        tile[sx, sy] = arr[x, y]

    if lx == 0: #for top
        if x > 0:
            tile[0, sy] = arr[x - 1, y]
        else:
            tile[0, sy] = 0.0
    
    if ly == 0: #for left
        if y > 0:
            tile[sx, 0] = arr[x, y - 1]
        else:
            tile[sx, 0] = 0.0

    if lx == cuda.blockDim.x - 1: #for bottom
        if x < h - 1:
            tile[sx + 1, sy] = arr[x + 1, y]
        else:
            tile[sx + 1, sy] = 0.0

    if ly == cuda.blockDim.y - 1: #for right
        if y < w - 1:
            tile[sx, sy + 1] = arr[x, y + 1]
        else:
            tile[sx, sy + 1] = 0.0

    if lx == 0 and ly == 0: #for top left cornor
        if x > 0 and y > 0:
            tile[0, 0] = arr[x - 1, y - 1]
        else:
            tile[0, 0] = 0.0
    
    if lx == 0 and ly == cuda.blockDim.y - 1: #for top right
        if y < w - 1 and x > 0:
            tile[sx - 1, sy + 1] = arr[x - 1, y + 1]
        else:
            tile[sx - 1, sy + 1] = 0.0

    if lx == cuda.blockDim.x - 1 and ly == 0: #for bottom left
        if x < h - 1 and y > 0:
            tile[sx + 1, sy - 1] = arr[x + 1, y - 1]
        else:
            tile[sx + 1, sy - 1] = 0.0

    if lx == cuda.blockDim.x - 1 and ly == cuda.blockDim.y - 1: #for bottom right
        if x < h - 1 and y < w - 1:
            tile[sx + 1, sy + 1] = arr[x + 1, y + 1]
        else:
            tile[sx + 1, sy + 1] = 0.0
    
    cuda.syncthreads()

    if x < h and y < w:
        s = (
        -2 * tile[sx - 1, sy - 1] +  -1 * tile[sx, sy - 1] +  0 * tile[sx + 1, sy - 1] +
        -1 * tile[sx - 1, sy]       + 1 * tile[sx , sy]    +  1 * tile[sx + 1, sy]     +
        0 * tile[sx - 1, sy + 1]  + 1 * tile[sx, sy + 1] +  2 * tile[sx + 1, sy + 1]
        )
        if s < 0: s = 0
        elif s > 255: s= 255
        out[x, y] = s 
    

blockpergrid = 81, 75
threadperblock = 16, 16

img_arr = mpimg.imread("test_img.jpg")
out = np.zeros_like(img_arr)
h, w, _ = img_arr.shape

g_img = cuda.to_device(img_arr)
g_out = cuda.to_device(out)

conv[blockpergrid, threadperblock](g_img[:,:,0], g_out[:,:,0], h, w)
conv[blockpergrid, threadperblock](g_img[:,:,1], g_out[:,:,1], h, w)
conv[blockpergrid, threadperblock](g_img[:,:,2], g_out[:,:,2], h, w)

result = g_out.copy_to_host()

plt.subplot(1,2,1)
plt.imshow(img_arr)
plt.subplot(1,2,2)
plt.imshow(result)
plt.show()
 


