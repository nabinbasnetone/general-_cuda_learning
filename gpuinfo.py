from numba import cuda
import numpy as np

print(cuda.is_available())
print(cuda.gpus)

device = cuda.get_current_device()
print(device.name)
print(device.compute_capability)
print(device.id)
print(device.MAX_THREADS_PER_BLOCK)
print(" ------------")
print(device.MAX_BLOCK_DIM_X)
print(device.MAX_BLOCK_DIM_Y)
print(device.MAX_BLOCK_DIM_Z)
print(" ------------")
print(device.MAX_GRID_DIM_X)
print(device.MAX_GRID_DIM_Y)
print(device.MAX_GRID_DIM_Z)
print(" ------------")
print(device.MAX_SHARED_MEMORY_PER_BLOCK / 1024)
print(device.WARP_SIZE)
print(cuda.current_context().get_memory_info()[1] / (1024**3))
print(cuda.current_context().get_memory_info())