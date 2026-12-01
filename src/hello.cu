
#include <iostream>
#include <cuda_runtime.h>

__global__ void helloGPU()
{
    printf("Hello from CUDA GPU! Thread ID: %d\n", threadIdx.x);
}

int main()
{
    helloGPU<<<1, 5>>>();

    cudaDeviceSynchronize();

    std::cout << "CUDA program completed!" << std::endl;

    return 0;
}
