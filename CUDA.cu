#include <iostream>
#include <cuda.h>
#include <chrono>

using namespace std;

#define N 100000

// CUDA Kernel
__global__ void vectorAdd(int *A, int *B, int *C) {

    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if(i < N)
        C[i] = A[i] + B[i];
}

int main() {

    int A[N], B[N], C[N], seqC[N];

    int *d_A, *d_B, *d_C;

    // Initialize vectors
    for(int i = 0; i < N; i++) {
        A[i] = i;
        B[i] = i;
    }

    // ==============================
    // Sequential Addition
    // ==============================
    auto start = chrono::high_resolution_clock::now();

    for(int i = 0; i < N; i++) {
        seqC[i] = A[i] + B[i];
    }

    auto end = chrono::high_resolution_clock::now();

    double seqTime =
    chrono::duration<double>(end - start).count();

    cout << "Sequential Time: "
         << seqTime << " seconds\n";


    // ==============================
    // CUDA Memory Allocation
    // ==============================
    cudaMalloc((void**)&d_A, N*sizeof(int));
    cudaMalloc((void**)&d_B, N*sizeof(int));
    cudaMalloc((void**)&d_C, N*sizeof(int));

    cudaMemcpy(d_A, A, N*sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B, N*sizeof(int), cudaMemcpyHostToDevice);


    // ==============================
    // Parallel CUDA Addition
    // ==============================
    start = chrono::high_resolution_clock::now();

    vectorAdd<<<(N+255)/256, 256>>>(d_A, d_B, d_C);

    cudaMemcpy(C, d_C, N*sizeof(int), cudaMemcpyDeviceToHost);

    end = chrono::high_resolution_clock::now();

    double parTime =
    chrono::duration<double>(end - start).count();

    cout << "Parallel CUDA Time: "
         << parTime << " seconds\n";


    // Sample Output
    cout << "\nSample Results:\n";

    for(int i = 0; i < 5; i++) {
        cout << A[i] << " + "
             << B[i] << " = "
             << C[i] << endl;
    }

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);

    return 0;
}