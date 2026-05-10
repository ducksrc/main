#include <iostream>
#include <cuda.h>
#include <chrono>

using namespace std;

#define N 3
#define SIZE 100000

// =====================================
// CUDA Kernel for Vector Addition
// =====================================
__global__ void vectorAdd(int *A, int *B, int *C) {

    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if(i < SIZE)
        C[i] = A[i] + B[i];
}


// =====================================
// CUDA Kernel for Matrix Multiplication
// =====================================
__global__ void matrixMul(int A[N][N], int B[N][N], int C[N][N]) {

    int row = threadIdx.y;
    int col = threadIdx.x;

    int sum = 0;

    for(int k = 0; k < N; k++) {
        sum += A[row][k] * B[k][col];
    }

    C[row][col] = sum;
}


int main() {

    // =====================================
    // VECTOR ADDITION
    // =====================================

    int A[SIZE], B[SIZE], C[SIZE], seqC[SIZE];

    int *d_A, *d_B, *d_C;

    for(int i = 0; i < SIZE; i++) {
        A[i] = i;
        B[i] = i;
    }

    // Sequential Vector Addition
    auto start = chrono::high_resolution_clock::now();

    for(int i = 0; i < SIZE; i++) {
        seqC[i] = A[i] + B[i];
    }

    auto end = chrono::high_resolution_clock::now();

    double seqTime =
    chrono::duration<double>(end - start).count();

    cout << "Sequential Vector Addition Time: "
         << seqTime << " seconds\n";


    // CUDA Memory Allocation
    cudaMalloc((void**)&d_A, SIZE*sizeof(int));
    cudaMalloc((void**)&d_B, SIZE*sizeof(int));
    cudaMalloc((void**)&d_C, SIZE*sizeof(int));

    cudaMemcpy(d_A, A, SIZE*sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_B, B, SIZE*sizeof(int), cudaMemcpyHostToDevice);

    // Parallel Vector Addition
    start = chrono::high_resolution_clock::now();

    vectorAdd<<<(SIZE+255)/256, 256>>>(d_A, d_B, d_C);

    cudaMemcpy(C, d_C, SIZE*sizeof(int), cudaMemcpyDeviceToHost);

    end = chrono::high_resolution_clock::now();

    double parTime =
    chrono::duration<double>(end - start).count();

    cout << "Parallel Vector Addition Time: "
         << parTime << " seconds\n";

    cout << "\nSample Vector Output:\n";

    for(int i = 0; i < 5; i++) {
        cout << A[i] << " + "
             << B[i] << " = "
             << C[i] << endl;
    }

    cudaFree(d_A);
    cudaFree(d_B);
    cudaFree(d_C);


    // =====================================
    // MATRIX MULTIPLICATION
    // =====================================

    int M1[N][N] = {
        {1,2,3},
        {4,5,6},
        {7,8,9}
    };

    int M2[N][N] = {
        {1,1,1},
        {1,1,1},
        {1,1,1}
    };

    int M3[N][N], seqM[N][N];

    int (*d_M1)[N], (*d_M2)[N], (*d_M3)[N];

    // Sequential Matrix Multiplication
    start = chrono::high_resolution_clock::now();

    for(int i = 0; i < N; i++) {

        for(int j = 0; j < N; j++) {

            seqM[i][j] = 0;

            for(int k = 0; k < N; k++) {
                seqM[i][j] += M1[i][k] * M2[k][j];
            }
        }
    }

    end = chrono::high_resolution_clock::now();

    seqTime =
    chrono::duration<double>(end - start).count();

    cout << "\nSequential Matrix Multiplication Time: "
         << seqTime << " seconds\n";


    // CUDA Memory Allocation
    cudaMalloc((void**)&d_M1, sizeof(M1));
    cudaMalloc((void**)&d_M2, sizeof(M2));
    cudaMalloc((void**)&d_M3, sizeof(M3));

    cudaMemcpy(d_M1, M1, sizeof(M1), cudaMemcpyHostToDevice);
    cudaMemcpy(d_M2, M2, sizeof(M2), cudaMemcpyHostToDevice);

    // Parallel Matrix Multiplication
    dim3 threads(N, N);

    start = chrono::high_resolution_clock::now();

    matrixMul<<<1, threads>>>(d_M1, d_M2, d_M3);

    cudaMemcpy(M3, d_M3, sizeof(M3), cudaMemcpyDeviceToHost);

    end = chrono::high_resolution_clock::now();

    parTime =
    chrono::duration<double>(end - start).count();

    cout << "Parallel Matrix Multiplication Time: "
         << parTime << " seconds\n";


    // Print Matrix Result
    cout << "\nMatrix Multiplication Result:\n";

    for(int i = 0; i < N; i++) {

        for(int j = 0; j < N; j++) {
            cout << M3[i][j] << " ";
        }

        cout << endl;
    }

    cudaFree(d_M1);
    cudaFree(d_M2);
    cudaFree(d_M3);

    return 0;
}
