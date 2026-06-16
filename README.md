# Parallel Matrix Multiplication

This repository contains C++ implementations of matrix multiplication using different parallel programming approaches:

* **Sequential implementation** — baseline version used to measure `T1`;
* **MPI implementation** — parallel matrix multiplication using process-based parallelism;
* **OpenMP implementation** — parallel matrix multiplication using thread-based parallelism.

The task is to multiply two square matrices:

```text
C = A * B
```

Each element of the result matrix is calculated as the scalar product of a row from matrix `A` and a column from matrix `B`.

## Project Structure

```text
ParalelMatrixMult/
├── MatrixMultSequential/   # Sequential matrix multiplication
├── ParallelMatrixMult/     # MPI-based implementation
└── OpenMPMatrixMult/       # OpenMP-based implementation
```

## Sequential Version

The sequential program performs matrix multiplication using the standard triple-loop algorithm.

Run example:

```bat
MatrixMultSequential.exe 500
```

where `500` is the matrix size `500 x 500`.

## MPI Version

The MPI version uses horizontal row-block decomposition. Matrix `A` is divided between MPI processes by rows, while matrix `B` is broadcast to all processes. Each process computes its own block of rows of matrix `C`.

Main MPI functions used:

```text
MPI_Init
MPI_Comm_rank
MPI_Comm_size
MPI_Bcast
MPI_Scatterv
MPI_Gatherv
MPI_Gather
MPI_Reduce
MPI_Finalize
```

Run example:

```bat
mpiexec -n 4 ParallelMatrixMult.exe 500
```

where `4` is the number of MPI processes.

## OpenMP Version

The OpenMP version uses shared-memory parallelism. The outer loop over matrix rows is parallelized with OpenMP, and rows of the result matrix are distributed between threads.

Main OpenMP constructs used:

```text
#pragma omp parallel
#pragma omp for schedule(static)
omp_get_wtime
omp_set_num_threads
```

Run example:

```bat
OpenMPMatrixMult.exe 500 4
```

where `500` is the matrix size and `4` is the number of threads.

## Experimental Parameters

The experiments were performed for the following matrix sizes:

```text
N = 100, 200, 400, 600, 800, 1000
```

For parallel versions, the following configurations were tested:

```text
MPI processes: 2, 4, 8
OpenMP threads: 2, 4, 8
```

The following metrics were calculated:

```text
Speedup:     S(p) = T1 / Tp
Efficiency: E(p) = S(p) / p * 100%
```

where `T1` is the sequential execution time and `Tp` is the parallel execution time.

## Technologies

* C++
* Visual Studio
* Microsoft MPI
* OpenMP

## Notes

All versions use the same fixed random seed for matrix generation. This ensures reproducible input data for performance comparison.
