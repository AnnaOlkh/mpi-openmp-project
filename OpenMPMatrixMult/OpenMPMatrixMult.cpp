#ifdef _WIN32
#define NOMINMAX
#endif

#include <omp.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

static const int SEED = 7;

void fillMatrices(std::vector<double>& A, std::vector<double>& B, int n)
{
    srand(SEED);

    for (int i = 0; i < n * n; ++i) {
        A[i] = static_cast<double>(rand() % 10);
        B[i] = static_cast<double>(rand() % 10);
    }
}

void multiplyOpenMP(
    const std::vector<double>& A,
    const std::vector<double>& B,
    std::vector<double>& C,
    int n,
    int threadCount,
    std::vector<int>& rowsPerThread,
    std::vector<double>& threadTimes
)
{
    std::fill(C.begin(), C.end(), 0.0);

    rowsPerThread.assign(threadCount, 0);
    threadTimes.assign(threadCount, 0.0);

    omp_set_num_threads(threadCount);

#pragma omp parallel
    {
        int tid = omp_get_thread_num();

        double localStart = omp_get_wtime();

#pragma omp for schedule(static)
        for (int i = 0; i < n; ++i) {
            rowsPerThread[tid]++;

            for (int j = 0; j < n; ++j) {
                double sum = 0.0;

                for (int k = 0; k < n; ++k) {
                    sum += A[i * n + k] * B[k * n + j];
                }

                C[i * n + j] = sum;
            }
        }

        double localEnd = omp_get_wtime();
        threadTimes[tid] = localEnd - localStart;
    }
}

int main(int argc, char* argv[])
{
#ifdef _WIN32
    SetConsoleOutputCP(65001);
#endif

    int n = 500;
    int threadCount = 4;

    if (argc > 1) {
        n = std::atoi(argv[1]);
    }

    if (argc > 2) {
        threadCount = std::atoi(argv[2]);
    }

    if (n <= 0) {
        std::printf("Error: matrix size must be positive.\n");
        return 1;
    }

    if (threadCount <= 0) {
        std::printf("Error: thread count must be positive.\n");
        return 1;
    }

    std::vector<double> A(n * n);
    std::vector<double> B(n * n);
    std::vector<double> C(n * n);

    fillMatrices(A, B, n);

    std::vector<int> rowsPerThread;
    std::vector<double> threadTimes;

    std::printf("=== Parallel Matrix Multiplication with OpenMP ===\n");
    std::printf("Operation: C = A * B\n");
    std::printf("Matrix size: %d x %d\n", n, n);
    std::printf("Number of threads: %d\n", threadCount);

    double startTime = omp_get_wtime();

    multiplyOpenMP(
        A,
        B,
        C,
        n,
        threadCount,
        rowsPerThread,
        threadTimes
    );

    double endTime = omp_get_wtime();
    double openmpTime = endTime - startTime;

    std::printf("Thread details:\n");

    for (int i = 0; i < threadCount; ++i) {
        std::printf(
            "  Thread %d: rows = %d, block elements = %d, local time = %.7f sec\n",
            i,
            rowsPerThread[i],
            rowsPerThread[i] * n,
            threadTimes[i]
        );
    }

    std::printf("\nOpenMP execution time: %.7f sec\n", openmpTime);

    return 0;
}