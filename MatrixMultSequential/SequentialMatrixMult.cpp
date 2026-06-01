#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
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

void multiplySequential(
    const std::vector<double>& A,
    const std::vector<double>& B,
    std::vector<double>& C,
    int n
)
{
    std::fill(C.begin(), C.end(), 0.0);

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            double sum = 0.0;

            for (int k = 0; k < n; ++k) {
                sum += A[i * n + k] * B[k * n + j];
            }

            C[i * n + j] = sum;
        }
    }
}

int main(int argc, char* argv[])
{
#ifdef _WIN32
    SetConsoleOutputCP(65001);
#endif

    int n = 500;

    if (argc > 1) {
        n = std::atoi(argv[1]);
    }

    if (n <= 0) {
        std::printf("Error: matrix size must be positive.\n");
        return 1;
    }

    std::vector<double> A(n * n);
    std::vector<double> B(n * n);
    std::vector<double> C(n * n);

    fillMatrices(A, B, n);

    std::printf("=== Sequential Matrix Multiplication ===\n");
    std::printf("Operation: C = A * B\n");
    std::printf("Matrix size: %d x %d\n", n, n);
    std::printf("Seed: %d\n\n", SEED);

    auto startTime = std::chrono::high_resolution_clock::now();

    multiplySequential(A, B, C, n);

    auto endTime = std::chrono::high_resolution_clock::now();

    std::chrono::duration<double> elapsed = endTime - startTime;
    double sequentialTime = elapsed.count();

    std::printf("Sequential execution time: %.7f sec\n", sequentialTime);

    return 0;
}