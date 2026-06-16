#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif

static const int SEED = 7;
static const int PRINT_LIMIT = 25;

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

void multiplyReference(
    const std::vector<double>& A,
    const std::vector<double>& B,
    std::vector<double>& C,
    int n
)
{
    std::fill(C.begin(), C.end(), 0.0);

    for (int i = 0; i < n; ++i) {
        for (int k = 0; k < n; ++k) {
            double a = A[i * n + k];

            for (int j = 0; j < n; ++j) {
                C[i * n + j] += a * B[k * n + j];
            }
        }
    }
}

bool compareMatrices(
    const std::vector<double>& actual,
    const std::vector<double>& expected,
    double& maxDifference,
    double eps = 1e-9
)
{
    if (actual.size() != expected.size()) {
        maxDifference = -1.0;
        return false;
    }

    maxDifference = 0.0;

    for (size_t i = 0; i < actual.size(); ++i) {
        double diff = std::abs(actual[i] - expected[i]);

        if (diff > maxDifference) {
            maxDifference = diff;
        }

        if (diff > eps) {
            return false;
        }
    }

    return true;
}

void printMatrix(const char* title, const std::vector<double>& M, int n)
{
    std::printf("\n%s:\n", title);

    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            std::printf("%10.2f ", M[i * n + j]);
        }

        std::printf("\n");
    }
}

void appendTestResult(
    const char* method,
    int n,
    int workers,
    bool passed,
    double maxDifference
)
{
    std::ofstream file("test_results.txt", std::ios::app);

    file << method
        << "; N=" << n
        << "; workers=" << workers
        << "; maxDifference=" << maxDifference
        << "; result=" << (passed ? "PASSED" : "FAILED")
        << "\n";
}

int main(int argc, char* argv[])
{
#ifdef _WIN32
    SetConsoleOutputCP(65001);
#endif

    bool checkMode = (argc > 1 && std::strcmp(argv[1], "--check") == 0);

    int n = 500;

    if (checkMode) {
        if (argc > 2) {
            n = std::atoi(argv[2]);
        }
    }
    else {
        if (argc > 1) {
            n = std::atoi(argv[1]);
        }
    }

    if (n <= 0) {
        std::printf("Error: matrix size must be positive.\n");
        return 1;
    }

    std::vector<double> A(n * n);
    std::vector<double> B(n * n);
    std::vector<double> C(n * n);
    std::vector<double> expected(n * n);

    fillMatrices(A, B, n);

    if (checkMode) {
        multiplySequential(A, B, C, n);
        multiplyReference(A, B, expected, n);

        double maxDifference = 0.0;
        bool passed = compareMatrices(C, expected, maxDifference);

        std::printf("=== Sequential Matrix Multiplication Correctness Check ===\n");
        std::printf("Matrix size: %d x %d\n", n, n);
        std::printf("Max element-wise difference: %.12f\n", maxDifference);
        std::printf("Correctness test: %s\n", passed ? "PASSED" : "FAILED");
        std::printf("Result written to test_results.txt\n");

        if (n <= PRINT_LIMIT) {
            printMatrix("Matrix A", A, n);
            printMatrix("Matrix B", B, n);
            printMatrix("Sequential result C", C, n);
            printMatrix("Reference result", expected, n);
        }

        appendTestResult("Sequential", n, 1, passed, maxDifference);

        return passed ? 0 : 1;
    }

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