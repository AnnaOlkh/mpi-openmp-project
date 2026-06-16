#ifdef _WIN32
#define NOMINMAX
#endif

#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

static const int ROOT = 0;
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

void buildCountsAndDisplacements(
    int n,
    int procCount,
    std::vector<int>& rowsPerProcess,
    std::vector<int>& sendCounts,
    std::vector<int>& displacements
)
{
    rowsPerProcess.resize(procCount);
    sendCounts.resize(procCount);
    displacements.resize(procCount);

    int baseRows = n / procCount;
    int extraRows = n % procCount;

    int offset = 0;

    for (int i = 0; i < procCount; ++i) {
        rowsPerProcess[i] = baseRows + (i < extraRows ? 1 : 0);
        sendCounts[i] = rowsPerProcess[i] * n;
        displacements[i] = offset;
        offset += sendCounts[i];
    }
}

void multiplyBlock(
    const std::vector<double>& localA,
    const std::vector<double>& B,
    std::vector<double>& localC,
    int localRows,
    int n
)
{
    std::fill(localC.begin(), localC.end(), 0.0);

    for (int i = 0; i < localRows; ++i) {
        for (int j = 0; j < n; ++j) {
            double sum = 0.0;

            for (int k = 0; k < n; ++k) {
                sum += localA[i * n + k] * B[k * n + j];
            }

            localC[i * n + j] = sum;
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
    MPI_Init(&argc, &argv);

#ifdef _WIN32
    SetConsoleOutputCP(65001);
#endif

    int rank = 0;
    int procCount = 0;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &procCount);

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
        if (rank == ROOT) {
            std::printf("Error: matrix size must be positive.\n");
        }

        MPI_Finalize();
        return 1;
    }

    std::vector<int> rowsPerProcess;
    std::vector<int> sendCounts;
    std::vector<int> displacements;

    buildCountsAndDisplacements(
        n,
        procCount,
        rowsPerProcess,
        sendCounts,
        displacements
    );

    int localRows = rowsPerProcess[rank];

    std::vector<double> A;
    std::vector<double> B(n * n);
    std::vector<double> C;
    std::vector<double> expected;

    if (rank == ROOT) {
        A.resize(n * n);
        C.resize(n * n);

        fillMatrices(A, B, n);

        if (checkMode) {
            expected.resize(n * n);
            multiplyReference(A, B, expected, n);

            std::printf("=== MPI Matrix Multiplication Correctness Check ===\n");
            std::printf("Matrix size: %d x %d\n", n, n);
            std::printf("Number of processes: %d\n\n", procCount);
        }
        else {
            std::printf("=== Parallel Matrix Multiplication with MPI ===\n");
            std::printf("Operation: C = A * B\n");
            std::printf("Matrix size: %d x %d\n", n, n);
            std::printf("Number of processes: %d\n", procCount);
            std::printf("Partitioning method: horizontal row blocks of matrix A\n\n");
        }
    }

    std::vector<double> localA(localRows * n);
    std::vector<double> localC(localRows * n);

    MPI_Barrier(MPI_COMM_WORLD);
    double startTime = MPI_Wtime();

    MPI_Bcast(
        B.data(),
        n * n,
        MPI_DOUBLE,
        ROOT,
        MPI_COMM_WORLD
    );

    MPI_Scatterv(
        rank == ROOT ? A.data() : nullptr,
        sendCounts.data(),
        displacements.data(),
        MPI_DOUBLE,
        localA.data(),
        localRows * n,
        MPI_DOUBLE,
        ROOT,
        MPI_COMM_WORLD
    );

    multiplyBlock(localA, B, localC, localRows, n);

    MPI_Gatherv(
        localC.data(),
        localRows * n,
        MPI_DOUBLE,
        rank == ROOT ? C.data() : nullptr,
        sendCounts.data(),
        displacements.data(),
        MPI_DOUBLE,
        ROOT,
        MPI_COMM_WORLD
    );

    if (checkMode) {
        int testPassed = 1;
        double maxDifference = 0.0;

        if (rank == ROOT) {
            bool passed = compareMatrices(C, expected, maxDifference);
            testPassed = passed ? 1 : 0;

            std::printf("Max element-wise difference: %.12f\n", maxDifference);
            std::printf("Correctness test: %s\n", passed ? "PASSED" : "FAILED");
            std::printf("Result written to test_results.txt\n");

            if (n <= PRINT_LIMIT) {
                printMatrix("Matrix A", A, n);
                printMatrix("Matrix B", B, n);
                printMatrix("MPI result C", C, n);
                printMatrix("Reference result", expected, n);
            }

            appendTestResult("MPI", n, procCount, passed, maxDifference);
        }

        MPI_Bcast(&testPassed, 1, MPI_INT, ROOT, MPI_COMM_WORLD);

        MPI_Finalize();

        return testPassed ? 0 : 1;
    }

    double endTime = MPI_Wtime();
    double localTime = endTime - startTime;

    std::vector<double> allTimes;

    if (rank == ROOT) {
        allTimes.resize(procCount);
    }

    MPI_Gather(
        &localTime,
        1,
        MPI_DOUBLE,
        rank == ROOT ? allTimes.data() : nullptr,
        1,
        MPI_DOUBLE,
        ROOT,
        MPI_COMM_WORLD
    );

    double parallelTime = 0.0;

    MPI_Reduce(
        &localTime,
        &parallelTime,
        1,
        MPI_DOUBLE,
        MPI_MAX,
        ROOT,
        MPI_COMM_WORLD
    );

    if (rank == ROOT) {
        std::printf("Process details:\n");

        for (int i = 0; i < procCount; ++i) {
            std::printf(
                "  Process %d: rows = %d, block elements = %d, local time = %.7f sec\n",
                i,
                rowsPerProcess[i],
                sendCounts[i],
                allTimes[i]
            );
        }

        std::printf("\nMPI execution time: %.7f sec\n", parallelTime);
    }

    MPI_Finalize();
    return 0;
}