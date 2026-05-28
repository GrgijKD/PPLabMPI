#include <iostream>
#include <random>
#include <algorithm>
#include <mpi.h>

// Найбільший спільний дільник
long long gcd(long long a, long long b) {
    while (b) {
        a %= b;
        std::swap(a, b);
    }
    return a;
}

// Модульне множення
unsigned long long mul_mod(unsigned long long a, unsigned long long b, unsigned long long m) {
    unsigned long long res = 0;
    a %= m;
    while (b > 0) {
        if (b % 2 == 1) res = (res + a) % m;
        a = (a * 2) % m;
        b /= 2;
    }
    return res;
}

// Піднесення до степеня за модулем
long long power_mod(long long base, long long exp, long long m) {
    long long res = 1;
    base %= m;
    while (exp > 0) {
        if (exp % 2 == 1) res = mul_mod(res, base, m);
        base = mul_mod(base, base, m);
        exp /= 2;
    }
    return res;
}

// Перевірка числа на простоту
bool is_prime(long long n) {
    if (n < 2) return false;
    if (n == 2 || n == 3) return true;
    if (n % 2 == 0) return false;

    long long d = n - 1;
    int s = 0;
    while (d % 2 == 0) {
        d /= 2;
        s++;
    }
    
    // Базові значення для перевірки чисел
    static const long long bases[] = { 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37 };
    for (long long a : bases) {
        if (n <= a) break;
        long long x = power_mod(a, d, n);
        if (x == 1 || x == n - 1) continue;
        bool composite = true;
        for (int r = 1; r < s; r++) {
            x = mul_mod(x, x, n);
            if (x == n - 1) {
                composite = false;
                break;
            }
        }
        if (composite) return false;
    }
    return true;
}

// Алгоритм Полларда rho з модифікацією Брента
long long pollard_brent_parallel(long long n, int rank) {
    if (n % 2 == 0) return 2;
    if (is_prime(n)) return n;

    // Унікальний seed для процесу
    std::mt19937_64 rng(1337 + rank);
    std::uniform_int_distribution<long long> dist(1, n - 1);

    long long y = dist(rng);
    long long c = dist(rng);
    long long m = dist(rng);
    long long g = 1, r = 1, q = 1;
    long long x, ys;

    int check_counter = 0;

    while (g == 1) {
        x = y;
        for (int i = 0; i < r; i++)
            y = (mul_mod(y, y, n) + c) % n;

        long long k = 0;
        while (k < r && g == 1) {
            ys = y;
            for (int i = 0; i < std::min(m, r - k); i++) {
                y = (mul_mod(y, y, n) + c) % n;
                q = mul_mod(q, std::abs(x - y), n);
            }
            g = gcd(q, n);
            k += m;

            // Періодична перевірка, чи не знайшовся інший дільник
            if (++check_counter % 100 == 0) {
                long long global_g = 1;
                MPI_Allreduce(&g, &global_g, 1, MPI_LONG_LONG, MPI_MAX, MPI_COMM_WORLD);
                if (global_g > 1) return global_g;
            }
        }
        r *= 2;
    }

    if (g == n) {
        do {
            ys = (mul_mod(ys, ys, n) + c) % n;
            g = gcd(std::abs(x - ys), n);
        } while (g == 1);
    }

    return g;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    while (true) {
        long long n = 0;

        if (rank == 0) {
            std::cout << "Алгоритм Полларда rho (MPI)" << std::endl;
            std::cout << "Введіть число для факторизації: ";
            if (!(std::cin >> n)) {
                n = 0;
                std::cout << "Некоректний ввід" << std::endl;
                return 1;
            }
        }

        MPI_Bcast(&n, 1, MPI_LONG_LONG, 0, MPI_COMM_WORLD);

        if (n < 2) {
            std::cout << "Введіть число >= 2" << std::endl;
            std::cout << "-------" << std::endl;
            continue;
        }

        if (is_prime(n)) {
            if (rank == 0) std::cout << "Результат: " << n << " вже просте" << std::endl;
            std::cout << "-------" << std::endl;
        }
        else {
            double start_time = MPI_Wtime();

            long long d = pollard_brent_parallel(n, rank);

            // Збираємо найбільший знайдений дільник
            long long final_d = 0;
            MPI_Reduce(&d, &final_d, 1, MPI_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);

            if (rank == 0) {
                double end_time = MPI_Wtime();
                std::cout << "Множник 1: " << final_d << std::endl;
                std::cout << "Множник 2: " << n / final_d << std::endl;
                std::cout << "Час виконання: " << end_time - start_time << " сек." << std::endl;
                std::cout << "-------" << std::endl;
            }
        }

        // Синхронізація перед наступною ітерацією
        MPI_Barrier(MPI_COMM_WORLD);
    }

    MPI_Finalize();
    return 0;
}