#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <time.h>
#include <math.h>
#include <stdint.h>
#include <omp.h> // OpenMP

#define N 1000
#define K 4
#define RUNS 1000000
#define DELTA 0.01
#define C_COST 1.0

// --- 高速乱数生成 (XorShift128) ---
typedef struct {
    uint32_t x, y, z, w;
    bool has_spare;
    double spare;
} RngState;

void seed_rng(RngState *rng, uint32_t seed) {
    rng->x = seed;
    rng->y = seed * 1812433253 + 1;
    rng->z = seed * 1812433253 + 2;
    rng->w = seed * 1812433253 + 3;
    rng->has_spare = false;
}

uint32_t xorshift128(RngState *rng) {
    uint32_t t = rng->x ^ (rng->x << 11);
    rng->x = rng->y; rng->y = rng->z; rng->z = rng->w;
    return rng->w = (rng->w ^ (rng->w >> 19)) ^ (t ^ (t >> 8));
}

double rand_double(RngState *rng) {
    return (double)xorshift128(rng) / 4294967296.0;
}

double rand_normal(RngState *rng) {
    if (rng->has_spare) {
        rng->has_spare = false;
        return rng->spare;
    }
    double u, v, s;
    do {
        u = rand_double(rng) * 2.0 - 1.0;
        v = rand_double(rng) * 2.0 - 1.0;
        s = u * u + v * v;
    } while (s >= 1.0 || s == 0.0);
    
    s = sqrt(-2.0 * log(s) / s);
    rng->spare = v * s;
    rng->has_spare = true;
    return u * s;
}

// --- Pythonで生成したグラフの読み込み ---
void load_graph_from_file(const char *filename, int adj[N][K]) {
    FILE *fp = fopen(filename, "r");
    if (!fp) {
        perror("Error: Failed to open adjacency_list.txt");
        exit(EXIT_FAILURE);
    }
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < K; j++) {
            if (fscanf(fp, "%d", &adj[i][j]) != 1) {
                fprintf(stderr, "Error: Invalid format in %s at node %d\n", filename, i);
                fclose(fp);
                exit(EXIT_FAILURE);
            }
        }
    }
    fclose(fp);
    printf("Graph successfully loaded from %s\n", filename);
}

// --- 利得計算 ---
double get_payoff(int i, int adj[N][K], int strategy[N], double B, double noiseB, double noiseC, RngState *rng) {
    double payoff = 0.0;
    for (int j = 0; j < K; j++) {
        int nei = adj[i][j];
        if (strategy[i] == 1 && strategy[nei] == 1) {
            payoff += (B - C_COST) + noiseB - noiseC;
        } else if (strategy[i] == 1 && strategy[nei] == 0) {
            payoff += -C_COST - noiseC;
        } else if (strategy[i] == 0 && strategy[nei] == 1) {
            payoff += B + noiseB;
        }
    }
    return payoff;
}

// --- Death-Birth 更新 ---
int update(int adj[N][K], int strategy[N], double B, double thetaB, double thetaC, RngState *rng) {
    int death = xorshift128(rng) % N;

    int s0 = strategy[adj[death][0]];
    bool all_same = true;
    for (int i = 1; i < K; i++) {
        if (strategy[adj[death][i]] != s0) { all_same = false; break; }
    }

    if (all_same) {
        int old_state = strategy[death];
        strategy[death] = s0;
        return s0 - old_state;
    }

    double fitness[K];
    double fitness_sum = 0.0;
    int neighbors[K];

    double noiseB = thetaB * rand_normal(rng);
    double noiseC = thetaC * rand_normal(rng);

    for (int i = 0; i < K; i++) {
        int nei = adj[death][i];
        neighbors[i] = nei;
        double payoff = get_payoff(nei, adj, strategy, B, noiseB, noiseC, rng);
        fitness[i] = 2-exp(-DELTA * payoff); // 適応度を正の値に変換
        if (fitness[i] < 0) printf("Warning: Negative fitness encountered! Setting to 0.\n");
        fitness[i] = fmax(fitness[i], 0.0);
        fitness_sum += fitness[i];
    }

    double r = rand_double(rng) * fitness_sum;
    double cum = 0.0;
    int chosen = 0;
    for (int i = 0; i < K; i++) {
        cum += fitness[i];
        if (r <= cum) { chosen = i; break; }
    }

    int old_state = strategy[death];
    int new_state = strategy[neighbors[chosen]];
    strategy[death] = new_state;

    return new_state - old_state;
}

// --- メインシミュレーション関数 (ネットワーク生成処理を削除) ---
void run_simulation(double B, double thetaB, double thetaC, double *resRhoC, double *resRhoD, int shared_adj[N][K]) {
    int successC = 0;
    int successD = 0;

    // shared_adj は読み取り専用なのでスレッド間で安全に共有されます
    #pragma omp parallel reduction(+:successC, successD)
    {
        RngState rng;
        seed_rng(&rng, (uint32_t)time(NULL) + omp_get_thread_num() * 19937 + (uint32_t)(B*100));

        // 戦略配列はスレッドごとに独立させる
        int local_strategy[N];

        // --- C定着率の計算 ---
        #pragma omp for
        for (int run = 0; run < RUNS; run++) {
            // 注意: 毎回のネットワーク生成処理(generate_random_regular_graph)は削除しました
            
            for(int i=0; i<N; i++) local_strategy[i] = 0;
            local_strategy[xorshift128(&rng) % N] = 1;

            int count = 1;
            while (count > 0 && count < N) {
                count += update(shared_adj, local_strategy, B, thetaB, thetaC, &rng);
            }
            if (count == N) successC++;
        }

        // --- D定着率の計算 ---
        #pragma omp for
        for (int run = 0; run < RUNS; run++) {
            for(int i=0; i<N; i++) local_strategy[i] = 1;
            local_strategy[xorshift128(&rng) % N] = 0;

            int count = 1;
            while (count > 0 && count < N) {
                int change = update(shared_adj, local_strategy, B, thetaB, thetaC, &rng);
                count -= change;
            }
            if (count == N) successD++;
        }
    }

    *resRhoC = (double)successC / RUNS;
    *resRhoD = (double)successD / RUNS;
}

int main() {
    double thetaB_list[] = {4};
    double thetaC_list[] = {0};
    int num_cases = sizeof(thetaB_list) / sizeof(thetaB_list[0]);

    // ===== Pythonで生成した固定グラフの読み込み =====
    int shared_adj[N][K];
    load_graph_from_file("adjacency_list.txt", shared_adj);

    char filename[256];
    printf("Max threads: %d\n", omp_get_max_threads());

    for (int idx = 0; idx < num_cases; idx++) {
        double tB = thetaB_list[idx];
        double tC = thetaC_list[idx];

        snprintf(filename, sizeof(filename), "result1000000_fast_B%.0f_C%.0f.txt", tB, tC);
        FILE *fp = fopen(filename, "w"); // "w" にして上書きにするか適宜調整

        printf("=== ThetaB=%.2f, ThetaC=%.2f ===\n", tB, tC);
        
        for (double b_val = 3.8; b_val <= 6.0 + 1e-9; b_val += 0.2) {
            double rhoC, rhoD;
            
            // 共有している固定ネットワークを引数で渡す
            run_simulation(b_val, tB, tC, &rhoC, &rhoD, shared_adj);

            printf("B=%.2f, rhoC=%.4f, rhoD=%.4f\n", b_val, rhoC, rhoD);
            fprintf(fp, "%.2f %lf %lf\n", b_val, rhoC, rhoD);
            fflush(fp);

            if (rhoC - rhoD > 0.005) break;
        }
        fclose(fp);
    }
    return 0;
}