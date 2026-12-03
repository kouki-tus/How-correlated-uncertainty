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

// --- 高速乱数生成 (XorShift128) のための構造体 ---
typedef struct {
    uint32_t x;
    uint32_t y;
    uint32_t z;
    uint32_t w;
    bool has_spare;
    double spare;
} RngState;

// 乱数の初期化
void seed_rng(RngState *rng, uint32_t seed) {
    rng->x = seed;
    rng->y = seed * 1812433253 + 1;
    rng->z = seed * 1812433253 + 2;
    rng->w = seed * 1812433253 + 3;
    rng->has_spare = false;
}

// [0, UINT32_MAX] の整数乱数
uint32_t xorshift128(RngState *rng) {
    uint32_t t = rng->x ^ (rng->x << 11);
    rng->x = rng->y; rng->y = rng->z; rng->z = rng->w;
    return rng->w = (rng->w ^ (rng->w >> 19)) ^ (t ^ (t >> 8));
}

// [0, 1) の実数乱数
double rand_double(RngState *rng) {
    return (double)xorshift128(rng) / 4294967296.0;
}

// 標準正規分布 (Box-Muller)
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

// --- ノイズのセンタリング(平均0)とスケーリング(指定の標準偏差) ---
void normalize_noise(double *noise, int n_size, double target_std) {
    if (target_std <= 0.0) {
        for (int i = 0; i < n_size; i++) noise[i] = 0.0;
        return;
    }

    // 1. 平均を求めてセンタリング（平均0にする）
    double sum = 0.0;
    for (int i = 0; i < n_size; i++) {
        sum += noise[i];
    }
    double mean = sum / n_size;

    double sq_sum = 0.0;
    for (int i = 0; i < n_size; i++) {
        noise[i] -= mean; // 平均を引く
        sq_sum += noise[i] * noise[i];
    }
    
    // 2. 標準偏差を求めてスケーリング（分散を合わせる）
    if (sq_sum > 0.0) {
        double std = sqrt(sq_sum / n_size);
        for (int i = 0; i < n_size; i++) {
            noise[i] = (noise[i] / std) * target_std;
        }
    } else {
        for (int i = 0; i < n_size; i++) noise[i] = 0.0;
    }
}

// --- グラフ生成 (スレッドセーフ版) ---
void generate_random_regular_graph(int adj[N][K], RngState *rng) {
    int stubs[N * K];
    int degree_count[N];
    bool success = false;

    while (!success) {
        success = true;
        int idx = 0;
        for (int i = 0; i < N; i++) {
            degree_count[i] = 0;
            for (int j = 0; j < K; j++) {
                stubs[idx++] = i;
                adj[i][j] = -1;
            }
        }

        // Shuffle
        for (int i = N * K - 1; i > 0; i--) {
            int j = xorshift128(rng) % (i + 1);
            int temp = stubs[i];
            stubs[i] = stubs[j];
            stubs[j] = temp;
        }

        for (int i = 0; i < N * K; i += 2) {
            int u = stubs[i];
            int v = stubs[i + 1];

            if (u == v) { success = false; break; }
            
            bool already = false;
            for (int k = 0; k < degree_count[u]; k++) {
                if (adj[u][k] == v) { already = true; break; }
            }
            if (already) { success = false; break; }

            adj[u][degree_count[u]++] = v;
            adj[v][degree_count[v]++] = u;
        }
    }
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
// 【修正】thetaB, thetaC の代わりに、固定ノイズ配列を受け取るように変更
int update(int adj[N][K], int strategy[N], double B, double local_noiseB[N], double local_noiseC[N], RngState *rng) {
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

    for (int i = 0; i < K; i++) {
        int nei = adj[death][i];
        neighbors[i] = nei;
        
        // 【修正】乱数生成を削除し、各個人の配列から固定ノイズを取り出す
        double nB = local_noiseB[nei];
        double nC = local_noiseC[nei];
        
        double payoff = get_payoff(nei, adj, strategy, B, nB, nC, rng);
        fitness[i] = 1 + DELTA * payoff;
        if (fitness[i] < 0) printf("Warning: Negative fitness encountered! Setting to 0.\n");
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

// --- メインシミュレーション関数 ---
void run_simulation(double B, double thetaB, double thetaC, double *resRhoC, double *resRhoD) {
    int successC = 0;
    int successD = 0;

    // 並列領域
    #pragma omp parallel reduction(+:successC, successD)
    {
        RngState rng;
        seed_rng(&rng, (uint32_t)time(NULL) + omp_get_thread_num() * 19937 + (uint32_t)(B*100));

        // スレッドローカルなメモリ確保
        int local_adj[N][K];
        int local_strategy[N];
        
        // 【修正】ノイズ用配列の宣言
        double local_noiseB[N];
        double local_noiseC[N];

        // --- C定着率の計算 ---
        #pragma omp for
        for (int run = 0; run < RUNS; run++) {
            generate_random_regular_graph(local_adj, &rng);
            
            for(int i=0; i<N; i++) local_strategy[i] = 0;
            local_strategy[xorshift128(&rng) % N] = 1;

            // まずは標準正規分布(標準偏差1)として乱数を生成
            for (int i = 0; i < N; i++) {
                local_noiseB[i] = rand_normal(&rng);
                local_noiseC[i] = rand_normal(&rng);
            }
            
            // N人の配列全体に対して、平均0、標準偏差thetaになるよう強制補正
            normalize_noise(local_noiseB, N, thetaB);
            normalize_noise(local_noiseC, N, thetaC);

            int count = 1;
            while (count > 0 && count < N) {
                // 【修正】配列を渡すように変更
                count += update(local_adj, local_strategy, B, local_noiseB, local_noiseC, &rng);
            }
            if (count == N) successC++;
        }

        // --- D定着率の計算 ---
        #pragma omp for
        for (int run = 0; run < RUNS; run++) {
            generate_random_regular_graph(local_adj, &rng);

            for(int i=0; i<N; i++) local_strategy[i] = 1;
            local_strategy[xorshift128(&rng) % N] = 0;

            // 【修正】Dの計算時も同様にノイズ生成と補正を行う
            for (int i = 0; i < N; i++) {
                local_noiseB[i] = rand_normal(&rng);
                local_noiseC[i] = rand_normal(&rng);
            }
            normalize_noise(local_noiseB, N, thetaB);
            normalize_noise(local_noiseC, N, thetaC);

            int count = 1; 
            while (count > 0 && count < N) {
                // 【修正】配列を渡すように変更
                int change = update(local_adj, local_strategy, B, local_noiseB, local_noiseC, &rng);
                count -= change;
            }
            if (count == N) successD++;
        }
    }

    *resRhoC = (double)successC / RUNS;
    *resRhoD = (double)successD / RUNS;
}

int main() {
    double thetaB_list[] = {0,0,0,0,0};
    double thetaC_list[] = {0,2,4,1,3};
    int num_cases = sizeof(thetaB_list) / sizeof(thetaB_list[0]);

    char filename[256];

    printf("Max threads: %d\n", omp_get_max_threads());

    for (int idx = 0; idx < num_cases; idx++) {
        double tB = thetaB_list[idx];
        double tC = thetaC_list[idx];

        snprintf(filename, sizeof(filename), "result1000000_fast_B%.0f_C%.0f.txt", tB, tC);
        FILE *fp = fopen(filename, "a");

        printf("=== ThetaB=%.2f, ThetaC=%.2f ===\n", tB, tC);

        for (double b_val = 3.6; b_val <= 4.6 + 1e-9; b_val += 0.1) {
            double rhoC, rhoD;
            
            run_simulation(b_val, tB, tC, &rhoC, &rhoD);

            printf("B=%.2f, rhoC=%.4f, rhoD=%.4f\n", b_val, rhoC, rhoD);
            fprintf(fp, "%.2f %lf %lf\n", b_val, rhoC, rhoD);
            fflush(fp);

            if (rhoC - rhoD > 0.005) break;
        }
        fclose(fp);
    }
    return 0;
}