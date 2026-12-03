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
// (元の generate_random_regular_graph は削除しました)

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
        
        double nB = local_noiseB[nei];
        double nC = local_noiseC[nei];
        
        double payoff = get_payoff(nei, adj, strategy, B, nB, nC, rng);
        fitness[i] = 2-exp(-DELTA * payoff); // 適応度を正の値に変換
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
// 【変更】引数に shared_adj を追加
void run_simulation(double B, double thetaB, double thetaC, double *resRhoC, double *resRhoD, int shared_adj[N][K]) {
    int successC = 0;
    int successD = 0;

    // 並列領域
    #pragma omp parallel reduction(+:successC, successD)
    {
        RngState rng;
        seed_rng(&rng, (uint32_t)time(NULL) + omp_get_thread_num() * 19937 + (uint32_t)(B*100));

        // スレッドローカルなメモリ確保
        // (local_adj は削除)
        int local_strategy[N];
        double local_noiseB[N];
        double local_noiseC[N];

        // --- C定着率の計算 ---
        #pragma omp for
        for (int run = 0; run < RUNS; run++) {
            // 【変更】generate_random_regular_graph の呼び出しを削除
            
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
                // 【変更】shared_adj を渡すように変更
                count += update(shared_adj, local_strategy, B, local_noiseB, local_noiseC, &rng);
            }
            if (count == N) successC++;
        }

        // --- D定着率の計算 ---
        #pragma omp for
        for (int run = 0; run < RUNS; run++) {
            // 【変更】generate_random_regular_graph の呼び出しを削除

            for(int i=0; i<N; i++) local_strategy[i] = 1;
            local_strategy[xorshift128(&rng) % N] = 0;

            for (int i = 0; i < N; i++) {
                local_noiseB[i] = rand_normal(&rng);
                local_noiseC[i] = rand_normal(&rng);
            }
            normalize_noise(local_noiseB, N, thetaB);
            normalize_noise(local_noiseC, N, thetaC);

            int count = 1; 
            while (count > 0 && count < N) {
                // 【変更】shared_adj を渡すように変更
                int change = update(shared_adj, local_strategy, B, local_noiseB, local_noiseC, &rng);
                count -= change;
            }
            if (count == N) successD++;
        }
    }

    *resRhoC = (double)successC / RUNS;
    *resRhoD = (double)successD / RUNS;
}

int main() {
    double thetaC_list[] = {0};
    double thetaB_list[] = {4};
    int num_cases = sizeof(thetaB_list) / sizeof(thetaB_list[0]);

    // ===== 【追加】プログラム開始時に固定グラフを一度だけ読み込む =====
    int shared_adj[N][K];
    load_graph_from_file("adjacency_list.txt", shared_adj);
    // ==============================================================

    char filename[256];

    printf("Max threads: %d\n", omp_get_max_threads());

    for (int idx = 0; idx < num_cases; idx++) {
        double tB = thetaB_list[idx];
        double tC = thetaC_list[idx];

        snprintf(filename, sizeof(filename), "result1000000_fast_B%.0f_C%.0f.txt", tB, tC);
        FILE *fp = fopen(filename, "a");

        printf("=== ThetaB=%.2f, ThetaC=%.2f ===\n", tB, tC);

        for (double b_val = 3.8; b_val <= 6.0 + 1e-9; b_val += 0.1) {
            double rhoC, rhoD;
            
            // 【変更】シミュレーション関数に shared_adj を渡す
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