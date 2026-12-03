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
// 各スレッドが独自の状態を持つことで高速化とスレッドセーフを実現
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

    for (int i = 0; i < K; i++) {
        int nei = adj[death][i];
        neighbors[i] = nei;
        double noiseB = thetaB * rand_normal(rng);
        double noiseC = thetaC * rand_normal(rng);
        double payoff = get_payoff(nei, adj, strategy, B, noiseB, noiseC, rng);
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
        // スレッドごとの乱数初期化
        // 異なるシードを与えるため、時刻 + スレッドID を使用
        RngState rng;
        seed_rng(&rng, (uint32_t)time(NULL) + omp_get_thread_num() * 19937 + (uint32_t)(B*100));

        // スレッドローカルなメモリ確保
        int local_adj[N][K];
        int local_strategy[N];

        // --- C定着率の計算 ---
        #pragma omp for
        for (int run = 0; run < RUNS; run++) {
            generate_random_regular_graph(local_adj, &rng);
            
            for(int i=0; i<N; i++) local_strategy[i] = 0;
            local_strategy[xorshift128(&rng) % N] = 1;

            int count = 1;
            while (count > 0 && count < N) {
                count += update(local_adj, local_strategy, B, thetaB, thetaC, &rng);
            }
            if (count == N) successC++;
        }

        // --- D定着率の計算 ---
        #pragma omp for
        for (int run = 0; run < RUNS; run++) {
            generate_random_regular_graph(local_adj, &rng);

            for(int i=0; i<N; i++) local_strategy[i] = 1;
            local_strategy[xorshift128(&rng) % N] = 0;

            int count = 1; // ここはDの数ではなく「変異体(D)の数」
            // 注意: 元のコードのsimulate_rhoDでは D_count を追跡していたのでそれに合わせる
            // D侵入: 全員C(1)の中にD(0)が1人
            
            while (count > 0 && count < N) {
                // update関数は「Cの増減」を返す。
                // Dが増える = Cが減る => update < 0 => count(D)が増える
                int change = update(local_adj, local_strategy, B, thetaB, thetaC, &rng);
                // change = +1 (D->C) => Dが1減る
                // change = -1 (C->D) => Dが1増える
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

    // 並列化の設定確認
    printf("Max threads: %d\n", omp_get_max_threads());

    for (int idx = 0; idx < num_cases; idx++) {
        double tB = thetaB_list[idx];
        double tC = thetaC_list[idx];

        snprintf(filename, sizeof(filename), "result1000000_fast_B%.0f_C%.0f.txt", tB, tC);
        FILE *fp = fopen(filename, "a"); // "a"ではなく"w"で新規作成または上書き推奨

        printf("=== ThetaB=%.2f, ThetaC=%.2f ===\n", tB, tC);
        
        for (double b_val = 3.6; b_val <= 4.6 + 1e-9; b_val += 0.1) {
            double rhoC, rhoD;
            
            // シミュレーション実行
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
