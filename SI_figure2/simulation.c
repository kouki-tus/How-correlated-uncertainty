#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <time.h>
#include <math.h>
#include <stdint.h>
#include <omp.h>

#define N 1000
#define K 4
#define RUNS 1000000
#define DELTA 0.01
#define C_COST 1.0

int adj[N][K]; 

// --- 乱数構造体 ---
typedef struct {
    uint32_t x, y, z, w;
    int has_spare;
    double spare;
} RngState;

void init_xor128(RngState *state, uint32_t seed) {
    state->x = 123456789;
    state->y = 362436069;
    state->z = 521288629;
    state->w = seed;
    state->x ^= state->w;
    state->y ^= state->w;
    state->z ^= state->w;
    state->has_spare = 0;
    state->spare = 0.0;
}

static inline uint32_t xor128(RngState *state) {
    uint32_t t = state->x ^ (state->x << 11);
    state->x = state->y;
    state->y = state->z;
    state->z = state->w;
    return state->w = (state->w ^ (state->w >> 19)) ^ (t ^ (t >> 8));
}

static inline double next_double(RngState *state) {
    return (double)xor128(state) / 4294967295.0;
}

double rand_normal(RngState *state) {
    if (state->has_spare) {
        state->has_spare = 0;
        return state->spare;
    }
    state->has_spare = 1;
    double u, v, s;
    do {
        u = next_double(state) * 2.0 - 1.0;
        v = next_double(state) * 2.0 - 1.0;
        s = u * u + v * v;
    } while (s >= 1.0 || s == 0.0);
    s = sqrt(-2.0 * log(s) / s);
    state->spare = v * s;
    return u * s;
}

void load_adjacency_list(const char *filename) {
    FILE *fp = fopen(filename, "r");
    if (!fp) {
        // ファイルがない場合はプログラム内で生成（テスト用）
        // 実際の利用時はファイルを用意してください
        printf("Generating random regular graph internally (file not found)...\n");
        // 簡易的なランダム接続（厳密な正則グラフではないが動作確認用）
        // ※実際は外部ファイルを読み込んでください
        for(int i=0; i<N; i++){
            for(int j=0; j<K; j++){
                adj[i][j] = (i + j + 1) % N; 
            }
        }
        return;
    }
    for (int i = 0; i < N; i++)
        for (int j = 0; j < K; j++)
            if (fscanf(fp, "%d", &adj[i][j]) != 1) {
                printf("Error reading at node %d\n", i);
                exit(1);
            }
    fclose(fp);
}

// 利得計算（ノイズ値は外部から受け取る）
// ノイズ生成ロジックを分離するため、ここでは純粋な計算のみ行う
double get_payoff(int i, double B_val, double noiseB, double noiseC, int *strategy) {
    double payoff = 0.0;
    
    // 元のコードのロジックを維持:
    // ループ内で noiseB, noiseC を加算しているため、
    // 実質的に "相互作用回数" 分だけノイズが加算される仕様に従う
    
    for (int j = 0; j < K; j++) {
        int nei = adj[i][j];
        int s_i = strategy[i];
        int s_nei = strategy[nei];
        
        if (s_i == 1 && s_nei == 1) {
            payoff += (B_val - C_COST) + noiseB - noiseC;
        } else if (s_i == 1 && s_nei == 0) {
            payoff += -C_COST - noiseC;
        } else if (s_i == 0 && s_nei == 1) {
            payoff += B_val + noiseB;
        }
        // D-D (0-0) は 0
    }
    return payoff;
}

// Death-Birth更新 (相関ノイズ対応)
int update_correlated(double B_val, double thetaB, double thetaC, double rho, int *strategy, RngState *rng) {
    int death = xor128(rng) % N;

    // --- Optimization: 全員同じ戦略なら計算不要 ---
    int s0 = strategy[adj[death][0]];
    bool all_same = true;
    for (int i = 1; i < K; i++) {
        if (strategy[adj[death][i]] != s0) { all_same = false; break; }
    }
    if (all_same) {
        int old_state = strategy[death];
        int new_state = s0;
        strategy[death] = new_state;
        return new_state - old_state;
    }
    // ------------------------------------------

    double fitness_sum = 0.0;
    double fitness[K];
    int neighbors[K];

    // 相関ノイズの係数計算
    // X_i = sqrt(rho)*Z_common + sqrt(1-rho)*Z_indiv
    double sqrt_rho = sqrt(rho);
    double sqrt_one_minus_rho = sqrt(1.0 - rho);

    // 共通ノイズ成分の生成 (近傍間で共有)
    double z_common_B = (thetaB > 0) ? rand_normal(rng) : 0.0;
    double z_common_C = (thetaC > 0) ? rand_normal(rng) : 0.0;

    for (int i = 0; i < K; i++) {
        int nei = adj[death][i];
        neighbors[i] = nei;

        // 個別ノイズ成分の生成
        double z_indiv_B = (thetaB > 0) ? rand_normal(rng) : 0.0;
        double z_indiv_C = (thetaC > 0) ? rand_normal(rng) : 0.0;

        // 相関を持たせた最終的なノイズ値
        double current_noiseB = thetaB * (sqrt_rho * z_common_B + sqrt_one_minus_rho * z_indiv_B);
        double current_noiseC = thetaC * (sqrt_rho * z_common_C + sqrt_one_minus_rho * z_indiv_C);

        // 利得計算
        double payoff = get_payoff(nei, B_val, current_noiseB, current_noiseC, strategy);
        
        fitness[i] = exp(DELTA * payoff);
        fitness_sum += fitness[i];
    }

    // ルーレット選択
    double r = next_double(rng) * fitness_sum;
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

// 協力者定着率
double simulate_rhoC(double B_val, double thetaB, double thetaC, double rho) {
    int success = 0;
    int completed_runs = 0;

    #pragma omp parallel reduction(+:success)
    {
        int strategy_local[N];
        RngState rng_local;
        init_xor128(&rng_local, (uint32_t)time(NULL) ^ (uint32_t)omp_get_thread_num() ^ 0x12345678);

        #pragma omp for
        for (int run = 0; run < RUNS; run++) {
            #pragma omp atomic
            completed_runs++;
            if (omp_get_thread_num() == 0 && completed_runs % (RUNS / 20) == 0) {
                 fprintf(stderr, "\r[B=%.2f, rho=%.1f] C-Fixation: %3d%%", B_val, rho, (int)((double)completed_runs / RUNS * 100));
            }

            for (int i = 0; i < N; i++) strategy_local[i] = 0;
            strategy_local[xor128(&rng_local) % N] = 1;

            int C_count = 1;
            while (C_count > 0 && C_count < N) {
                C_count += update_correlated(B_val, thetaB, thetaC, rho, strategy_local, &rng_local);
            }
            if (C_count == N) success++;
        }
    }
    fprintf(stderr, " Done.\n");
    return (double)success / RUNS;
}

// 裏切り者定着率
double simulate_rhoD(double B_val, double thetaB, double thetaC, double rho) {
    int success = 0;
    int completed_runs = 0;

    #pragma omp parallel reduction(+:success)
    {
        int strategy_local[N];
        RngState rng_local;
        init_xor128(&rng_local, (uint32_t)time(NULL) ^ (uint32_t)omp_get_thread_num() ^ 0x87654321);

        #pragma omp for
        for (int run = 0; run < RUNS; run++) {
            #pragma omp atomic
            completed_runs++;
            if (omp_get_thread_num() == 0 && completed_runs % (RUNS / 20) == 0) {
                 fprintf(stderr, "\r[B=%.2f, rho=%.1f] D-Fixation: %3d%%", B_val, rho, (int)((double)completed_runs / RUNS * 100));
            }

            for (int i = 0; i < N; i++) strategy_local[i] = 1;
            strategy_local[xor128(&rng_local) % N] = 0;

            int D_count = 1;
            while (D_count > 0 && D_count < N) {
                D_count -= update_correlated(B_val, thetaB, thetaC, rho, strategy_local, &rng_local);
            }
            if (D_count == N) success++;
        }
    }
    fprintf(stderr, " Done.\n");
    return (double)success / RUNS;
}

int main() {
    load_adjacency_list("adjacency_list.txt");

    // 指定のパラメータ設定
    double fixed_thetaB = 0.0;
    double fixed_thetaC = 4.0;

    
    // rhoのリスト (0.0 から 1.0 まで 0.2 刻み)
    double rho_list[] = {0.0,0.2,0.4,0.6,0.8,1.0};
    int num_rhos = sizeof(rho_list) / sizeof(rho_list[0]);

    printf("Running with %d OpenMP threads.\n", omp_get_max_threads());
    printf("Fixed Parameters: thetaB = %.2f, thetaC = %.2f\n", fixed_thetaB, fixed_thetaC);

    for (int r = 0; r < num_rhos; r++) {
        double rho = rho_list[r];
        
        char filename[256];
        snprintf(filename, sizeof(filename), "result2000_thetaC_%.2f_rho_%.2f.txt", fixed_thetaC, rho);
        
        FILE *fp = fopen(filename, "a");
        if (!fp) {
            printf("Error opening file: %s\n", filename);
            continue;
        }

        printf("\n=== Simulation for rho = %.2f ===\n", rho);

        // Bのスイープ (範囲は適宜調整してください)
        for (double B_val = 3.0; B_val <= 4.2 + 1e-10; B_val += 0.1) {
            double rhoC = simulate_rhoC(B_val, fixed_thetaB, fixed_thetaC, rho);
            double rhoD = simulate_rhoD(B_val, fixed_thetaB, fixed_thetaC, rho);
            
            printf("  B=%.2f, rhoC=%.6f, rhoD=%.6f\n", B_val, rhoC, rhoD);
            fprintf(fp, "%.2f %lf %lf\n", B_val, rhoC, rhoD);
            fflush(fp);

            // 差が十分開いたら次のrhoへ（時短のため）
            // 必要なければこのbreakは削除してください
            if (rhoC - rhoD > 0.05 ) break; 
        }

        fclose(fp);
        printf("Saved: %s\n", filename);
    }

    return 0;
}