#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <time.h>
#include <math.h>
#include <stdint.h>
#include <omp.h>

#define N 100000
#define K 4

// --- Simulation Settings ---
#define BURN_IN_STEPS 1000000000
#define MEASURE_STEPS 1000000000
#define TRIALS 100
#define DELTA 0.01
#define C_COST 1.0

// ★進捗表示の更新頻度
#define PROGRESS_MASK 0xFFFFFF 

typedef int8_t strategy_t;

// --- RNG ---
typedef struct {
    uint32_t x, y, z, w; 
    double spare_normal; 
    bool has_spare;      
} RngState;

void init_rng(RngState *rng, uint32_t seed) {
    rng->x = 123456789 ^ seed;
    rng->y = 362436069 ^ (seed << 5);
    rng->z = 521288629 ^ (seed >> 7);
    rng->w = 88675123 ^ (seed << 13);
    rng->has_spare = false;
}

static inline uint32_t xorshift128(RngState *rng) {
    uint32_t t = rng->x ^ (rng->x << 11);
    rng->x = rng->y; rng->y = rng->z; rng->z = rng->w;
    return rng->w = (rng->w ^ (rng->w >> 19)) ^ (t ^ (t >> 8));
}

static inline double rand_double(RngState *rng) {
    return xorshift128(rng) * (1.0 / 4294967296.0);
}

static inline int rand_int(RngState *rng, int max) {
    return xorshift128(rng) % max;
}

double rand_normal(RngState *rng) {
    if (rng->has_spare) {
        rng->has_spare = false;
        return rng->spare_normal;
    }
    double u, v, s;
    do {
        u = rand_double(rng) * 2.0 - 1.0;
        v = rand_double(rng) * 2.0 - 1.0;
        s = u * u + v * v;
    } while (s >= 1.0 || s == 0.0);
    s = sqrt(-2.0 * log(s) / s);
    rng->spare_normal = v * s;
    rng->has_spare = true;
    return u * s;
}

// --- Fast Exp ---
static inline double fast_exp(double x) {
    x = 1.0 + x / 1024.0;
    x *= x; x *= x; x *= x; x *= x;
    x *= x; x *= x; x *= x; x *= x;
    x *= x; x *= x;
    return x;
}

// --- Structure ---
typedef struct {
    double qsd_pC;
    int count_0;
    int count_1;
} SimResult;

// --- Global Read-Only ---
int adj[N][K];

void load_adjacency_list(const char *filename) {
    FILE *fp = fopen(filename, "r");
    if (!fp) {
        printf("Adjacency file not found. Generating default ring graph...\n");
        for(int i=0; i<N; i++)
            for(int j=0; j<K; j++) adj[i][j] = (i+j+1)%N;
        return;
    }
    for (int i = 0; i < N; i++)
        for (int j = 0; j < K; j++)
            if (fscanf(fp, "%d", &adj[i][j]) != 1) exit(1);
    fclose(fp);
}

// --- Noise Initialization (Optimized for ThetaB=0) ---
void initialize_noise_local(double *noiseB, double *noiseC, double thetaB, double thetaC, RngState *rng) {
    
    // === Noise B の処理 ===
        for (int i = 0; i < N; i++) {
            noiseB[i] = 0.0;
        }

    // === Noise C の処理 (常に実行) ===
    double sum = 0.0;
    for (int i = 0; i < N; i++) {
        noiseC[i] = rand_normal(rng);
        sum += noiseC[i];
    }
    double mean = sum / N;
    double sum_sq = 0.0;
    for (int i = 0; i < N; i++) {
        noiseC[i] -= mean;
        sum_sq += noiseC[i] * noiseC[i];
    }
    double current_std = sqrt(sum_sq / N);
    double scale_factor = (current_std > 1e-9) ? (thetaC / current_std) : 0.0;
    
    for (int i = 0; i < N; i++) {
        noiseC[i] *= scale_factor;
    }
}

// --- Optimized Payoff ---
static inline double get_payoff_fast(int i, strategy_t *strat, double *nB, double *nC, double B_val) {
    int k_C = 0;
    k_C += strat[adj[i][0]];
    k_C += strat[adj[i][1]];
    k_C += strat[adj[i][2]];
    k_C += strat[adj[i][3]];

    double benefit_term = k_C * (B_val + nB[i]);
    return benefit_term - strat[i] * K * (C_COST + nC[i]);
}

// --- Optimized Update ---
int update_local(strategy_t *strat, double *nB, double *nC, double B_val, RngState *rng) {
    int death = rand_int(rng, N);
    
    strategy_t s0 = strat[adj[death][0]];
    if (strat[adj[death][1]] == s0 && 
        strat[adj[death][2]] == s0 && 
        strat[adj[death][3]] == s0) {
        
        strategy_t old_state = strat[death];
        strat[death] = s0;
        return s0 - old_state;
    }

    double fitness[K];
    double fitness_sum = 0.0;
    int neighbors[K];

    for (int i = 0; i < K; i++) {
        int nei = adj[death][i];
        neighbors[i] = nei;
        double payoff = get_payoff_fast(nei, strat, nB, nC, B_val);
        fitness[i] = fast_exp(DELTA * payoff);
        fitness_sum += fitness[i];
    }

    double r = rand_double(rng) * fitness_sum;
    double cum = 0.0;
    int chosen = 0;
    for (int i = 0; i < K; i++) {
        cum += fitness[i];
        if (r <= cum) { chosen = i; break; }
    }

    strategy_t old_state = strat[death];
    strategy_t new_state = strat[neighbors[chosen]];
    strat[death] = new_state;
    return new_state - old_state;
}

// --- Parallel Simulation ---
SimResult simulate_parallel(double B_val, double thetaB, double thetaC) {
    SimResult total_res = {0.0, 0, 0};
    double global_sum_pC = 0.0;
    int global_survived = 0;
    
    long long reduce_count_0 = 0;
    long long reduce_count_1 = 0;

    double start_time = omp_get_wtime();

    #pragma omp parallel reduction(+:global_sum_pC, global_survived, reduce_count_0, reduce_count_1)
    {
        int thread_id = omp_get_thread_num();

        strategy_t *local_strategy = (strategy_t*)malloc(N * sizeof(strategy_t));
        double *local_noiseB = (double*)malloc(N * sizeof(double));
        double *local_noiseC = (double*)malloc(N * sizeof(double));
        
        RngState rng;
        init_rng(&rng, (uint32_t)(time(NULL) ^ (thread_id + 1) * 999983));

        #pragma omp for
        for (int tr = 0; tr < TRIALS; tr++) {
            // Init
            int C_count = 0;
            for (int i = 0; i < N; i++) {
                if (rand_double(&rng) <= 0.5) {
                    local_strategy[i] = 1;
                    C_count++;
                } else {
                    local_strategy[i] = 0;
                }
            }
            // ★ ノイズ初期化 (ThetaB=0なら高速)
            initialize_noise_local(local_noiseB, local_noiseC, thetaB, thetaC, &rng);

            bool absorbed = false;
            
            // Burn-in
            for (int t = 0; t < BURN_IN_STEPS; t++) {
                if (thread_id == 0 && (t & PROGRESS_MASK) == 0) {
                    double elapsed = omp_get_wtime() - start_time;
                    double progress = (double)t / BURN_IN_STEPS * 100.0;
                    printf("\r    [Thread 0] Burn-in: %.1f%% (Trial %d) | Time: %.0fs", progress, tr+1, elapsed);
                    fflush(stdout);
                }

                int change = update_local(local_strategy, local_noiseB, local_noiseC, B_val, &rng);
                C_count += change;
                if (C_count == 0) { reduce_count_0++; absorbed = true; break; }
                if (C_count == N) { reduce_count_1++; absorbed = true; break; }
            }

            // Measure
            if (!absorbed) {
                long long sum_steps = 0;
                for (int t = 0; t < MEASURE_STEPS; t++) {
                    if (thread_id == 0 && (t & PROGRESS_MASK) == 0) {
                        double elapsed = omp_get_wtime() - start_time;
                        double progress = (double)t / MEASURE_STEPS * 100.0;
                        printf("\r    [Thread 0] Measure: %.1f%% (Trial %d) | Time: %.0fs", progress, tr+1, elapsed);
                        fflush(stdout);
                    }

                    int change = update_local(local_strategy, local_noiseB, local_noiseC, B_val, &rng);
                    C_count += change;
                    if (C_count == 0) { reduce_count_0++; absorbed = true; break; }
                    if (C_count == N) { reduce_count_1++; absorbed = true; break; }
                    sum_steps += C_count;
                }
                if (!absorbed) {
                    double avg = (double)sum_steps / ((double)MEASURE_STEPS * N);
                    global_sum_pC += avg;
                    global_survived++;
                }
            }
        }
        free(local_strategy);
        free(local_noiseB);
        free(local_noiseC);
    }
    
    printf("\r                                                                 \r");

    if (global_survived > 0) {
        total_res.qsd_pC = global_sum_pC / global_survived;
    } else {
        total_res.qsd_pC = 0.0;
    }
    total_res.count_0 = (int)reduce_count_0;
    total_res.count_1 = (int)reduce_count_1;

    return total_res;
}

int main() {
    load_adjacency_list("adjacency_list.txt");

    const char *outfile = "phase_diagram_fixedB.txt";
    FILE *fp = fopen(outfile, "a");
    if (!fp) { perror("Cannot open output file"); exit(1); }
    
    fprintf(fp, "ThetaB ThetaC ThetaC_Sq B QSD_pC Count_0 Count_1\n");
    fflush(fp);

    printf("=== Phase Diagram (Fixed ThetaB=0, Variable ThetaC) ===\n");
    #pragma omp parallel
    {
        #pragma omp master
        printf("Threads: %d\n", omp_get_num_threads());
    }

    // ★ ThetaB は 0 で固定
    double thetaB = 0.0;

    // ★ ThetaC の分散(Sq)を 0 から 36 まで 2 ずつ増やす
    for (int tc_sq = 0; tc_sq <= 36; tc_sq += 2) {

        double thetaC = sqrt((double)tc_sq);

        for (double b_val = 1.0; b_val <= 5.0 + 1e-9; b_val += 0.1) {

            printf("Running: ThetaC_Sq=%d (ThetaC=%.2f), B=%.2f\n", tc_sq, thetaC, b_val);

            double start = omp_get_wtime();
            SimResult res = simulate_parallel(b_val, thetaB, thetaC);
            double end = omp_get_wtime();

            printf("  -> QSD=%.4f (%.2fs)\n", res.qsd_pC, end - start);
            
            fprintf(fp, "%.2f %.4f %d %.2f %.6f %d %d\n", 
                    thetaB, thetaC, tc_sq, b_val, res.qsd_pC, res.count_0, res.count_1);
            fflush(fp);
        }
        fprintf(fp, "\n");
    }

    fclose(fp);
    printf("\nAll Done! Data saved to %s\n", outfile);

    return 0;
}