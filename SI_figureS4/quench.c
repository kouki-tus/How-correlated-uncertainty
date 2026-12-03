#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <time.h>
#include <math.h>

#define N 1000
#define K 4
#define RUNS 1000000
#define DELTA 0.01
#define C_COST 1.0
double B = 2.0;

int adj[N][K];
int strategy[N]; // 0: D, 1: C
double individual_noise_B[N];
double individual_noise_C[N];

// 標準正規分布（Box-Muller法）
double rand_normal() {
    static int has_spare = 0;
    static double spare;
    if (has_spare) {
        has_spare = 0;
        return spare;
    }
    has_spare = 1;
    double u, v, s;
    do {
        u = (rand() / ((double) RAND_MAX)) * 2.0 - 1.0;
        v = (rand() / ((double) RAND_MAX)) * 2.0 - 1.0;
        s = u * u + v * v;
    } while (s >= 1.0 || s == 0.0);
    s = sqrt(-2.0 * log(s) / s);
    spare = v * s;
    return u * s;
}
/* 一様(0,1) */
static inline double randu() {
    return (double)rand() / ((double)RAND_MAX + 1.0);
}

// ノイズの初期化（個体ごとに一度だけ生成）
void initialize_individual_noise(double thetaB, double thetaC)
{
    double sumB = 0.0, sumC = 0.0;

    for (int i = 0; i < N; i++) {
        individual_noise_C[i] = thetaC*rand_normal();
        individual_noise_B[i] = thetaB*rand_normal();
        sumB += individual_noise_B[i];
        sumC += individual_noise_C[i];
    }

    // センターリング
    double meanB = sumB / N;
    double meanC = sumC / N;
    for (int i = 0; i < N; i++) {
        individual_noise_B[i] -= meanB;
        individual_noise_C[i] -= meanC;
    }

    // --- 分散再スケーリング部（必要なら有効化） ---
// #if 0
    double varB = 0.0, varC = 0.0;
    for (int i = 0; i < N; i++) {
        varB += individual_noise_B[i] * individual_noise_B[i];
        varC += individual_noise_C[i] * individual_noise_C[i];
    }
    varB /= N;
    varC /= N;
    double scaleB = (thetaB > 0) ? (thetaB / sqrt(varB)) : 0.0;
    double scaleC = (thetaC > 0) ? (thetaC / sqrt(varC)) : 0.0;
    for (int i = 0; i < N; i++) {
        individual_noise_B[i] *= scaleB;
        individual_noise_C[i] *= scaleC;
    }
}


// ネットワーク読み込み
void load_adjacency_list(const char *filename) {
    FILE *fp = fopen(filename, "r");
    if (!fp) {
        printf("Failed to open adjacency list file: %s\n", filename);
        exit(1);
    }
    for (int i = 0; i < N; i++)
        for (int j = 0; j < K; j++)
            if (fscanf(fp, "%d", &adj[i][j]) != 1) {
                printf("Error reading at node %d\n", i);
                exit(1);
            }
    fclose(fp);
}

// 利得計算（個体ごとの固定ノイズを使用）
double get_payoff_with_noise(int i) {
    double payoff = 0.0;
    for (int j = 0; j < K; j++) {
        int nei = adj[i][j];
        if (strategy[i] == 1 && strategy[nei] == 1) {
            payoff += (B - C_COST) + individual_noise_B[i] - individual_noise_C[i];
        } else if (strategy[i] == 1 && strategy[nei] == 0) {
            payoff += -C_COST - individual_noise_C[i];
        } else if (strategy[i] == 0 && strategy[nei] == 1) {
            payoff += B + individual_noise_B[i];
        }
    }
    return payoff;
}

// Death-Birth更新（死亡個体の近傍だけに同じノイズを割り当て）
// 返り値: この更新での C 個体数の増減 ( +1: D->C / -1: C->D / 0: 変化なし )
int update_with_local_shared_noise(double thetaB, double thetaC) {
    int death = rand() % N;

    // ---- 早期判定：死亡ノードの近傍が全て同じ戦略なら、利得計算をスキップ ----
    int s0 = strategy[adj[death][0]];
    bool all_same = true;
    for (int i = 1; i < K; i++) {
        if (strategy[adj[death][i]] != s0) { all_same = false; break; }
    }

    // （もし「死亡ノード自身も同じ」を条件に含めたい場合は、以下1行を有効化）
    // all_same = all_same && (strategy[death] == s0);

    if (all_same) {
        int old_state = strategy[death];
        int new_state = s0;             // 近傍が全同一なので、誰が選ばれてもこの値に決まる
        strategy[death] = new_state;
        return new_state - old_state;   // +1(D->C), -1(C->D), 0(不変)
    }
    // -----------------------------------------------------------------------

    // ここから通常処理（利得→適応度→ルーレット選択）
    // このステップの近隣用ノイズを一度だけ生成

    double fitness_sum = 0.0;
    double fitness[K];
    int neighbors[K];

    for (int i = 0; i < K; i++) {
        int nei = adj[death][i];
        neighbors[i] = nei;
        double payoff = get_payoff_with_noise(nei);
        fitness[i] = exp(DELTA * payoff);
        fitness_sum += fitness[i];
    }

    double r = ((double)rand() / RAND_MAX) * fitness_sum;
    double cum = 0.0;
    int chosen = 0;
    for (int i = 0; i < K; i++) {
        cum += fitness[i];
        if (r <= cum) { chosen = i; break; }
    }

    int old_state = strategy[death];                 // 0: D, 1: C
    int new_state = strategy[neighbors[chosen]];     // 0 or 1
    strategy[death] = new_state;

    return new_state - old_state; // +1(D->C), -1(C->D), 0(不変)
}

// 協力者定着率の計算
double simulate_rhoC_with_noise(double thetaB, double thetaC) {
    int success = 0;
    for (int run = 0; run < RUNS; run++) {
        initialize_individual_noise(thetaB, thetaC);
        if (run%1000==0){
        fprintf(stderr,"%.2f%%\r",run/(double)RUNS*100);
        }

        for (int i = 0; i < N; i++) strategy[i] = 0;
        strategy[rand() % N] = 1;

        int C_count=1;
        while (1) {
            if (C_count == 0 || C_count == N) break;
            C_count+=update_with_local_shared_noise(thetaB, thetaC);
        }
        if (C_count == N) success++;
    }
    printf("\n");
    return (double)success / RUNS;
}


// 裏切り者定着率の計算
double simulate_rhoD_with_noise(double thetaB, double thetaC) {
    int success = 0;
    for (int run = 0; run < RUNS; run++) {
        initialize_individual_noise(thetaB, thetaC);
        if (run%1000==0){
        fprintf(stderr,"%.2f%%\r",run/(double)RUNS*100);
        }

        for (int i = 0; i < N; i++) strategy[i] = 1;
        strategy[rand() % N] = 0;

        int D_count=1;
        while (1) {
            if (D_count == 0 || D_count == N) break;
            D_count-=update_with_local_shared_noise(thetaB, thetaC);
        }
        if (D_count == N) success++;
    }
    printf("\n");
    return (double)success / RUNS;
}

int main() {
    srand(time(NULL));
    load_adjacency_list("adjacency_list.txt");

    double thetaC_list[] = {2,4,6};
    double thetaB_list[] = {0,0,0};
    int num_cases = sizeof(thetaB_list) / sizeof(thetaB_list[0]);

    char filename[256];

    for (int case_idx = 0; case_idx < num_cases; case_idx++) {
        double thetaB = thetaB_list[case_idx];
        double thetaC = thetaC_list[case_idx];

        snprintf(filename, sizeof(filename),
                 "result_disorder5_thetaB_%.2f_thetaC_%.2f.txt", thetaB, thetaC);
        FILE *fp = fopen(filename, "a");
        if (!fp) {
            printf("Error opening file: %s\n", filename);
            continue;
        }
        

        printf("=== θB = %.2f, θC = %.2f ===\n", thetaB, thetaC);

        for (B =1.5; B <= 5.1+1e-10; B += 0.5) {
            printf("Simulating B = %.2f\n", B);
            double rhoC = simulate_rhoC_with_noise(thetaB, thetaC);
            double rhoD = simulate_rhoD_with_noise(thetaB, thetaC);
            printf("B = %.2f, rhoC = %.4f, rhoD = %.4f\n", B, rhoC, rhoD);
            fprintf(fp, "%.2f %.4f %.4f\n", B, rhoC, rhoD);
            fflush(fp);
            // if (rhoC-rhoD>0.01) break;
        }

        fclose(fp);
        printf("Saved: %s\n\n", filename);
    }

    return 0;
}