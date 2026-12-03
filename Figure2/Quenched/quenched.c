#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <time.h>
#include <math.h>

#define N 400
#define K 4
#define RUNS 100000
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

// ノイズの初期化（個体ごとに一度だけ生成）
void initialize_individual_noise(double thetaB, double thetaC)
{
    double sumB = 0.0, sumC = 0.0;

    for (int i = 0; i < N; i++) {
        individual_noise_B[i] = thetaB * rand_normal();
        individual_noise_C[i] = thetaC * rand_normal();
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
        // varC += individual_noise_C[i] * individual_noise_C[i];
    }
    varB /= N;
    varC /= N;
    double scaleB = thetaB / sqrt(varB);
    // double scaleC = thetaC / sqrt(varC);
    for (int i = 0; i < N; i++) {
        individual_noise_B[i] *= scaleB;
        // individual_noise_C[i] *= scaleC;
    }
// #endif

    // --- 平均と分散を再計算して表示 ---
    double sumB2 = 0.0, sumC2 = 0.0;
    double meanB2 = 0.0, meanC2 = 0.0;
    for (int i = 0; i < N; i++) {
        meanB2 += individual_noise_B[i];
        meanC2 += individual_noise_C[i];
        sumB2 += individual_noise_B[i] * individual_noise_B[i];
        sumC2 += individual_noise_C[i] * individual_noise_C[i];
    }
    meanB2 /= N;
    meanC2 /= N;
    double varB2 = 0.0, varC2 = 0.0;
    for (int i = 0; i < N; i++) {
        varB2 += (individual_noise_B[i] - meanB2) * (individual_noise_B[i] - meanB2);
        varC2 += (individual_noise_C[i] - meanC2) * (individual_noise_C[i] - meanC2);
    }
    varB2 /= N;
    varC2 /= N;

    printf("[B] mean = %.6f, var = %.6f\n", meanB2, varB2);
    printf("[C] mean = %.6f, var = %.6f\n", meanC2, varC2);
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

// プログレスバー表示
void print_progress(int cur, int tot) {
    static int last_percent = -1;
    int percent = (int)((double)cur / tot * 100);
    if (percent != last_percent) {
        last_percent = percent;
        int w = 40, pos = (percent * w) / 100;
        printf("[");
        for (int i = 0; i < w; i++) putchar(i < pos ? '=' : (i == pos ? '>' : ' '));
        printf("] %3d%%\r", percent);
    }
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

// Death-Birth更新
void update_with_noise() {
    int death = rand() % N;
    double fitness_sum = 0.0;
    double fitness[K];

    for (int i = 0; i < K; i++) {
        int nei = adj[death][i];
        double payoff = get_payoff_with_noise(nei);
        fitness[i] = exp(DELTA * payoff);
        fitness_sum += fitness[i];
    }

    double r = ((double)rand() / RAND_MAX) * fitness_sum;
    double cum = 0.0;
    for (int i = 0; i < K; i++) {
        cum += fitness[i];
        if (r <= cum) {
            strategy[death] = strategy[adj[death][i]];
            break;
        }
    }
}

// 協力者定着率の計算
double simulate_rhoC_with_noise(double thetaB, double thetaC) {
    int success = 0;
    for (int run = 0; run < RUNS; run++) {
        // print_progress(run + 1, RUNS);
        if (run%100==0){
            fprintf(stderr,"\rProgress: %d/%d (%.2f%%)",run,RUNS,100.0*(run+1)/RUNS);
        }
        
        // initialize_individual_noise(thetaB, thetaC);
        
        for (int i = 0; i < N; i++) strategy[i] = 0;
        strategy[rand()%N] = 1;

        int C_count;
        while (1) {
            C_count = 0;
            for (int i = 0; i < N; i++) if (strategy[i] == 1) C_count++;
            if (C_count == 0 || C_count == N) break;
            update_with_noise();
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
        // print_progress(run + 1, RUNS);
        if (run%100==0){
            fprintf(stderr,"\rProgress: %d/%d (%.2f%%)",run,RUNS,100.0*(run+1)/RUNS);
        }
        // initialize_individual_noise(thetaB, thetaC);

        for (int i = 0; i < N; i++) strategy[i] = 1;
        strategy[rand()%N] = 0;

        int D_count;
        while (1) {
            D_count = 0;
            for (int i = 0; i < N; i++) if (strategy[i] == 0) D_count++;
            // printf("%d\n",D_count);
            if (D_count == 0 || D_count == N) break;
            update_with_noise();
        }
        if (D_count == N) success++;
    }
    printf("\n");
    return (double)success / RUNS;
}

int main() {
    srand(time(NULL));
    load_adjacency_list("adjacency_list.txt");

    double thetaC_list[] = {0};
    double thetaB_list[] = {6};
    int num_cases = sizeof(thetaB_list) / sizeof(thetaB_list[0]);

    char filename[256];

    for (int case_idx = 0; case_idx < num_cases; case_idx++) {
        double thetaB = thetaB_list[case_idx];
        double thetaC = thetaC_list[case_idx];

        snprintf(filename, sizeof(filename),
                 "result_thetaB_%.2f_thetaC_%.2f.txt", thetaB, thetaC);
        FILE *fp = fopen(filename, "a");
        if (!fp) {
            printf("Error opening file: %s\n", filename);
            continue;
        }
        initialize_individual_noise(thetaB, thetaC);

        printf("=== θB = %.2f, θC = %.2f ===\n", thetaB, thetaC);

        for (B = 2.6; B <= 5.0; B += 0.2) {
            printf("Simulating B = %.2f\n", B);
            double rhoC = simulate_rhoC_with_noise(thetaB, thetaC);
            double rhoD = simulate_rhoD_with_noise(thetaB, thetaC);
            printf("B = %.2f, rhoC = %.4f, rhoD = %.4f\n", B, rhoC, rhoD);
            fprintf(fp, "%.2f %.4f %.4f\n", B, rhoC, rhoD);
            fflush(fp);
            if (rhoC-rhoD>0.005) break;
        }

        fclose(fp);
        printf("Saved: %s\n\n", filename);
    }

    return 0;
}
