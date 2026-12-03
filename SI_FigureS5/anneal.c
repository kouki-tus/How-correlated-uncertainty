#include <stdio.h>
#include <stdlib.h>
#include <stdbool.h>
#include <time.h>
#include <math.h>
#include <string.h> /* memset */

/* ====== 出力制御：①定着率 + ④pビン集計のみ ====== */
#define SAMPLE_STRIDE 10 /* 等間隔サンプリング間隔（ビン集計用） */

/* pビン（条件付き時間平均 ⟨·⟩_{t|p}） */
#define BIN_WIDTH 0.01   /* pのビン幅 */
#define MIN_BIN_COUNT 50 /* このサンプル未満のビンは出力しない */
#define NBINS ((int)(1.0 / BIN_WIDTH) + 1)
/* ================================================ */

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

/* === pビン集計用（⟨·⟩_{t|p}） === */
typedef struct
{
    double sum_covB, sum_covC;
    double sum_ppDeltaB, sum_ppDeltaC; /* p(1-p)ΔB / p(1-p)ΔC */
    double sum_p;                      /* 参考: ビン内のpの平均 */
    double sum_meanXiB, sum_meanXiC;   /* ξの母集団平均の監視（理想は≈0） */
    long cnt;
} BinAcc;

/* 標準正規分布（Box-Muller法） */
static double rand_normal()
{
    static int has_spare = 0;
    static double spare;
    if (has_spare)
    {
        has_spare = 0;
        return spare;
    }
    has_spare = 1;
    double u, v, s;
    do
    {
        u = (rand() / (double)RAND_MAX) * 2.0 - 1.0;
        v = (rand() / (double)RAND_MAX) * 2.0 - 1.0;
        s = u * u + v * v;
    } while (s >= 1.0 || s == 0.0);
    s = sqrt(-2.0 * log(s) / s);
    spare = v * s;
    return u * s;
}

/* ノイズの初期化（個体ごとに一度だけ生成） */
void initialize_individual_noise(double Bmean, double thetaB, double thetaC)
{
    double sumB = 0.0, sumC = 0.0;
    for (int i = 0; i < N; i++)
    {
        individual_noise_B[i] = thetaB * rand_normal();
        individual_noise_C[i] = thetaC * rand_normal();
        sumB += individual_noise_B[i];
        sumC += individual_noise_C[i];
    }
    /* センターリング */
    double meanB = sumB / N, meanC = sumC / N;
    for (int i = 0; i < N; i++)
    {
        individual_noise_B[i] -= meanB;
        individual_noise_C[i] -= meanC;
    }
    /* 分散再スケーリング（両方） */
    double varB = 0.0, varC = 0.0;
    for (int i = 0; i < N; i++)
    {
        varB += individual_noise_B[i] * individual_noise_B[i];
        varC += individual_noise_C[i] * individual_noise_C[i];
    }
    varB /= N;
    varC /= N;
    double scaleB = (thetaB > 0.0 && varB > 0.0) ? (thetaB / sqrt(varB)) : 1.0;
    double scaleC = (thetaC > 0.0 && varC > 0.0) ? (thetaC / sqrt(varC)) : 1.0;
    for (int i = 0; i < N; i++)
    {
        individual_noise_B[i] *= scaleB;
        individual_noise_C[i] *= scaleC;
    }
    /* 確認出力 */
    // double meanB2 = 0.0, meanC2 = 0.0, varB2 = 0.0, varC2 = 0.0;
    // for (int i = 0; i < N; i++)
    // {
    //     meanB2 += individual_noise_B[i];
    //     meanC2 += individual_noise_C[i];
    // }
    // meanB2 /= N;
    // meanC2 /= N;
    // for (int i = 0; i < N; i++)
    // {
    //     varB2 += (individual_noise_B[i] - meanB2) * (individual_noise_B[i] - meanB2);
    //     varC2 += (individual_noise_C[i] - meanC2) * (individual_noise_C[i] - meanC2);
    // }
    // varB2 /= N;
    // varC2 /= N;
    // printf("[B] mean = %.6f, var = %.6f\n", meanB2, varB2);
    // printf("[C] mean = %.6f, var = %.6f\n", meanC2, varC2);
}

/* ネットワーク読み込み */
void load_adjacency_list(const char *filename)
{
    FILE *fp = fopen(filename, "r");
    if (!fp)
    {
        printf("Failed to open adjacency list file: %s\n", filename);
        exit(1);
    }
    for (int i = 0; i < N; i++)
        for (int j = 0; j < K; j++)
            if (fscanf(fp, "%d", &adj[i][j]) != 1)
            {
                printf("Error reading at node %d\n", i);
                exit(1);
            }
    fclose(fp);
}

/* 利得計算（個体ごとの固定ノイズを使用） */
double get_payoff_with_noise(int i)
{
    double payoff = 0.0;
    for (int j = 0; j < K; j++)
    {
        int nei = adj[i][j];
        if (strategy[i] == 1 && strategy[nei] == 1)
        {
            payoff += (B - C_COST) + individual_noise_B[i] - individual_noise_C[i];
        }
        else if (strategy[i] == 1 && strategy[nei] == 0)
        {
            payoff += -C_COST - individual_noise_C[i];
        }
        else if (strategy[i] == 0 && strategy[nei] == 1)
        {
            payoff += B + individual_noise_B[i];
        }
    }
    return payoff;
}

/* 相関を1回分計算：Cov(C,xiB), Cov(C,xiC), ΔB, ΔC, p, meanXiB, meanXiC */
static inline void compute_correlations_once(double *covB, double *covC,
                                             double *DeltaB, double *DeltaC,
                                             double *p_out,
                                             double *meanXiB_out,
                                             double *meanXiC_out)
{
    int nC = 0, nD = 0;
    double sumCxiB = 0.0, sumCxiC = 0.0;
    double sumB_C = 0.0, sumB_D = 0.0;
    double sumC_C = 0.0, sumC_D = 0.0;
    double meanXiB = 0.0, meanXiC = 0.0;

    for (int i = 0; i < N; i++)
    {
        int Ci = strategy[i]; /* 0 or 1 */
        if (Ci)
        {
            nC++;
            sumCxiB += individual_noise_B[i];
            sumCxiC += individual_noise_C[i];
            sumB_C += individual_noise_B[i];
            sumC_C += individual_noise_C[i];
        }
        else
        {
            nD++;
            sumB_D += individual_noise_B[i];
            sumC_D += individual_noise_C[i];
        }
        meanXiB += individual_noise_B[i];
        meanXiC += individual_noise_C[i];
    }
    double p = (double)nC / N;
    meanXiB /= N;
    meanXiC /= N;

    /* Cov(C, xi) = E[C*xi] - E[C]E[xi];  E[C*xi] = (1/N)*sum_{i in C} xi_i */
    double ECxiB = (nC > 0) ? (sumCxiB / N) : 0.0;
    double ECxiC = (nC > 0) ? (sumCxiC / N) : 0.0;
    *covB = ECxiB - p * meanXiB;
    *covC = ECxiC - p * meanXiC;

    /* Δ = E[xi|C] - E[xi|D]（C, D のどちらかが0なら未定義→0） */
    *DeltaB = (nC > 0 && nD > 0) ? (sumB_C / nC - sumB_D / nD) : 0.0;
    *DeltaC = (nC > 0 && nD > 0) ? (sumC_C / nC - sumC_D / nD) : 0.0;

    if (p_out)
        *p_out = p;
    if (meanXiB_out)
        *meanXiB_out = meanXiB;
    if (meanXiC_out)
        *meanXiC_out = meanXiC;
}

/* p をビン番号に変換（0..NBINS-1 にクリップ） */
static inline int p_to_bin(double p)
{
    int b = (int)floor(p / BIN_WIDTH);
    if (b < 0)
        b = 0;
    if (b >= NBINS)
        b = NBINS - 1;
    return b;
}

/* Death-Birth更新 */
int update_with_local_shared_noise(double thetaB, double thetaC)
{
    int death = rand() % N;

    /* 早期判定：死亡ノード近傍が全て同じ戦略なら、利得計算をスキップ */
    int s0 = strategy[adj[death][0]];
    bool all_same = true;
    for (int i = 1; i < K; i++)
    {
        if (strategy[adj[death][i]] != s0)
        {
            all_same = false;
            break;
        }
    }
    if (all_same)
    {
        int old_state = strategy[death];
        int new_state = s0;
        strategy[death] = new_state;
        return new_state - old_state; // +1(D->C), -1(C->D), 0(不変)
    }

    double fitness_sum = 0.0;
    double fitness[K];
    int neighbors[K];

    for (int i = 0; i < K; i++)
    {
        int nei = adj[death][i];
        neighbors[i] = nei;
        double payoff = get_payoff_with_noise(nei);
        fitness[i] = exp(DELTA * payoff);
        fitness_sum += fitness[i];
    }

    double r = ((double)rand() / RAND_MAX) * fitness_sum;
    double cum = 0.0;
    int chosen = 0;
    for (int i = 0; i < K; i++)
    {
        cum += fitness[i];
        if (r <= cum)
        {
            chosen = i;
            break;
        }
    }

    int old_state = strategy[death];             // 0: D, 1: C
    int new_state = strategy[neighbors[chosen]]; // 0 or 1
    strategy[death] = new_state;

    return new_state - old_state; // +1(D->C), -1(C->D), 0(不変)
}

/* 協力者定着率 + pビン集計（rhoC） */
double simulate_rhoC_with_noise(double thetaB, double thetaC, int sample)
{
    int success = 0;
    static long global_step = 0; /* 等間隔サンプリング用 */
    BinAcc bins[NBINS];
    memset(bins, 0, sizeof(bins));

    for (int run = 0; run < RUNS; run++)
    {
        if (run % 100 == 0)
        {
            fprintf(stderr, "[rhoC] %.2f%%\r", run / (double)RUNS * 100.0);
        }

        for (int i = 0; i < N; i++)
            strategy[i] = 0;
        strategy[rand() % N] = 1;

        int C_count = 1;
        while (1)
        {
            if (C_count == 0 || C_count == N)
                break;
            C_count += update_with_local_shared_noise(thetaB, thetaC);

            /* 非吸収 & 等間隔サンプル時のみ記録（pビン） */
            global_step++;
            if (C_count > 0 && C_count < N && (global_step % SAMPLE_STRIDE) == 0)
            {
                double covB, covC, dB, dC, pnow, meanXiB, meanXiC;
                compute_correlations_once(&covB, &covC, &dB, &dC, &pnow, &meanXiB, &meanXiC);
                int b = p_to_bin(pnow);
                bins[b].sum_covB += covB;
                bins[b].sum_covC += covC;
                bins[b].sum_ppDeltaB += pnow * (1.0 - pnow) * dB;
                bins[b].sum_ppDeltaC += pnow * (1.0 - pnow) * dC;
                bins[b].sum_p += pnow;
                bins[b].sum_meanXiB += meanXiB;
                bins[b].sum_meanXiC += meanXiC;
                bins[b].cnt += 1;
            }
            if (global_step%5==0){
                initialize_individual_noise(B,thetaB,thetaC);
            }
        }
        if (C_count == N)
            success++;
    }
    printf("\n");

    /* pビン結果を書き出し（⟨·⟩_{t|p}） */
    {
        char binfile[256];
        snprintf(binfile, sizeof(binfile),
                 "bins_thetaB_%.2f_thetaC_%.2f_B_%.2f_rhoC_%d.txt", thetaB, thetaC, B, sample);
        FILE *bf = fopen(binfile, "w");
        if (bf)
        {
            fprintf(bf, "# p_bin_center  <CovB>  <CovC>  <p(1-p)ΔB>  <p(1-p)ΔC>  count  <meanXiB>  <meanXiC>\n");
            for (int b = 0; b < NBINS; b++)
            {
                if (bins[b].cnt >= MIN_BIN_COUNT)
                {
                    double p_center = (b + 0.5) * BIN_WIDTH;
                    double cB = bins[b].sum_covB / bins[b].cnt;
                    double cC = bins[b].sum_covC / bins[b].cnt;
                    double ppB = bins[b].sum_ppDeltaB / bins[b].cnt;
                    double ppC = bins[b].sum_ppDeltaC / bins[b].cnt;
                    double mXB = bins[b].sum_meanXiB / bins[b].cnt;
                    double mXC = bins[b].sum_meanXiC / bins[b].cnt;
                    fprintf(bf, "%.6f %.6e %.6e %.6e %.6e %ld %.3e %.3e\n",
                            p_center, cB, cC, ppB, ppC, bins[b].cnt, mXB, mXC);
                }
            }
            fclose(bf);
        }
    }

    return (double)success / RUNS;
}

/* 裏切り者定着率 + pビン集計（rhoD） */
double simulate_rhoD_with_noise(double thetaB, double thetaC, int sample)
{
    int success = 0;
    static long global_step = 0; /* 等間隔サンプリング用 */
    BinAcc bins[NBINS];
    memset(bins, 0, sizeof(bins));

    for (int run = 0; run < RUNS; run++)
    {
        if (run % 100 == 0)
        {
            fprintf(stderr, "[rhoD] %.2f%%\r", run / (double)RUNS * 100.0);
        }

        for (int i = 0; i < N; i++)
            strategy[i] = 1;
        strategy[rand() % N] = 0;

        int D_count = 1;
        while (1)
        {
            if (D_count == 0 || D_count == N)
                break;
            D_count -= update_with_local_shared_noise(thetaB, thetaC);

            global_step++;
            if (D_count > 0 && D_count < N && (global_step % SAMPLE_STRIDE) == 0)
            {
                double covB, covC, dB, dC, pnow, meanXiB, meanXiC;
                compute_correlations_once(&covB, &covC, &dB, &dC, &pnow, &meanXiB, &meanXiC);
                int b = p_to_bin(pnow);
                bins[b].sum_covB += covB;
                bins[b].sum_covC += covC;
                bins[b].sum_ppDeltaB += pnow * (1.0 - pnow) * dB;
                bins[b].sum_ppDeltaC += pnow * (1.0 - pnow) * dC;
                bins[b].sum_p += pnow;
                bins[b].sum_meanXiB += meanXiB;
                bins[b].sum_meanXiC += meanXiC;
                bins[b].cnt += 1;
            }
            if (global_step%5==0){
                initialize_individual_noise(B,thetaB,thetaC);
            }
        }
        if (D_count == N)
            success++;
    }
    printf("\n");

    /* pビン結果（rhoD） */
    {
        char binfile[256];
        snprintf(binfile, sizeof(binfile),
                 "bins_thetaB_%.2f_thetaC_%.2f_B_%.2f_rhoD_%d.txt", thetaB, thetaC, B, sample);
        FILE *bf = fopen(binfile, "w");
        if (bf)
        {
            fprintf(bf, "# p_bin_center  <CovB>  <CovC>  <p(1-p)ΔB>  <p(1-p)ΔC>  count  <meanXiB>  <meanXiC>\n");
            for (int b = 0; b < NBINS; b++)
            {
                if (bins[b].cnt >= MIN_BIN_COUNT)
                {
                    double p_center = (b + 0.5) * BIN_WIDTH;
                    double cB = bins[b].sum_covB / bins[b].cnt;
                    double cC = bins[b].sum_covC / bins[b].cnt;
                    double ppB = bins[b].sum_ppDeltaB / bins[b].cnt;
                    double ppC = bins[b].sum_ppDeltaC / bins[b].cnt;
                    double mXB = bins[b].sum_meanXiB / bins[b].cnt;
                    double mXC = bins[b].sum_meanXiC / bins[b].cnt;
                    fprintf(bf, "%.6f %.6e %.6e %.6e %.6e %ld %.3e %.3e\n",
                            p_center, cB, cC, ppB, ppC, bins[b].cnt, mXB, mXC);
                }
            }
            fclose(bf);
        }
    }

    return (double)success / RUNS;
}

int main()
{
    srand((unsigned)time(NULL));
    load_adjacency_list("adjacency_list.txt");

    double thetaC_list[] = {4};
    double thetaB_list[] = {4};
    int num_cases = sizeof(thetaB_list) / sizeof(thetaB_list[0]);

    char filename[256];

    for (int case_idx = 0; case_idx < num_cases; case_idx++)
    {
        double thetaB = thetaB_list[case_idx];
        double thetaC = thetaC_list[case_idx];
        printf("=== θB = %.2f, θC = %.2f ===\n", thetaB, thetaC);

        int n = 0;
        while (n < 10)
        {
            snprintf(filename, sizeof(filename),
                     "result_disorder18_in_thetaB_%.2f_thetaC_%.2f_%d.txt", thetaB, thetaC,n);
            FILE *fp = fopen(filename, "a");
            if (!fp)
            {
                printf("Error opening file: %s\n", filename);
                continue;
            }
            for (B = 2.4; B <= 4.2 + 1e-10; B += 0.2)
            {
                printf("Simulating B = %.2f\n", B);
                initialize_individual_noise(B, thetaB, thetaC);

                /* ④：pビン集計（rhoC, rhoD で別々にファイル出力） */
                double rhoC = simulate_rhoC_with_noise(thetaB, thetaC, n);
                double rhoD = simulate_rhoD_with_noise(thetaB, thetaC, n);

                /* ①：定着率ファイルに追記 */
                printf("B = %.2f, rhoC = %.4f, rhoD = %.4f\n", B, rhoC, rhoD);
                fprintf(fp, "%d %.2f %.4f %.4f\n", n, B, rhoC, rhoD);
                fflush(fp);

                if (rhoC - rhoD > 0.005)
                    break;
            }
            fclose(fp);
            printf("Saved: %s\n\n", filename);
            n++;
        }
    }
    return 0;
}
