// GEMM 4단계(Naive, RB4, RT, F16) kernel 을 ViT-B/16 100장의 행렬 크기로 같은 조건에서 번갈아 잰다. F16 의 kernel 이름은 gemm_f32 다.
// 각 kernel 의 시간은 OpenCL profiling event (GPU 에서 실제로 돈 시간)이고, 값은 CPU 에서 double 로 계산한 기준과 대조한다.
// 쓰는 법: gemm_ladder_bench.exe [반복 횟수=5] [k_*.cl 폴더=.] [결과 json 경로]
#define _CRT_SECURE_NO_WARNINGS
#define CL_TARGET_OPENCL_VERSION 120
#pragma warning(disable : 4996)
#include <CL/cl.h>
#include <immintrin.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CK(e) do { cl_int _e = (e); if (_e != CL_SUCCESS) { printf("OpenCL error %d at line %d\n", _e, __LINE__); exit(1); } } while (0)

typedef struct { const char* name; int M, K, N; int act_legacy, act_final; int count; } Shape;
typedef struct { const char* name; const char* file; const char* kname; int lx, ly, bn, bm; int is_final; } Stage;

// 한 번의 ViT 추론(100장)에서 선형층 GEMM 은 patch embedding 1번 + 12층 x (QKV, out_proj, FC1, FC2)
// act: 0 그대로, 1 GELU, 2 residual 더하기. F16 은 half 로 내보내는 3(QKV)과 GELU 후 half 로 내보내는 1(FC1)을 쓴다
static const Shape shapes[5] = {
    { "conv",     19600,  768,  768, 0, 0,  1 },
    { "qkv",      19700,  768, 2304, 0, 3, 12 },
    { "out_proj", 19700,  768,  768, 2, 2, 12 },
    { "fc1",      19700,  768, 3072, 1, 1, 12 },
    { "fc2",      19700, 3072,  768, 2, 2, 12 },
};
static const Stage stages[4] = {
    { "naive", "k_naive.cl", "gemm_naive", 16, 16,  16,  16, 0 },
    { "rb4",   "k_rb4.cl",   "gemm_rb4",   16,  4,  64,  16, 0 },
    { "rt",    "k_rt.cl",    "gemm_rt",    16, 16, 128, 128, 0 },
    { "final", "k_final.cl", "gemm_f32",  256,  1, 128,   0, 1 },
};
#define NSHAPE 5
#define NSTAGE 4

static unsigned long long rng_state = 88172645463325252ull;
static float frand(void) {                       // [-1, 1)
    rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17;
    return (float)((rng_state >> 40) & 0xFFFFFF) / 8388608.0f - 1.0f;
}
// CPU 의 F16C 명령으로 float 와 half 를 바꾼다 (MSVC 이름). 가장 가까운 half 로 반올림하므로 GPU 의 vstore_half 와 같은 값이다
static unsigned short f2h(float x) { return (unsigned short)(_mm_cvtsi128_si32(_mm_cvtps_ph(_mm_set_ss(x), 0)) & 0xFFFF); }
static float h2f(unsigned short h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h))); }

static char* read_file(const char* dir, const char* name, size_t* len) {
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE* f = fopen(path, "rb");
    if (!f) { printf("cannot open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END); size_t n = (size_t)ftell(f); rewind(f);
    char* s = (char*)malloc(n + 1);
    if (fread(s, 1, n, f) != n) { printf("short read %s\n", path); exit(1); }
    s[n] = 0; fclose(f); *len = n;
    return s;
}

static int cmp_double(const void* a, const void* b) { double x = *(const double*)a, y = *(const double*)b; return (x > y) - (x < y); }
static double median(double* v, int n) { qsort(v, n, sizeof(double), cmp_double); return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]); }

int main(int argc, char** argv) {
    int rounds = (argc > 1) ? atoi(argv[1]) : 5;
    const char* dir = (argc > 2) ? argv[2] : ".";
    const char* json_path = (argc > 3) ? argv[3] : NULL;
    cl_int err;

    // 장치 고르기: NVIDIA GPU 를 먼저 찾는다
    cl_uint np = 0; CK(clGetPlatformIDs(0, NULL, &np));
    cl_platform_id plats[8]; CK(clGetPlatformIDs(np > 8 ? 8 : np, plats, NULL));
    cl_device_id dev = NULL; cl_platform_id plat = NULL;
    for (cl_uint i = 0; i < np && i < 8; i++) {
        cl_device_id d; cl_uint nd = 0;
        if (clGetDeviceIDs(plats[i], CL_DEVICE_TYPE_GPU, 1, &d, &nd) != CL_SUCCESS || nd == 0) continue;
        char vend[256]; clGetDeviceInfo(d, CL_DEVICE_VENDOR, sizeof(vend), vend, NULL);
        if (strstr(vend, "NVIDIA") || dev == NULL) { dev = d; plat = plats[i]; if (strstr(vend, "NVIDIA")) break; }
    }
    if (!dev) { printf("no GPU\n"); return 1; }
    char dname[256], dver[256]; cl_uint cu = 0, mhz = 0;
    clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof(dname), dname, NULL);
    clGetDeviceInfo(dev, CL_DEVICE_VERSION, sizeof(dver), dver, NULL);
    clGetDeviceInfo(dev, CL_DEVICE_MAX_COMPUTE_UNITS, sizeof(cu), &cu, NULL);
    clGetDeviceInfo(dev, CL_DEVICE_MAX_CLOCK_FREQUENCY, sizeof(mhz), &mhz, NULL);
    printf("DEVICE %s | %s | %u compute units | max clock %u MHz | rounds %d\n", dname, dver, cu, mhz, rounds);

    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err); CK(err);
    cl_command_queue q = clCreateCommandQueue(ctx, dev, CL_QUEUE_PROFILING_ENABLE, &err); CK(err);

    cl_program prog[NSTAGE]; cl_kernel kern[NSTAGE];
    for (int s = 0; s < NSTAGE; s++) {
        size_t len; char* src = read_file(dir, stages[s].file, &len);
        prog[s] = clCreateProgramWithSource(ctx, 1, (const char**)&src, &len, &err); CK(err);
        err = clBuildProgram(prog[s], 1, &dev, "", NULL, NULL);
        if (err != CL_SUCCESS) {
            size_t ls; clGetProgramBuildInfo(prog[s], dev, CL_PROGRAM_BUILD_LOG, 0, NULL, &ls);
            char* lg = (char*)malloc(ls + 1); clGetProgramBuildInfo(prog[s], dev, CL_PROGRAM_BUILD_LOG, ls, lg, NULL); lg[ls] = 0;
            printf("build error (%s):\n%s\n", stages[s].name, lg); return 1;
        }
        kern[s] = clCreateKernel(prog[s], stages[s].kname, &err); CK(err);
        free(src);
    }

    double times[NSHAPE][NSTAGE][64];  // [shape][stage][round] ms
    double maxerr[NSHAPE][NSTAGE];
    int pass[NSHAPE][NSTAGE];

    for (int sh = 0; sh < NSHAPE; sh++) {
        const Shape* S = &shapes[sh];
        int M = S->M, K = S->K, N = S->N;
        int Mpad = (M + 127) / 128 * 128 + 4;                         // RB4 는 M 다음 3행까지 읽을 수 있다
        size_t nA = (size_t)Mpad * K, nW = (size_t)K * N, nY = (size_t)Mpad * N;
        printf("SHAPE %s M=%d K=%d N=%d (%.2f GFLOP)\n", S->name, M, K, N, 2.0 * M * N * K / 1e9);
        fflush(stdout);

        float* hA = (float*)malloc(nA * 4); float* hW = (float*)malloc(nW * 4); float* hWt = (float*)malloc(nW * 4);
        float* hb = (float*)malloc((size_t)N * 4); float* hY0 = (float*)malloc(nY * 4);
        unsigned short* hAh = (unsigned short*)malloc(nA * 2); unsigned short* hWh = (unsigned short*)malloc(nW * 2);
        if (!hA || !hW || !hWt || !hb || !hY0 || !hAh || !hWh) { printf("out of host memory\n"); return 1; }
        float wscale = 1.0f / sqrtf((float)K);
        for (size_t i = 0; i < nA; i++) hA[i] = frand();
        for (size_t i = 0; i < nW; i++) hW[i] = frand() * wscale;                   // [N][K]
        for (int n = 0; n < N; n++) for (int k = 0; k < K; k++) hWt[(size_t)k * N + n] = hW[(size_t)n * K + k];   // [K][N]
        for (int i = 0; i < N; i++) hb[i] = frand() * 0.1f;
        for (size_t i = 0; i < nY; i++) hY0[i] = frand();
        for (size_t i = 0; i < nA; i++) hAh[i] = f2h(hA[i]);
        for (size_t i = 0; i < nW; i++) hWh[i] = f2h(hW[i]);

        cl_mem dA = clCreateBuffer(ctx, CL_MEM_READ_ONLY, nA * 4, NULL, &err); CK(err);
        cl_mem dWt = clCreateBuffer(ctx, CL_MEM_READ_ONLY, nW * 4, NULL, &err); CK(err);
        cl_mem dB = clCreateBuffer(ctx, CL_MEM_READ_ONLY, (size_t)N * 4, NULL, &err); CK(err);
        cl_mem dY = clCreateBuffer(ctx, CL_MEM_READ_WRITE, nY * 4, NULL, &err); CK(err);
        cl_mem dAh = clCreateBuffer(ctx, CL_MEM_READ_ONLY, nA * 2, NULL, &err); CK(err);
        cl_mem dWh = clCreateBuffer(ctx, CL_MEM_READ_ONLY, nW * 2, NULL, &err); CK(err);
        cl_mem dCf = clCreateBuffer(ctx, CL_MEM_READ_WRITE, nY * 4, NULL, &err); CK(err);
        cl_mem dCh = clCreateBuffer(ctx, CL_MEM_READ_WRITE, nY * 2, NULL, &err); CK(err);
        CK(clEnqueueWriteBuffer(q, dA, CL_TRUE, 0, nA * 4, hA, 0, NULL, NULL));
        CK(clEnqueueWriteBuffer(q, dWt, CL_TRUE, 0, nW * 4, hWt, 0, NULL, NULL));
        CK(clEnqueueWriteBuffer(q, dB, CL_TRUE, 0, (size_t)N * 4, hb, 0, NULL, NULL));
        CK(clEnqueueWriteBuffer(q, dAh, CL_TRUE, 0, nA * 2, hAh, 0, NULL, NULL));
        CK(clEnqueueWriteBuffer(q, dWh, CL_TRUE, 0, nW * 2, hWh, 0, NULL, NULL));

        // ---- 한 번 실행하는 함수 (인라인으로 반복 사용) ----
        #define LAUNCH(st, evp) do { \
            const Stage* T = &stages[st]; \
            int act = T->is_final ? S->act_final : S->act_legacy; \
            size_t loc[2], glb[2]; \
            if (T->is_final) { loc[0] = 256; loc[1] = 1; glb[0] = (size_t)(N / 128 * 256); glb[1] = (size_t)((M + 127) / 128); \
                CK(clSetKernelArg(kern[st], 0, sizeof(cl_mem), &dAh)); CK(clSetKernelArg(kern[st], 1, sizeof(cl_mem), &dWh)); \
                CK(clSetKernelArg(kern[st], 2, sizeof(cl_mem), &dB));  CK(clSetKernelArg(kern[st], 3, sizeof(cl_mem), &dCf)); \
                CK(clSetKernelArg(kern[st], 4, sizeof(cl_mem), &dCh)); CK(clSetKernelArg(kern[st], 5, sizeof(int), &M)); \
                CK(clSetKernelArg(kern[st], 6, sizeof(int), &K));      CK(clSetKernelArg(kern[st], 7, sizeof(int), &N)); \
                CK(clSetKernelArg(kern[st], 8, sizeof(int), &act)); \
            } else { loc[0] = T->lx; loc[1] = T->ly; glb[0] = (size_t)(N / T->bn * T->lx); glb[1] = (size_t)((M + T->bm - 1) / T->bm * T->ly); \
                CK(clSetKernelArg(kern[st], 0, sizeof(cl_mem), &dA));  CK(clSetKernelArg(kern[st], 1, sizeof(cl_mem), &dWt)); \
                CK(clSetKernelArg(kern[st], 2, sizeof(cl_mem), &dB));  CK(clSetKernelArg(kern[st], 3, sizeof(cl_mem), &dY)); \
                CK(clSetKernelArg(kern[st], 4, sizeof(int), &M));      CK(clSetKernelArg(kern[st], 5, sizeof(int), &K)); \
                CK(clSetKernelArg(kern[st], 6, sizeof(int), &N));      CK(clSetKernelArg(kern[st], 7, sizeof(int), &act)); \
            } \
            CK(clEnqueueNDRangeKernel(q, kern[st], 2, NULL, glb, loc, 0, NULL, evp)); \
        } while (0)

        // ---- 정확도 확인: 값 몇 줄을 CPU double 계산과 대조 ----
        int rows[9] = { 0, 1, 5, 127, 128, 129, M / 2, M - 129, M - 1 };
        for (int st = 0; st < NSTAGE; st++) {
            const Stage* T = &stages[st];
            int act = T->is_final ? S->act_final : S->act_legacy;
            CK(clEnqueueWriteBuffer(q, dY, CL_TRUE, 0, nY * 4, hY0, 0, NULL, NULL));
            CK(clEnqueueWriteBuffer(q, dCf, CL_TRUE, 0, nY * 4, hY0, 0, NULL, NULL));
            LAUNCH(st, NULL);
            CK(clFinish(q));
            double worst = 0.0; int ok = 1;
            float* row = (float*)malloc((size_t)N * 4);
            unsigned short* rowh = (unsigned short*)malloc((size_t)N * 2);
            for (int ri = 0; ri < 9; ri++) {
                int r = rows[ri];
                if (T->is_final && (act == 1 || act == 3)) CK(clEnqueueReadBuffer(q, dCh, CL_TRUE, (size_t)r * N * 2, (size_t)N * 2, rowh, 0, NULL, NULL));
                else CK(clEnqueueReadBuffer(q, T->is_final ? dCf : dY, CL_TRUE, (size_t)r * N * 4, (size_t)N * 4, row, 0, NULL, NULL));
                for (int c = 0; c < N; c += 7) {
                    double s = hb[c];
                    for (int k = 0; k < K; k++) {
                        double a = T->is_final ? h2f(hAh[(size_t)r * K + k]) : hA[(size_t)r * K + k];
                        double w = T->is_final ? h2f(hWh[(size_t)c * K + k]) : hW[(size_t)c * K + k];
                        s += a * w;
                    }
                    if (act == 1) s = 0.5 * s * (1.0 + erf(s * 0.70710678118654752));
                    if (act == 2) s += hY0[(size_t)r * N + c];
                    double got = (T->is_final && (act == 1 || act == 3)) ? h2f(rowh[c]) : row[c];
                    double d = fabs(got - s);
                    if (d > worst) worst = d;
                    if (d > 2e-3 + 2e-3 * fabs(s)) ok = 0;
                }
            }
            free(row); free(rowh);
            maxerr[sh][st] = worst; pass[sh][st] = ok;
            printf("CHECK %-8s %-5s max_abs_err %.3e %s\n", S->name, T->name, worst, ok ? "OK" : "FAIL");
        }

        // ---- 시간 재기: 한 번 데우고, rounds 바퀴를 stage 순서로 번갈아 ----
        for (int st = 0; st < NSTAGE; st++) { LAUNCH(st, NULL); CK(clFinish(q)); }
        for (int r = 0; r < rounds; r++) {
            for (int si = 0; si < NSTAGE; si++) {
                int st = (r % 2 == 0) ? si : NSTAGE - 1 - si;       // 짝수 바퀴는 앞에서, 홀수 바퀴는 뒤에서 시작해 순서 효과를 없앤다
                cl_event ev;
                LAUNCH(st, &ev);
                CK(clWaitForEvents(1, &ev));
                cl_ulong t0, t1;
                CK(clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof(t0), &t0, NULL));
                CK(clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof(t1), &t1, NULL));
                CK(clReleaseEvent(ev));
                times[sh][st][r] = (double)(t1 - t0) * 1e-6;
            }
        }
        for (int st = 0; st < NSTAGE; st++) {
            double tmp[64]; for (int r = 0; r < rounds; r++) tmp[r] = times[sh][st][r];
            double mn = tmp[0]; for (int r = 1; r < rounds; r++) if (tmp[r] < mn) mn = tmp[r];
            double md = median(tmp, rounds);
            printf("TIME %-8s %-5s median %9.3f ms  min %9.3f ms  %6.2f TFLOPS(median)\n", S->name, stages[st].name, md, mn, 2.0 * M * N * K / (md * 1e-3) / 1e12);
            fflush(stdout);
        }
        clReleaseMemObject(dA); clReleaseMemObject(dWt); clReleaseMemObject(dB); clReleaseMemObject(dY);
        clReleaseMemObject(dAh); clReleaseMemObject(dWh); clReleaseMemObject(dCf); clReleaseMemObject(dCh);
        free(hA); free(hW); free(hWt); free(hb); free(hY0); free(hAh); free(hWh);
    }

    // ---- 요약: ViT 한 번(100장)의 GEMM 시간 합 ----
    printf("SUMMARY (ViT 100 images, linear layers only: conv + 12 x (qkv + out_proj + fc1 + fc2))\n");
    double tot[NSTAGE], flop = 0.0;
    for (int sh = 0; sh < NSHAPE; sh++) flop += 2.0 * shapes[sh].M * shapes[sh].N * shapes[sh].K * shapes[sh].count;
    for (int st = 0; st < NSTAGE; st++) {
        double t = 0.0;
        for (int sh = 0; sh < NSHAPE; sh++) { double tmp[64]; for (int r = 0; r < rounds; r++) tmp[r] = times[sh][st][r]; t += median(tmp, rounds) * shapes[sh].count; }
        tot[st] = t;
        printf("TOTAL %-5s %9.1f ms  %6.2f TFLOPS\n", stages[st].name, t, flop / (t * 1e-3) / 1e12);
    }
    printf("TOTAL_FLOP %.3f TFLOP\n", flop / 1e12);

    if (json_path) {
        FILE* jf = fopen(json_path, "w");
        fprintf(jf, "{\n  \"device\": \"%s\", \"rounds\": %d, \"total_tflop\": %.4f,\n  \"stages\": {\n", dname, rounds, flop / 1e12);
        for (int st = 0; st < NSTAGE; st++) {
            fprintf(jf, "    \"%s\": { \"total_ms\": %.2f, \"tflops\": %.3f, \"shapes\": {", stages[st].name, tot[st], flop / (tot[st] * 1e-3) / 1e12);
            for (int sh = 0; sh < NSHAPE; sh++) {
                double tmp[64]; for (int r = 0; r < rounds; r++) tmp[r] = times[sh][st][r];
                double mn = tmp[0]; for (int r = 1; r < rounds; r++) if (tmp[r] < mn) mn = tmp[r];
                double md = median(tmp, rounds);
                fprintf(jf, "%s\"%s\": { \"median_ms\": %.3f, \"min_ms\": %.3f, \"tflops\": %.3f, \"count\": %d, \"max_abs_err\": %.3e, \"pass\": %s }",
                    sh ? ", " : " ", shapes[sh].name, md, mn, 2.0 * shapes[sh].M * shapes[sh].N * shapes[sh].K / (md * 1e-3) / 1e12, shapes[sh].count, maxerr[sh][st], pass[sh][st] ? "true" : "false");
            }
            fprintf(jf, " } }%s\n", st < NSTAGE - 1 ? "," : "");
        }
        fprintf(jf, "  }\n}\n");
        fclose(jf);
    }
    return 0;
}
