#pragma warning(disable : 4996)
#define CL_TARGET_OPENCL_VERSION 120
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <CL/cl.h>
#include "Network.h"
void ViT_opencl(ImageData* image, Network* networks, float** probabilities);

// 모델 크기
#define NTOK    197
#define NPATCH  196
#define EMB     768
#define QKV_W   2304
#define HID     3072
#define NHEAD   12
#define NLAYER  12
#define NCLASS  1000
#define IMG_FLOATS (3 * 224 * 224)

// batch 크기
#define BATCH   100
#define MPAD    (((BATCH * NTOK + 127) / 128) * 128)

#define CHECK_ERROR(err) \
    if (err != CL_SUCCESS) { \
        printf("[%s:%d] OpenCL error %d\n", __FILE__, __LINE__, err); \
        exit(EXIT_FAILURE); \
    }

char* get_source_code(const char* file_name, size_t* len) {
    FILE* file = fopen(file_name, "rb");
    if (file == NULL) {
        printf("[%s:%d] Failed to open %s\n", __FILE__, __LINE__, file_name);
        exit(EXIT_FAILURE);
    }

    fseek(file, 0, SEEK_END);
    size_t length = (size_t)ftell(file);
    rewind(file);

    char* source_code = (char*)malloc(length + 1);
    fread(source_code, length, 1, file);
    source_code[length] = '\0';
    fclose(file);
    *len = length;

    return source_code;
}

void build_error(cl_program program, cl_device_id device, cl_int err) {
    if (err == CL_BUILD_PROGRAM_FAILURE) {
        size_t log_size;
        char* log;

        err = clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, NULL, &log_size);
        CHECK_ERROR(err);

        log = (char*)malloc(log_size + 1);
        err = clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, log_size, log, NULL);
        CHECK_ERROR(err);

        log[log_size] = '\0';
        printf("Compiler error:\n%s\n", log);
        free(log);
        exit(0);
    };
}

void ViT_opencl(ImageData* image, Network* networks, float** probabilities) {
    cl_int err;
    int n = image->n;
    clock_t t0 = clock();

    // kernel 인자용 상수
    cl_mem nullmem = NULL;
    int emb = EMB, qkv_w = QKV_W, hid = HID;
    int one = 1, zero = 0;
    int act_f = 0, act_gelu = 1, act_res = 2, act_h = 3;
    size_t local1[1] = { 256 };
    size_t local2[2] = { 256, 1 };
    float dummy;

    // platform, device, context, queue
    cl_platform_id platform;
    err = clGetPlatformIDs(1, &platform, NULL);
    CHECK_ERROR(err);

    cl_device_id device;
    err = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, NULL);
    CHECK_ERROR(err);

    cl_context context = clCreateContext(NULL, 1, &device, NULL, NULL, &err);
    CHECK_ERROR(err);

    cl_command_queue queue = clCreateCommandQueue(context, device, 0, &err);
    CHECK_ERROR(err);
    cl_command_queue queue_up = clCreateCommandQueue(context, device, 0, &err);
    CHECK_ERROR(err);
    clock_t t1 = clock();

    // program, kernel
    size_t kernel_source_size;
    char* kernel_source = get_source_code("kernel.cl", &kernel_source_size);
    cl_program program = clCreateProgramWithSource(context, 1, (const char**)&kernel_source, &kernel_source_size, &err);
    CHECK_ERROR(err);

    err = clBuildProgram(program, 1, &device, "", NULL, NULL);
    build_error(program, device, err);
    CHECK_ERROR(err);
    free(kernel_source);

    cl_kernel k_half = clCreateKernel(program, "to_half", &err);
    CHECK_ERROR(err);
    cl_kernel k_patch = clCreateKernel(program, "patchify", &err);
    CHECK_ERROR(err);
    cl_kernel k_gemm = clCreateKernel(program, "gemm_f32", &err);
    CHECK_ERROR(err);
    cl_kernel k_embed = clCreateKernel(program, "embed_tokens", &err);
    CHECK_ERROR(err);
    cl_kernel k_ln = clCreateKernel(program, "layer_norm", &err);
    CHECK_ERROR(err);
    cl_kernel k_attn = clCreateKernel(program, "attention", &err);
    CHECK_ERROR(err);
    cl_kernel k_gather = clCreateKernel(program, "gather_cls", &err);
    CHECK_ERROR(err);
    cl_kernel k_head = clCreateKernel(program, "head_linear", &err);
    CHECK_ERROR(err);
    cl_kernel k_softmax = clCreateKernel(program, "softmax_rows", &err);
    CHECK_ERROR(err);
    clock_t t2 = clock();

    // weight buffer
    // 0: cls, 1~2: conv, 3: pos, 4~147: 층마다 12개, 148~149: LN, 150~151: head
    // GEMM에 쓰는 weight는 half
    int is_gemm[152];
    cl_mem wbuf[152];
    for (int i = 0; i < 152; i++) {
        if (networks[i].data == NULL) {
            printf("weight %d is missing (check ./Network)\n", i);
            exit(EXIT_FAILURE);
        }
        int j = (i - 4) % 12;
        is_gemm[i] = (i == 1) || (i >= 4 && i < 148 && (j == 2 || j == 4 || j == 8 || j == 10));
        if (is_gemm[i])
            wbuf[i] = clCreateBuffer(context, CL_MEM_READ_WRITE, 2 * networks[i].size, NULL, &err);
        else
            wbuf[i] = clCreateBuffer(context, CL_MEM_READ_ONLY, sizeof(float) * networks[i].size, NULL, &err);
        CHECK_ERROR(err);
    }
    cl_mem bufStage = clCreateBuffer(context, CL_MEM_READ_ONLY, sizeof(float) * HID * EMB, NULL, &err);
    CHECK_ERROR(err);

    // 중간 결과 buffer
    cl_mem bufImg = clCreateBuffer(context, CL_MEM_READ_ONLY, sizeof(float) * BATCH * IMG_FLOATS, NULL, &err);
    CHECK_ERROR(err);
    cl_mem bufPatch = clCreateBuffer(context, CL_MEM_READ_WRITE, 2 * MPAD * EMB, NULL, &err);
    CHECK_ERROR(err);
    cl_mem bufEmb = clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(float) * MPAD * EMB, NULL, &err);
    CHECK_ERROR(err);
    cl_mem bufX = clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(float) * MPAD * EMB, NULL, &err);
    CHECK_ERROR(err);
    cl_mem bufXn = clCreateBuffer(context, CL_MEM_READ_WRITE, 2 * MPAD * EMB, NULL, &err);
    CHECK_ERROR(err);
    cl_mem bufQKV = clCreateBuffer(context, CL_MEM_READ_WRITE, 2 * MPAD * QKV_W, NULL, &err);
    CHECK_ERROR(err);
    cl_mem bufO = clCreateBuffer(context, CL_MEM_READ_WRITE, 2 * MPAD * EMB, NULL, &err);
    CHECK_ERROR(err);
    cl_mem bufH = clCreateBuffer(context, CL_MEM_READ_WRITE, 2 * MPAD * HID, NULL, &err);
    CHECK_ERROR(err);
    cl_mem bufXc = clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(float) * BATCH * EMB, NULL, &err);
    CHECK_ERROR(err);
    cl_mem bufCls = clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(float) * BATCH * EMB, NULL, &err);
    CHECK_ERROR(err);
    cl_mem bufLogit = clCreateBuffer(context, CL_MEM_READ_WRITE, sizeof(float) * BATCH * NCLASS, NULL, &err);
    CHECK_ERROR(err);
    cl_mem bufProb = clCreateBuffer(context, CL_MEM_WRITE_ONLY, sizeof(float) * BATCH * NCLASS, NULL, &err);
    CHECK_ERROR(err);
    float* prob_host = (float*)malloc(sizeof(float) * BATCH * NCLASS);
    if (prob_host == NULL) exit(EXIT_FAILURE);

    // encoder 밖 weight 먼저 전송
    for (int i = 0; i < 152; i++) {
        if (i >= 4 && i < 148) continue;
        if (!is_gemm[i]) {
            err = clEnqueueWriteBuffer(queue_up, wbuf[i], CL_FALSE, 0, sizeof(float) * networks[i].size, networks[i].data, 0, NULL, NULL);
            CHECK_ERROR(err);
        }
        else {
            err = clEnqueueWriteBuffer(queue_up, bufStage, CL_FALSE, 0, sizeof(float) * networks[i].size, networks[i].data, 0, NULL, NULL);
            CHECK_ERROR(err);

            int count = (int)networks[i].size;
            err = clSetKernelArg(k_half, 0, sizeof(cl_mem), &bufStage);
            err |= clSetKernelArg(k_half, 1, sizeof(cl_mem), &wbuf[i]);
            err |= clSetKernelArg(k_half, 2, sizeof(int), &count);
            CHECK_ERROR(err);
            size_t g_half[1] = { (size_t)(count + 255) / 256 * 256 };
            err = clEnqueueNDRangeKernel(queue_up, k_half, 1, NULL, g_half, local1, 0, NULL, NULL);
            CHECK_ERROR(err);
        }
    }
    // 전송 끝날 때까지 대기
    err = clEnqueueReadBuffer(queue_up, wbuf[151], CL_TRUE, 0, sizeof(float), &dummy, 0, NULL, NULL);
    CHECK_ERROR(err);
    clock_t t3 = clock();

    // batch 단위 추론
    for (int first = 0; first < n; first += BATCH) {
        int nb = (n - first < BATCH) ? (n - first) : BATCH;
        int M = nb * NTOK;
        int Mp = nb * NPATCH;

        // 이미지 전송
        for (int b = 0; b < nb; b++) {
            err = clEnqueueWriteBuffer(queue, bufImg, CL_FALSE, sizeof(float) * (size_t)b * IMG_FLOATS,
                sizeof(float) * IMG_FLOATS, image[first + b].data, 0, NULL, NULL);
            CHECK_ERROR(err);
        }

        // patch embedding
        err = clSetKernelArg(k_patch, 0, sizeof(cl_mem), &bufImg);
        err |= clSetKernelArg(k_patch, 1, sizeof(cl_mem), &bufPatch);
        err |= clSetKernelArg(k_patch, 2, sizeof(int), &nb);
        CHECK_ERROR(err);
        size_t g_patch[2] = { EMB, (size_t)Mp };
        err = clEnqueueNDRangeKernel(queue, k_patch, 2, NULL, g_patch, local2, 0, NULL, NULL);
        CHECK_ERROR(err);

        err = clSetKernelArg(k_gemm, 0, sizeof(cl_mem), &bufPatch);
        err |= clSetKernelArg(k_gemm, 1, sizeof(cl_mem), &wbuf[1]);
        err |= clSetKernelArg(k_gemm, 2, sizeof(cl_mem), &wbuf[2]);
        err |= clSetKernelArg(k_gemm, 3, sizeof(cl_mem), &bufEmb);
        err |= clSetKernelArg(k_gemm, 4, sizeof(cl_mem), &nullmem);
        err |= clSetKernelArg(k_gemm, 5, sizeof(int), &Mp);
        err |= clSetKernelArg(k_gemm, 6, sizeof(int), &emb);
        err |= clSetKernelArg(k_gemm, 7, sizeof(int), &emb);
        err |= clSetKernelArg(k_gemm, 8, sizeof(int), &act_f);
        CHECK_ERROR(err);
        size_t g_conv[2] = { EMB / 128 * 256, (size_t)(Mp + 127) / 128 };
        err = clEnqueueNDRangeKernel(queue, k_gemm, 2, NULL, g_conv, local2, 0, NULL, NULL);
        CHECK_ERROR(err);

        err = clSetKernelArg(k_embed, 0, sizeof(cl_mem), &bufEmb);
        err |= clSetKernelArg(k_embed, 1, sizeof(cl_mem), &wbuf[0]);
        err |= clSetKernelArg(k_embed, 2, sizeof(cl_mem), &wbuf[3]);
        err |= clSetKernelArg(k_embed, 3, sizeof(cl_mem), &bufX);
        err |= clSetKernelArg(k_embed, 4, sizeof(int), &nb);
        CHECK_ERROR(err);
        size_t g_embed[2] = { EMB, (size_t)M };
        err = clEnqueueNDRangeKernel(queue, k_embed, 2, NULL, g_embed, local2, 0, NULL, NULL);
        CHECK_ERROR(err);

        // encoder 12층 (마지막 층은 class token 행만)
        for (int L = 0; L < NLAYER; L++) {
            int w = 4 + 12 * L;
            int last = (L == NLAYER - 1);
            int rows = last ? nb : M;
            cl_mem x = last ? bufXc : bufX;

            // 이번 층 weight 전송
            // queue의 이전 층(L-1) 계산 커널이 비동기로 실행되는 동안
            // CPU가 바로 다음 반복(L)으로 넘어와 queue_up에 층 L weight를 올리고 대기하므로 전송과 계산이 겹친다
            if (first == 0) {
                for (int i = w; i < w + 12; i++) {
                    if (!is_gemm[i]) {
                        err = clEnqueueWriteBuffer(queue_up, wbuf[i], CL_FALSE, 0, sizeof(float) * networks[i].size, networks[i].data, 0, NULL, NULL);
                        CHECK_ERROR(err);
                    }
                    else {
                        err = clEnqueueWriteBuffer(queue_up, bufStage, CL_FALSE, 0, sizeof(float) * networks[i].size, networks[i].data, 0, NULL, NULL);
                        CHECK_ERROR(err);

                        int count = (int)networks[i].size;
                        err = clSetKernelArg(k_half, 0, sizeof(cl_mem), &bufStage);
                        err |= clSetKernelArg(k_half, 1, sizeof(cl_mem), &wbuf[i]);
                        err |= clSetKernelArg(k_half, 2, sizeof(int), &count);
                        CHECK_ERROR(err);
                        size_t g_half[1] = { (size_t)(count + 255) / 256 * 256 };
                        err = clEnqueueNDRangeKernel(queue_up, k_half, 1, NULL, g_half, local1, 0, NULL, NULL);
                        CHECK_ERROR(err);
                    }
                }
                err = clEnqueueReadBuffer(queue_up, wbuf[w + 11], CL_TRUE, 0, sizeof(float), &dummy, 0, NULL, NULL);
                CHECK_ERROR(err);
            }

            // LN1
            err = clSetKernelArg(k_ln, 0, sizeof(cl_mem), &bufX);
            err |= clSetKernelArg(k_ln, 1, sizeof(cl_mem), &nullmem);
            err |= clSetKernelArg(k_ln, 2, sizeof(cl_mem), &bufXn);
            err |= clSetKernelArg(k_ln, 3, sizeof(cl_mem), &wbuf[w + 0]);
            err |= clSetKernelArg(k_ln, 4, sizeof(cl_mem), &wbuf[w + 1]);
            err |= clSetKernelArg(k_ln, 5, sizeof(int), &M);
            err |= clSetKernelArg(k_ln, 6, sizeof(int), &one);
            err |= clSetKernelArg(k_ln, 7, sizeof(int), &one);
            CHECK_ERROR(err);
            size_t g_ln1[1] = { (size_t)(M + 7) / 8 * 256 };
            err = clEnqueueNDRangeKernel(queue, k_ln, 1, NULL, g_ln1, local1, 0, NULL, NULL);
            CHECK_ERROR(err);

            // QKV
            err = clSetKernelArg(k_gemm, 0, sizeof(cl_mem), &bufXn);
            err |= clSetKernelArg(k_gemm, 1, sizeof(cl_mem), &wbuf[w + 2]);
            err |= clSetKernelArg(k_gemm, 2, sizeof(cl_mem), &wbuf[w + 3]);
            err |= clSetKernelArg(k_gemm, 3, sizeof(cl_mem), &nullmem);
            err |= clSetKernelArg(k_gemm, 4, sizeof(cl_mem), &bufQKV);
            err |= clSetKernelArg(k_gemm, 5, sizeof(int), &M);
            err |= clSetKernelArg(k_gemm, 6, sizeof(int), &emb);
            err |= clSetKernelArg(k_gemm, 7, sizeof(int), &qkv_w);
            err |= clSetKernelArg(k_gemm, 8, sizeof(int), &act_h);
            CHECK_ERROR(err);
            size_t g_qkv[2] = { QKV_W / 128 * 256, (size_t)(M + 127) / 128 };
            err = clEnqueueNDRangeKernel(queue, k_gemm, 2, NULL, g_qkv, local2, 0, NULL, NULL);
            CHECK_ERROR(err);

            // attention
            err = clSetKernelArg(k_attn, 0, sizeof(cl_mem), &bufQKV);
            err |= clSetKernelArg(k_attn, 1, sizeof(cl_mem), &bufO);
            err |= clSetKernelArg(k_attn, 2, sizeof(int), &last);
            CHECK_ERROR(err);
            size_t g_attn[2] = { (size_t)256 * (last ? 1 : (NTOK + 31) / 32), (size_t)nb * NHEAD };
            err = clEnqueueNDRangeKernel(queue, k_attn, 2, NULL, g_attn, local2, 0, NULL, NULL);
            CHECK_ERROR(err);

            // class token 행 모으기
            if (last) {
                err = clSetKernelArg(k_gather, 0, sizeof(cl_mem), &bufX);
                err |= clSetKernelArg(k_gather, 1, sizeof(cl_mem), &bufXc);
                err |= clSetKernelArg(k_gather, 2, sizeof(int), &nb);
                CHECK_ERROR(err);
                size_t g_gather[2] = { EMB, (size_t)nb };
                err = clEnqueueNDRangeKernel(queue, k_gather, 2, NULL, g_gather, local2, 0, NULL, NULL);
                CHECK_ERROR(err);
            }

            // out_proj + residual
            err = clSetKernelArg(k_gemm, 0, sizeof(cl_mem), &bufO);
            err |= clSetKernelArg(k_gemm, 1, sizeof(cl_mem), &wbuf[w + 4]);
            err |= clSetKernelArg(k_gemm, 2, sizeof(cl_mem), &wbuf[w + 5]);
            err |= clSetKernelArg(k_gemm, 3, sizeof(cl_mem), &x);
            err |= clSetKernelArg(k_gemm, 4, sizeof(cl_mem), &nullmem);
            err |= clSetKernelArg(k_gemm, 5, sizeof(int), &rows);
            err |= clSetKernelArg(k_gemm, 6, sizeof(int), &emb);
            err |= clSetKernelArg(k_gemm, 7, sizeof(int), &emb);
            err |= clSetKernelArg(k_gemm, 8, sizeof(int), &act_res);
            CHECK_ERROR(err);
            size_t g_out[2] = { EMB / 128 * 256, (size_t)(rows + 127) / 128 };
            err = clEnqueueNDRangeKernel(queue, k_gemm, 2, NULL, g_out, local2, 0, NULL, NULL);
            CHECK_ERROR(err);

            // LN2
            err = clSetKernelArg(k_ln, 0, sizeof(cl_mem), &x);
            err |= clSetKernelArg(k_ln, 1, sizeof(cl_mem), &nullmem);
            err |= clSetKernelArg(k_ln, 2, sizeof(cl_mem), &bufXn);
            err |= clSetKernelArg(k_ln, 3, sizeof(cl_mem), &wbuf[w + 6]);
            err |= clSetKernelArg(k_ln, 4, sizeof(cl_mem), &wbuf[w + 7]);
            err |= clSetKernelArg(k_ln, 5, sizeof(int), &rows);
            err |= clSetKernelArg(k_ln, 6, sizeof(int), &one);
            err |= clSetKernelArg(k_ln, 7, sizeof(int), &one);
            CHECK_ERROR(err);
            size_t g_ln2[1] = { (size_t)(rows + 7) / 8 * 256 };
            err = clEnqueueNDRangeKernel(queue, k_ln, 1, NULL, g_ln2, local1, 0, NULL, NULL);
            CHECK_ERROR(err);

            // FC1 + GELU
            err = clSetKernelArg(k_gemm, 0, sizeof(cl_mem), &bufXn);
            err |= clSetKernelArg(k_gemm, 1, sizeof(cl_mem), &wbuf[w + 8]);
            err |= clSetKernelArg(k_gemm, 2, sizeof(cl_mem), &wbuf[w + 9]);
            err |= clSetKernelArg(k_gemm, 3, sizeof(cl_mem), &nullmem);
            err |= clSetKernelArg(k_gemm, 4, sizeof(cl_mem), &bufH);
            err |= clSetKernelArg(k_gemm, 5, sizeof(int), &rows);
            err |= clSetKernelArg(k_gemm, 6, sizeof(int), &emb);
            err |= clSetKernelArg(k_gemm, 7, sizeof(int), &hid);
            err |= clSetKernelArg(k_gemm, 8, sizeof(int), &act_gelu);
            CHECK_ERROR(err);
            size_t g_fc1[2] = { HID / 128 * 256, (size_t)(rows + 127) / 128 };
            err = clEnqueueNDRangeKernel(queue, k_gemm, 2, NULL, g_fc1, local2, 0, NULL, NULL);
            CHECK_ERROR(err);

            // FC2 + residual
            err = clSetKernelArg(k_gemm, 0, sizeof(cl_mem), &bufH);
            err |= clSetKernelArg(k_gemm, 1, sizeof(cl_mem), &wbuf[w + 10]);
            err |= clSetKernelArg(k_gemm, 2, sizeof(cl_mem), &wbuf[w + 11]);
            err |= clSetKernelArg(k_gemm, 3, sizeof(cl_mem), &x);
            err |= clSetKernelArg(k_gemm, 4, sizeof(cl_mem), &nullmem);
            err |= clSetKernelArg(k_gemm, 5, sizeof(int), &rows);
            err |= clSetKernelArg(k_gemm, 6, sizeof(int), &hid);
            err |= clSetKernelArg(k_gemm, 7, sizeof(int), &emb);
            err |= clSetKernelArg(k_gemm, 8, sizeof(int), &act_res);
            CHECK_ERROR(err);
            size_t g_fc2[2] = { EMB / 128 * 256, (size_t)(rows + 127) / 128 };
            err = clEnqueueNDRangeKernel(queue, k_gemm, 2, NULL, g_fc2, local2, 0, NULL, NULL);
            CHECK_ERROR(err);
        }

        // LN, head, softmax
        err = clSetKernelArg(k_ln, 0, sizeof(cl_mem), &bufXc);
        err |= clSetKernelArg(k_ln, 1, sizeof(cl_mem), &bufCls);
        err |= clSetKernelArg(k_ln, 2, sizeof(cl_mem), &nullmem);
        err |= clSetKernelArg(k_ln, 3, sizeof(cl_mem), &wbuf[148]);
        err |= clSetKernelArg(k_ln, 4, sizeof(cl_mem), &wbuf[149]);
        err |= clSetKernelArg(k_ln, 5, sizeof(int), &nb);
        err |= clSetKernelArg(k_ln, 6, sizeof(int), &one);
        err |= clSetKernelArg(k_ln, 7, sizeof(int), &zero);
        CHECK_ERROR(err);
        size_t g_lnf[1] = { (size_t)(nb + 7) / 8 * 256 };
        err = clEnqueueNDRangeKernel(queue, k_ln, 1, NULL, g_lnf, local1, 0, NULL, NULL);
        CHECK_ERROR(err);

        err = clSetKernelArg(k_head, 0, sizeof(cl_mem), &bufCls);
        err |= clSetKernelArg(k_head, 1, sizeof(cl_mem), &wbuf[150]);
        err |= clSetKernelArg(k_head, 2, sizeof(cl_mem), &wbuf[151]);
        err |= clSetKernelArg(k_head, 3, sizeof(cl_mem), &bufLogit);
        err |= clSetKernelArg(k_head, 4, sizeof(int), &nb);
        CHECK_ERROR(err);
        size_t g_head[2] = { NCLASS / 8 * 256, (size_t)(nb + 3) / 4 };
        err = clEnqueueNDRangeKernel(queue, k_head, 2, NULL, g_head, local2, 0, NULL, NULL);
        CHECK_ERROR(err);

        err = clSetKernelArg(k_softmax, 0, sizeof(cl_mem), &bufLogit);
        err |= clSetKernelArg(k_softmax, 1, sizeof(cl_mem), &bufProb);
        CHECK_ERROR(err);
        size_t g_softmax[1] = { (size_t)nb * 256 };
        err = clEnqueueNDRangeKernel(queue, k_softmax, 1, NULL, g_softmax, local1, 0, NULL, NULL);
        CHECK_ERROR(err);

        // 결과 읽기
        err = clEnqueueReadBuffer(queue, bufProb, CL_TRUE, 0, sizeof(float) * nb * NCLASS, prob_host, 0, NULL, NULL);
        CHECK_ERROR(err);
        for (int b = 0; b < nb; b++)
            memcpy(probabilities[first + b], prob_host + b * NCLASS, sizeof(float) * NCLASS);
    }
    clock_t t4 = clock();
    free(prob_host);

    printf("ViT_opencl\tinit %.3f / build %.3f / buffer %.3f / run %.3f sec\n",
        (double)(t1 - t0) / CLOCKS_PER_SEC, (double)(t2 - t1) / CLOCKS_PER_SEC,
        (double)(t3 - t2) / CLOCKS_PER_SEC, (double)(t4 - t3) / CLOCKS_PER_SEC);
}
