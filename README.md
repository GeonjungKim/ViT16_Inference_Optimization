# ViT-B/16 추론의 OpenCL GPU 가속

사전학습된 ViT-B/16(ImageNet 1000 클래스)의 이미지 100장 추론을 OpenCL로 GPU에서 처리하는 코드다. 대학 멀티코어프로그래밍 수업의 3인 팀 프로젝트에서 제출한 최종 host와 kernel, 그리고 행렬곱(GEMM) kernel 4단계의 측정 프로그램을 담았다.

- **담당(저장소 작성자)**: GEMM kernel 최적화 계획 및 구현, OpenCL host, 전체 모델 통합(100장 batch, buffer 관리, weight 전송과 계산 중첩)
- **팀원 담당**: attention kernel 최적화, patch embedding·reduction kernel, 성능·정확도 분석

## 결과

RTX 4070 Laptop(Core i7-13700H)에서 2026-12-17에 충전기를 뺀 상태로 측정했다.

| 단계 | GEMM kernel | GEMM 시간 | TFLOPS | 100장 전체 |
|---|---|---|---|---|
| Naive | work-item 1개가 출력 1칸 | 4,152 ms | 0.81 | 4.40초 |
| RB4 | 4×4 register blocking | 1,102 ms | 3.06 | 1.78초 |
| RT | 128×128 tile과 local memory | 475 ms | 7.09 | 0.99초 |
| F16(최종) | RT에 half 저장, 다음 구간 미리 읽기 추가 | 437 ms | 7.71 | 0.74초 |

- GEMM 시간: 100장에 해당하는 선형 계층 행렬곱만 kernel 실행 시간으로 21회 잰 중앙값(`gemm_bench/`). `0.81 → 7.71 TFLOPS`는 측정 중 SM clock 중앙값(1,448 MHz) 기준 FP32 이론 최대(13.3 TFLOPS) 대비 약 6% → 58%다.
- 100장 전체: `ViT_opencl()` 호출 시간(driver 초기화, kernel build, weight 전송 포함), 네 버전을 번갈아 7회 잰 중앙값. F16의 전체 시간에는 GEMM 밖의 변경도 들어 있다.
- 순차 C 코드(CPU 1 thread, /O2): 장당 약 10초, 100장 환산 약 996초
- 100장 모두 순차 C 코드와 같은 분류 결과, 최대 확률 차이 0.0013(과제 허용 오차 0.01)

노트북의 전원 상태에 따라 최종 코드의 전체 시간은 0.6~1.8초로 달라졌다.

## 저장소 구성

```text
vit-b16-opencl/
├── src/
│   ├── ViT_opencl.c           # OpenCL host (100장 batch, 2-queue 전송·계산 중첩, 전체 모델 통합)
│   └── kernel.cl              # 최종 ViT-B/16 kernel 9개
└── gemm_bench/
    ├── gemm_ladder_bench.c    # GEMM 4단계 단독 빌드·실행 벤치마크 및 CPU double 검증
    └── k_{naive,rb4,rt,final}.cl  # 단계별 GEMM kernel
```

## 구조

추론 순서는 patchify, patch embedding(GEMM), class token과 position embedding, encoder 12층, 마지막 LayerNorm, head, softmax다. 최종 코드는 host `src/ViT_opencl.c`와 kernel `src/kernel.cl` 두 파일이다.

| kernel | 하는 일 |
|---|---|
| `to_half` | weight를 half로 변환 |
| `patchify` | 224×224×3 이미지를 16×16 patch로 펼쳐 Conv2d를 행렬곱으로 계산할 수 있게 함 |
| `gemm_f32` | 행렬곱(patch embedding, QKV, out-proj, FC1, FC2)과 bias, GELU, residual |
| `embed_tokens` | class token과 position embedding |
| `layer_norm` | LayerNorm |
| `attention` | score, softmax, PV를 한 kernel에서 계산(score는 global memory에 쓰지 않음) |
| `gather_cls` | 마지막 층에서 class token 행 모으기 |
| `head_linear` | 1000 class 점수 |
| `softmax_rows` | 확률 |

host의 주요 구조는 다음과 같다.

- context, program, kernel, buffer는 호출당 한 번 만든다.
- 이미지 100장을 19,700행(197 token × 100장) 행렬 하나로 묶는다.
- command queue를 2개 두고 다음 층 weight 전송과 half 변환은 `queue_up`에, 계산은 `queue`에 넣는다. 그 층의 weight가 도착했는지는 `CL_TRUE` read로 확인한다(queue 1개 대비 전송·계산 구간 `0.55초 → 0.50초`, 7회 번갈아 잰 중앙값).

## GEMM 4단계

`gemm_bench/`의 `k_naive.cl`, `k_rb4.cl`, `k_rt.cl`, `k_final.cl`이 네 단계의 kernel이다. `k_rb4.cl`, `k_rt.cl`, `k_final.cl`의 kernel은 각각 RB4 제출본, RT 제출본, 최종 코드의 것과 같고, `k_naive.cl`은 비교 기준으로 둔 것이다. F16의 kernel 이름은 누적 정밀도를 따라 `gemm_f32`다.

측정 프로그램은 다음과 같이 빌드하고 실행한다(Visual Studio의 x64 Native Tools 명령 창, `CUDA_PATH`는 CUDA Toolkit 설치 폴더).

```bat
cd gemm_bench
cl /O2 /utf-8 /I"%CUDA_PATH%\include" gemm_ladder_bench.c /link /LIBPATH:"%CUDA_PATH%\lib\x64" OpenCL.lib
gemm_ladder_bench.exe 21
```

네 단계를 같은 크기의 난수 입력으로 번갈아 실행하고, 결과를 CPU double 계산과 비교한 뒤 `TOTAL` 줄에 단계별 시간을 낸다.

## 빌드와 실행 (최종 코드)

이 저장소에는 수업에서 제공한 뼈대 코드(`Main.c`, `Network.c/h`, 정답 비교 프로그램 등)와 weight, 입력 데이터가 **없다**. 빌드하고 실행하려면 그 파일이 있어야 한다.

1. `Main.c`에 `void ViT_opencl(ImageData* image, Network* networks, float** probabilities);` 선언을 넣고, `ViT_seq(...)` 호출을 `ViT_opencl(images, network, probabilities);`로 바꾼다.
2. `src/ViT_opencl.c`를 프로젝트에 추가하고 OpenCL SDK(`CL/cl.h`, `OpenCL.lib`)를 연결한다.
3. `src/kernel.cl`을 실행 폴더에 복사해 두고(`kernel.cl`) Release x64로 빌드한다.

확인한 환경은 RTX 4070 Laptop(OpenCL 3.0 driver)이며, host는 OpenCL 1.2 API, kernel은 OpenCL C 1.2를 쓴다.

## 알려진 한계

- 첫 번째 OpenCL platform의 첫 번째 GPU를 쓴다.
- `attention` kernel이 local memory를 약 44 KB 쓴다. local memory가 이보다 작은 GPU에서는 실행되지 않는다.
- 모델 크기(197 token, 768 차원 등)는 ViT-B/16에 맞춘 상수다.
- 수업에서 다룬 함수만 써서 `clRelease*`와 `clFlush`가 없다. 계산 queue의 command가 바로 실행되기 시작하는 것은 NVIDIA driver 동작에 기대며, 실제 서비스 코드라면 둘 다 호출해야 한다.

## 출처

`get_source_code`, `build_error`, `CHECK_ERROR`는 수업에서 제공한 예제 코드의 함수다.
