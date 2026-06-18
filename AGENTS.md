# AGENTS.md

## Core Rule: GPU 가용성은 절대 추정하지 않는다

이 저장소에서 CUDA/GPU 관련 응답은 **반드시 실측 결과 기반**으로만 말한다.

- 금지: “GPU를 못 씁니다” 같은 단정 발화 (검증 전)
- 필수: 아래 검증 절차 후에만 결론 제시

## Core Rule: 실험 실행에서 CPU 강제 사용 금지

이 저장소의 학습/실험 실행은 속도가 핵심이므로, 사용자가 명시적으로 요청하지 않는 한 CPU-only 실행을 강제하지 않는다.

- 금지: `CUDA_VISIBLE_DEVICES=""`로 GPU를 숨기고 학습/실험을 실행
- 금지: 속도 확인 목적의 실험을 CPU로 임의 실행
- 필수: 학습/실험 전에 GPU Verification Protocol을 수행
- 필수: CUDA 실행이 불가능하면 CPU로 fallback하지 말고, 현재 실행 컨텍스트에서 CUDA가 잡히지 않는다고 보고하고 실행을 중단

---

## Core Rule: 공정 비교에서 Ours에 oracle 정보를 주지 않는다

이 저장소의 baseline 비교 실험에서는 **Ours 또는 특정 알고리즘에만 true data-generating model 정보를 주는 것을 금지**한다.

- 금지: Ours에만 true transition parameter, true GP kernel/hyperparameter, true reward decoder, true noise variance, true latent dimensionality/decomposition 같은 privileged information을 넣고 baseline과 비교
- 금지: true simulator parameter를 알고 쓰는 model-matched posterior sampler를 일반적인 Ours 성능처럼 보고
- 금지: "데이터 생성식이 그렇다"는 이유만으로 Ours inference에도 같은 kernel/decoder/parameter를 oracle로 제공
- 필수: 모든 알고리즘이 접근 가능한 정보 범위를 실험 전에 명시
- 필수: Ours가 kernel, dynamics, reward model, noise variance를 학습해야 하는 설정이라면 실제로 학습 절차/pretrain/validation protocol을 구현하고 기록
- 필수: 부득이하게 true model을 쓰는 경우, 결과와 보고서에 **oracle/model-matched diagnostic**이라고 명확히 표시하고 fair baseline comparison으로 주장하지 않음
- 필수: 실험 설계 PDF나 user request가 data-generating process만 명시한 경우, 이를 Ours가 해당 true model을 알고 있다는 허가로 해석하지 않음

공정 비교의 기본 원칙:

- 같은 종류의 사전지식은 모든 비교 방법에 동등하게 제공한다.
- 특정 방법만 model-matched로 만들면 그 실험은 algorithm comparison이 아니라 oracle sanity check다.
- 결과 해석 전에 "무엇을 알고 시작했는가"를 먼저 점검한다.

---

## GPU Verification Protocol (필수 절차)

### 1) 시스템 GPU 확인
```bash
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
```

### 2) 실행할 Python 인터프리터에서 Torch CUDA 확인
```bash
python -c "import sys,torch; print(sys.executable); print(torch.__version__); print(torch.cuda.is_available(), torch.cuda.device_count(), torch.version.cuda)"
```

### 3) 실제 CUDA 텐서 할당 확인
```bash
python -c "import torch; x=torch.randn(1, device='cuda:0'); print(x.device)"
```

### 4) Conda env별 확인 (필요 시)
```bash
/home/marydenya/miniconda3/envs/ls4/bin/python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"
/home/marydenya/miniconda3/envs/vrnn/bin/python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"
```

---

## 응답 규칙 (거짓 단정 방지)

- 샌드박스에서 CUDA 실패 시:
  - “GPU 없음”이라고 말하지 말고,
  - “현재 실행 컨텍스트(샌드박스)에서 실패, 실사용 셸 재검증 필요”로 표현한다.
- 실사용 셸(권한 상승) 검증에서 `cuda_available=True`면:
  - GPU 사용 가능으로 확정한다.
- 검증 결과가 충돌하면:
  - 인터프리터 경로/버전 차이를 원인 후보로 제시하고, 각 경로별 결과를 표처럼 함께 제시한다.

---

## 일반 원칙

- 모르면 우기지 않는다.
- 사용자가 수식/구현 가능성을 명시적으로 제시했는데 확신이 없으면, 먼저 그 식이 코드/수학적으로 성립하는지 차분히 대조한다.
- 구현 제약이 있다고 주장할 때는, 실제 제약인지 내 구현 실수인지 먼저 확인하고 말한다.
- 가능한 것을 불가능하다고 단정하지 않는다.

---

## 최종 결론 보고 형식

GPU 상태 보고 시 아래 3가지를 반드시 포함한다.

1. 사용한 인터프리터 경로 (`sys.executable`)
2. torch 버전 및 CUDA build (`torch.__version__`, `torch.version.cuda`)
3. 가용성 결과 (`torch.cuda.is_available()`, `torch.cuda.device_count()`)

검증 없이 추정/가정으로 결론을 말하지 않는다.
