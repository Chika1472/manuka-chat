<a id="readme-top"></a>

<div align="center">

# Manuka Chat

**작은 GPT를 처음부터 직접 만들어, 한국어로 일상 대화를 나눌 수 있을까?**

한국어 일상대화·뉴스·메신저 말뭉치로 SentencePiece 토크나이저와 GPT형 Transformer를 학습하고,<br>
그 체크포인트와 대화하는 **Streamlit 메신저 데모**까지 만든 프로젝트. 모델은 외부 모델 라이브러리 없이 **PyTorch로 직접 구현**했다.

<sub>체크포인트 3종 (0527 · 0611 · v3) · PyTorch · 로컬 및 Google Colab 학습 · 단일 턴 한국어 대화</sub>

<br>

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](.devcontainer/devcontainer.json)
[![PyTorch](https://img.shields.io/badge/PyTorch-%E2%89%A52.2-EE4C2C?logo=pytorch&logoColor=white)](requirements.txt)
[![SentencePiece](https://img.shields.io/badge/SentencePiece-%E2%89%A50.2-4285F4)](requirements.txt)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35%2B-FF4B4B?logo=streamlit&logoColor=white)](streamlit-dashboard/)
[![Google Colab](https://img.shields.io/badge/Google%20Colab-notebooks-F9AB00?logo=googlecolab&logoColor=white)](notebook/)
[![Git LFS](https://img.shields.io/badge/Git%20LFS-checkpoints-F64935?logo=gitlfs&logoColor=white)](.gitattributes)

[데모 실행](#시작하기) · [학습 과정](#학습-파이프라인) · [결과 보기](#학습-결과) · [폴더 안내](#저장소-구성)

</div>

<br>

> [!IMPORTANT]
> **[Manuka v5 개발판](docs/v5/README.md)**은 v4의 9~10층을 공유하는 루프 트랜스포머를 Python과 PyTorch로 구현했다. 응답 중심 SFT, 선택적 선호 학습, 메모리 절약형 손실 계산, 한국어 검색과 블라인드 평가를 지원한다. 로컬에서는 콜드 테스트와 소규모 파일럿만 진행했다. 파일럿은 앱이 자동으로 선택하지 않는다.
>
> [학습 환경으로 옮기기](docs/v5/README.md) · [v5 구현](manuka/v5/) · [질문 재참조 실험과 실제 답변](docs/v5/reading.md) · [구조 연구](docs/v5/research-architecture.md) · [사후학습 연구](docs/v5/research-posttraining.md) · [선호 자료 160쌍](data/v5/)

> [!NOTE]
> **Manuka v3**는 0611을 바탕으로 질문에서 답변을 생성하고 답변에서 질문을 복원하는 두 방향을 함께 학습했다. 하나의 디코더가 문장 유사도도 계산한다. 앱은 별도로 설치한 v5나 v4가 없으면 기본 배포본 중 v3를 우선 사용하며, 여전히 마지막 메시지 하나만 읽는다. 시제나 대화 의도를 잘못 해석할 수 있다.
>
> 동일한 데이터와 검색 메모리로 학습·평가한 기존 구조와 비교했을 때, 별도 시험 집합 1,203쌍의 답변 4지선다 정확도가 **62.34%에서 67.58%**로 올랐다. 다음 토큰 적중률은 47.12%에서 46.95%로 소폭 낮아졌다.
>
> [v3 모델 구조와 비교 결과](docs/v3/README.md) · [학습 및 평가 노트북](notebook/v3/train-and-evaluate.ipynb) · [v3 구현](manuka/v3/) · [다음 작업자 인수인계](docs/v3/HANDOFF.md)

<details>
<summary><b>목차</b></summary>

1. [한눈에 보기](#한눈에-보기)
2. [프로젝트 소개](#프로젝트-소개)
3. [데이터](#데이터)
4. [학습 파이프라인](#학습-파이프라인)
5. [학습 결과](#학습-결과)
6. [채팅 데모](#채팅-데모)
7. [저장소 구성](#저장소-구성)
8. [시작하기](#시작하기)
9. [참고자료](#참고자료)

</details>

---

## 한눈에 보기

| 구분 | 내용 |
|---|---|
| **무엇** | 처음부터 학습한 소형 한국어 대화 모델 Manuka와 Streamlit 채팅 데모 |
| **모델** | 디코더 전용 Transformer — RoPE · RMSNorm · QK-Norm · SwiGLU · 임베딩–출력층 가중치 공유, PyTorch로 직접 구현 |
| **체크포인트** | 0527 (42.3M) · 0611 (81.4M) · [v3](model/manuka-model-v3/) (약 82M, v5·v4를 별도 배포하지 않은 경우 데모 기본값) |
| **토크나이저** | SentencePiece Unigram, byte fallback, 특수 토큰 `PAD` `BOS` `SEP` `EOS` `UNK` = 0 1 2 3 4 |
| **데이터** | 일상대화 JSON 14,229개 · 뉴스 문서 1,206,618개 · 메신저 대화 3,836개 · v3 추가 학습용 공개 한국어 문답 9,370쌍 |
| **학습 방식** | 0527 대화쌍 학습 · 0611 평문 사전학습 후 SFT · v3 양방향 생성과 대조 학습 |
| **학습 환경** | [Google Colab 노트북](#노트북으로-다시-학습하기) 또는 [로컬 Python](#로컬에서-학습하기) |
| **데모** | Streamlit 메신저 UI — CPU·GPU 자동 선택, 샘플링 설정 조절, 모델 파일 상태 점검 |
| **평가** | [v3와 같은 데이터로 재학습한 0611 비교](docs/v3/README.md). 응답 손실, 4지선다 정확도, 자유 생성 진단을 구분해 기록했다. |

<p align="right"><a href="#readme-top">맨 위로 ↑</a></p>

---

## 프로젝트 소개

### 무엇을 만들었나

대형 언어 모델을 이루는 부품 — 토크나이저, Transformer, 사전학습, 지도 미세조정(SFT), 샘플링 디코딩 — 을 직접 구현해, 한국어로 말을 주고받는 작은 모델 하나를 처음부터 끝까지 만들었다.

모델 코드는 PyTorch 기본 연산으로 작성했다. 학습 코드와 [채팅 데모](streamlit-dashboard/manuka_inference.py)가 [`GPTScratch`](manuka/model.py)를 함께 사용하므로, 노트북에서 저장한 `model.pt`를 데모 앱이 그대로 읽는다.

모델이 하는 일은 단순하다. 사용자의 발화 하나를 받아 **그 뒤에 올 법한 발화 하나**를 만든다. 학습 데이터도 같은 모양 — 한국어 일상 대화에서 앞 발화와 뒤 발화를 짝지은 쌍 — 으로 만들었다.

### 초기 실험 0527과 0611

| 버전 | 학습 방식 | 학습 데이터 | 모델 | 결과 |
|---|---|---|---|---|
| **0527** | 대화쌍 지도학습 한 단계 | 일상대화 쌍 9,298,863개 | 42.3M · 10층 · 어휘 16k | 5 epoch, 검증 손실 4.280 |
| **0611** | ① 평문 사전학습 → ② SFT | ① 뉴스·일상대화 청크 1,599,292개 (5.5억 토큰)<br>② 고품질 일상대화 쌍 300,000개 | 81.4M · 12층 · 어휘 32k | SFT 1 epoch, 검증 손실 3.931 |

폴더와 노트북 이름의 숫자는 실험 날짜(MMDD)다. 0611에서는 모델을 키우고, 대화 형식을 가르치기 전에 뉴스·일상대화 평문으로 다음 토큰 예측부터 익히는 2단계 방식으로 바꿨다. 두 손실값은 토크나이저와 데이터가 달라 직접 비교할 수 없다([학습 결과](#학습-결과) 참고).

<p align="right"><a href="#readme-top">맨 위로 ↑</a></p>

---

## 데이터

v3는 [Chatbot_data](https://github.com/songys/Chatbot_data/tree/4cf20d13fc46f5037fd1c531cd566e2dd9f72974)의 한국어 문답을 사용했다. 원본 파일과 대화쌍 분리 방법은 [v3 안내](docs/v3/README.md)에 정리했다. 이 절의 나머지는 0527과 0611 자료에 관한 설명이다.

> [!IMPORTANT]
> **원자료는 저장소에 포함되어 있지 않다.** 노트북은 Google Drive의 `MyDrive/text_dataset/dataset/` 아래에 아래 zip 파일이 있다고 가정한다. 저장소에는 일상대화 원자료의 형식을 보여 주는 샘플 1건([`example.json`](example.json))만 있다.

### 원자료

| 자료 | 파일 | 형식 | 규모 | 쓰인 곳 |
|---|---|---|---|---|
| 일상대화 | `일상대화_데이터.zip` | JSON (`document` → `utterance`), [`example.json`](example.json)과 같은 형식 | 파일 14,229개 · 발화 4,570,823개 | 0527 학습 쌍, 0611 사전학습·SFT |
| 뉴스 | `뉴스_데이터.zip` | JSON · JSONL · TXT (본문 필드를 자동으로 찾음) | 문서 1,206,618개 | 0611 사전학습 |
| 메신저 | `메신저_데이터.zip` | CSV (`doc_id`, `form`, `speaker` 열) | 대화 3,836개 | 0611 토크나이저 학습. SFT용 쌍 660,455개도 만들었지만 최종 모델 학습에는 쓰지 않음 |

일상대화 문서는 2인 대화가 11,520개로 가장 많고, 1인 380개, 3인 1,554개, 4인 775개다.

### 일상대화 원자료 형식

[`example.json`](example.json)은 국립국어원 구어 말뭉치 형식의 문서 1건(1인 독백, 발화 72개)이다. 구조와 노트북이 쓰는 필드는 다음과 같다.

| 필드 | 내용 | 노트북에서 |
|---|---|---|
| `id` · `metadata` | 말뭉치 정보 (생산: 국립국어원, 분류: 구어 > 사적 대화 > 독백) | 쓰지 않음 |
| `document[].id` | 문서 ID | 예시마다 출처로 기록 |
| `document[].metadata` | 주제, 화자 정보, 관계 | 쓰지 않음 |
| `document[].utterance[]` | 발화 목록 | 아래 필드를 읽음 |
| └ `form` | 정제된 전사 | 학습 텍스트로 우선 사용 |
| └ `original_form` | 원 전사 | `form`이 비어 있을 때 사용 |
| └ `speaker_id` | 화자 ID | 화자 태그 부여, 다른 화자 쌍 판정 |
| └ `start` · `end` | 발화 시각(초) | `start`로 발화 순서 정렬 |

```json
{
  "id": "SCRW2400000192.1.1.1",
  "form": "음 저는 약간 국물 없이는 밥을 못 먹는 스타일이라서",
  "original_form": "음~ 저는 약간 국물 없이는 밥을 못 먹는 스타일이라서",
  "speaker_id": "SD2401726",
  "start": 0.48339,
  "end": 7.07174,
  "note": ""
}
```

### 학습 데이터로 바꾸는 방식

| 용도 | 만드는 방식 | 거르는 기준 | 결과 |
|---|---|---|---|
| **0527 학습** | 같은 문서에서 i번째 문장 → i+1번째(`next_1`), i+2번째(`next_2`) 문장으로 쌍을 만든다. 같은 화자끼리도 허용 | 한글 비율 10% 미만 제외. 512자가 넘는 문장은 단어 단위로 나눔 | 9,298,863쌍 (`next_1` 4,656,546 · `next_2` 4,642,317) |
| **0611 사전학습** | 일상대화 문서 하나를 화자 태그가 붙은 평문으로 바꾸고 뉴스 본문과 합친다 (아래 [0611](#2-0611--사전학습-후-sft) 참고) | 한글 비율 2% 미만 제외 | 512토큰 청크 1,599,292개 |
| **0611 SFT** | 바로 다음 문장(`next_1`)만, **다른 화자끼리만** | 한글 20% 이상 · 숫자 25% 이하 · 영문 45% 이하, 같은 글자 6번 이상 연속 금지, URL·`@`·`#`·`[음악]` 같은 표시 제외, "구독" · "좋아요" · "자 여러분" 같은 방송형 표현 제외, 프롬프트 2–240자 · 응답 4–300자 | 시드 42로 섞은 뒤 앞 300,000쌍 |

<p align="right"><a href="#readme-top">맨 위로 ↑</a></p>

---

## 학습 파이프라인

v3 학습은 [`manuka/v3/train.py`](manuka/v3/train.py)에서 시작한다. [준비와 실행 절차](docs/v3/README.md) 또는 [노트북](notebook/v3/train-and-evaluate.ipynb)을 이용한다. 아래는 0527과 0611의 학습 흐름이다.

전처리와 학습 구현은 [`manuka/`](manuka/)에 있다. Colab 노트북과 로컬 명령행은 [같은 실행 함수](manuka/train.py)를 호출한다. 아래 실험 수치와 생성 예시는 기존 공개 체크포인트 기준이다.

| 바꾸려는 내용 | 파일 |
|---|---|
| 실험별 배치, 학습률, 모델 크기 | [`config.py`](manuka/config.py)의 `DEFAULTS`, `ARCHITECTURES` |
| 시작 가중치, 학습 실행, 결과 폴더 | [`train.py`](manuka/train.py)의 `train()` |
| 대화쌍 선택, SFT 필터와 캐시 | [`dialogue.py`](manuka/dialogue.py) |
| 말뭉치 구성, 토크나이저, 학습 청크 | [`preprocess.py`](manuka/preprocess.py) · [`corpus.py`](manuka/corpus.py) |
| 토큰 파일 읽기, 검증 분할, 배치와 정답 위치 | [`data.py`](manuka/data.py) |
| 손실, 그래디언트 누적, 검증, 체크포인트 재개 | [`engine.py`](manuka/engine.py) |
| Transformer와 가중치 공유 | [`model.py`](manuka/model.py) |
| JSONL 처리, 파일 교체와 모델 ZIP 저장 | [`artifacts.py`](manuka/artifacts.py) |

### 전체 흐름

```mermaid
flowchart LR
    subgraph RAW["원자료 (저장소 미포함)"]
        D["일상대화 JSON"]
        N["뉴스"]
        M["메신저 CSV"]
    end

    D --> A1["0527 · cpu-prepare<br/>대화쌍 930만 · spm16k"]
    A1 --> A2["0527 · gpu-train<br/>42.3M 학습"]
    A2 --> C1[("model/<br/>manuka-model-0527")]

    D --> B1["0611 · preprocess<br/>평문 코퍼스 · spm32k"]
    N --> B1
    M --> B1
    B1 --> B2["0611 · pretrain<br/>81.4M 사전학습"]
    B2 --> B3["0611 · sft<br/>일상대화 30만 쌍"]
    D --> B3
    B3 --> C2[("model/<br/>manuka-model-0611")]

    C1 -.-> APP["Streamlit 메신저<br/>streamlit-dashboard/"]
    C2 --> APP
```

### 입력 형식

```text
대화쌍 · SFT    [BOS] 앞 발화 [SEP] 다음 발화 [EOS]            손실: 다음 발화와 EOS에만
0611 사전학습   [BOS] <daily> <turn> <spk_00> 발화 … [EOS]     손실: 모든 토큰
               [BOS] <pretrain> 뉴스 본문 … [EOS]
추론           [BOS] 사용자 발화 [SEP] → 다음 발화 생성 → [EOS]에서 멈춤
```

### 1. 0527 — 대화쌍으로 바로 학습

| 단계 | 노트북 | 내용 |
|---|---|---|
| 전처리 | [`0527/cpu-prepare.ipynb`](notebook/0527/cpu-prepare.ipynb) | 대화쌍 9,298,863개 생성 → spm16k 학습 → 토큰화 (평균 16.1토큰, 최대 138토큰, epoch당 약 1.5억 토큰) |
| 학습 | [`0527/gpu-train.ipynb`](notebook/0527/gpu-train.ipynb) | 학습 9,112,886 · 검증 185,977 (2%), epoch당 업데이트 2,967번, epoch당 약 35분 |
| 추론 | [`0527/inference.ipynb`](notebook/0527/inference.ipynb) | KV 캐시 디코딩, 대화 루프 |

- **설정** — AdamW(β 0.9 · 0.95, weight decay 0.1), 학습률 3e-4 → 3e-5 (워밍업 1,780스텝 뒤 코사인 감소), 배치 768 × 누적 4, 라벨 스무딩 0.02, bf16/fp16 혼합 정밀도, 그래디언트 클리핑 1.0.
- 10 epoch를 계획했지만 6번째 epoch 도중 수동으로 멈췄다. 저장된 체크포인트는 검증 손실이 가장 낮았던 5번째 epoch(4.2802)다.

### 2. 0611 — 사전학습 후 SFT

| 단계 | 노트북 | 내용 |
|---|---|---|
| 전처리 | [`0611/preprocess.ipynb`](notebook/0611/preprocess.ipynb) | 화자 태그 코퍼스 → spm32k 학습 → 사전학습 청크 1,599,292개, 메신저 SFT 쌍 660,455개 토큰화 |
| 사전학습 | [`0611/pretrain.ipynb`](notebook/0611/pretrain.ipynb) | 81.4M 모델 평문 언어모델 학습, 끊긴 학습 이어 하기 |
| 사전학습 확인 | [`0611/pretrain-infernace.ipynb`](notebook/0611/pretrain-infernace.ipynb) | SFT 전에 이어쓰기(continuation) 결과 확인 |
| SFT | [`0611/sft.ipynb`](notebook/0611/sft.ipynb) | 고품질 일상대화 쌍 300,000개로 미세조정 |
| 최종 추론 | [`0611/fianl-infernace.ipynb`](notebook/0611/fianl-infernace.ipynb) | 채팅형 생성, 종료 이유와 토큰 수 표시 |

**전처리**

1. 일상대화 문서를 `<turn> <spk_00> 발화 <turn> <spk_01> 발화 …` 형태의 한 줄로 바꾼다. 화자 번호는 문서마다 등장 순서대로 붙이고(최대 64명, 그 이상은 `<spk_other>`), 줄 앞에 출처 토큰 `<daily>` · `<pretrain>` · `<messenger>`를 붙인다.
2. 세 출처를 합친 평문 코퍼스(줄당 최대 8,000자)로 SentencePiece Unigram 32k를 학습한다. 출처·화자 태그 69개는 쪼개지지 않도록 user-defined symbol로 등록한다.
3. 사전학습 행은 일상대화와 뉴스만 쓴다. 512토큰 단위로 잘라 뉴스 1,482,980개 + 일상대화 116,312개 = 1,599,292개 청크(epoch당 550,729,748토큰)를 만든다. 16토큰보다 짧은 조각은 버린다.
4. 메신저 대화는 인접 발화쌍 660,455개로 따로 토큰화해 저장한다.

새로 토크나이저를 학습할 때는 8,000자짜리 한글 줄도 포함하도록 SentencePiece의 최대 입력 길이를 32,768바이트로 설정했다. 기존 노트북에서 4,192바이트를 넘어 건너뛴 줄이 포함될 수 있어, 새 토크나이저의 토큰 ID는 공개 모델과 다를 수 있다. 기존 가중치에는 함께 저장된 토크나이저를 사용한다.

**사전학습** — AdamW, 학습률 3e-4 → 3e-5, 배치 128 × 누적 8, 최대 3 epoch, 라벨 스무딩 0.02. epoch마다 `training_checkpoint_latest.pt`(모델·옵티마이저·스케줄러·AMP·난수 상태)를 저장해 Colab 세션이 끊겨도 이어서 학습한다. 노트북에 실행 출력이 저장되지 않아 사전학습 손실은 기록이 없다.

**SFT** — 사전학습 가중치에서 시작해 학습률 2e-5 → 2e-6, weight decay 0.02, 라벨 스무딩 없음, 배치 128 × 누적 4, 1 epoch로 학습했다. 쌍은 0527과 같은 방식으로 문장을 나눈 뒤 [더 엄격한 기준](#학습-데이터로-바꾸는-방식)으로 걸렀다. 30만 쌍은 epoch당 5,836,025토큰(그중 응답 2,623,210토큰), 가장 긴 예시는 98토큰이다.

### 3. 모델 구조

```text
토큰 → 임베딩 → RMSNorm → [Transformer 블록 × N] → RMSNorm → 출력층 → 다음 토큰 확률
                                                   (출력층은 임베딩과 가중치 공유)
Transformer 블록 (pre-norm)
  x = x + α_attn · Attention(RMSNorm(x))
  x = x + α_mlp  · SwiGLU(RMSNorm(x))

  Attention : q·k에 헤드별 RMSNorm(QK-Norm) → RoPE → scaled_dot_product_attention
  SwiGLU    : W3( SiLU(W1·x) ⊙ W2·x )
  α         : 학습되는 잔차 스케일 (초기값 1.0)
```

| 항목 | 0527 | 0611 |
|---|---|---|
| 파라미터 | 42,283,284 (42.3M) | 81,446,680 (81.4M) |
| 어휘 크기 | 16,000 | 32,000 |
| 은닉 차원 `d_model` | 512 | 640 |
| 층 수 | 10 | 12 |
| 어텐션 헤드 (KV 헤드) | 8 (8) | 10 (10) |
| 헤드 차원 | 64 | 64 |
| SwiGLU 중간 차원 | 1,536 | 1,792 |
| 최대 문맥 길이 | 512 | 512 |
| RoPE θ | 1,000,000 | 1,000,000 |
| dropout | 0.08 | 0.08 |
| `model.pt` 크기 | 169 MB (fp32) | 326 MB (fp32) |

- KV 헤드 수(`n_kv_heads`)를 줄이면 GQA로 동작하도록 구현돼 있지만, 두 체크포인트 모두 일반 멀티헤드 어텐션(헤드 수 = KV 헤드 수)이다.
- RoPE 스케일링(`linear` · `ntk`)도 구현돼 있으나 두 모델 모두 배율 1.0이다.
- 선형층·임베딩 가중치는 N(0, 0.02)로 초기화하고, 잔차로 더해지는 출력 투영(`out_proj`, `w3`)만 표준편차 0.02/√(2 × 층 수)로 작게 시작한다.
- 파라미터 수는 `ManukaGenerator.info()`가 보고한 값이며, `model.pt` 크기(파라미터 × 4바이트)와도 맞는다.

### 4. 응답 생성 방식

`[BOS] 사용자 발화 [SEP]`를 넣고 KV 캐시로 한 토큰씩 생성하다가 `[EOS]`가 나오면 멈춘다. `PAD` · `BOS` · `SEP` · `UNK`는 생성하지 않는다.

| 규칙 | 기본값 | 하는 일 |
|---|---|---|
| temperature | 0.72 | 낮을수록 확률이 높은 토큰 위주로 고른다 |
| top-k | 60 | 점수 상위 60개 토큰만 후보로 둔다 |
| top-p | 0.88 | 누적 확률 88%까지의 토큰만 후보로 둔다 (nucleus sampling) |
| repetition penalty | 1.12 | 이미 나온 토큰의 점수를 낮춘다 |
| no-repeat n-gram | 4 | 같은 4-gram이 다시 나오지 않게 한다 |
| 최대 생성 토큰 | v3 64 · 0611 192 · 0527 96 | `config.json`의 `generation` 값 |
| 최소 생성 토큰 | v3 1 · 이전 모델 24 | 그전에는 EOS를 막는다 |
| 문장 끝 EOS | v3 끔 · 이전 모델 켬 | 응답이 `. ! ? … ~` 같은 문장 부호로 끝났을 때만 EOS를 허용한다 |

v3는 입력의 KV 캐시를 공유해 기본 네 응답을 병렬 생성한다. 완성한 응답들 중 질문 반복이 적은 후보를 우선으로, 두 방향의 점수와 문장 유사도, 답변 우도를 조합해 하나를 선택한다. [채점 방식](docs/v3/README.md)을 참고한다.

이전 모델의 마지막 두 규칙은 답이 문장 중간에서 끊기지 않게 하는 장치로, [`fianl-infernace.ipynb`](notebook/0611/fianl-infernace.ipynb)와 [`manuka_inference.py`](streamlit-dashboard/manuka_inference.py)(데모 앱)에서 쓴다.

<p align="right"><a href="#readme-top">맨 위로 ↑</a></p>

---

## 학습 결과

v3는 [같은 한국어 문답 분할을 사용한 비교 실험](docs/v3/README.md)에서 평가했다. 아래 표의 손실은 초기 실험에서 사용한 별도 데이터의 수치다.

| 단계 | 모델 | 학습 데이터 | 검증 손실 | 비고 |
|---|---|---|---|---|
| 0527 대화쌍 학습 | 42.3M · 16k | 대화쌍 930만 | **4.280** (5 epoch) | 10 epoch 계획, 6번째 epoch 도중 중단 |
| 0611 사전학습 | 81.4M · 32k | 청크 160만 · 5.5억 토큰 | 기록 없음 | 노트북 출력 미저장 |
| 0611 SFT | 81.4M · 32k | 대화쌍 30만 | **3.931** (1 epoch) | v3의 시작 가중치 |

<details>
<summary><b>0527 epoch별 검증 손실</b></summary>

<br>

| epoch | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| 검증 손실 | 4.6699 | 4.4575 | 4.3731 | 4.3202 | **4.2802** |

- epoch마다 약 35분이 걸렸다.
- 학습 손실은 처음 100스텝 평균 8.43에서 5번째 epoch 끝 무렵 약 4.27까지 내려갔다.
- 원래 학습 셀의 출력은 [`0527/training.log`](notebook/0527/training.log)에 보관했다.

</details>

> [!TIP]
> **손실값을 읽는 방법** — 0527과 0611은 토크나이저(16k · 32k), 학습 데이터, 라벨 스무딩(0.02 · 없음)이 모두 달라 손실 크기를 직접 비교할 수 없다. 검증 손실은 응답 토큰에 대한 교차 엔트로피일 뿐 대화 품질을 직접 재는 지표가 아니다. v3의 자동 평가도 별도의 사람 평가를 대체하지 않는다.

### 생성 예시

각 초기 체크포인트의 기본 설정으로 `ManukaGenerator.generate_reply(입력, seed=42)`를 CPU에서 실행한 결과다(PyTorch 2.14.1). 같은 시드여도 PyTorch 버전이나 장치가 다르면 결과가 달라질 수 있다.

| 입력 | 0611 | 0527 |
|---|---|---|
| 안녕, 오늘 하루는 어땠어? | 어 내일 하루는 괜찮아. 고맙게도. 넌 그러면은 내가 그 친구랑 같이 여행을 갈 때 어떤 식으로 계획을 짜야? | 오늘 하루는 그냥 밥 먹고 왔어. 마지막 날... 건방지다고.. 마지막 날에??. |
| 주말에 뭐 할 거야? | 주말에 뭐 할 거야? 일하는데? 일하면은. 그럼 평일에 또 한번 해 봐야겠네. 넌 주말에 뭐 하고 싶은데? | 주말에?근데..? 그러니까 주말에도 할 수 있는 거고 주말에도 할 수도 있고..엔 할 수 있는데. |
| 요즘 날씨가 너무 덥다. | 아 맞아. 근데 그거는 좀 힘들긴 했어. 걔네가 원래 옷이 너무 얇아 가지고 그렇게 꾸미고 막 이렇게 하잖아. | 그래서 나는 얇은 옷을 좀 많이 입는 거 같아.. 겨울 같은 때는.? 안 입지. 같고 그냥 니트나 이런 것도 입고 다녀도 되지 않을까? |

두 모델 모두 일상 구어체 문장을 만들어 내지만, 첫마디만 질문의 주제를 따르고 곧 맥락에서 벗어나는 경우가 많다. 0611의 답은 0527보다 문장 부호와 어절이 덜 깨진다. 몇 개 예시에서 본 경향일 뿐 체계적인 평가 결과는 아니다.

<p align="right"><a href="#readme-top">맨 위로 ↑</a></p>

---

## 채팅 데모

[`streamlit-dashboard/`](streamlit-dashboard/)의 Streamlit 앱으로 체크포인트와 대화한다. 실행 방법은 [시작하기](#시작하기)에 있다.

| 파일 | 역할 |
|---|---|
| [`streamlit_messenger_app.py`](streamlit-dashboard/streamlit_messenger_app.py) | 메신저형 UI "Manuka Messenger" — 말풍선 대화, 설정 팝오버, 모델 파일 상태 점검 |
| [`manuka_inference.py`](streamlit-dashboard/manuka_inference.py) | 공통 모델을 사용해 체크포인트 로드와 디코딩을 담당하는 `ManukaGenerator`, `GenerationResult` |

### 화면

- **대화** — 사용자 말풍선은 오른쪽, 모델 답은 왼쪽에 쌓인다. 답마다 생성 토큰 수 · 걸린 시간 · 장치 · 파라미터 수가 칩으로 붙는다. 대화 기록은 화면 표시용이고, 모델에는 **마지막 메시지 하나만** 들어간다.
- **Settings** — 오른쪽 위 버튼으로 연다. 바꾼 값은 다음 메시지부터 적용된다.

| 설정 | 기본값 | 범위 |
|---|---|---|
| Model directory | v5 배포본 → v4 → v3 → 0611 순으로 [자동 선택](#모델-경로와-git-lfs-처리) | 경로 |
| Device | `auto` (CUDA가 있으면 GPU) | `auto` · `cpu` · `cuda` |
| Context length | 512 | 4–512 |
| Max new tokens | v3 64 · 0611 192 | 1 – min(256, 문맥 길이 − 3) |
| Min new tokens | v3 1 · 0611 24 | 0 – min(96, 최대 생성 토큰) |
| Temperature | 0.72 | 0.1–1.5 |
| Top p | 0.88 | 0.05–1.0 |
| Top k | 60 | 0–200 |
| Repetition penalty | 1.12 | 1.0–1.5 |
| No repeat ngram | 4 | 0–8 |
| EOS requires sentence end | v3 끔 · 0611 켬 | 켬 · 끔 |
| Reply candidates | v3 4 | 1–8. 한 개를 선택하면 재채점을 생략한다. |
| Use seed · Seed | 끔 · 42 | 0 – 2³¹−1 |

- **상태 점검** — Settings 아래쪽에 Model Dir · Config · Weights · Tokenizer · Dependencies 상태가 나온다. 문제가 있으면 메시지를 보냈을 때 모델 답 대신 빨간 오류 말풍선으로 이유를 알려 준다.

### 모델 경로와 Git LFS 처리

- 앱은 `model/manuka-model-v5`와 `model/manuka-model-v4`를 차례로 확인해 설정과 필수 파일이 갖춰진 첫 모델을 선택한다. v5는 `config.json`의 `training.pilot`이 `false`일 때만 자동으로 선택한다. 파일럿은 **Settings → Model directory**에 모델 폴더를 직접 지정한다.
- 두 모델 모두 선택할 수 없으면 `model/manuka-model-v3/model.pt`가 있는지 확인해 v3를 선택한다. 이 파일이 없으면 0611의 Streamlit Cloud 경로를 확인한 뒤 로컬 `model/manuka-model-0611`을 찾는다.
- 선택한 폴더의 `model.pt`가 실제 가중치가 아니라 Git LFS 포인터 파일이면 `git lfs pull --include <그 model.pt 경로>`를 자동으로 실행한다. 루트의 [`packages.txt`](packages.txt)는 Streamlit Community Cloud와 Dev Container가 apt로 설치하는 목록이며 `git-lfs` 하나가 들어 있다.
- 앱은 `st.cache_resource`로 모델을 캐시한다. 가중치, 설정, 토크나이저, 토큰 메모리, 데이터 목록의 수정 시간이 바뀌면 다시 불러온다.

### 코드에서 바로 쓰기

저장소 루트에서 실행한다.

```python
import sys
sys.path.append("streamlit-dashboard")

from manuka_inference import ManukaGenerator

gen = ManukaGenerator("model/manuka-model-v3", device="cpu")  # device=None이면 자동 선택
print(gen.info())        # 장치, 어휘 크기, 층 수, 파라미터 수 등

result = gen.generate_reply("주말에 뭐 할 거야?", seed=42)
print(result.text)       # 생성된 답
print(result.token_count, f"{result.elapsed_seconds:.2f}s", result.device)
```

v3에서는 `candidate_count=1`로 한 답변만 생성할 수 있다. `generate_reply`는 `max_ctx`, `max_new_tokens`, `seed`와 [생성 규칙](#4-응답-생성-방식)의 샘플링 인자(`temperature`, `top_p`, `top_k`, `repetition_penalty`, `no_repeat_ngram_size`, `min_new_tokens`, `eos_requires_sentence_end`)를 받는다. 가중치는 `strict=True`로 불러오므로 설정과 구조가 다르면 바로 오류가 난다.

<p align="right"><a href="#readme-top">맨 위로 ↑</a></p>

---

## 저장소 구성

```text
manuka-chat/
├── manuka/                   전처리, 학습, 공통 모델
├── tests/                    데이터·학습·추론 호환성 테스트
├── benchmarks/               학습 속도, v3 대화 품질과 생성 시간 측정
├── docs/v3/                  모델 설명, 평가 결과, 문답 데이터 라이선스
├── model/                    학습된 체크포인트 (Git LFS)
│   ├── manuka-model-0527/    42.3M 파라미터 · spm16k
│   ├── manuka-model-0611/    81.4M 파라미터 · spm32k
│   └── manuka-model-v3/      양방향 학습 모델 · 토큰 메모리
├── notebook/                 Colab 노트북 (실험 날짜별)
│   ├── 0527/                 대화쌍 전처리 → 학습 → 추론
│   ├── 0611/                 전처리 → 사전학습 → SFT → 추론
│   └── v3/                   재학습과 비교 평가
├── streamlit-dashboard/      Streamlit 채팅 앱과 추론 모듈
├── .devcontainer/            GitHub Codespaces · Dev Container 설정
├── example.json              일상대화 원자료 샘플 1건
├── requirements.txt          Python 의존성
├── packages.txt              시스템(apt) 의존성
└── .gitattributes            Git LFS 추적 규칙
```

| 폴더 | 무엇이 있나 |
|---|---|
| **`model/`** | 체크포인트 폴더 3개. 가중치 `model.pt`, 구조·학습 설정 `config.json`, 토크나이저 `spm*.model`이 공통으로 있다. v3에는 `memory.pt`, `manifest.json`, `run.json`도 있다 |
| **`notebook/`** | 노트북 10개. `0527/` 3개, `0611/` 6개, `v3/` 1개 |
| **`streamlit-dashboard/`** | 채팅 앱 `streamlit_messenger_app.py`와 추론 모듈 `manuka_inference.py` |
| **`.devcontainer/`** | Python 3.11 컨테이너, 의존성 자동 설치, 8501 포트 미리보기 |

### 노트북

| 노트북 | 정리 전 이름 | 하는 일 | 실행 출력 |
|---|---|---|---|
| [`0527/cpu-prepare.ipynb`](notebook/0527/cpu-prepare.ipynb) | `01-cpu-prepare-0527` | 대화쌍 생성, spm16k 학습, 토큰화, Drive 저장 | 없음 |
| [`0527/gpu-train.ipynb`](notebook/0527/gpu-train.ipynb) | `02-gpu-train-0527` | 42.3M 모델 학습, 최적 모델 저장·압축 | [학습 로그](notebook/0527/training.log) |
| [`0527/inference.ipynb`](notebook/0527/inference.ipynb) | `03-inference-0527` | 단일 턴 응답 생성, 대화 루프 | 있음 |
| [`0611/preprocess.ipynb`](notebook/0611/preprocess.ipynb) | `04-preprocess-exp` | 화자 태그 코퍼스, spm32k 학습, 사전학습·메신저 SFT 토큰화 | 없음 |
| [`0611/pretrain.ipynb`](notebook/0611/pretrain.ipynb) | `05-pretrain-exp` | 81.4M 사전학습, 학습 체크포인트 이어 하기 | 없음 |
| [`0611/pretrain-infernace.ipynb`](notebook/0611/pretrain-infernace.ipynb) | `06-pretrain-infernace` | 사전학습 모델 이어쓰기 | 없음 |
| [`0611/sft.ipynb`](notebook/0611/sft.ipynb) | `07-sft-online-exp` | 일상대화 30만 쌍 생성과 SFT | 없음 |
| [`0611/sft-online.ipynb`](notebook/0611/sft-online.ipynb) | `07-sft-exp` | 호환용 실행 파일. `sft.ipynb`와 둘 중 하나만 실행 | 없음 |
| [`0611/fianl-infernace.ipynb`](notebook/0611/fianl-infernace.ipynb) | `08-fianl-infernace` | SFT 모델 채팅형 생성, 종료 이유 표시 | 없음 |

[v3 실험 노트북](notebook/v3/train-and-evaluate.ipynb)은 배포 모델 검증, 추가 학습, 여러 시드의 가중치 병합과 기존 구조 비교를 지원한다.

이전 추론 노트북이 예전 파일명을 가리킬 때는 위 표의 두 번째 열로 현재 파일을 찾으면 된다.

<details>
<summary><b>0527과 0611 체크포인트 파일 상세</b></summary>

<br>

| 파일 | 0527 | 0611 | 내용 |
|---|---|---|---|
| `model.pt` | 169 MB · LFS | 326 MB · LFS | `state_dict` (fp32) |
| `config.json` | 1.2 KB | 1.9 KB · LFS | 구조, 특수 토큰, 생성 기본값, 옵티마이저·학습 설정, 최적 검증 손실, 학습 당시 Drive 경로. 0611은 사전학습 모델 경로와 SFT 데이터 정보도 담는다 |
| `spm16k.model` / `spm32k.model` | 550 KB | 854 KB · LFS | SentencePiece 모델 |
| `spm16k.vocab` / `spm32k.vocab` | 322 KB | 638 KB · LFS | 어휘 목록과 점수 |
| `data_manifest.json` | 969 B | 3.4 KB · LFS | 전처리 통계 — 파일·문서·예시 수, 토큰 수, 입력 형식, 특수 토큰 |
| `sft_data_manifest.json` | — | 1.2 KB · LFS | SFT 쌍 규칙, 필터 기준, 통계 |

Git LFS 대상은 [`.gitattributes`](.gitattributes)에 정해져 있다. 0527과 v3는 `model.pt`만, 0611은 폴더 전체가 LFS로 저장된다.

</details>

<details>
<summary><b>루트 파일 상세</b></summary>

<br>

| 파일 | 내용 |
|---|---|
| [`example.json`](example.json) | 일상대화 원자료 샘플 — 국립국어원 구어 말뭉치 형식, 1인 독백, 발화 72개 |
| [`requirements.txt`](requirements.txt) | `streamlit>=1.35`, `numpy>=1.23`, `torch>=2.2`, `sentencepiece>=0.2` |
| [`packages.txt`](packages.txt) | `git-lfs` |
| [`.gitattributes`](.gitattributes) | Git LFS 추적 규칙 |
| [`.devcontainer/devcontainer.json`](.devcontainer/devcontainer.json) | `mcr.microsoft.com/devcontainers/python:1-3.11-bookworm` 이미지, `packages.txt` · `requirements.txt` 설치, Streamlit 자동 실행, 8501 포트 미리보기, VS Code Python · Pylance 확장 |

</details>

<p align="right"><a href="#readme-top">맨 위로 ↑</a></p>

---

## 시작하기

### 준비물

- **Python 3.11 이상**을 사용한다. Dev Container는 3.11이며 v3는 3.14.2에서 검증했다.
- **Git LFS** — Git에서 체크포인트를 받을 때 필요하다. 실제 가중치가 포함된 ZIP에서는 이 단계를 건너뛴다.
- **GPU는 없어도 된다** — CPU만으로 실행되며, 검증 환경에서는 답 하나에 1초가 안 걸렸다.
- **디스크 공간** — 세 모델과 토큰 메모리 약 850 MB에 더해 PyTorch 설치 공간. Linux에서 PyPI의 `torch`는 CUDA 라이브러리까지 받아 수 GB를 차지한다. GPU를 쓰지 않을 거라면 [PyTorch 설치 안내](https://pytorch.org/get-started/locally/)를 따라 CPU 전용 빌드를 먼저 설치해도 된다.

### 설치

전체 ZIP으로 시작하면 압축을 풀고 프로젝트 루트에서 아래 3단계부터 실행한다. Git을 쓰면 v3 파일이 포함된 버전인지 확인한다.

```bash
# 1. Git LFS 켜기 (컴퓨터마다 한 번)
git lfs install

# 2. 저장소와 체크포인트 받기
git clone https://github.com/Chika1472/manuka-chat.git
cd manuka-chat
git lfs pull                    # 체크포인트가 포인터 파일로만 받아졌을 때 실제 파일을 받는다

# 3. 가상환경과 의존성
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 실행

```bash
streamlit run streamlit-dashboard/streamlit_messenger_app.py
```

브라우저에서 <http://localhost:8501>을 연다. v5나 v4를 따로 배포하지 않았다면 [모델 선택 순서](#모델-경로와-git-lfs-처리)에 따라 v3를 먼저 찾는다.

| 하고 싶은 일 | 방법 |
|---|---|
| **v3와 대화** | 위 명령을 실행하고 바로 메시지를 입력한다 |
| 0611 모델과 대화 | Settings → Model directory에 `model/manuka-model-0611`을 입력한다 |
| 0527 모델과 대화 | Settings → Model directory에 `model/manuka-model-0527`을 입력한다 (저장소 루트에서 실행한 경우) |
| 같은 입력에 같은 답 받기 | Settings → Use seed를 켠다 |
| 파이썬 코드에서 쓰기 | [`ManukaGenerator`](#코드에서-바로-쓰기)를 쓴다 |
| GitHub Codespaces | [Dev Container 설정](.devcontainer/devcontainer.json)이 메신저 앱을 실행하고 8501 포트를 전달한다. |

> [!NOTE]
> 이번 v3 검증에는 Python 3.14.2, PyTorch 2.10.0+cu126, Streamlit 1.58.0, SentencePiece 0.2.3을 썼다. CPU 앱에서 v3 → 0611 → 0527 → v3 순으로 모델을 바꿔 가며 답변 생성을 확인했다.

### 노트북으로 다시 학습하기

v3는 [전용 노트북](notebook/v3/train-and-evaluate.ipynb)을 사용한다. 아래 준비 방법은 이전 두 실험에 해당한다.

1. **학습 코드**를 먼저 준비한다. Colab에서는 [`manuka/`](manuka/) 폴더를 `MyDrive/manuka-chat/manuka/`로 복사한다. 또는 저장소 루트에서 `python -m zipfile -c manuka-training.zip manuka`를 실행해 만든 ZIP을 `MyDrive/manuka-training.zip`으로 올린다. 로컬 Jupyter에서는 저장소 안에서 열면 된다.
2. **원자료**는 `MyDrive/text_dataset/dataset/`에 둔다. 0527에는 일상대화만 필요하고, 0611 전처리에는 [세 가지 원자료](#데이터)가 모두 필요하다. 기존 `prepared/` 폴더가 있으면 전처리를 건너뛸 수 있다.
3. **실행**할 노트북을 열고 첫 셀에 출력되는 학습 코드 위치와 두 번째 코드 셀의 `TEXT_ROOT`를 확인한다. 실행 폴더나 Drive에 저장소가 있으면 ZIP보다 먼저 사용한다. 각 단계에서 같은 데이터 경로를 사용한다. Colab에서 코드를 업데이트한 경우 런타임을 다시 시작한다.

| 버전 | 실행 순서 | 런타임 | 결과가 저장되는 곳 (`MyDrive/text_dataset/manuka/` 아래) |
|---|---|---|---|
| 0527 | `cpu-prepare` → `gpu-train` → `inference` | 전처리 CPU, 학습 GPU, 추론 GPU 또는 CPU | `manuka-0527/prepared/`, `manuka-0527/manuka-model/` |
| 0611 | `preprocess` → `pretrain` → (`pretrain-infernace`) → `sft` → `fianl-infernace` | 전처리 CPU, 학습 GPU, 추론 GPU 또는 CPU | `04-preprocess-exp/prepared/`, `04-preprocess-exp/manuka-pretrain-model/`, `04-preprocess-exp/manuka-sft-model/` |

학습이 끝난 모델 폴더(`manuka-model/` 또는 `manuka-sft-model/`)를 이 저장소의 `model/` 아래에 넣고 Settings에서 그 경로를 지정한다. 노트북의 마지막 셀은 폴더와 같은 이름의 ZIP을 만든다.

> [!WARNING]
> 같은 폴더를 사용하면 `model.pt`, `config.json`, ZIP을 덮어쓴다. 새 실험은 `DATA_ROOT`를 분리한다. 0611 사전학습은 `training_checkpoint_latest.pt` 또는 이전 형식의 `training_checkpoint_epoch1.pt`에서 **마지막으로 저장한 epoch 다음부터** 재개한다. SFT는 기존 토큰 파일을 재사용한다. 원자료나 토크나이저를 바꿨다면 `FORCE_REBUILD_SFT_DATA = True`로 다시 만든다.

### 로컬에서 학습하기

v3는 [별도 명령](docs/v3/README.md)을 사용한다. 다음 명령은 0527과 0611용이다.

설치 후 저장소 루트에서 실행한다. 아래 예시는 `text_dataset/` 아래의 파일 배치를 Drive와 같게 둔다. 원자료에서 시작할 때는 필요한 실험의 전처리만 실행한다.

로컬에서 `python -m pip install "orjson>=3.9"`을 실행하면 대용량 JSONL 처리가 빨라진다. 패키지가 없으면 Python 기본 JSON 모듈을 쓴다. Colab 노트북에서는 설치를 자동으로 시도한다.

```python
from pathlib import Path
from manuka.dialogue import prepare_0527
from manuka.preprocess import prepare_0611

root = Path("text_dataset")
prepare_0611(root / "manuka/04-preprocess-exp", root / "dataset")
# prepare_0527(root / "manuka/manuka-0527", root / "dataset")
```

```bash
# 0611 사전학습 후 SFT
python -m manuka.train pretrain text_dataset/manuka/04-preprocess-exp
python -m manuka.train sft text_dataset/manuka/04-preprocess-exp --archive

# 0527 실험을 따로 실행할 때
python -m manuka.train 0527 text_dataset/manuka/manuka-0527 --archive
```

- **GPU 메모리**가 부족하면 배치를 줄이고 누적 횟수를 늘린다. 예를 들어 사전학습에 `--batch-size 4 --accum 256 --gradient-checkpointing`을 붙이면 한 번에 업데이트하는 예시 수를 1,024개로 유지한다. 노트북에서는 `replace(DEFAULTS[PHASE], batch_size=4, accum=256, gradient_checkpointing=True)`로 설정한다.
- **길이별 배치**는 한 번의 업데이트에 쓰이는 예시 안에서 패딩이 줄어들 때만 적용한다. 정답 토큰에 원래 미니배치의 가중치를 적용하므로 짧은 응답의 비중이 달라지지 않는다. 드롭아웃과 부동소수점 덧셈 순서는 달라질 수 있다. 긴 응답이 모여 순간 GPU 메모리가 늘어나면 `--no-group-by-length` 또는 노트북의 `group_by_length=False`로 기존 순서를 쓴다.
- **손실 계산**은 정답 위치에서만 마지막 정규화와 어휘 투영을 수행한다. 기본적으로 4,096토큰을 넘으면 출력층을 나눠 계산하고 역전파 때 해당 부분을 다시 계산한다. `--loss-chunk-size 0`으로 끌 수 있다. 오른쪽 패딩만 사용해야 인과 어텐션에 별도 패딩 마스크가 필요 없다.
- **데이터 호환성**을 위해 기존 JSONL의 `labels`와 마스킹을 계속 읽는다. 새 0611 사전학습 파일에는 중복되는 `labels`를 기록하지 않는다. 파일을 외부 코드에서 읽을 때는 `row.get("labels", row["input_ids"])`로 정답을 얻는다. 0527과 SFT는 응답 마스크가 있는 `labels`를 저장한다.
- **모델 ZIP**은 `--archive`로 만든다. 기본값은 `.pt` 파일을 그대로 넣어 저장 시간을 줄인다. 용량을 줄이려면 `--compress-weights` 또는 노트북의 `archive_model(MODEL_DIR, compress_weights=True)`를 쓴다. ZIP과 체크포인트는 새 파일을 완성한 뒤 기존 파일을 교체한다.
- **재현성**을 위해 시드 42로 검증 데이터를 고르고 학습 순서는 epoch별 난수 생성기로 정한다. 기존 체크포인트를 읽을 수 있지만 이전 노트북과 배치 순서 및 혼합 정밀도 연산 결과가 달라질 수 있다. `--no-resume`, `--rebuild-sft` 등 전체 옵션은 `python -m manuka.train --help`에서 확인한다.
- **토크나이저 일치 여부**는 사전학습을 재개할 때 저장된 모델 폴더와 비교하고, 새 SFT 캐시에는 토크나이저의 체크섬을 기록한다. 이전 SFT 캐시에 체크섬이 없으면 자동으로 대조할 수 없으므로 토크나이저가 바뀌었다면 `--rebuild-sft`를 사용한다.

### 학습 코드 검증

```bash
python -m pip install pytest
python -m pytest -q tests
python -m benchmarks.training
python -m benchmarks.updates
```

테스트는 작은 한글 ZIP과 축소 모델로 전처리, 손실과 기울기 비교, 학습 재개, 채팅 모듈 로드까지 검증한다. 별도 원자료와 공개 가중치 없이 실행할 수 있다.

두 벤치마크는 CUDA와 합성 입력을 사용한다. `benchmarks.training`은 0611 크기 모델에서 전체 패딩 위치와 정답 위치만 계산한 경우의 순전파·역전파를 비교한다. `benchmarks.updates`는 같은 샘플로 길이별 배치를 켜고 끈 뒤 배치 조립, GPU 전송, 기울기 누적과 AdamW까지 측정한다. 예를 들어 `python -m benchmarks.updates sft`는 SFT만 실행한다. 두 명령 모두 파일 읽기와 저장 시간은 제외한다.

<p align="right"><a href="#readme-top">맨 위로 ↑</a></p>

---

## 참고자료

**구현에 쓰인 기법**

- Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., & Liu, Y. (2021). RoFormer: Enhanced Transformer with Rotary Position Embedding. [arXiv:2104.09864](https://arxiv.org/abs/2104.09864) — RoPE
- Zhang, B., & Sennrich, R. (2019). Root Mean Square Layer Normalization. *NeurIPS 2019*. [arXiv:1910.07467](https://arxiv.org/abs/1910.07467) — RMSNorm
- Shazeer, N. (2020). GLU Variants Improve Transformer. [arXiv:2002.05202](https://arxiv.org/abs/2002.05202) — SwiGLU
- Henry, A., Dachapally, P. R., Pawar, S., & Chen, Y. (2020). Query-Key Normalization for Transformers. *Findings of EMNLP 2020*. [arXiv:2010.04245](https://arxiv.org/abs/2010.04245) — QK-Norm
- Press, O., & Wolf, L. (2017). Using the Output Embedding to Improve Language Models. *EACL 2017*. [arXiv:1608.05859](https://arxiv.org/abs/1608.05859) — 임베딩–출력층 가중치 공유
- Loshchilov, I., & Hutter, F. (2019). Decoupled Weight Decay Regularization. *ICLR 2019*. [arXiv:1711.05101](https://arxiv.org/abs/1711.05101) — AdamW
- Kudo, T., & Richardson, J. (2018). SentencePiece: A simple and language independent subword tokenizer and detokenizer for Neural Text Processing. *EMNLP 2018*. [arXiv:1808.06226](https://arxiv.org/abs/1808.06226)
- Kudo, T. (2018). Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates. *ACL 2018*. [arXiv:1804.10959](https://arxiv.org/abs/1804.10959) — Unigram 토크나이저
- Holtzman, A., Buys, J., Du, L., Forbes, M., & Choi, Y. (2020). The Curious Case of Neural Text Degeneration. *ICLR 2020*. [arXiv:1904.09751](https://arxiv.org/abs/1904.09751) — top-p 샘플링
- Keskar, N. S., McCann, B., Varshney, L. R., Xiong, C., & Socher, R. (2019). CTRL: A Conditional Transformer Language Model for Controllable Generation. [arXiv:1909.05858](https://arxiv.org/abs/1909.05858) — repetition penalty

**도구**

- [PyTorch](https://pytorch.org/) · [SentencePiece](https://github.com/google/sentencepiece) · [Streamlit](https://streamlit.io/) · [Google Colab](https://colab.research.google.com/) · [Git LFS](https://git-lfs.com/)

**자료 출처**

- 일상대화 원자료 형식은 국립국어원 구어 말뭉치를 따른다([`example.json`](example.json) 메타데이터 기준). 국립국어원 말뭉치는 [모두의 말뭉치](https://corpus.korean.go.kr/)에서 이용 신청을 거쳐 받을 수 있다.

- v3 학습과 평가에는 [송영숙 님의 Chatbot_data](https://github.com/songys/Chatbot_data/tree/4cf20d13fc46f5037fd1c531cd566e2dd9f72974)를 사용했다. [MIT 라이선스 사본](docs/v3/Chatbot_data-LICENSE.txt)을 포함한다.

원자료의 저작권과 이용 조건은 각 제공처의 정책을 따른다.

<p align="right"><a href="#readme-top">맨 위로 ↑</a></p>
