# Trust-Aware Spam Ranking 기반 비교 실험 및 분석

## Overview
- 문제: 웹 host 그래프가 주어졌을 때, 어떤 조건이 가장 Spam host를 잘 탐지할 것인가 
- 목표: PageRank, Personalized PageRank(PPR), TrustRank, Spam mass를 같은 power iteration 위에서 구현해 비교하고, trusted seed를 어떻게 고르느냐(출처, 개수, noise, β)가 탐지 성능에 주는 영향을 평가
- 사용 데이터셋: [WEBSPAM-UK2007](https://chato.cl/webspam/datasets/uk2007/) (`.uk` 웹 host 그래프 114,529개 host, 1,836,441개 edge + host 단위 spam 라벨). 파일 형식, 라벨, 통계, 라이선스는 [data/README.md](data/README.md) 참고.
- 주요 결과: validation에서 고른 Spam mass + `domain_high_pr` seed가 test에서 PR-AUC 0.0869로 기본 TrustRank(0.0777)보다 평균 +0.0093 높았음(5회 반복 모두 유의). 전체 수준은 낮고(무작위 기준선 0.0594의 약 1.46배), 개선은 순위 맨 위가 아니라 오히려 중간 구간에서 나왔음.


## Team 

- 팀 번호: G05

| 이름 | E-mail | 담당 | 
|---|---|---|
| 양지윤 | yangji03@ajou.ac.kr | 데이터, 그래프, 랭킹 엔진 등 |
| 김재학 | kimjaehak@ajou.ac.kr | seed, PPR, TrustRank, spam mass 등 |
| 김지환 | kjasonh03@ajou.ac.kr | 평가 protocol, 실험 E1–E6, final test, 결과 분석 |


## Repository layout

```
Trust-Aware_Spam_Ranking/
├── configs/
│   ├── default.yaml            # 공통 설정 (경로, β, tol, 분할 비율, 난수, PPR 도메인)
│   ├── seeds.yaml              # topic, trusted seed 기본 선정 조건
│   ├── experiments/e1–e6.yaml  # 실험 E1–E6 설정
│   └── final.yaml              # 최종 test 평가 목록 (test 실행 전 commit)
├── data/
│   ├── README.md               # 데이터 출처, 파일 형식, 라벨, 통계, SHA-256, 라이선스
│   ├── raw/                    # 원본 (Git 제외, download_data.py가 생성)
│   └── processed/              # 전처리 결과 (Git 제외, build_processed.py가 생성)
├── src/  
│   ├── common/schema.py        # 공통 자료형 HostGraph, Dataset, 라벨 상수
│   ├── config.py               # 설정 파일 읽기
│   ├── data.py                 # 원본 parsing, train/val/test 분할, load_dataset
│   ├── graph.py                # 전이 행렬, 도메인 판정
│   ├── rank.py                 # 공통 power iteration, PageRank
│   ├── ppr.py                  # Personalized PageRank
│   ├── trust.py                # TrustRank, spam mass, hop 거리, Inverse PageRank
│   ├── seeds.py                # seed 설정 검증, topic, trusted seed 선정, 개인화 벡터
│   ├── seed_strategies.py      # seed 선정 전략 (domain, commercial, high_pr, svd, domain_high_pr)
│   ├── baselines.py            # random, in-degree baseline
│   └── metrics.py              # PR-AUC, ROC-AUC, P@K, 점수 방향, paired bootstrap
├── scripts/  
│   ├── download_data.py        # 원본 다운로드
│   ├── build_processed.py      # raw → processed
│   ├── run_experiment.py       # 실험 E1–E6 (validation)
│   ├── run_final_test.py       # 최종 test (한 번만)
│   ├── run_baselines.py        # (선택) PageRank, baseline 점수 저장
│   └── run_seeded_rankings.py  # (선택) PPR, TrustRank 등 점수 저장
├── notebooks/  
│   ├── 01_eda.ipynb            # 데이터 탐색
│   └── 02_results.ipynb        # 결과 표, 그림, 오류 분석
├── results/  
│   ├── metrics/                # 실험, test 결과 CSV와 요약 표(summary_*.md), 분석 표
│   ├── figures/                # EDA, 실험, test 그림
│   └── scores/                 # (선택) 점수 파일 (Git 제외)
├── tests/                      # pytest (엔진, 설정, seed, PPR, trust, 지표, seed 전략, 실험 runner)
├── docs/  
│   ├── function_reference.md   # 함수 사용법과 공통 자료형
│   ├── file_entry.md           # 파일별 담당과 내용
│   └── AI_USE.md               # AI 사용 기록
├── requirements.txt            # 패키지 버전 고정
└── pytest.ini
```


# Data


## Sources and acquisition
- WEBSPAM-UK2007 공식 사이트(https://chato.cl/webspam/datasets/uk2007/)에서 `scripts/download_data.py`가 원본 4개(host graph, hostname, SET1·SET2 라벨)를 직접 받음.  
(아래 How to run 참고)

- 원본 파일 목록, 형식, SHA-256, 라이선스(CC BY-NC-SA 3.0)는 [data/README.md](data/README.md)에 있음.
- `data/raw/`, `data/processed/`는 Git에 올리지 않음.


## Preprocessing

`build_processed.py`가 원본 4개를 읽어 `data/processed/`에 아래 파일을 만듦. 실행 결과와 점검 통계는 `meta.json`에 기록되며, 기대값과 다르면 경고를 출력함.

| 단계 | 처리 | 결과 |
|---|---|---|
| 그래프 | host 단위 link 파일(`도착id:링크수`)을 인접 행렬 A로 변환(`A[i, j]` = i → j link 수). self-loop 제거, 중복 edge 합산 | 114,529 host, 1,836,441 edge (self-loop 0, 중복 0) |
| host 이름 | 줄 번호 = host id. id를 다시 매기지 않음 | `hostnames.txt` |
| 라벨 | SET1·SET2 라벨을 host id에 연결 (spam / nonspam / undecided) | 6,479개 (SET1 4,275, SET2 2,204) |
| 분할 | SET1을 사이트 단위로 train/val 층화 분할(val 30%, `random_seed` 42). SET2는 test | train 2,798 (spam 155), val 1,200 (spam 67), test 2,055 (spam 122) |
| 제외 | undecided host는 train/val/test 모두에서 제외 | SET1 277개, SET2 149개 |

- 사이트 단위 분할: 같은 사이트(예: `www1.example.co.uk`와 `www2.example.co.uk` → `example.co.uk`)의 host는 train과 val 중 한쪽에만 들어감. seed와 같은 사이트의 host가 val에 들어가 성능이 부풀려지는 누수를 막기 위함. train과 val이 공유하는 사이트는 0개임.
- 전이 행렬: 기본은 link 수와 무관하게 out-link 하나당 1/out-degree(강의 방식)임. link 수에 비례하는 가중 버전은 비교용(가중 PageRank)으로만 씀.
- dead end: out-link가 없는 host가 49,379개(43.1%)라 power iteration에서 teleport로 처리함(`dangling: teleport`). in-link가 없는 host는 4,766개, 고립 host는 3,380개임.
- 결측값 처리나 feature 변환은 하지 않음. 모든 host를 그래프에 남기고 라벨이 없는 host도 점수 계산에는 포함함.


# How to run

## Environment/setup
- Python 3.12
- 패키지: `pip install -r requirements.txt`


## Run

모든 commands는 프로젝트 루트에서 실행함. 

### 1. Data preparation
```
python scripts/download_data.py      # 원본 4개 → data/raw/ (이미 받은 파일은 건너뜀)
python scripts/build_processed.py    # data/raw/ → data/processed/ (그래프, 라벨, train/val/test 분할)
```
- 처음 한 번 실행함. 데이터 출처와 전처리 내용은 위 Data 절 참고.

### 2. Validation

```
python scripts/run_experiment.py configs/experiments/e1.yaml   #  E1: 방법 9개 비교
python scripts/run_experiment.py configs/experiments/e2.yaml   #  E2: seed 출처
python scripts/run_experiment.py configs/experiments/e3.yaml   #  E3: seed 개수
python scripts/run_experiment.py configs/experiments/e4.yaml   #  E4: seed noise
python scripts/run_experiment.py configs/experiments/e5.yaml   #  E5: β
python scripts/run_experiment.py configs/experiments/e6.yaml   #  E6: SVD seed
```

- 점수는 실행 중에 계산하므로 다른 script를 먼저 돌릴 필요가 없음.
- 결과는 `results/metrics/e1.csv` … `e6.csv`에 저장됨. validation만 사용함.
- `--n-boot 200`을 붙이면 빠르게 확인할 수 있음. 보고서 수치는 기본값 1000으로 만들었음.

### 3. Test

```
python scripts/run_final_test.py     
# configs/final.yaml의 목록을 test에서 평가 → results/metrics/final_test.csv
```
- cf., test를 여러 번 보지 않도록 결과 파일이 이미 있으면 실행하지 않음. repository에는 제출한 결과 파일이 들어 있으므로, 다시 만들어 확인하려면 `--overwrite`를 붙임.



### 4. Reproducing Tables/Figures
| 노트북 | 만드는 것 |
|---|---|
| `notebooks/01_eda.ipynb` | 데이터 통계표, degree 분포, 도메인별 spam 비율 그림 → `results/figures/` |
| `notebooks/02_results.ipynb` | E1–E6, 최종 test 요약 표(`results/metrics/summary_*.md`), 결과 그림(`results/figures/e*.png`, `final_test.png`), 오류 분석 표 |
| `notebooks/03_report_figures.ipynb` | 보고서 Table VIII(`results/metrics/link_distribution.md`), 상위 k개 표(`test_topk.md`), Fig. 2(`results/figures/test_cumulative.png`), Fig. 3(`test_before_after.png`) |
- EDA(01) 노트북은 데이터를 다운받은 후 진행
- 결과(02) 노트북은 실험을 모두 진행하고 얻은 결과로 실행.


### (Optional) Saving score files

점수 파일 저장 및 확인 방법
```
python scripts/run_baselines.py        
# PageRank, random, in-degree 점수 → results/scores/

python scripts/run_seeded_rankings.py  
# PPR, TrustRank, spam mass, hop, Inverse PageRank 점수 → results/scores/
```

- 진행한 실험과 별개로, 점수를 파일로 따로 보고 싶을 때만 사용.  
- 실험과 동일 조건에서 점수를 보려면 따로 설정 파일을 작성해야 함.

### (Optional) Running tests
코드가 잘 동작하는지 테스트. 데이터 불필요.

```
pytest     
```

### (Optional) Running New Experiments

E1–E6 외에도 설정 파일을 새로 만들어 같은 방식으로 실험할 수 있음.

1. `configs/experiments/` 아래에 YAML 파일 작성 (예: `e7.yaml`)
2. 아래 command로 실행 → 결과는 `results/metrics/<name>.csv`에 저장

```
python scripts/run_experiment.py configs/experiments/e7.yaml
```

설정 파일 예시:

```yaml
name: e7                                   # 결과 파일 이름 (results/metrics/e7.csv)
methods: [trustrank, spam_mass]            # 평가할 방법
fixed: {n_seeds: 100}                      # 모든 조합에 고정할 값 (선택)
grid:                                      # 바꿔 가며 돌릴 값 (모든 조합을 실행)
  seed_strategy: [random, domain_high_pr]
  beta: [0.85, 0.95]
  random_seed: [0, 1, 2, 3, 4]
reference: {method: trustrank, seed_strategy: random, beta: 0.85}   # Δ, ↑/↓를 계산할 비교 기준. grid 안의 조합이어야 함 (선택)
```

| 항목 | 쓸 수 있는 값 |
|---|---|
| `methods` | `random`, `indegree`, `pagerank`, `pagerank_weighted`, `inverse_pagerank`, `ppr`, `trustrank`, `spam_mass`, `hop` |
| `seed_strategy` | `random`, `domain`, `commercial`, `high_pr`, `svd`, `domain_high_pr` |
| `n_seeds` | 양의 정수 또는 `all` (train nonspam 전체) |
| `contamination_rate` | 0–1 (seed 중 spam 비율, `random` 전략에서만 지원) |
| `beta` | 0–1 (link를 따라갈 확률) |
| `random_seed` | 0 이상의 정수 |

- 지정하지 않은 값은 `configs/default.yaml`(β 등)과 `configs/seeds.yaml`(seed 100개 등)의 기본값을 따름.
- validation만 사용함. test 평가는 `run_final_test.py`에서만 함.
- `--n-boot 200`을 붙이면 bootstrap 반복 수를 줄여 빠르게 확인 가능.

# Algorithms

PageRank 계열 방법은 하나의 power iteration(`src/rank.py`)을 공유하고 teleport 벡터만 다름.

| 알고리즘 | 역할 | 구현 |
|---|---|---|
| PageRank | link 구조만으로 host 중요도 계산. 비교 기준 | `src/rank.py` |
| Personalized PageRank | `ac.uk`, `gov.uk` host로만 teleport (라벨 미사용) | `src/ppr.py` |
| TrustRank | trusted seed(학습용 NONSPAM)로만 teleport | `src/trust.py` |
| Spam mass | (PageRank − TrustRank) / PageRank. 클수록 spam 의심 | `src/trust.py` |
| Truncated SVD | 인접 행렬의 out-link 패턴 축마다 seed 후보 선정 (E6) | `src/seed_strategies.py` |

- baseline: random, in-degree, 가중 PageRank, Inverse PageRank, hop 거리.



# Settings and Random seeds

모든 script와 notebook은 `configs/`의 설정을 읽음. bootstrap 반복 수와 난수만 script 인자의 기본값을 씀.

| 항목 | 값 | 위치 |
|---|---|---|
| β / tol / max_iter / dead end | 0.85 / 1.0e-8 / 300 / teleport | `configs/default.yaml` `rank` |
| train/val 분할 | SET1을 사이트 단위로 val 30%, `random_seed` 42. test = SET2 | `configs/default.yaml` `split` |
| PPR 도메인 | `ac.uk`, `gov.uk` | `configs/default.yaml` `domains` |
| 기본 trusted seed | 학습용 NONSPAM에서 무작위 100개 | `configs/seeds.yaml` |
| 실험 반복 | `random_seed` 0–4 (seed 추첨, random baseline) | `configs/experiments/*.yaml`, `configs/final.yaml` |
| bootstrap | 1,000회, `seed` 0 | `scripts/run_experiment.py` 기본값 |


# Evaluation

- 점수는 전체 그래프에서 한 번 계산하고, 라벨은 seed 선정(train), 설정 선택(val), 최종 채점(test)에만 씀.
- 지표: PR-AUC(주 지표), ROC-AUC, P@K(경계 동점은 기댓값). UNDECIDED host는 평가에서 제외함.
- 신뢰구간: stratified paired bootstrap 1,000회, 95% percentile. 기본 TrustRank와의 차이를 5회 반복마다 검정함.
- 방법, 설정, 점수 방향은 validation으로만 정하고, `configs/final.yaml`을 commit한 뒤 test를 한 번만 봄.


# References and External code

- 데이터: "Web Spam Collections", http://chato.cl/webspam/datasets/ (WEBSPAM-UK2007). Laboratory of Web Algorithmics, University of Milan 수집. 접근일 2026-11-20. 라이선스 CC BY-NC-SA 3.0.
- 방법: PageRank (Page et al., Stanford InfoLab TR 1999-66), TrustRank (Gyöngyi et al., VLDB 2004), spam mass (Gyöngyi et al., VLDB 2006).
- 외부 라이브러리(버전은 `requirements.txt`): numpy, scipy(희소 행렬, truncated SVD `svds`), pandas, scikit-learn(PR-AUC, ROC-AUC 계산), PyYAML, matplotlib, pytest. networkx는 `tests/test_rank.py`에서 PageRank 결과 검증에만 씀.
- `src/`, `scripts/`, `tests/`, `notebooks/`의 코드는 모두 팀이 작성했음. 외부에서 가져온 코드는 없음.


# AI-use statement

본 팀은 2026-11-17부터 2026-12-04까지 코드 구현, 테스트, 노트북, 문서 작성을 위해 OpenAI Codex(GPT-6 Sol/Luna)와 Anthropic Claude(Claude Opus 5.5, Claude Sonnet 5.5)를 사용하였음. 도움받은 파일과 작업, 검증 방법은 [docs/AI_USE.md](docs/AI_USE.md)에 작업별로 기록. `pytest`, 작은 예제와의 대조, 원본 데이터 직접 집계, 결과 CSV 재계산으로 출력을 검증하고 수정.
