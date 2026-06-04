"""
config.py
---------
전역 설정 파일.
실험에 사용할 파라미터, 함수 목록, 저장 경로 등을 한 곳에서 관리한다.
"""

import os

# ──────────────────────────────────────────────
# 경로 설정
# ──────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(BASE_DIR, "results")
TABLES_DIR  = os.path.join(RESULTS_DIR, "tables")
FIGURES_DIR = os.path.join(RESULTS_DIR, "figures")

# ──────────────────────────────────────────────
# 1차원 실험 설정
# ──────────────────────────────────────────────

# 격자 기반 방법: 분할 수 n 목록
QUADRATURE_N_LIST = [4, 8, 16, 32, 64, 128, 256, 512, 1024]

# Monte Carlo 계열: 표본 수 N 목록
MC_N_LIST = [10, 50, 100, 500, 1_000, 5_000, 10_000, 50_000, 100_000]

# Monte Carlo 반복 실험 횟수 (평균 오차 & 표준편차 계산용)
MC_REPEAT = 30

# ──────────────────────────────────────────────
# 고차원 실험 설정
# ──────────────────────────────────────────────

# 실험할 차원 목록
HIGH_DIM_LIST = [1, 2, 3, 5, 8, 10]

# 고차원 격자 기반: 차원별 분할 수
#   차원이 커질수록 n을 줄여 계산량 폭발을 방지
HIGH_DIM_QUAD_N = {1: 64, 2: 32, 3: 16, 5: 8, 8: 4, 10: 4}

# 고차원 Monte Carlo: 표본 수
HIGH_DIM_MC_N = 50_000

# ──────────────────────────────────────────────
# 사용할 테스트 함수 이름 목록
# (functions.py 의 FUNCTIONS 딕셔너리 키와 일치해야 함)
# ──────────────────────────────────────────────
FUNCTIONS_1D = ["sin", "sin10x", "gaussian_peak", "runge", "step", "steep_sigmoid"]
FUNCTIONS_HD = ["exp_product", "sum_of_squares"]

# ──────────────────────────────────────────────
# 사용할 근사법 목록
# ──────────────────────────────────────────────
QUADRATURE_METHODS = ["midpoint", "trapezoidal", "simpson", "gauss"]
MC_METHODS         = ["monte_carlo", "quasi_mc", "mcmc"]

# ──────────────────────────────────────────────
# 그래프 설정
# ──────────────────────────────────────────────
FIGURE_DPI    = 150
FIGURE_FORMAT = "png"   # "png" or "pdf"
