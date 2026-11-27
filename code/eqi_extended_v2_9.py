"""
EQI S119 — 확장 번역 코드 v2.9 (v2.7 전체 무수정 + 확률·통계 법칙 6단계 ψ 파이프라인: 볼츠만)
  v2.8 → v2.9 (MAPSI §118 지적 → perplexity S119 검토 4건, v2.8 원본·로그 보존, v2.8 계산값·태그 불변)
    ① PS-8: 계산 정의 (p0 = 1/Z) 와 §118 공리상 역할 (공리 1 켤레쌍 x = Z, y = p0) 병기
    ② seed 성분쌍 (a, b) 과 켤레쌍 (Z, p0) 구별: 필드 seed_pair / conj_pair 분리, 각 쌍의 곱·제곱합 기록 (PR 묶음)
    ③ PS-7 '무관' 범위 한정: 현재 p0 계산식의 입력 의존성 (|ψ0|², Z(n)) 에 한정, 물리 주장 아님
    ④ 거시·로컬 보른 1 → 미시·글로벌 Z(n) 연결을 함수 born_to_global() · 수식 · 장부로 명시 (BG 묶음)
       Z(n) = B_loc + C(n),  B_loc = |ψ0|² = 1 (보른, 페르마 정적분, D1 승격 자리)
                             C(n) = n·TRANSFER = n·(FEYNMAN − FERMAT) = n·GAP (파인만 열린 몫, 일 장부)
       리프트 Ψ = √Z·ψ0 (관측 전 부정적분) ↔ 관측 Ψ/√Z = ψ0 (정적분 1 복원), 접점 n = 0: Z = 1 = μ + Λ
  ── 아래는 v2.8 머리말 (보존) ──
EQI S119 — 확장 번역 코드 v2.8 (v2.7 전체 무수정 + 확률·통계 법칙 6단계 ψ 파이프라인: 볼츠만)
  v2.7 → v2.8 (S119 인수인계 §2.0, MAPSI S118 확정 6단계 / MAPSI S119 비율 1 = 보른 규칙 확인)
    · v2.7 은 모듈로 import 해서 111 줄을 그대로 다시 실행 (코드·출력 무수정, 원본·로그 보존)
    · 새 묶음 PS (①②③ 보른 → seed ψ → 재정규화), PH (④ 오일러 다리), LT (⑤ 격자), CM (⑥ 공통 모듈),
      BZψ (기존 BZ-1~9 와 대조) 를 v2.7 ROWS 뒤에 추가
  방향 (전방 연역, MAPSI S119 정정):
    ① 비율 1 = 보른 규칙 |ψ|² = 1 (거시/로컬, D1 승격 자리, 관측 후 정적분 1)
    ② ψ0 = a + i·b, a = D1(0) = tanh(φ⁻²), b = D2(0) = √(1 − a²)   (이론적 기반 v1 §8)
    ③ 1 → Z(n) = 1 + n·GAP (미시/글로벌, 관측 전 부정적분): 진폭 리프트 Ψ(n) = √Z(n)·ψ0 → |Ψ|² = Z
       (Z·ψ0 는 노름 Z² 이므로 쓰지 않음, perplexity S119 검토 01)
       관측 = 정적분 1 복원 (Ψ/√Z). 이때 노름 장부 Z = 1 (페르마 단일 경로) + n·GAP (파인만 열린 몫) 의
       몫으로 볼츠만 점유 p0 = 1/Z, p1 = n·GAP/Z 가 나옴 → 볼츠만 확률은 출발점이 아니라 재현 대상
    ④ 위상 장부: θ_seed = atan2(b, a), θ_cycle = n_im·IG, total_phase 는 따로 기록.
       초기 위상을 더한 전체 ψ 를 1 + e^(iπ_EQI) 슈냐와 같다고 하지 않음
       π_EQI 는 §90a 고정점 (상한 400, 정지 1e−395, 오일러 v4.1 과 같은 절차를 순수 함수로 재구현)
    ⑤ 격자: ε = GAP/φ, ε₁ + ε₂ = GAP (ε₁ = μ·GAP, ε₂ = Λ·GAP, μ + Λ = 1 읽기), [n]+{n} (§4b int_part),
       알려진 tip 경계의 membrane_split 세분 절차 검산 (독립 발견 아님, 사이클 n ≠ 실제 시간 τ)
    ⑥ 공통 모듈: v2.7 state() 의 세 장부 (C·I·D)·포논 차수·P_tunnel 과 파이프라인 값을 대조
  변수 분리 (perplexity S119 검토 01): psi_seed (a, b) / psi_amp (√p0, √p1) / ell_D1·ell_D2 (v2.7 §35 타원) 는
    서로 다른 필드. v2.7 state() 의 D1·D2 는 §35 타원 좌표이므로 ψ 성분 이름으로 쓰지 않음
  등록·Type 승격 없음. 분류: F (정의) / R (대수필연) / O (관찰, 보류) / I (해석)
실행: python eqi_extended_v2_9.py [--full]
  (같은 폴더에 eqi_extended_v2_7.py, eqi_maxwell_layers.py v1.5, eqi_unified_engine_v9_7.py;
   S119_BZ_bridge_checks.json 이 있으면 perplexity 6점 대조를 추가로 출력)
기준 환경: mpmath 1.4.0 (CLAUDE.md)
"""
import os
import json
import mpmath
from mpmath import mpf, mpc, log, sqrt, nstr, fabs, tanh, atan2, exp, sin, power

import eqi_extended_v2_7 as X          # v2.7 전체 (모듈 수준 출력 없음, __main__ 블록만 실행 안 됨)

mpmath.mp.dps = 400
M = X.M
PHI, GAP, GD, IG = X.PHI, X.GAP, X.GD, X.IG
MU, LAM = 1 / PHI, PHI ** -2
SIGMA = mpf(1) / 2
N_C, N_WE = X.N_C, X.N_WE
chk, s = X.chk, X.s


# ───────────────────────────── ② seed ψ ─────────────────────────────
A_SEED = tanh(PHI ** -2)                 # D1(0) 실수부
B_SEED = sqrt(1 - A_SEED ** 2)           # D2(0) 허수부
PSI0 = mpc(A_SEED, B_SEED)


# ───────────────────────────── ④ §90a 고정점 (순수 함수, 오일러 v4.1 과 같은 절차) ─────────────────────────────
PI_137 = 4 * mpmath.fsum([mpf(-1) ** k / (2 * k + 1) for k in range(137)])
ALPHA_INV = 360 * PHI ** -2 - 2 * PHI ** -3 + (3 * PHI) ** -5
ALPHA = 1 / ALPHA_INV
LN_C = log(PHI) / 2


def F90a(x):
    return PI_137 - ALPHA - PHI ** -2 * log(x) * GD ** 3 + LN_C ** 4 * GD ** 4 * ALPHA_INV / 12


def fixed_point(cap=400, stop=mpf(10) ** -395):
    x = PI_137
    for it in range(1, cap + 1):
        xn = F90a(x)
        if fabs(xn - x) <= stop:
            return xn, it, True
        x = xn
    return x, cap, False


PI_EQI_400, PI_ITERS, PI_CONV = fixed_point()


# ───────────────────────────── ①→③ 보른 1 (거시·로컬) → Z(n) (미시·글로벌) 연결 ─────────────────────────────
def born_to_global(n_re, n_im=0, psi0=PSI0):
    """
    거시·로컬 보른 1 에서 미시·글로벌 Z(n) 으로 넘어가는 장부.
      B_loc  = |ψ0|²                      보른 1 (페르마 단일 경로, 정적분, 거시/로컬 D1 승격 자리)
      C(n)   = n·TRANSFER = n·GAP         파인만 열린 몫 (일 장부, 사이클마다 GAP)
      Z(n)   = B_loc·(1 + n·GAP) = B_loc + B_loc·C(n)   (|ψ0|² = 1 이므로 Z = 1 + n·GAP)
      리프트 = √Z (관측 전 부정적분 진폭 인자), 관측 = 1/√Z (정적분 1 복원)
      복소 n: 진폭 장부 |Z_pol| = 1 + n_re·GAP, 위상 장부 n_im·IG 는 따로 (선형 Z_lin 과 극형 Z_pol 분리 보존)
    """
    n_re, n_im = mpf(n_re), mpf(n_im)
    B_loc = fabs(psi0) ** 2
    C = n_re * M.TRANSFER
    Z_amp = B_loc * (1 + C)                                    # 실수 진폭 장부
    Z_cplx = X.Z_lin(mpc(n_re, n_im)) if n_im == 0 else X.Z_pol(n_re, n_im)
    lift = sqrt(1 + C)
    return dict(B_loc=B_loc, C=C, Z_amp=Z_amp, Z_cplx=Z_cplx, lift=lift, obs=1 / lift,
                phase=n_im * IG)


# ───────────────────────────── 파이프라인 상태 ─────────────────────────────
def psi_pipeline(n_re, n_im=0, psi0=PSI0):
    """① 보른 1 → ② seed → ③ 리프트·관측 → 볼츠만 점유. 필드는 이름으로 분리 (ψ ≠ §35 타원)."""
    n_re, n_im = mpf(n_re), mpf(n_im)
    seed_norm = fabs(psi0) ** 2                                # ① 보른 1
    if n_im == 0:
        Z = 1 + n_re * GAP                                     # ③ 선형 Z_lin (일 장부)
        amp = sqrt(Z)
    else:
        Z = X.Z_pol(n_re, n_im)                                # ③ 극형 Z_pol (위상 장부)
        amp = sqrt(1 + n_re * GAP)                             # 진폭은 |Z_pol| 의 제곱근, 위상은 장부로
    Psi = amp * psi0                                           # 리프트 Ψ = √|Z|·ψ0 (위상 θ_cycle 은 별도 필드)
    lift_norm = fabs(Psi) ** 2                                 # = |Z|·|ψ0|²
    obs_norm = lift_norm / (amp ** 2)                          # 관측 = 정적분 1 복원
    # 노름 장부: |Ψ|² = |ψ0|²·1 (페르마 바닥) + |ψ0|²·n·GAP (파인만 열린 몫)
    w0 = seed_norm * 1
    w1 = seed_norm * n_re * GAP
    p0, p1 = w0 / lift_norm, w1 / lift_norm                    # 볼츠만 점유 (실수 n_re 기준)
    th_seed = atan2(psi0.imag, psi0.real)
    th_cycle = n_im * IG
    ip, fp = M.int_part(n_re)                                  # ⑤ [n] D1 뼈대 / {n} D2 세포막
    return dict(seed_norm=seed_norm, Z=Z, Psi=Psi, lift_norm=lift_norm, obs_norm=obs_norm,
                w0=w0, w1=w1, p0=p0, p1=p1,
                psi_amp=mpc(sqrt(p0), sqrt(p1)),               # 점유 진폭 (대조용, 입력 아님)
                th_seed=th_seed, th_cycle=th_cycle, total_phase=th_seed + th_cycle,
                seed_pair=(psi0.real, psi0.imag),                # seed 성분쌍 (보른 제곱합 1)
                conj_pair=(Z if n_im == 0 else fabs(Z), p0),     # §118 공리 1 켤레쌍 (x = Z, y = p0)
                n_int=ip, n_frac=fp)


POINTS = [
    ("n=0 보른 접점", mpf(0)),
    ("n=1 FEYNMAN", mpf(1)),
    ("n=1/GAP 1비트", 1 / GAP),
    ("n=μ/GAP 두 공리 (B21)", MU / GAP),
    ("n=φ⁻³/GAP 계 B", PHI ** -3 / GAP),
    ("n=φ/GAP Z_aniso", PHI / GAP),
    ("n=n_c tip", N_C),
    ("n=(φ³−1)/GAP θ_L", (PHI ** 3 - 1) / GAP),
    ("n=We 도달", N_WE),
]


def ps_checks():
    print("\n" + "=" * 100)
    print("v2.8~2.9 신규 — 확률·통계 법칙 6단계 ψ 파이프라인 [볼츠만] (S119 §2.0, 전방 연역: 보른 1 → ψ → 1+nGAP)")
    print("=" * 100)
    print("\n── PS. ①②③ 보른 규칙 → seed ψ 대입 → 재정규화·관측")
    chk("PS-1", "① seed 보른 노름 a² + b² = 1 (a = tanh φ⁻²)", A_SEED ** 2 + B_SEED ** 2, mpf(1), "F", "이론적 기반 §8", basis="정의")
    cs, sn = M.trig_eqi(atan2(B_SEED, A_SEED))
    chk("PS-2a", "② cos(θ_seed) [짝수 계승 급수] = a = D1(0)", cs, A_SEED, "R", "trig_eqi (CM [J])")
    chk("PS-2b", "② sin(θ_seed) [홀수 계승 급수] = b = D2(0)", sn, B_SEED, "R", "trig_eqi (CM [J])")
    print(f"          a = {s(A_SEED, 20)}  b = {s(B_SEED, 20)}  θ_seed = {s(atan2(B_SEED, A_SEED), 20)}")
    th = atan2(B_SEED, A_SEED)
    print(f"          [기록] θ_seed vs π/φ² : 차 {s(fabs(th - mpmath.pi / PHI ** 2) / (mpmath.pi / PHI ** 2) * 100, 6)} %"
          f" (결정 대기 5번, TZ 표기 안 함)")
    for tag, (nm, n) in zip("abcdefghi", POINTS):
        st = psi_pipeline(n)
        chk(f"PS-3{tag}", f"③ 리프트 |√Z·ψ0|² = Z(n)  [{nm}]", st["lift_norm"], 1 + n * GAP, "R", "√Z 리프트", basis="대수필연")
    st = psi_pipeline(N_C)
    chk("PS-4", "③ 관측 (정적분): |Ψ|²/Z = 1 [tip]", st["obs_norm"], mpf(1), "R", "이론적 기반 §5", basis="정의")
    print("          노름 장부 |Ψ|² = |ψ0|²·1 (페르마 바닥) + |ψ0|²·n·GAP (파인만 열린 몫) → 관측 몫 p0 = 1/Z, p1 = n·GAP/Z")
    for tag, (nm, n) in zip("abcdefghi", POINTS):
        st = psi_pipeline(n)
        chk(f"PS-5{tag}", f"③→볼츠만: p0 = v2.7 state Y  [{nm}]", st["p0"], X.state("boltzmann", n)["Y"].real, "R", "BZ 대조")
    st = psi_pipeline(N_C)
    chk("PS-6", "p0 + p1 = 1 (확률 합, 관측 후 보른 1) [tip]", st["p0"] + st["p1"], mpf(1), "R", "", basis="정의")
    # seed 위상 독립성: 점유는 |ψ0|² 에만 의존
    st_r = psi_pipeline(N_C, psi0=mpc(1, 0))
    chk("PS-7", "현재 p0 식의 입력: p0(ψ0) = p0(ψ0 = 1)", st["p0"], st_r["p0"], "O", "입력 의존성 관찰")
    print("          [O, 범위 한정] 현재 계산식 p0 = |ψ0|²/(|ψ0|²·Z) 의 입력은 |ψ0|² 와 Z(n) 뿐이고 seed 분할 (a, b) 은 입력이 아님."
          "\n              이는 이 판 계산식의 입력 의존성에 한정된 기록이며, 볼츠만 확률이 위상과 물리적으로 무관하다는 주장이 아님."
          "\n              seed 분할은 ④ 위상 장부 (θ_seed) 에 기록됨")
    # B21: x = Z, y = p0
    for nm, n in (("n=1", mpf(1)), ("tip", N_C)):
        st = psi_pipeline(n)
        chk(f"PS-8{'a' if nm == 'n=1' else 'b'}", f"Z·p0 = 1 [{nm}]  (계산 정의 p0 = 1/Z)", st["Z"] * st["p0"], mpf(1), "R",
            "§118 역할: 공리 1 xy = 1 켤레쌍 (x = Z, y = p0)", basis="정의")
    print("          PS-8 병기: 계산상 근거 = 정의 (p0 = 1/Z, 관측 정규화) / §118 공리상 역할 = 공리 1 정보보존 xy = 1 의 켤레쌍."
          "\n              두 칸은 따로 적음 (계산 정의가 공리를 증명하지 않고, 공리가 계산 정의를 대신하지 않음)")
    st = psi_pipeline(MU / GAP)
    chk("PS-9", "공리 2 x − y = 1: Z − p0 = 1 [n = μ/GAP 에서만]", st["Z"] - st["p0"], mpf(1), "R", "§118 / B21 후보")
    st1 = psi_pipeline(N_C)
    print(f"          (대조) tip 에서 Z − p0 = {s(st1['Z'] - st1['p0'], 16)} ≠ 1 → 공리 2 는 μ/GAP 한 점")
    # 역방향 구성 흔적 (철회된 매핑) 기록
    n_star = 1 / (mpmath.sinh(PHI ** -2) ** 2 * GAP)
    print(f"          [철회 기록] 역방향 매핑 (ψ_BZ 를 입력으로 둠) 에서 나왔던 n* = 1/(sinh²φ⁻²·GAP) = {s(n_star, 16)}"
          "\n              — 전방 파이프라인에서는 등장하지 않음. 해석·등록 없음")


def bg_checks():
    print("\n── BG. 거시·로컬 보른 1 → 미시·글로벌 Z(n) 연결 장부 (born_to_global)")
    print("          수식: Z(n) = B_loc + B_loc·C(n),  B_loc = |ψ0|² = 1,  C(n) = n·TRANSFER,  TRANSFER = FEYNMAN − FERMAT = GAP")
    g0 = born_to_global(0)
    chk("BG-1", "B_loc = |ψ0|² = FERMAT = 1 (보른, 정적분)", g0["B_loc"], M.FERMAT, "R", "공통 모듈 [K]", basis="정의")
    chk("BG-2", "TRANSFER = FEYNMAN − FERMAT = GAP", M.TRANSFER, GAP, "R", "원칙U, 공통 모듈 [K]")
    chk("BG-3", "접점 n = 0: Z = 1 = μ + Λ (보른, 스케일 반전 접점)", g0["Z_amp"], MU + LAM, "R", "§18~§20")
    g1 = born_to_global(1)
    chk("BG-4", "n = 1: Z = FEYNMAN = 1 + GAP (부정적분 한 사이클)", g1["Z_amp"], M.FEYNMAN, "R", "이론적 기반 §5")
    for tag, (nm, n) in zip("abc", (("1/GAP", 1 / GAP), ("tip", N_C), ("We", N_WE))):
        g = born_to_global(n)
        chk(f"BG-5{tag}", f"장부 닫힘 B_loc + C(n) = Z_lin(n) [{nm}]", g["B_loc"] + g["C"], X.Z_lin(n).real, "R", "", basis="정의")
    g = born_to_global(N_C)
    psi_back = (g["lift"] * PSI0) * g["obs"]
    chk("BG-6", "리프트 → 관측 왕복 |Ψ/√Z − ψ0| = 0 [tip]", fabs(psi_back - PSI0), mpf(0), "R", "부정적분 ↔ 정적분")
    chk("BG-7", "C(n_c) = TIP (tip 에서 열린 몫 = T_RBC_D1)", g["C"], M.TIP, "R", "공통 모듈 [G]")
    gc = born_to_global(10, PI_EQI_400 / IG)
    chk("BG-8", "복소 n: 진폭 장부 Z_amp = |Z_pol| [n = 10 + i·π_EQI/IG]", gc["Z_amp"], fabs(gc["Z_cplx"]), "R", "Z_lin·Z_pol 분리")
    print(f"          같은 점 위상 장부 θ = n_im·IG = {s(gc['phase'], 16)} (= π_EQI, 진폭 장부와 따로)")
    print("          점별 장부 (B_loc | C(n) = n·GAP | Z = B_loc + C | 리프트 √Z | 관측 1/√Z):")
    for nm, n in POINTS:
        g = born_to_global(n)
        print(f"            {nm:24s} {s(g['B_loc'], 4):>5s} | {s(g['C'], 12):>16s} | {s(g['Z_amp'], 12):>16s} | {s(g['lift'], 12):>16s} | {s(g['obs'], 12):>16s}")
    # psi_pipeline 이 같은 장부를 쓰는지
    st = psi_pipeline(N_C)
    chk("BG-9", "psi_pipeline |Ψ|² = born_to_global Z_amp [tip]", st["lift_norm"], born_to_global(N_C)["Z_amp"],
        "R", "두 함수 같은 장부", basis="정의")


def pr_checks():
    print("\n── PR. seed 성분쌍 (a, b) 과 §118 켤레쌍 (Z, p0) 구별")
    st = psi_pipeline(MU / GAP)
    a, b = st["seed_pair"]
    x, y = st["conj_pair"]
    chk("PR-1", "seed 쌍: a² + b² = 1 (보른 제곱합)", a ** 2 + b ** 2, mpf(1), "F", "이론적 기반 §8", basis="정의")
    chk("PR-2", "켤레쌍 (n = μ/GAP): x·y = 1 (공리 1)", x * y, mpf(1), "R", "§118 공리 1", basis="정의")
    chk("PR-3", "켤레쌍 (n = μ/GAP): x − y = 1 (공리 2)", x - y, mpf(1), "R", "§118 공리 2 / B21 후보")
    print(f"          [기록] seed 쌍 곱 a·b = {s(a * b, 16)} ≠ 1, 차 a − b = {s(a - b, 16)} ≠ 1"
          "\n              → seed 성분쌍은 §118 두 공리의 쌍이 아님. 두 공리는 이 판에서 켤레쌍 (Z, p0) 에 작동"
          "\n              seed 쌍 = 보른 제곱합 정규화 (①②), 켤레쌍 = 재정규화·관측 장부 (③). 두 쌍을 같은 변수로 쓰지 않음")


def ph_checks():
    print("\n── PH. ④ 오일러 다리 (위상 장부, π_EQI §90a 고정점)")
    chk("PH-1", "§90a 고정점 수렴 (상한 400, 정지 1e−395)", mpf(1 if PI_CONV else 0), mpf(1), "F", f"반복 {PI_ITERS}", basis="정의")
    chk("PH-1b", "고정점 잔차 |F(π_EQI) − π_EQI|", fabs(F90a(PI_EQI_400) - PI_EQI_400), mpf(0), "R", "§90a",
        basis="고정점", tol=mpf(10) ** -395)
    print(f"          π_EQI(400) − M.PI_EQI(공통 모듈 v1.5, 60회) = {s(PI_EQI_400 - M.PI_EQI, 6)}  → v1.6 패치 대상 (NOW05)")
    n_im = PI_EQI_400 / IG
    st = psi_pipeline(0, n_im)
    chk("PH-2", "θ_cycle(n_im = π_EQI/IG) = π_EQI", st["th_cycle"], PI_EQI_400, "R", "", basis="정의")
    zt = (1 + GAP) ** (mpc(0, 1) * n_im)
    eps = PI_EQI_400 - mpmath.pi
    chk("PH-3a", "1 + (1+GAP)^(i·n_im) 실수부 = 2·sin²(ε/2) (D1)", (1 + zt).real, 2 * sin(eps / 2) ** 2, "R", "오일러 v4.1 D1-c")
    chk("PH-3b", "1 + (1+GAP)^(i·n_im) 허수부 = −sin ε (D2, 이월 잔류)", (1 + zt).imag, -sin(eps), "R", "오일러 v4.1 D2-c")
    cs, sn = M.trig_eqi(PI_EQI_400)
    chk("PH-3c", "계승 급수 cos(π_EQI) = 닫힌 꼴 −cos ε", cs, -mpmath.cos(eps), "R", "trig_eqi")
    print(f"          슈냐 (1 + e^(iπ_EQI)) = {s((1 + zt).real, 8)} + {s((1 + zt).imag, 12)} i   ε = {s(eps, 16)}")
    print(f"          θ_seed = {s(st['th_seed'], 16)}  θ_cycle = {s(st['th_cycle'], 16)}  total_phase = {s(st['total_phase'], 16)}"
          "\n          — total_phase 는 장부 기록만. 전체 ψ 를 슈냐와 같다고 하지 않음")
    # 극형 리프트: 진폭 = √(1 + n_re·GAP), 위상 = 장부
    nr = mpf(10)
    st = psi_pipeline(nr, n_im)
    chk("PH-4", "극형 리프트 노름 |Ψ|² = |Z_pol| = 1 + n_re·GAP [n = 10 + i·π_EQI/IG]", st["lift_norm"], fabs(st["Z"]), "R",
        "Z_lin·Z_pol 분리 보존")
    print("          복소 n 에서 |ψ|² 를 복소 Z 와 동일시하지 않음 (노름 = |Z_pol|, 위상 n_im·IG 는 θ_cycle 장부)")


def lt_checks():
    print("\n── LT. ⑤ 플랑크 길이-시간 큐비트 적응형 격자 정보 포논 동역학")
    eps = GAP / PHI
    e1, e2 = MU * GAP, LAM * GAP
    chk("LT-1", "ε = GAP/φ = ε₁ (μ·GAP, 길이 D1)", eps, e1, "R", "이론적 기반 §6", basis="정의")
    chk("LT-2", "ε₁ + ε₂ = GAP (ε₂ = Λ·GAP, 시간 D2, μ + Λ = 1)", e1 + e2, GAP, "R", "이론적 기반 §4·§6")
    print(f"          ε₁ = {s(e1, 16)}  ε₂ = {s(e2, 16)}  (읽기: ε₁/ε₂ = φ, 보른 μ + Λ = 1 의 GAP 배)")
    print("          점별 [n] (D1 뼈대) + {n} (D2 세포막), int_part (§4b):")
    for nm, n in POINTS:
        st = psi_pipeline(n)
        print(f"            {nm:24s} [n] = {s(st['n_int'], 6):>6s}  {{n}} = {s(st['n_frac'], 14):>18s}")
    st = psi_pipeline(N_C)
    chk("LT-3", "[n_c] + {n_c} = n_c (정수부·소수부 보존)", st["n_int"] + st["n_frac"], N_C, "F", "§4b", basis="정의")
    # 알려진 tip 경계의 세분 절차 검산
    a, b = mpf(0), mpf(34)                           # k=2 격자 N = 34 안 (tip 포함 구간)
    crossed = (lambda p: p * GAP >= M.TIP)
    edge, led = M.membrane_split(a, b, crossed, min_width=0)
    sm = led.summary()
    width_last = (led.steps[-1][2] - led.steps[-1][1]) if led.steps else b - a
    left = edge - width_last
    chk("LT-4", "membrane_split [0, 34]: 최종 칸이 n_c 를 포함", mpf(1 if (left < N_C <= edge) else 0), mpf(1), "F",
        "알려진 경계 세분 절차", basis="정의")
    print(f"          단계 {sm['steps']} (μ 몫 {sm['kept_mu (길이)']}, Λ 몫 {sm['kept_lam (시간)']}), 최종 칸 [{s(left, 12)}, {s(edge, 12)}],"
          f" 폭 비 {s(sm['final_width_ratio'], 6)} (X7 = {s(M.X7_CUT, 6)})")
    print(f"          소거 장부 {s(sm['erased_nat'], 12)} nat = {s(sm['erased_bit'], 12)} bit  — 독립 발견 아님, 사이클 n 과 실제 시간 τ 동일시 안 함")
    pe = psi_pipeline(edge)
    print(f"          경계 상한에서 p0 = {s(pe['p0'], 14)} vs tip p0 = m_g = {s(X.M_G, 14)} (해상도 차)")


def cm_checks():
    print("\n── CM. ⑥ 공통 모듈 연결 (v2.7 state() 세 장부·포논 사다리 ↔ 파이프라인)")
    for tag, (nm, n) in zip("abc", (("n=1/GAP", 1 / GAP), ("tip", N_C), ("We", N_WE))):
        st, ss = psi_pipeline(n), X.state("boltzmann", n)
        chk(f"CM-1{tag}", f"정보 장부 I = ln|Ψ|² = state info [{nm}]", log(st["lift_norm"]), ss["info"].real, "R", "ln Z")
    st, ss = psi_pipeline(N_C), X.state("boltzmann", N_C)
    chk("CM-2", "소산 D = C − I = n·GAP − ln|Ψ|² [tip]", N_C * GAP - log(st["lift_norm"]), ss["diss"].real, "R", "확장 v4 §6.2")
    chk("CM-3", "tip 에서 |Ψ|² = CENTER = m_i (C-6)", st["lift_norm"], X.M_I, "R", "§P-chain")
    print("          점별 포논 차수 k · 잔류 · P_tunnel(k) (공통 모듈 [H]·[M]):")
    for nm, n in POINTS:
        ss = X.state("boltzmann", n)
        print(f"            {nm:24s} k = {ss['k']}  잔류 {s(ss['resid'], 10):>16s}  P_tun {s(ss['P_tun'], 10):>14s}"
              f"  방출 {s(ss['emit'], 8):>12s}  ell_D1 {s(ss['D1'], 8):>12s}")
    print("          ell_D1 = v2.7 §35 타원 좌표 (ψ 성분 아님, 별도 필드)")


def bz_compare():
    print("\n── BZψ. 기존 BZ 묶음과 대조 (파이프라인 끝에서 재현되는지)")
    st = psi_pipeline(N_C)
    chk("BZψ-3", "tip: p0 = m_g = h·ν_p (BZ-3)", st["p0"], X.M_G, "R", "C-5b")
    chk("BZψ-4", "tip: p1 = W = h·ν_p·TIP (BZ-4)", st["p1"], X.A_S24 * X.NU_P * M.TIP, "R", "X-5")
    chk("BZψ-5", "1비트: p0 = σ (BZ-5)", psi_pipeline(1 / GAP)["p0"], SIGMA, "R", "실라르드")
    chk("BZψ-6", "μ/GAP: |Ψ|² = φ (BZ-6)", psi_pipeline(MU / GAP)["lift_norm"], PHI, "R", "S116 §13 A")
    chk("BZψ-7", "φ⁻³/GAP: |Ψ|² = 2μ (BZ-7)", psi_pipeline(PHI ** -3 / GAP)["lift_norm"], 2 / PHI, "R", "S116 §13 B")
    chk("BZψ-8", "φ/GAP: |Ψ|² = φ² (BZ-8)", psi_pipeline(PHI / GAP)["lift_norm"], PHI ** 2, "R", "v3.4 1680행")
    chk("BZψ-9", "(φ³−1)/GAP: ln|Ψ|² = θ_L = 3 ln φ (BZ-9)", log(psi_pipeline((PHI ** 3 - 1) / GAP)["lift_norm"]),
        3 * log(PHI), "R", "")
    chk("BZψ-We", "We 도달: p0 = St = φ^(−11/4) (B18)", psi_pipeline(N_WE)["p0"], PHI ** (mpf(-11) / 4), "R", "S118 §2.3 B18")
    fn = os.path.join(os.path.dirname(os.path.abspath(__file__)), "S119_BZ_bridge_checks.json")
    if os.path.exists(fn):
        rows = json.load(open(fn, encoding="utf-8"))["rows"]
        print("          perplexity S119_BZ_bridge_checks.json 6점 대조 (JSON 문자열 자릿수 끝 수준 차는 기록만):")
        for r in rows:
            st = psi_pipeline(mpf(r["n"]))
            print(f"            {r['point']:11s} n = {s(mpf(r['n']), 14):>18s}  |p0 차| {nstr(fabs(st['p0'] - mpf(r['p0'])), 3):>10s}"
                  f"  |Z 차| {nstr(fabs(st['lift_norm'] - mpf(r['Z'])), 3):>10s}")
    else:
        print("          (S119_BZ_bridge_checks.json 없음 → perplexity 6점 대조 생략)")


if __name__ == "__main__":
    print("=" * 100)
    print(f"EQI 확장 번역 v2.9 (mp.dps = {mpmath.mp.dps}, mpmath {mpmath.__version__})  = v2.7 무수정 + 6단계 ψ 파이프라인 [볼츠만]")
    print("=" * 100)
    print("\n[v2.7 구간 — 코드·출력 무수정 재실행]")
    X.bridge_checks()
    X.planck_regression()
    X.debroglie_checks()
    X.branch_checks()
    X.sign_demo()
    X.d4_checks()
    X.compton_checks()
    X.boltzmann_checks()
    X.landauer_checks()
    X.ledger("landauer")
    n27 = len(X.ROWS)
    bad27 = [t for t, g in X.ROWS if g != "PASS"]
    print(f"\n요약 (v2.7 구간): 검산 {n27} 줄, PASS {n27 - len(bad27)}, FAIL {bad27 if bad27 else '없음'}")
    ps_checks()
    bg_checks()
    pr_checks()
    ph_checks()
    lt_checks()
    cm_checks()
    bz_compare()
    new = X.ROWS[n27:]
    badn = [t for t, g in new if g != "PASS"]
    print(f"\n요약 (v2.8~2.9 신규): 검산 {len(new)} 줄, PASS {len(new) - len(badn)}, FAIL {badn if badn else '없음'}")
    bad = [t for t, g in X.ROWS if g != "PASS"]
    print(f"요약 (전체): 검산 {len(X.ROWS)} 줄, PASS {len(X.ROWS) - len(bad)}, FAIL {bad if bad else '없음'}")
