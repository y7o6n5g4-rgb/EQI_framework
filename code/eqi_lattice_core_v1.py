# -*- coding: utf-8 -*-
"""
eqi_lattice_core_v1.py — EQI 격자 핵심 v1 (S120 인수인계 §2.0 순서 1·1')
플랑크 길이-시간 큐비트 적응형 격자 정보 포논 동역학의 공통 핵심.
법칙은 이 핵심 위에 대입값만 바꿔 올린다 (프리앰블 v6 설계 원칙 ①).
Maestro: MAPSI(맏이) | Architect: Claude | Verifier: 딥시크 | 문헌·고문: perplexity pro

작업 전 5줄
  ① 공리   : 맥스웰 도깨비 & 란다우 원리. GAP = ln25/100 = 길이-시간 관측창 상전이의 기울기.
             관측 = tip 에서의 상전이 (지불 1 = h·ν_p + W). 관측을 비용 없는 연산으로 두지 않음.
  ② 길이·시간: 창 길이 = 지불 간격 (데이터·기울기가 정함, 손 고정 없음). 시간 칸 τ = 사이클 수, ℓ = c·τ.
  ③ 잡음·잔류: 넘친 몫 {·} = 방출 씨앗 → 다음 창 시작값 (버리지 않음). 위상 π_EQI 잔류(슈냐) 이월.
  ④ 근거   : S118 인수인계 v9 1.5 '창 길이 = 상전이 단위' (창 = 지불 간격, 잔여 이월 = 다음 창 시작값)
             S117 확장번역 v4 §0 (①~⑦ 단계)·§0.1 (C = n·GAP, tip = 경계조건, [x]+{x})·정수 사이클 장부·X-3~X-6·X-12
             v3.4 §16 §4-U (C = GAP 관측 최소 비용, 정적분 D1 / 부정적분 D2), §93 (관측 = 상전이),
                  §7 12임계치 표 + §47 (T_TH_D1 n = 62.58), §9 D1 입자성·실수축 / D2 파동성·허수축,
                  S94 블록 (π = D2→D1 상전이 완료 = 파동성→입자성 완료), §77③ CM-21 A_c
             S120 인수인계 §2.0 순서 1·1' (MAPSI S119 말미), §6 (X7 해상도 φ^(−7.5) < GAP < φ^(−6.5))
             S119 성과정리 §6.1 (W-1~W-4, 영역별 유효 범위)
             엔진 v9.7 완성판 §15 (X7 금지선), §18 We, §21 [R]·[S]·[T]
             LIGO v2.2 누적 지불 루프 (A ≥ A_CRIT → 지불, 잔여 이월)
  ⑤ 판정   : 자기 공리 안 일관성. 검산 항목은 아래 사전 등록 (실행 전 고정). 근거/수치 분리.
             대수필연 = 기호 관계 + 400자리 절대차 < 1e-390. 기록만 하는 항목은 등급 없음.

설계 배치 (문서 등록식 아님 → 근거 '정의(설계 배치)')
  DL-1 기본 기울기: 사이클 1 칸 = Δn 1 = C 에 TRANSFER(= GAP) 1 회 (공통 모듈 [K], 확장번역 §0.1 "사이클마다 +GAP").
       법칙·데이터는 Δn 열을 바꿔 넣는다 (LIGO 는 칸별 값).
  DL-2 창 닫힘 판정: 정수 사이클 경계에서 n ≥ n_c 이면 지불 (확장번역 정수 사이클 장부 "첫 붕괴 = 사이클 33").
  DL-3 이월: 넘친 몫 o = n − n_c 를 다음 창 시작값으로 (S118 v9 "잔여 이월 = 다음 창 시작값", LIGO v2.2 A −= A_CRIT).
       같은 양을 방출 장부에 에너지 K = h·ν_p·o·GAP 로 1 회 기재 (확장번역 X-6, "방출 씨앗 (보존)").
       → 방출과 이월은 같은 몫의 두 이름이며 장부 합산 시 1 회만 센다.
  DL-4 위상: 창 하나가 닫힐 때 위상 π_EQI 1 회 (인수인계 1' "tip 닫힘 = 위상 π 완료, π_EQI 잔류 이월").
       닫힘마다 1 + e^(iπ_EQI) = 슈냐 (실수 D1 잔류, 허수 D2 잔류). 허수 잔류는 다음 창 위상 시작값.
  DL-5 1' 이중 장부: [n] 정수 사이클 = 입자 장부 (D1), {n} 넘친 몫 + 위상 = 파동 장부 (D2).

사전 등록 검산 (실행 전 고정, S120)
  LC-1  [n] + {n} = n (모든 특수점)                                       R
  LC-2  ℓ = c·τ ⇒ ℓ² = φ·τ² (창 시간 칸 → 길이 칸)                         R
  LC-3  tip: C(n_c) = TIP, Z(n_c) = CENTER, E = h·ν_p·Z(n_c) = 1           R (X-3 재현)
  LC-4  지불 1 = h·ν_p + W, W = h·ν_p·TIP                                  R (확장번역 §0 ④)
  LC-5  첫 창: 사이클 33 에서 닫힘, 넘친 몫 0.1260687 사이클 / Z 0.0040580 / 에너지 0.0019717   R (정수 사이클 장부 재현)
  LC-6  K 창 장부 닫힘: Σ 사이클 = K·n_c + o_K − o_0 (잔류 누락 0)          R
  LC-7  창 길이 ∈ {32, 33} 사이클, 평균 창 길이 → n_c                       기록
  LC-8  위상: 닫힘 K 회 후 θ_K − K·π = K·ε (ε = π_EQI − π), 닫힘마다 허수 잔류 = −sin ε   R
  LC-9  A 장부: ∫₀^(n_c) T_n dn = A_c (CM-21) / 이산 합이 A_c 에 닿는 사이클   R / 기록
  LC-10 7체 경계: φ^(−7.5) < GAP < φ^(−6.5), TH_D1 껍질 n = 62.58, X7 n = 63.10, 두 껍질 간격 Δn < 1   R / 기록
  LC-11 특수점 표 (S119 점 + TH_D1·X7·We): [n]+{n}, 확장 껍질, 누적 창 수 [n/n_c]+{·}, 영역 (S119 §6.1)   기록
  LC-12 §21 [R] 대입 검산: TH_D1 = 양성자·Ro/We 를 넣은 껍질 좌표 = TH_D1 껍질 좌표   R (대입, 전방 재현 아님)

구현 범위 (출력에 명시)
  · 이 판은 핵심 장부의 정의와 대수 검산이다. 법칙 대입 (볼츠만·란다우어·흑체·훅) 은 다음 판 (§2.0 순서 2).
  · 큰 Δn (한 칸이 n_c 를 여러 번 넘는 경우) 의 지불 규칙은 정하지 않았다 — 특수점은 상태 좌표로만 분류.
  · §21 [R] 의 관측창 지불 포함 전방 재현 방식은 문서 근거 없음 → MAPSI 결정 대기 (LC-12 는 대입 검산만).
"""

import os
import sys

import mpmath
from mpmath import mp, mpf, log, sqrt, sin, cos, pi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eqi_maxwell_layers as M  # noqa: E402

mp.dps = 400

PHI, GAP, c = M.PHI, M.GAP, M.c_EQI
CENTER, TIP, N_C = M.CENTER, M.TIP, M.N_C
HNU = PHI ** (mpf(-3) / 2)              # h·ν_p = φ^(−3/2) = m_g (S116 §2, 확장번역 §1 ②)
W_WORK = HNU * TIP                      # 일함수 (란다우 비용)
EPS = M.PI_EQI - pi                     # ε = π_EQI − π
TH_D1 = PHI ** (mpf(-13) / 2)
X7_D = PHI ** (mpf(-15) / 2)            # 메르센 k=6 D2 지수 −7.5
WE = PHI ** (mpf(11) / 4)
PROTON = PHI ** (mpf(-7) / 2)
RO = PHI ** (mpf(-1) / 4)

# 확장 껍질 (v3.4 §7 + §47): k=1..5 공통 모듈 그대로, 그 너머 TH_D1 (§47) · X7 (k=6, 차단)
LADDER_EXT = [(f"k{k}", name, nk) for k, name, nk in M.PHONON_LADDER] + [
    ("TH_D1", "T_TH_D1 = CENTER − φ^(−13/2) (§47 말기, X7 직전)", (CENTER - TH_D1) / GAP),
    ("X7", "k=6 13차 CENTER − φ^(−15/2) (차단, φ^(−7.5) < GAP)", (CENTER - X7_D) / GAP),
]

ROWS = []


def show(x, d=20):
    return mpmath.nstr(x, d)


def alg(tag, label, calc, target, src):
    e = abs(calc - target)
    g = "대수필연" if e < mpf(10) ** -390 else "대수필연 미달"
    ROWS.append((tag, g))
    print(f"[{tag}] {label} | {show(calc)} | {show(target)} | {mpmath.nstr(e, 3)} | {g} | {src}")


def rec(tag, label, val, src):
    ROWS.append((tag, "기록"))
    print(f"[{tag}] {label} | {val} | 기록 | {src}")


def split(x):
    """[x] + {x} (§4b: floor 금지 — 공통 모듈 int_part 사용)."""
    return M.int_part(mpf(x))


def shell(n):
    """확장 껍질: n 이 넘은 마지막 껍질과 그 위 잔류. k1 미만 = 장전."""
    hit, nk_hit = "장전", LADDER_EXT[0][2]
    for key, _, nk in LADDER_EXT:
        if n >= nk:
            hit, nk_hit = key, nk
    return hit, n - nk_hit


def region(n):
    """S119 성과정리 §6.1 영역 (사이클 축)."""
    n_th, n_x7 = LADDER_EXT[-2][2], LADDER_EXT[-1][2]
    if n < n_th:
        return "5체 영역"
    if n < n_x7:
        return "7체 경계 (TH_D1~X7)"
    return "X7 너머 (창 해상도 한계)"


# ── 격자 핵심: 창 장부 ────────────────────────────────────────────────
def run_windows(steps, n0=mpf(0), theta0=mpf(0)):
    """
    steps : Δn 열 (사이클 칸마다 기울기 GAP 의 배수). DL-1 기본 = 1.
    창 = 지불과 지불 사이. 정수 칸 경계에서 n ≥ n_c 이면 지불 (DL-2), 넘친 몫 이월 (DL-3), 위상 π_EQI (DL-4).
    반환: 창 목록, 끝 상태.
    """
    n, theta = mpf(n0), mpf(theta0)
    windows, cells = [], 0
    start_n, start_cell = n, 0
    for dn in steps:
        n += dn
        cells += 1
        if n >= N_C:
            o = n - N_C                                  # 넘친 몫 (사이클 단위)
            tau = cells - start_cell                     # 창 시간 칸 수 (정수, 입자 장부)
            tau_exact = N_C - start_n                    # 연속 창 길이 (시작 씨앗 → tip)
            theta += M.PI_EQI                            # 창 닫힘 위상 (DL-4)
            sh_re = 1 + cos(M.PI_EQI)                    # 슈냐 실수 잔류 (D1)
            sh_im = sin(M.PI_EQI)                        # 슈냐 허수 잔류 (D2, 이월)
            windows.append({
                "k": len(windows) + 1, "start_seed": start_n, "close_cell": cells,
                "tau": tau, "tau_exact": tau_exact, "ell": M.length_from_time(tau),
                "overflow": o, "emit_Z": o * GAP, "emit_E": HNU * o * GAP,
                "theta": theta, "shunya_re": sh_re, "shunya_im": sh_im,
            })
            n = o                                        # 정적분 1 로 닫힘, 넘친 몫이 다음 창 시작값
            start_n, start_cell = n, cells
    return windows, {"n": n, "cells": cells, "theta": theta}


def A_crossing(left=True):
    """이산 A 장부: Σ T_k (왼쪽 합 k=0..N−1 / 오른쪽 합 k=1..N) 가 A_c 에 닿는 정수 N."""
    A_c = PHI ** -3 * mpf(3) / 2 * M.LN_C / M.GD
    s, N = mpf(0), 0
    while s < A_c:
        k = N if left else N + 1
        s += M.T_n(k)
        N += 1
    return N, s - A_c


def main():
    from eqi_unified_engine_v9_7 import EQIConstants
    E = EQIConstants()

    print("=" * 96)
    print(" EQI 격자 핵심 v1 (S120 §2.0 순서 1·1') | mp.dps = 400 | mpmath", mpmath.__version__)
    print(" 구현 범위: 핵심 장부 정의·대수 검산. 법칙 대입은 다음 판. 큰 Δn 지불 규칙·§21[R] 전방 재현은 미정 (MAPSI).")
    print("=" * 96)

    alg("LC-0", "n_c (공통 모듈) = 엔진 EQIConstants.n_c", N_C, E.n_c, "엔진 v9.7 완성판")
    alg("LC-0b", "TH_D1 (이 판) = 엔진 TH_D1", TH_D1, E.TH_D1, "엔진 §21")

    print("-" * 96, "\n ▶ LC-1·2 칸 [n]+{n}, 길이-시간 ℓ = c·τ")
    ip, fp = split(N_C)
    alg("LC-1", f"[n_c]+{{n_c}} = n_c  ([n_c] = {show(ip, 3)}, {{n_c}} = {show(fp, 12)})", ip + fp, N_C, "§4b·확장번역 §0.1")
    tau = mpf(33)
    alg("LC-2", "ℓ(τ=33)² = φ·τ²", M.length_from_time(tau) ** 2, PHI * tau ** 2, "S24, 공통 모듈 [G]")

    print("-" * 96, "\n ▶ LC-3·4 tip 지불")
    alg("LC-3a", "C(n_c) = n_c·GAP = TIP", N_C * GAP, TIP, "확장번역 §0 ③")
    alg("LC-3b", "Z(n_c) = 1 + n_c·GAP = CENTER", 1 + N_C * GAP, CENTER, "CM-19")
    alg("LC-3c", "E(n_c) = h·ν_p·Z(n_c) = 1", HNU * (1 + N_C * GAP), mpf(1), "X-3")
    alg("LC-4a", "1 = h·ν_p + W", HNU + W_WORK, mpf(1), "확장번역 §0 ④")
    alg("LC-4b", "W = 1 − h·ν_p = h·ν_p·TIP", 1 - HNU, W_WORK, "X-5")

    print("-" * 96, "\n ▶ LC-5~8 창 장부 (DL-1 기본 기울기, 40 창)")
    K = 40
    wins, end = run_windows([mpf(1)] * 1400)
    wins = wins[:K]
    w1 = wins[0]
    rec("LC-5a", "첫 창 닫힘 사이클 (정수, 입자 장부)", w1["close_cell"], "정수 사이클 장부: 33")
    alg("LC-5b", "첫 창 넘친 몫 = 33 − n_c", w1["overflow"], 33 - N_C, "확장번역 정수 사이클 장부")
    print(f"        넘친 몫 {show(w1['overflow'], 8)} 사이클 / Z {show(w1['emit_Z'], 8)} / 에너지 {show(w1['emit_E'], 8)}"
          f"   (문서: 0.1260687 / 0.0040580 / 0.0019717)")
    alg("LC-5c", "방출 에너지 = h·ν_p·(n − n_c)·GAP = E(33) − E(n_c)", w1["emit_E"], HNU * (1 + 33 * GAP) - 1, "X-6")

    tot_tau = sum(w["tau"] for w in wins)
    alg("LC-6", f"Σ 사이클 ({K} 창) = K·n_c + o_K − o_0  (잔류 누락 0)", mpf(tot_tau),
        K * N_C + wins[-1]["overflow"] - 0, "S118 v9 잔여 이월")
    lens = sorted(set(w["tau"] for w in wins))
    n32 = sum(1 for w in wins if w["tau"] == 32)
    rec("LC-7", "창 길이 종류 / 32칸 창 수 / 평균 창 길이",
        f"{lens} / {n32} / {show(mpf(tot_tau) / K, 15)} (n_c = {show(N_C, 15)})", "기록")
    alg("LC-7b", "연속 창 길이 Σ (n_c − 시작 씨앗) 와 정수 칸 합의 차 = o_K", mpf(tot_tau) - sum(w["tau_exact"] for w in wins),
        wins[-1]["overflow"], "[n]+{n} 장부")
    print("        ↳ LC-7b 미달 = 사전 등록 식 오기 (아키텍트). 'n_c − 시작 씨앗' 은 창의 연속 길이가 아님. 미달 기록 유지.")
    # 사후 정정 (사전 등록 아님): 이월 규칙에서 k 번째 지불의 연속 위치 = k·n_c → 연속 창 길이 = n_c (매 창)
    #   정수 칸 장부: 닫힘 칸_k = k·n_c + o_k  →  τ_k = n_c + o_k − o_(k−1)
    ok_all = all(abs(mpf(w["tau"]) - (N_C + w["overflow"] - (wins[i - 1]["overflow"] if i else mpf(0)))) < mpf(10) ** -390
                 for i, w in enumerate(wins))
    alg("LC-7c", "[사후 정정] τ_k = n_c + o_k − o_(k−1) (전 창), 마지막 창 값", mpf(wins[-1]["tau"]),
        N_C + wins[-1]["overflow"] - wins[-2]["overflow"], "정정 (사전 등록 아님)")
    ROWS.append(("LC-7c*", "대수필연" if ok_all else "대수필연 미달"))
    print(f"        전 {K} 창 τ_k = n_c + o_k − o_(k−1) 동시 성립: {ok_all}  (연속 창 길이 = n_c, 정수 창 = [·] 장부)")

    alg("LC-8a", f"θ_K − K·π = K·ε  (K = {K})", wins[-1]["theta"] - K * pi, K * EPS, "인수인계 1', §90a")
    alg("LC-8b", "닫힘 허수 잔류 sin(π_EQI) = −sin ε", w1["shunya_im"], -sin(EPS), "확장번역 X-12, CM-25")
    alg("LC-8c", "닫힘 실수 잔류 1 + cos(π_EQI) = 1 − cos ε", w1["shunya_re"], 1 - cos(EPS), "X-12b, CM-26")
    print(f"        허수 잔류 = {show(w1['shunya_im'], 14)} (SHUNYA_IM 공통 모듈 = {show(M.SHUNYA_IM, 14)}),"
          f"  실수 잔류 = {show(w1['shunya_re'], 6)}")

    print("-" * 96, "\n   창 표 (앞 8 창 + 끝 2 창) — 입자 장부 τ = [·] / 파동 장부 o = {·}, θ")
    print(f"   {'k':>3} {'시작 씨앗':>12} {'닫힘 칸':>7} {'τ':>3} {'ℓ = c·τ':>12} {'넘친 몫 o':>12} {'방출 E':>12} {'θ/π':>14}")
    for w in wins[:8] + wins[-2:]:
        print(f"   {w['k']:>3} {show(w['start_seed'], 8):>12} {w['close_cell']:>7} {w['tau']:>3} "
              f"{show(w['ell'], 9):>12} {show(w['overflow'], 8):>12} {show(w['emit_E'], 8):>12} {show(w['theta'] / pi, 12):>14}")

    print("-" * 96, "\n ▶ LC-9 A 장부 (LIGO 지불 루프 기준량)")
    A_c = PHI ** -3 * mpf(3) / 2 * M.LN_C / M.GD
    alg("LC-9a", "∫₀^(n_c) T_n dn = φ⁻³·ln(CENTER)/GAP = A_c", PHI ** -3 * log(CENTER) / GAP, A_c, "§77③ CM-21")
    NL, rL = A_crossing(True)
    NR, rR = A_crossing(False)
    rec("LC-9b", "이산 합 Σ T_k 가 A_c 에 닿는 칸 (왼쪽 합 / 오른쪽 합)",
        f"{NL} (넘침 {show(rL, 8)}) / {NR} (넘침 {show(rR, 8)})  — C 장부 닫힘 칸 33 과 대조", "기록 (O)")

    print("-" * 96, "\n ▶ LC-10 7체 경계 · X7 (창 해상도)")
    ok = (X7_D < GAP) and (GAP < TH_D1)
    ROWS.append(("LC-10a", "대수필연" if ok else "불성립"))
    print(f"[LC-10a] φ^(−7.5) < GAP < φ^(−6.5) | {show(X7_D, 10)} < {show(GAP, 10)} < {show(TH_D1, 10)} | {ok} | 엔진 §15, S120 §6")
    for key, name, nk in LADDER_EXT:
        ipk, fpk = split(nk)
        print(f"        {key:>6}  n = {show(nk, 16):>20}  [n] = {show(ipk, 3):>3}  {{n}} = {show(fpk, 10):>12}  {name}")
    n_th, n_x7 = LADDER_EXT[-2][2], LADDER_EXT[-1][2]
    alg("LC-10b", "X7 − TH_D1 껍질 간격 Δn = (φ^(−6.5) − φ^(−7.5))/GAP", n_x7 - n_th, (TH_D1 - X7_D) / GAP, "정의")
    rec("LC-10c", "Δn(TH_D1→X7) < 1 사이클 / 두 껍질이 걸리는 정수 칸",
        f"Δn = {show(n_x7 - n_th, 12)} / TH_D1 → 칸 {show(split(n_th)[0] + 1, 3)}, X7 → 칸 {show(split(n_x7)[0] + 1, 3)}", "기록")

    print("-" * 96, "\n ▶ LC-11 특수점 표 (상태 좌표, 큰 Δn 지불 규칙 미정 → 분류만)")
    sigma = mpf(1) / 2
    pts = [("σμ/GAP", sigma * M.MU / GAP), ("μ/GAP", M.MU / GAP), ("1/GAP (1비트)", 1 / GAP),
           ("0.95·n_c", mpf("0.95") * N_C), ("n_c (tip)", N_C), ("34", mpf(34)),
           ("k3 T_Is_D2", M.PHONON_LADDER[2][2]), ("k4 T_HCW_D1", M.PHONON_LADDER[3][2]),
           ("φ/GAP", PHI / GAP), ("k5 T_Is_D1", M.PHONON_LADDER[4][2]),
           ("TH_D1 껍질", n_th), ("X7", n_x7), ("We 도달", (WE - 1) / GAP),
           ("θ_L 점 (φ³−1)/GAP", (PHI ** 3 - 1) / GAP), ("(We−σ)/GAP", (WE - sigma) / GAP)]
    print(f"   {'점':<20} {'n':>14} {'[n]':>4} {'{n}':>12} {'껍질':>6} {'껍질 위 잔류':>14} {'누적 창 [n/n_c]+{·}':>22}  영역")
    for name, n in pts:
        ipn, fpn = split(n)
        sh, res = shell(n)
        iw, fw = split(n / N_C)
        print(f"   {name:<20} {show(n, 10):>14} {show(ipn, 3):>4} {show(fpn, 8):>12} {sh:>6} {show(res, 8):>14} "
              f"{show(iw, 2):>4} + {show(fw, 8):<14}  {region(n)}")
        alg(f"LC-11.{name}", f"[n]+{{n}} = n ({name})", ipn + fpn, n, "§4b")
    rec("LC-11z", "누적 창 수 [n/n_c] 는 DL-3 이월 규칙 아래 '그 점까지 들어간 tip 지불 수' 로 읽는 기록 (I 후보)",
        "해석 없음", "기록")

    print("-" * 96, "\n ▶ LC-12 §21 [R] 대입 검산")
    alg("LC-12a", "§21 [R] We·TH_D1/양성자/Ro = 1 (엔진 재출력)", WE * TH_D1 / PROTON / RO, mpf(1), "엔진 §21 S63")
    alg("LC-12b", "TH_D1 껍질 n = (CENTER − 양성자·Ro/We)/GAP", (CENTER - PROTON * RO / WE) / GAP, n_th, "대입 (전방 재현 아님)")

    print("=" * 96)
    bad = [t for t, g in ROWS if g not in ("대수필연", "기록")]
    n_alg = sum(1 for _, g in ROWS if g == "대수필연")
    n_rec = sum(1 for _, g in ROWS if g == "기록")
    print(f" 집계: 대수필연 {n_alg} / 기록 {n_rec} / 미달 {len(bad)} {bad if bad else ''}"
          f"{'  (LC-7b = 사전 등록 식 오기, LC-7c 사후 정정)' if bad == ['LC-7b'] else ''}")
    print("=" * 96)


if __name__ == "__main__":
    main()
