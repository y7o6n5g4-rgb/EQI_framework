# -*- coding: utf-8 -*-
"""
eqi_ligo_emergence_v2_3.py — LIGO 출현 v2.3 층 분해 (S121)
Maestro: MAPSI(맏이) | Architect: Claude | Verifier: Google AI | 문헌: perplexity pro

[v2.2 -> v2.3]
  기준: EQI_S117_LIGO_v2_3_설계서_v4.md + S121 인수인계 v4.3 §2.1 (S120 변경, 설계서보다 우선) + §2.2 L-1~L-6 (MAPSI S120 확정)
  · 축 1 주파수 층: φ 사다리 칸 k = [φ^k, φ^(k+1)) × f_anchor, 측정 가능 칸 T·B_k ≥ [x], 그 아래 = 기저층 (external 껍데기)
  · 층마다 v2.2 칸 분석 (뼈대 [x]=24 + μ:Λ 세포막 + GD 병합 + X7 절단) — v2.2 함수를 고치지 않고 import
  · 창 = 지불 간격 (§2.1, L-1): 격자 v1.1 pay_continuous (DL-6 연속 모드) 를 고치지 않고 import.
      칸 입력 Δn = n = (C − 1)/GAP (L-2). 지불 시점 = 창 경계, 잔여 이월 = 다음 창 시작값. 창 길이는 데이터가 정함.
      A 장부 (v2.2 A += T_(n_L), A_c 루프) 는 회귀 대조용으로 병기 (L-1).
  · 관측 = 지불 시점에서만 (원칙 ②, S120 LG-8). 창 통계 (D1 투과·D2 투과) 는 지불 창 단위로만 계산.
  · 슈냐 이중 장부 H·L 각각, 복소 Z_norm, 오일러 점 + 창 닫힘 위상 π_EQI (DL-4) 나란히, 회전 (π_EQI flip)
  · 껍질 LADDER_EXT (k1~k5 + TH_D1 + X7), 타원 렌즈 거울 쌍, 계면 막 비용, 두 장소 껍데기 (T/2 순환 이동) 기록
  · 공통 모듈 v1.6 (π_EQI 400 자리 수렴, [O] We 묶음)

작업 전 5줄
  ① 공리   : 맥스웰 도깨비 & 란다우 원리. 층·칸 경계 = 선택 투영, 관측 = tip 지불. 모든 층·계면·잔여·껍데기를 장부에 기록
  ② 길이·시간: 주파수 경계 = φ 사다리, 창 = 지불 간격 (상전이 단위). 고정 창 없음 (설계서 D-1 W_k = [x]/B_k 미적용)
  ③ 잡음·잔류: 배경 = external 슈냐 껍데기 (기저층 포함). 직류·NaN·창 잔여·열린 창 이월 모두 장부 안. π 자리 = π_EQI
  ④ 근거   : 설계서 v4 §1~§9, 인수인계 v4.3 §1·§2.1·§2.2, 격자 v1.1 머리말 (DL-6, LM-1~4), v2.2 머리말,
             공통 모듈 v1.6 [F]·[H]·[I]·[O], S118 인수인계 v9 1.5 (창 = 지불 간격), S120 DL-1~DL-6·LG-8
  ⑤ 판정   : 사전 등록 (아래, 실행 전 고정). 대수필연 = 400 자리 절대차 < 1e-390. 데이터 값 = 기록 (판정 문장 없음)

설계 배치 (정의(설계 배치), 문서 등록식 아님)
  SD-1 공식 창 장부 채널 = L (D2, 적분 누적) — v2.2 확정 설계 "A += T_(n_L)" 의 채널을 그대로 이음. H·S 연속 장부는 병기
  SD-2 칸 복소 n = n_re + i·n_im,  n_re = (C − 1)/GAP,  n_im = Δθ_칸 / IG  →  Z_D2 = 1 + n·GAP (n ∈ ℂ)
  SD-3 회전 flip = 누적 위상이 π_EQI 배수를 지나는 횟수 (한 바퀴 2π_EQI = eigenperiod φ³, 반 = φ³/2 = FLIP_PERIOD)
  SD-4 층 분석 단위 = 사다리 칸 k (설계서 §9 "층 15 + 기저층"). §2.4 기울기 부호 묶음 = 그 위의 층 표
  SD-5 사건 칸 (internal) = 합병 칸 |θ| ≥ 3lnφ (설계서 §4 마지막 줄: P2 정의 그대로). t_event 포함 칸은 따로 기록
  SD-6 R(τ) 지연은 전 구간 순환 이동 (np.roll). 경계 영향 = 양 끝 10 ms, 장부에 표기

사전 등록 — 검산 (실행 전 고정)
  PC-1 분할 Unity: max|x − (m + 기저층 + Σ_k 층_k)| / max|x|  (float64, 기준 ≤ 1e-12)            기록 + 기준
  PC-2 렌즈 곱 δ_H·δ_L = (W_H·W_L)³ = φ⁻⁹  (W_H = φ⁻², W_L = φ⁻¹, v9.1 계수)                        R
  PC-3 합성 가중 1/(1+φ³) = Λ/2,  φ³/(1+φ³) = φ/2,  합 = 1                                          R
  PC-4 Layer E 기저 c·Λ + c·φ = 2c  (φ + φ⁻² = 2)                                                  R
  PC-5 거울 기준 φ³·D2_ELL, 그 역수                                                                  기록
  PC-6 L-2 호환: 칸마다 Re Z_D2 = 1 + n·GAP = C  (설계서 §4 페르마 얼굴 = v2.2 channel_state n)       R (기호) + 데이터 최대 오차 기록
  PC-7 창 수표: 층마다 지불 창 수·창 길이 분포 (데이터가 정함)                                        기록
  PC-8 사다리 경계 (1 Hz 닻) + 나이퀴스트 닻 경계 fs/2·φ^(−j)  (L-4)                                  기록
  PC-9 감쇠율 γ = GD·φ^(−1.5),  P_tunnel k1~k5 (공통 모듈 값)                                       기록

사전 등록 — 예측 (실행 전 고정, 값만 기록)
  P1  각 층 비사건 칸 평균 n/n_c ≈ 0.95 (SGWB 장전, S36 §7) — 기저층 포함
  P2~P5  v2.2 문장 그대로, 층마다
  P6  t_event 포함 지불 창에서 k = 7~11 (29~322 Hz) 층은 D2 투과, 기저층과 k ≤ 4 층은 D2 그림자
  P7  t_event 포함 창의 중력파 대역 층에서 k ≥ 3 껍질 도달 칸이 몰리고, X7 도달 칸은 없다
  P7′ (L-5 사전 등록) 사건 칸 = I_s 껍질 k = 3·5 / 비사건 칸 = 적혈구 k ≤ 1

사용
  python eqi_ligo_emergence_v2_3.py --selftest                       # 사전 검산만 (데이터 없음)
  python eqi_ligo_emergence_v2_3.py H.txt L.txt --event GW150914 --t-event <GPS> [--gps-start <GPS>] [--fs 4096]
    · GWOSC txt 머리말 '# ... starting GPS 1126259446 ...' 이 있으면 --gps-start 생략 가능
    · CSV 2 열이면 둘째 열 = strain (v2.2 load_strain 그대로)
"""

import argparse
import json
import math
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eqi_maxwell_layers as M            # noqa: E402  공통 모듈 v1.6
import eqi_lattice_core_v1 as LV1         # noqa: E402  LADDER_EXT, shell
import eqi_lattice_core_v1_1 as LC        # noqa: E402  pay_continuous (DL-6)
import eqi_ligo_emergence_v2_2 as V22     # noqa: E402  v2.2 칸 분석 (무수정)
import mpmath                             # noqa: E402
from mpmath import mpf                    # noqa: E402

VERSION = "v2.3 (층 분해 + 지불 창, S121)"

# ── 상수 (float, 공통 모듈) ───────────────────────────────────────────
PHI, GAP, GD, IG = V22.PHI, V22.GAP, V22.GD, V22.IG
MU, LAM, N_C, PI_EQI = V22.MU, V22.LAM, V22.N_C, V22.PI_EQI
X_INT, X_FRAC = V22.X_INT, V22.X_FRAC
THETA_L, THETA_B, A_CRIT = V22.THETA_L, V22.THETA_B, V22.A_CRIT
TIP = float(M.TIP)
C_EQI = math.sqrt(PHI)
MEMBRANE_COST = X_FRAC * GD ** 2                 # 계면 하나당 {x}·GAP_D2² (설계서 §2.4)
GAMMA_DAMP = GD * PHI ** -1.5                    # 감쇠율 (설계서 §6 #7)
D2_ELL = float(M.D2_ELL)
MIRROR = PHI ** 3 * D2_ELL                       # H 렌즈 거울 기준 P_H/P_L
SHELL_KEYS = [k for k, _, _ in LV1.LADDER_EXT]   # k1..k5, TH_D1, X7
SHELL_N = {k: float(v) for k, _, v in LV1.LADDER_EXT}
SHELL_RANK = {"장전": 0, **{k: i + 1 for i, k in enumerate(SHELL_KEYS)}}
P_TUN = {f"k{k}": float(M.p_tunnel(k)) for k in range(1, 6)}
F_ANCHOR = 1.0                                   # L-4: 1 Hz 실행
TAU_MAX = 0.010                                  # ±10 ms (설계서 §3.1)
P6_K = (7, 8, 9, 10, 11)                         # 29~322 Hz (실행 전 고정)

PREDICTIONS = {
    "P1": "각 층 비사건 칸 평균 n/n_c ≈ 0.95 (SGWB 장전, S36 §7) — 기저층 포함",
    **{k: v for k, v in V22.PREDICTIONS.items() if k != "P1"},
    "P6": "t_event 포함 지불 창: k = 7~11 층 D2 투과 / 기저층·k ≤ 4 층 D2 그림자",
    "P7": "t_event 포함 창의 중력파 대역 층에서 k ≥ 3 껍질 도달 칸이 몰리고 X7 도달 칸은 없다",
    "P7′": "사건 칸 (합병 칸, internal) = I_s 껍질 k3·k5 / 비사건 칸 (external, 적혈구) = k ≤ 1 (L-5)",
}


# ── 400 자리 사전 검산 ────────────────────────────────────────────────
PC_ROWS = []


def _alg(tag, label, calc, target, src):
    e = abs(calc - target)
    g = "대수필연" if e < mpf(10) ** -390 else "대수필연 미달"
    PC_ROWS.append((tag, g))
    print(f"[{tag}] {label} | {mpmath.nstr(calc, 20)} | {mpmath.nstr(target, 20)} | {mpmath.nstr(e, 3)} | {g} | {src}")


def _rec(tag, label, val, src):
    PC_ROWS.append((tag, "기록"))
    print(f"[{tag}] {label} | {val} | 기록 | {src}")


def prechecks(fs=4096.0, T=32.0):
    P = M.PHI
    print("-" * 96, "\n ▶ 사전 검산 (400 자리, 데이터 무관)")
    WH, WL = P ** -2, P ** -1
    PH_, PL_ = mpf("1.37"), mpf("0.59")             # 임의 양수 파워 (약분 확인용)
    _alg("PC-2", "렌즈 곱 δ_H·δ_L = φ⁻⁹", (PH_ * WH ** 3 / PL_) * (PL_ * WL ** 3 / PH_), P ** -9, "설계서 §5.2, v9.1")
    _alg("PC-3a", "합성 가중 1/(1+φ³) = Λ/2", 1 / (1 + P ** 3), M.LAM / 2, "설계서 §6 #6")
    _alg("PC-3b", "합성 가중 φ³/(1+φ³) = φ/2", P ** 3 / (1 + P ** 3), P / 2, "설계서 §6 #6")
    _alg("PC-3c", "합성 가중 합 = 1", M.LAM / 2 + P / 2, mpf(1), "φ + φ⁻² = 2")
    _alg("PC-4", "Layer E 기저 c·Λ + c·φ = 2c", M.c_EQI * M.LAM + M.c_EQI * P, 2 * M.c_EQI, "설계서 §4")
    Cx = M.CENTER
    _alg("PC-6", "L-2 호환 1 + ((C−1)/GAP)·GAP = C (C = CENTER 점)", 1 + ((Cx - 1) / M.GAP) * M.GAP, Cx, "설계서 §4 = v2.2 n")
    _rec("PC-5", "거울 기준 φ³·D2_ELL / 역수", f"{mpmath.nstr(P ** 3 * M.D2_ELL, 12)} / {mpmath.nstr(1 / (P ** 3 * M.D2_ELL), 12)}",
         "설계서 §5.2")
    lad = ladder(fs, T)
    _rec("PC-8a", "1 Hz 닻 측정 가능 첫 칸 k₀ / 마지막 칸",
         f"k₀ = {lad['k0']} ({lad['bins'][0]['f_lo']:.6g} Hz), 마지막 k = {lad['bins'][-1]['k']} (잘림 {lad['bins'][-1]['truncated']})",
         f"T = {T} s, fs = {fs}")
    _rec("PC-8b", "나이퀴스트 닻 경계 fs/2·φ^(−j), j = 0~3",
         ", ".join(f"{b:.6g}" for b in lad["nyquist_edges"][:4]), "L-4 병기")
    _rec("PC-9", "γ = GD·φ^(−1.5) / P_tunnel k1~k5",
         f"{GAMMA_DAMP:.12g} / " + ", ".join(f"{k} {v:.6f}" for k, v in P_TUN.items()), "설계서 §6 #7, §5.1")
    _rec("PC-0", "공통 모듈 π_EQI 수렴 (반복 수, 수렴)", f"{M.PI_EQI_ITERS}, {M.PI_EQI_CONV}", "v1.6")
    bad = [t for t, g in PC_ROWS if g not in ("대수필연", "기록")]
    print(f" 사전 검산 집계: 대수필연 {sum(1 for _, g in PC_ROWS if g == '대수필연')} / 기록 "
          f"{sum(1 for _, g in PC_ROWS if g == '기록')} / 미달 {len(bad)} {bad}")
    return {"rows": PC_ROWS[:], "ladder": lad}


# ── 입력 ──────────────────────────────────────────────────────────────
def read_gps_start(path):
    """GWOSC txt 머리말에서 시작 GPS 를 찾음 (없으면 None)."""
    with open(path, encoding="utf-8", errors="ignore") as f:
        for _ in range(20):
            line = f.readline()
            if not line.startswith("#"):
                break
            m = re.search(r"GPS\s+([0-9]+(?:\.[0-9]+)?)", line)
            if m:
                return float(m.group(1))
    return None


def load_strain(path):
    """[v2.3] 머리줄 없는 파일의 첫 표본 보존 (v2.2 load_strain 은 pandas 기본 header 로 첫 줄을 열 이름으로 씀 — v2.2 는 무수정, 기록만).
    숫자만 있는 파일 → 첫 줄부터 읽음. 2 열 이상이면 둘째 열 (v2.2 규칙). 글자 머리줄이 있으면 v2.2 방식."""
    import pandas as pd
    first = ""
    with open(path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.strip() and not line.lstrip().startswith("#"):
                first = line
                break
    sep = "," if "," in first else r"\s+"
    df = pd.read_csv(path, comment="#", header=None, sep=sep)
    try:
        df = df.astype(float)
    except ValueError:
        return V22.load_strain(path)
    col = df.iloc[:, 1] if df.shape[1] > 1 else df.iloc[:, 0]
    return np.asarray(col.values, dtype=float)


def nan_ledger(h, l):
    """NaN/Inf 장부: 두 채널 공통으로 유한한 가장 긴 연속 구간 (보간 없음)."""
    ok = np.isfinite(h) & np.isfinite(l)
    bad = int((~ok).sum())
    best, s = (0, 0), None
    for i, v in enumerate(np.append(ok, False)):
        if v and s is None:
            s = i
        elif not v and s is not None:
            if i - s > best[1] - best[0]:
                best = (s, i)
            s = None
    return {"nonfinite_H": int((~np.isfinite(h)).sum()), "nonfinite_L": int((~np.isfinite(l)).sum()),
            "nonfinite_either": bad, "kept_start": best[0], "kept_end": best[1],
            "kept_len": best[1] - best[0]}, best


# ── 축 1: 사다리·분할 ─────────────────────────────────────────────────
def ladder(fs, T):
    nyq = fs / 2
    kmin = int(math.floor(math.log(1.0 / T) / math.log(PHI)))
    kmax = int(math.floor(math.log(nyq / F_ANCHOR) / math.log(PHI)))
    bins, k0 = [], None
    for k in range(kmin, kmax + 1):
        lo, hi = PHI ** k * F_ANCHOR, PHI ** (k + 1) * F_ANCHOR
        B = PHI ** (k - 1) * F_ANCHOR
        meas = T * B >= X_INT
        if meas and k0 is None:
            k0 = k
        if k0 is not None:
            bins.append({"k": k, "f_lo": lo, "f_hi": min(hi, nyq), "B_k": B, "TB": T * B,
                         "truncated": hi > nyq, "measurable": meas})
    nyq_edges = [nyq * PHI ** (-j) for j in range(0, 40) if nyq * PHI ** (-j) > 1.0 / T]
    return {"k0": k0, "bins": bins, "base": {"f_lo": 0.0, "f_hi": PHI ** k0 * F_ANCHOR},
            "nyquist_edges": nyq_edges}


def partition(x, fs, lad):
    """원시 x = 직류 m + 기저층 + Σ_k 층_k. FFT 빈을 겹침 없이 한 번씩 배정 (마스크 합 = 1)."""
    n = len(x)
    m = float(x.mean())
    X = np.fft.fft(x - m)
    f = np.abs(np.fft.fftfreq(n, 1 / fs))
    masks = {}
    base = (f > 0) & (f < lad["base"]["f_hi"])
    masks["base"] = base
    for b in lad["bins"]:
        hi = b["f_hi"] if not b["truncated"] else np.inf
        masks[b["k"]] = (f >= b["f_lo"]) & (f < hi)
    dc = f == 0
    cover = dc.astype(int) + sum(mk.astype(int) for mk in masks.values())
    h = np.zeros(n)                                   # 해석신호 승수 (v2.2 analytic_signal 과 같음)
    if n % 2 == 0:
        h[0] = h[n // 2] = 1.0
        h[1:n // 2] = 2.0
    else:
        h[0] = 1.0
        h[1:(n + 1) // 2] = 2.0
    layers, real_sum = {}, np.full(n, m)
    for key, mk in masks.items():
        z = np.fft.ifft(X * h * mk)
        layers[key] = z
        real_sum = real_sum + np.fft.ifft(X * mk).real
    P = np.abs(X) ** 2
    tot = float(P.sum() + (n * m) ** 2)
    power = {str(k): float(P[mk].sum() / tot) for k, mk in masks.items()}
    power["dc"] = float((n * m) ** 2 / tot)
    err = float(np.max(np.abs(x - real_sum)) / np.max(np.abs(x)))
    return layers, {"mask_cover_min": int(cover.min()), "mask_cover_max": int(cover.max()),
                    "unity_err": err, "power_fraction": power, "dc_m": m,
                    "bin_power": {str(k): float(P[mk].sum()) for k, mk in masks.items()}}


def slope_layers(bin_power, lad):
    """§2.4 칸 밀도 D_k = 파워/B_k, 기울기 s_k = ln D_k − ln D_(k−1), 같은 부호 묶음 = 한 층, 반전 극값 칸 = 계면."""
    ks = [b["k"] for b in lad["bins"]]
    D = {b["k"]: bin_power[str(b["k"])] / b["B_k"] for b in lad["bins"]}
    s = {}
    for i in range(1, len(ks)):
        a, b = D[ks[i - 1]], D[ks[i]]
        s[ks[i]] = math.log(b) - math.log(a) if a > 0 and b > 0 else None
    groups, cur, sign, interfaces = [], [], None, []
    for k in ks[1:]:
        sg = None if s[k] is None else (1 if s[k] > 0 else -1)
        if sign is not None and sg is not None and sg != sign:
            groups.append({"sign": "+" if sign > 0 else "−", "k": cur})
            interfaces.append(k - 1)                 # 부호 반전 자리의 극값 칸
            cur = []
        cur.append(k)
        sign = sg if sg is not None else sign
    if cur:
        groups.append({"sign": "+" if (sign or 1) > 0 else "−", "k": cur})
    return {"density": {str(k): v for k, v in D.items()}, "slope": {str(k): v for k, v in s.items()},
            "layers": groups, "interfaces": interfaces,
            "membrane_cost_total": len(interfaces) * MEMBRANE_COST, "membrane_cost_unit({x}·GD²)": MEMBRANE_COST}


# ── 창 통계 (지불 창 단위) ────────────────────────────────────────────
def _prefix(a):
    c = np.zeros(len(a) + 1, dtype=a.dtype)
    np.cumsum(a, out=c[1:])
    return c


class WindowStats:
    """D1 투과: |ψ_H|,|ψ_L| 상관 / D2 투과: max_τ |⟨e^{i(θ_H(t) − θ_L(t+τ))}⟩|, τ ∈ [−10, +10] ms."""

    def __init__(self, zH, zL, fs):
        self.fs = fs
        aH, aL = np.abs(zH), np.abs(zL)
        self.P = {k: _prefix(v) for k, v in
                  {"x": aH, "y": aL, "xx": aH * aH, "yy": aL * aL, "xy": aH * aL}.items()}
        thH, thL = np.angle(zH), np.angle(zL)
        L = int(round(TAU_MAX * fs))
        self.lags = list(range(-L, L + 1))
        uH = np.exp(1j * thH)
        uLc = np.exp(-1j * thL)
        self.Pz = [_prefix(uH * np.roll(uLc, -d)) for d in self.lags]

    def stat(self, a, b):
        n = b - a
        if n < 2:
            return None
        g = {k: (v[b] - v[a]) / n for k, v in self.P.items()}
        vx, vy = g["xx"] - g["x"] ** 2, g["yy"] - g["y"] ** 2
        d1 = float((g["xy"] - g["x"] * g["y"]) / math.sqrt(vx * vy)) if vx > 0 and vy > 0 else None
        zs = np.array([(p[b] - p[a]) / n for p in self.Pz])
        R = np.abs(zs)
        i = int(np.argmax(R))
        multi = int(np.sum(R >= R[i] * (1 - 1e-9)))
        return {"D1": d1, "D2": float(R[i]), "tau_ms": self.lags[i] / self.fs * 1e3,
                "mean_dphi": float(np.angle(zs[i])), "tau_multi": multi}


def classify(v):
    if v is None:
        return None
    return "투과" if v >= MU else ("그림자" if v < LAM else "부분")


def kind(d1, d2):
    t = (classify(d1), classify(d2))
    return {("투과", "투과"): "고체형", ("투과", "그림자"): "액체형", ("그림자", "그림자"): "불투과"}.get(t, f"{t[0]}/{t[1]}")


# ── 층 하나 분석 ──────────────────────────────────────────────────────
def shell_f(n):
    hit, res = LV1.shell(mpf(n))
    return hit, float(res)


def _ip(x):
    """정수부 = x − {x} (공통 모듈 int_part 와 같은 정의, {x} = x mod 1 ∈ [0, 1))."""
    return x - (x % 1.0)


def phase_cross(Th0, Th1, odd):
    """누적 위상이 π_EQI 배수 (odd=True: 홀수배) 를 지난 횟수 (원점 양쪽 모두 정확)."""
    if odd:
        a, b = (Th0 + PI_EQI) / (2 * PI_EQI), (Th1 + PI_EQI) / (2 * PI_EQI)
    else:
        a, b = Th0 / PI_EQI, Th1 / PI_EQI
    return int(abs(_ip(b) - _ip(a)))


def analyze_layer(key, zH, zL, fs, t_ev, ws_shift, B_k=None):
    pH, pL = np.abs(zH) ** 2, np.abs(zL) ** 2
    thH, thL = np.unwrap(np.angle(zH)), np.unwrap(np.angle(zL))
    zS = (LAM / 2) * zH + (PHI / 2) * zL                     # 합성 채널 S (설계서 §6 #6)
    pS, thS = np.abs(zS) ** 2, np.unwrap(np.angle(zS))
    gm = {"H": V22.means(pH)[1], "L": V22.means(pL)[1], "S": V22.means(pS)[1]}
    cells, led = V22.build_lattice(pH, pL)

    # 연속 장부 (C 장부, 격자 v1.1 pay_continuous) — L 공식 (SD-1), H·S 병기
    cl = {ch: {"n": mpf(0), "theta": mpf(0), "pays": 0} for ch in ("H", "L", "S")}
    A = 0.0
    sh = {ch: {"Theta": 0.0, "n_im": 0.0, "euler": 0, "flip": 0} for ch in ("H", "L")}
    rows, windows = [], []
    w_start_cell, w_start_s = 0, cells[0][0] if cells else 0
    prev_shell = {"H": None, "L": None}
    moves = {ch: {} for ch in ("H", "L")}
    max_err_pc6 = 0.0
    for i, (a, b) in enumerate(cells):
        st = {"H": V22.channel_state(pH, thH, a, b, gm["H"]),
              "L": V22.channel_state(pL, thL, a, b, gm["L"]),
              "S": V22.channel_state(pS, thS, a, b, gm["S"])}
        t_c = (a + b) / 2 / fs
        pays = {}
        for ch in ("H", "L", "S"):
            r = LC.pay_continuous(mpf(st[ch]["n"]), cl[ch]["n"], cl[ch]["theta"])
            cl[ch]["n"], cl[ch]["theta"] = r["carry"], r["theta"]
            cl[ch]["pays"] += r["pays"]
            pays[ch] = r["pays"]
        # A 장부 (v2.2, 회귀 대조)
        A += PHI ** -3 / (1 + st["L"]["n"] * GAP)
        a_paid = 0
        while A >= A_CRIT:
            A -= A_CRIT
            a_paid += 1
        # 슈냐 이중 장부 H·L
        shy = {}
        for ch, th in (("H", thH), ("L", thL)):
            s = st[ch]
            dth = s["dtheta"]
            T0 = sh[ch]["Theta"]
            sh[ch]["Theta"] += dth
            n_im = dth / IG
            sh[ch]["n_im"] += n_im
            e_x = phase_cross(T0, sh[ch]["Theta"], True)
            f_x = phase_cross(T0, sh[ch]["Theta"], False)
            sh[ch]["euler"] += e_x
            sh[ch]["flip"] += f_x
            ZD2 = complex(1 + s["n"] * GAP, GAP * n_im)
            Zn = (LAM / 2) * 1 + (PHI / 2) * ZD2
            max_err_pc6 = max(max_err_pc6, abs(ZD2.real - s["C"]))
            hit, res = shell_f(s["n"])
            if prev_shell[ch] is not None:
                mv = f"{prev_shell[ch]}→{hit}"
                moves[ch][mv] = moves[ch].get(mv, 0) + 1
            prev_shell[ch] = hit
            shy[ch] = {"n": s["n"], "n_over_nc": s["n"] / N_C, "n_im": n_im, "Z_D2": [ZD2.real, ZD2.imag],
                       "Z_norm": [Zn.real, Zn.imag], "euler_cross": e_x, "flip_cross": f_x,
                       "shell": hit, "shell_res": res, "plastic": s["n"] >= N_C,
                       "emit_Z": max(s["n"] - N_C, 0.0) * GAP}
        rho = (st["L"]["AM"] / gm["L"]) / (st["H"]["AM"] / gm["H"])
        theta = math.log(rho)
        dH, dL = st["H"]["dtheta"], st["L"]["dtheta"]
        fr = dH / dL if dL != 0 else None
        fstate = None if fr is None else ("|비−1|<GD" if abs(fr - 1) < GD else ("≤1+GAP" if abs(fr) <= 1 + GAP else ">1+GAP"))
        phr = st["H"]["AM"] / st["L"]["AM"]
        row = {"cell": i, "t": t_c, "t0": a / fs, "t1": b / fs, "width": b - a,
               "C": {ch: st[ch]["C"] for ch in ("H", "L", "S")},
               "shunya": shy, "theta": theta, "merger": abs(theta) >= THETA_L, "lorentz": abs(theta) >= THETA_B,
               "pays": pays, "pay_L": pays["L"] > 0, "A_paid": a_paid, "A_after": A,
               "carry_L": float(cl["L"]["n"]),
               "rupture_pay": pays["L"] > 0, "rupture_theta": abs(theta) >= THETA_L,
               "freq_ratio": fr, "freq_state": fstate,
               "phase_ratio_minus_phi": None if fr is None else abs(fr - PHI),
               "P_H_over_P_L": phr, "lens_dist": math.log(phr) - math.log(MIRROR),
               "H_occupancy": st["H"]["AM"] / (st["H"]["AM"] + st["L"]["AM"]),
               "C_H_over_C_L": st["H"]["C"] / st["L"]["C"],
               "contains_t_event": (t_ev is not None and a / fs <= t_ev < b / fs)}
        if i > 0:
            row["HL_cross_change"] = phr - rows[-1]["P_H_over_P_L"]
        rows.append(row)
        # 창 닫힘 = L 지불 시점 (관측은 여기서만)
        if pays["L"] > 0:
            windows.append({"close_cell": i, "start_cell": w_start_cell, "s0": w_start_s, "s1": b,
                            "pays": pays["L"], "carry_after": float(cl["L"]["n"]),
                            "theta_close_over_pi_eqi": float(cl["L"]["theta"] / M.PI_EQI)})
            w_start_cell, w_start_s = i + 1, b
    open_win = {"start_cell": w_start_cell, "s0": w_start_s, "s1": cells[-1][1] if cells else 0,
                "carry_L": float(cl["L"]["n"]), "state": "장전 (관측 없음)"}

    # 창 통계 (지불 창 단위)
    ws = WindowStats(zH, zL, fs)
    for w in windows:
        s0, s1 = w["s0"], w["s1"]
        w["t0"], w["t1"], w["len_s"] = s0 / fs, s1 / fs, (s1 - s0) / fs
        w["stat"] = ws.stat(s0, s1)
        w["stat_shift_T2"] = ws_shift(key).stat(s0, s1) if ws_shift else None
        w["kind"] = kind(w["stat"]["D1"], w["stat"]["D2"]) if w["stat"] else None
        w["D2_state"] = classify(w["stat"]["D2"]) if w["stat"] else None
        w["contains_t_event"] = t_ev is not None and w["t0"] <= t_ev < w["t1"]
        w["n_cells"] = w["close_cell"] - w["start_cell"] + 1
        w["TB_k"] = w["len_s"] * B_k if B_k else None          # 창 독립 표본 수 (설계서 §3.2 의 [x] 대조, 기록)

    lens = [w["len_s"] for w in windows]
    nonev = [r for r in rows if not r["merger"]]
    merg = [r for r in rows if r["merger"]]
    ev_cells = [r for r in rows if r["contains_t_event"]]

    def mean(xs):
        return float(np.mean(xs)) if xs else None

    shells = {ch: {k: sum(1 for r in rows if r["shunya"][ch]["shell"] == k) for k in ["장전"] + SHELL_KEYS} for ch in ("H", "L")}
    up_ratio = {}
    for ch in ("H", "L"):
        up_ratio[ch] = {}
        for k in ["k1", "k2", "k3", "k4", "k5"]:
            from_k = {m: c for m, c in moves[ch].items() if m.startswith(k + "→")}
            tot = sum(from_k.values())
            up = sum(c for m, c in from_k.items() if SHELL_RANK[m.split("→")[1]] > SHELL_RANK[k])
            up_ratio[ch][k] = {"from": tot, "up": up, "ratio": (up / tot) if tot else None, "P_tunnel": P_TUN[k]}

    win_ev = [w for w in windows if w["contains_t_event"]]
    near_rows = []
    if win_ev:
        w = win_ev[0]
        near_rows = rows[w["start_cell"]: w["close_cell"] + 1]
    elif t_ev is not None and open_win["s0"] / fs <= t_ev:
        near_rows = rows[open_win["start_cell"]:]

    def cnt_shell(rs, ch, pred):
        return sum(1 for r in rs if pred(SHELL_RANK[r["shunya"][ch]["shell"]]))

    out = {
        "key": str(key), "cells": len(rows), "lattice_ledger": led.to_dict(),
        "GM_fam": gm,
        "ln_N_cells": math.log(len(rows)) if rows else None,
        "ledger_C": {ch: {"pays": cl[ch]["pays"], "carry": float(cl[ch]["n"]),
                          "theta_over_pi_eqi": float(cl[ch]["theta"] / M.PI_EQI)} for ch in ("H", "L", "S")},
        "ledger_A(v2.2 회귀)": {"pays": sum(r["A_paid"] for r in rows), "carry": A},
        "shunya": {ch: {"Theta_total": sh[ch]["Theta"], "n_im_total": sh[ch]["n_im"],
                        "euler_points": sh[ch]["euler"], "flips": sh[ch]["flip"],
                        "Theta_carry_phase": math.remainder(sh[ch]["Theta"], 2 * PI_EQI)} for ch in ("H", "L")},
        "windows": {"count": len(windows),
                    "TB_k": {"median": float(np.median([w["TB_k"] for w in windows])) if (windows and B_k) else None,
                             "below_x(24)": sum(1 for w in windows if B_k and w["TB_k"] < X_INT),
                             "below_phi_inv(eigenperiod)": sum(1 for w in windows if B_k and w["TB_k"] <= MU)}, "len_s": {"min": min(lens) if lens else None, "median": float(np.median(lens)) if lens else None,
                                                     "max": max(lens) if lens else None},
                    "pays_per_window": {str(p): sum(1 for w in windows if w["pays"] == p) for p in sorted({w["pays"] for w in windows})},
                    "kinds": {k: sum(1 for w in windows if w["kind"] == k) for k in sorted({str(w["kind"]) for w in windows})},
                    "open": open_win, "list": windows},
        "shell_counts": shells, "shell_moves": moves, "shell_up_vs_P_tunnel": up_ratio,
        "pc6_max_err_ReZD2_minus_C": max_err_pc6,
        "pred": {
            "P1": {"H": mean([r["shunya"]["H"]["n_over_nc"] for r in nonev]),
                   "L": mean([r["shunya"]["L"]["n_over_nc"] for r in nonev]), "n_nonevent": len(nonev)},
            "P2": {"merger": len(merg), "lorentz": sum(1 for r in rows if r["lorentz"]),
                   "merger_cells": [{"cell": r["cell"], "t": r["t"], "theta": r["theta"],
                                     "n_H": r["shunya"]["H"]["n"], "shell_H": r["shunya"]["H"]["shell"],
                                     "n_L": r["shunya"]["L"]["n"], "shell_L": r["shunya"]["L"]["shell"]} for r in merg]},
            "P3": {"median_C_H/C_L": float(np.median([r["C_H_over_C_L"] for r in rows])) if rows else None, "phi": PHI},
            "P4": {"pays_L": cl["L"]["pays"], "merger_t": [r["t"] for r in merg],
                   "nearest_pay_dt": [min((abs(w["t1"] - r["t"]) for w in windows), default=None) for r in merg]},
            "P5": {"L_lead": sum(1 for r in merg if r["theta"] > 0), "H_lead": sum(1 for r in merg if r["theta"] < 0)},
            "P6": ({"window": [win_ev[0]["t0"], win_ev[0]["t1"]], "D2": win_ev[0]["stat"]["D2"] if win_ev[0]["stat"] else None,
                    "D2_state": win_ev[0]["D2_state"], "D1": win_ev[0]["stat"]["D1"] if win_ev[0]["stat"] else None,
                    "kind": win_ev[0]["kind"]} if win_ev else
                   ({"window": "열린 창 (장전, 관측 없음)"} if near_rows else None)),
            "P7": {ch: {"near_cells": len(near_rows),
                        "k>=3": cnt_shell(near_rows, ch, lambda r: r >= SHELL_RANK["k3"]),
                        "X7": cnt_shell(near_rows, ch, lambda r: r >= SHELL_RANK["X7"]),
                        "all_cells_k>=3": cnt_shell(rows, ch, lambda r: r >= SHELL_RANK["k3"])} for ch in ("H", "L")},
            "P7′": {ch: {"event_cells": {k: sum(1 for r in merg if r["shunya"][ch]["shell"] == k) for k in ["장전"] + SHELL_KEYS},
                         "nonevent_k<=1_fraction": (sum(1 for r in nonev if SHELL_RANK[r["shunya"][ch]["shell"]] <= SHELL_RANK["k1"]) / len(nonev)) if nonev else None}
                    for ch in ("H", "L")},
            "t_event_cells": [r["cell"] for r in ev_cells],
        },
        "rows": rows,
    }
    return out


# ── 본 실행 ───────────────────────────────────────────────────────────
def run(h_raw, l_raw, fs, event, t_ev_rel):
    nl, (s, e) = nan_ledger(h_raw, l_raw)
    h, l = h_raw[s:e], l_raw[s:e]
    t_ev = None if t_ev_rel is None else t_ev_rel - s / fs
    n = len(h)
    T = n / fs
    pc = prechecks(fs, T)
    lad = pc["ladder"]
    print("-" * 96, "\n ▶ 분할 (Unity 장부)")
    zs, parts = {}, {}
    for ch, x in (("H", h), ("L", l)):
        zs[ch], parts[ch] = partition(x, fs, lad)
        _rec(f"PC-1{ch}", f"분할 Unity [{ch}] max|x − Σ|/max|x| (기준 ≤ 1e-12) / 마스크 덮기 min·max",
             f"{parts[ch]['unity_err']:.3e} (≤1e-12: {parts[ch]['unity_err'] <= 1e-12}) / "
             f"{parts[ch]['mask_cover_min']}·{parts[ch]['mask_cover_max']}", "설계서 §2.3")
    slopes = {ch: slope_layers(parts[ch]["bin_power"], lad) for ch in ("H", "L")}
    agree = sorted(set(slopes["H"]["interfaces"]) & set(slopes["L"]["interfaces"]))

    # 두 장소 껍데기 (L 을 T/2 순환 이동) — 기록만 (D-3, L-3)
    half = n // 2
    shift_cache = {}

    def ws_shift(key):
        if key not in shift_cache:
            shift_cache[key] = WindowStats(zs["H"][key], np.roll(zs["L"][key], half), fs)
        return shift_cache[key]

    print("-" * 96, "\n ▶ 층 루프 (v2.2 칸 분석 + 지불 창 + 슈냐 이중 장부 + 껍질·렌즈)")
    layers = {}
    keys = ["base"] + [b["k"] for b in lad["bins"]]
    Bk = {b["k"]: b["B_k"] for b in lad["bins"]}
    Bk["base"] = lad["base"]["f_hi"]
    for key in keys:
        layers[str(key)] = analyze_layer(key, zs["H"][key], zs["L"][key], fs, t_ev, ws_shift, Bk[key])
        shift_cache.pop(key, None)
        Ly = layers[str(key)]
        print(f"   층 {str(key):>4} | 칸 {Ly['cells']:4d} | L 지불 {Ly['ledger_C']['L']['pays']:4d} (창 {Ly['windows']['count']:4d}, "
              f"열린 창 이월 {Ly['ledger_C']['L']['carry']:8.4f}) | A 장부 지불 {Ly['ledger_A(v2.2 회귀)']['pays']:4d} | "
              f"합병 {Ly['pred']['P2']['merger']:3d} | 창 길이 중앙 {Ly['windows']['len_s']['median'] if Ly['windows']['len_s']['median'] is not None else float('nan'):.4g} s")
    pc6 = max(Ly["pc6_max_err_ReZD2_minus_C"] for Ly in layers.values())
    _rec("PC-6d", "데이터 칸 최대 |Re Z_D2 − C| (float64)", f"{pc6:.3e}", "L-2 호환")
    _rec("PC-7", "창 수표 (층: 창 수 / 길이 중앙 s / T·B_k 중앙 / T·B_k < 24 창 수)",
         "; ".join(f"{k}: {v['windows']['count']}/{(v['windows']['len_s']['median'] or 0):.3g}/"
                   f"{(v['windows']['TB_k']['median'] or 0):.3g}/{v['windows']['TB_k']['below_x(24)']}" for k, v in layers.items()),
         "창 = 지불 간격")

    # 전 대역 v2.2 회귀 (무수정 run) — 직류 기억·회귀 대조
    print("-" * 96, "\n ▶ 전 대역 v2.2 (무수정 run) 회귀 대조")
    v22 = V22.run(h, l, fs, event)
    dc_mem = None
    if t_ev is not None:
        pre = [c for c in v22["cells"] if c["t1"] <= t_ev]
        post = [c for c in v22["cells"] if c["t0"] > t_ev]
        if pre and post:
            dc_mem = {ch: float(np.mean([c[ch]["DC_cell_mean_raw"] for c in post]) - np.mean([c[ch]["DC_cell_mean_raw"] for c in pre]))
                      for ch in ("H", "L")}
    print(f"   v2.2 칸 {v22['family']['cells']}, A 장부 지불 {len(v22['family']['payments'])}, 합병 {v22['prediction_values']['P2_counts']}")

    fam_ledger = {k: {"carry_L": v["ledger_C"]["L"]["carry"], "Theta_carry_phase_L": v["shunya"]["L"]["Theta_carry_phase"],
                      "n_im_total_L": v["shunya"]["L"]["n_im_total"]} for k, v in layers.items()}
    out = {
        "event": event, "version": VERSION, "fs": fs, "samples": n, "T_s": T,
        "module": f"eqi_maxwell_layers v1.6 (π_EQI {M.PI_EQI_ITERS} 회, 수렴 {M.PI_EQI_CONV}) + eqi_lattice_core_v1_1 + v2.2 import",
        "t_event_rel_s": t_ev,
        "decisions": {"L-1": "C 장부 (pay_continuous) = 공식 창 경계, A 장부 병기", "L-2": "칸 입력 Δn = n = (C−1)/GAP",
                      "L-3": "μ/Λ 문턱, T/2 순환 이동 쌍 기록, 기울기 부호·교대 기록",
                      "L-4": "1 Hz 실행 + 나이퀴스트 경계 병기", "L-5": "P7′ 사전 등록", "L-6": "분석기 v1.2 family 절",
                      "SD": ["SD-1 공식 채널 L", "SD-2 칸 복소 n", "SD-3 flip = π_EQI 배수 통과", "SD-4 층 단위 = 사다리 칸",
                             "SD-5 사건 칸 = 합병 칸", "SD-6 R(τ) 순환 지연"]},
        "constants": {"GAP": GAP, "GD": GD, "n_c": N_C, "TIP": TIP, "A_crit": A_CRIT, "IG": IG, "pi_EQI": PI_EQI,
                      "mu": MU, "Lambda": LAM, "membrane_cost": MEMBRANE_COST, "gamma_damp": GAMMA_DAMP,
                      "mirror_PH/PL": MIRROR, "shell_n": SHELL_N, "P_tunnel": P_TUN},
        "predictions_registered": PREDICTIONS,
        "prechecks": [list(r) for r in pc["rows"]],
        "nan_ledger": nl, "ladder": lad, "partition": {ch: {k: v for k, v in parts[ch].items() if k != "bin_power"} for ch in parts},
        "slope_layers": slopes, "slope_interfaces_HL_agree": agree,
        "dc_memory(post−pre)": dc_mem,
        "v22_regression": {"cells": v22["family"]["cells"], "payments_A": len(v22["family"]["payments"]),
                           "prediction_values": v22["prediction_values"], "lattice_ledger": v22["lattice_ledger"],
                           "dc_ledger": v22["dc_ledger"]},
        "family_ledger(이벤트 잔류)": fam_ledger,
        "layers": layers,
    }
    return out


def summary(o):
    print("=" * 96)
    print(f" EQI LIGO 출현 {o['version']} | {o['event']} | {o['samples']:,} @ {o['fs']} Hz | t_event(rel) = {o['t_event_rel_s']}")
    print("=" * 96)
    print(f" {'층':>4} {'칸':>4} {'창':>4} {'P1 H':>7} {'P1 L':>7} {'합병':>4} {'P6 D2':>8} {'상태':>5} {'P7 k≥3 H/L':>11} {'X7':>4} {'P7′ 비사건 k≤1 H/L':>18}")
    for k, v in o["layers"].items():
        p = v["pred"]
        p6 = p["P6"] or {}
        d2 = p6.get("D2")
        print(f" {k:>4} {v['cells']:4d} {v['windows']['count']:4d} "
              f"{(p['P1']['H'] or float('nan')):7.3f} {(p['P1']['L'] or float('nan')):7.3f} {p['P2']['merger']:4d} "
              f"{(d2 if d2 is not None else float('nan')):8.4f} {str(p6.get('D2_state')):>5} "
              f"{p['P7']['H']['k>=3']:>5}/{p['P7']['L']['k>=3']:<5} {p['P7']['H']['X7'] + p['P7']['L']['X7']:>4} "
              f"{(p['P7′']['H']['nonevent_k<=1_fraction'] or float('nan')):8.3f}/{(p['P7′']['L']['nonevent_k<=1_fraction'] or float('nan')):<8.3f}")
    print("-" * 96)
    print(" 사전 등록 예측 — 값만 기록 (판정은 MAPSI·Verifier)")
    for k, v in o["predictions_registered"].items():
        print(f"  {k}: {v}")
    print("=" * 96)


def main():
    ap = argparse.ArgumentParser(description="EQI LIGO 출현 v2.3")
    ap.add_argument("h_file", nargs="?")
    ap.add_argument("l_file", nargs="?")
    ap.add_argument("--event", default="EVENT")
    ap.add_argument("--fs", type=float, default=4096.0)
    ap.add_argument("--t-event", type=float, default=None, help="사건 GPS (GWOSC 목록, 실행 전 고정)")
    ap.add_argument("--gps-start", type=float, default=None, help="첫 표본 GPS (생략 시 H 파일 머리말에서 읽음)")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.selftest or not a.h_file:
        prechecks(a.fs, 32.0)
        return
    h, l = load_strain(a.h_file), load_strain(a.l_file)
    n = min(len(h), len(l))
    h, l = h[:n], l[:n]
    t_rel = None
    if a.t_event is not None:
        g0 = a.gps_start if a.gps_start is not None else read_gps_start(a.h_file)
        if g0 is None:
            sys.exit("--t-event 를 쓰려면 --gps-start 가 필요 (파일 머리말에 GPS 없음)")
        t_rel = a.t_event - g0
        if not (0 <= t_rel < n / a.fs):
            sys.exit(f"t_event 가 기록 밖: t_rel = {t_rel}")
        print(f" 사건 GPS {a.t_event} − 시작 GPS {g0} = {t_rel:.6f} s (실행 전 고정)")
    o = run(h, l, a.fs, a.event, t_rel)
    summary(o)
    path = a.out or f"eqi_ligo_emergence_v2_3_{a.event}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(o, f, ensure_ascii=False, indent=1, default=lambda x: x if not isinstance(x, (np.bool_,)) else bool(x))
    print(f" 저장: {path}")


if __name__ == "__main__":
    main()
