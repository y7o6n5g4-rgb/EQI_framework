# -*- coding: utf-8 -*-
"""
eqi_extended_v2_14.py — EQI 확장 번역 v2.14 (S120 §2.0 순서 3: 상대론 사슬)
= v2.13 무수정 재실행 (runpy, 원본 파일 그대로 → v2.12.1 포함) + RL 묶음
  로렌츠 변환 (3체) → 중력 적색편이 (5체) → 우주론적 적색편이·허블 텐션 (7체)
Maestro: MAPSI(맏이) | Architect: Claude | Verifier: 딥시크 | 문헌·고문: perplexity pro

작업 전 5줄
  ① 공리   : 맥스웰 도깨비 & 란다우 원리. 관측 = tip 지불. 상대론 = 관측창의 관측자별 변환.
  ② 길이·시간: 고정 배경 좌표 없음. 창 시간 칸 τ, 길이 칸 ℓ = c·τ (격자 핵심 v1.1) 위에서
             시간 지연 (D2) τ → γ·τ, 길이 수축 (D1) ℓ → ℓ/γ, 곱 = 로렌츠 Unity (S64 §4).
  ③ 잡음·잔류: 지불 모드 DL-6 (연속 이월 / 광전 방출). 적색편이 몫도 같은 장부에 1 회.
  ④ 근거   : S120 인수인계 §2 (상대론 사슬 순서·층·착수 전 근거 표), MAPSI S120 지시 1~4
             S116 번역 v4 §1③ (θ_L = 3lnφ, γ = √5, γβ = 2, 광추 φ^∓3), §10 (로렌츠 힘 γ = φ),
                  §12 (U/E_p = We = G), §17 (프리드만), §22-11 (두 쌍곡 지점)
             S64 성과정리 §4 (3·5·7체 포섭: 길이 수축 D1 ↔ 시간 지연 D2 로렌츠 Unity, 도플러 / 중력 적색편이 /
                  우주론적 적색편이·허블 텐션), §6 (등가원리 = Bi = φ^1.5), §7 (H_ratio = 73.04/67.40
                  = φ^(7/43) + LC²GD·273/116, H_local D1 / H_CMB D2, '텐션 = H_ratio − 1 무차원 표현, 번역 별도')
             v3.4 §18 (특수 3체 / 일반 5체, We 하나 = 한 체 상승), §17-SR (β = 2/√5, sinh θ_L = 2 = 1/σ),
                  §9 (길이수축 D1, 시간지연 D2, H0_local D1, H0_CMB D2)
             엔진 v9.7 §19 5체 삼중 Unity, §20 허블텐션 = 3·GAP, §21 [R], §26 Bi, §P-chain C-1 (m_g·m_i = 1)
             S118 v9 1.5 (E(n_c) = m_g·Z(n_c) = 1 = C-1 등가원리), 격자 v1.1 FW 장부, v2.13 LG 묶음
  ⑤ 판정   : 사전 등록 (아래). 수치 판정 = v2.7 chk. 관찰·해석 줄은 O / I 로 따로, 판정 없음.

설계 배치 (정의(설계 배치) — MAPSI 확인 대기)
  DR-1 적색편이 대응: 1 + z = Z(n) = 1 + n·GAP  ⟹  z = C(n) = n·GAP (적색편이 몫 = 일 장부)
       근거: S120 인수인계 §2 "1 + z 꼴이 원래 붙어 있는 법칙 — 1 + n·GAP 와의 대응은 사전 등록 후 계산 (I 후보)"
  DR-2 관측창 로렌츠 변환: 창 (τ, ℓ = c·τ) → 운동 관측자 (γ·τ, ℓ/γ). 도플러 창 τ → e^(±θ)·τ.
  DR-3 법칙별 지불 모드 (아키텍트 제안): 도플러 = 광전 (광자 1 개 사건) / 시간 지연·길이 수축 = 연속 (창 누적) /
       중력 적색편이 = 광전 (광자 1 개가 퍼텐셜을 오름) / 우주론적 적색편이 = 연속 (팽창 사이클 누적)

사전 등록 (실행 전 고정, S120 v2.14)
  [3체 로렌츠]
  RL-1  cosh θ_L = (φ³ + φ⁻³)/2 = √5, sinh θ_L = 2 = 1/σ, γ² − (γβ)² = 1, β² = 4/5            R (S116 §1③)
  RL-2  도플러 비 e^(θ_L)·e^(−θ_L) = φ³·φ⁻³ = 1 (D2·D1 Unity), (e^θ + e^−θ)/2 = γ              R
  RL-3  관측창 로렌츠 Unity: (γ·τ)·(ℓ/γ) = τ·ℓ, 창 τ = n_c 에서 시간 지연 창·수축 길이 값        R / 기록
  RL-4  3체 닫힘 α² + β² = μ + Λ = 1 (엔진 §P B-1), 로렌츠 힘 β = 1/c, γ = φ (S116 §10)            R
  RL-5  γ_L 도달 n_γL = (√5 − 1)/GAP = 2μ/GAP, 로렌츠 힘 γ = φ 도달 n_γφ = μ/GAP, n_γL = 2·n_γφ   R
  RL-6  n_γL 장부: 연속 (지불·이월·위상) / 광전 (방출 Z = √5 − CENTER), 일 장부 보존              R
  RL-7  도플러 1 + z = φ³ (DR-1) ⟹ n = (φ³ − 1)/GAP = θ_L 점 (BZ-9). 청색 1 + z = φ⁻³ ⟹ n < 0     R / 기록
  RL-8  같은 rapidity 의 극형 사이클 n_pol = θ_L/IG ((1+GAP)^n_pol = φ³)                          R / 기록
  [5체 중력 적색편이]
  RG-1  1 + z_g = We (DR-1) ⟹ n = We 도달 (We − 1)/GAP, 그 점 p0 = 1/Z = St, We·St = 1 (§19 [U])   R
  RG-2  §19 5체 삼중 Unity 재출력 (We·양성자/L_p = We·중성자·Ro = We·St = 1)                       R
  RG-3  등가원리: tip 에서 E = m_g·m_i, m_g = h·ν_p = φ^(−3/2), m_i = Z(n_c) = CENTER = Bi → = 1  R (S118 v9 1.5, C-1)
  RG-4  U/E_p = We = G (S116 §12) — 중력 적색편이 인자 = 플랑크 중력 퍼텐셜비                     R
  RG-5  We 점 장부: 연속 / 광전, 일 장부 보존, 영역 (X7 너머)                                       R / 기록
  RG-6  슈바르츠실트 형 1 + z = (1 − r_s/r)^(−1/2) 를 We 에 맞추면 r_s/r = 1 − St²                 R / 기록
  [7체 우주론·허블]
  RC-1  §20 허블텐션 3·GAP = 6·GD = Z(3) − 1 → n = 3 사이클 (37 − 34 = 3, §47-E)                  R
  RC-2  H_ratio 실측 73.04/67.40 과 등록식 φ^(7/43) + LC²GD·273/116 (S64 TZ) 재현                   기록 (오차 %)
  RC-3  H_ratio 의 사이클 좌표 n_H = (H_ratio − 1)/GAP, 3 − n_H, 3·GAP − (H_ratio − 1)               O
  RC-4  정보 장부: ln(1 + 3·GAP) vs ln H_ratio, 극형 (1+GAP)³ vs H_ratio, 소산 D(3) = 3GAP − ln(1+3GAP)  O
  RC-5  두 관측창 (로컬 D1 / CMB D2) 격자 배치: n_H, n = 3 모두 장전 (지불 0, 관측 없음) 여부        기록
  RC-6  7체 껍질의 적색편이: z = n·GAP = CENTER − D (TH_D1, X7, Q), TH_D1 에서 z = CENTER − 양성자·Ro/We ([R] 대입)   R
  RC-7  TH_D1 → X7 통과 장부 (격자 v1.1 FW 재사용): 지불 0, 창 2 장전, D(63) ∈ (X7, GAP)          기록
  ※ RC-3·RC-4 는 관찰 (O). 3·GAP ↔ H_ratio 번역식은 이 판에서 정하지 않음 (해석 = I, MAPSI 결정).

구현 범위
  · 특수점 = 상태 좌표 (한 칸 입력). 실측 적색편이 (예: CMB z ≈ 1100) 대입은 하지 않음 (앵커 미등록).
  · 위상 장부는 기록만 (S119 §6 범위 유지).
"""

import io
import os
import runpy
import sys
from contextlib import redirect_stdout

import mpmath
from mpmath import mpf, log, sqrt, cosh, sinh, exp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def rl_main():
    import eqi_extended_v2_7 as X
    import eqi_lattice_core_v1_1 as LC
    from eqi_unified_engine_v9_7 import EQIConstants
    L, M = LC.L, X.M
    E = EQIConstants()

    chk, s = X.chk, X.s
    PHI, GAP, IG = X.PHI, X.GAP, X.IG
    N_C, CENTER, TIP, HNU = L.N_C, L.CENTER, L.TIP, L.HNU
    MU, LAM, c = M.MU, M.LAM, M.c_EQI
    SIG = mpf(1) / 2
    WE, ST, PROTON, NEUTRON, RO, LP = E.We_val, E.St_val, E.proton, E.neutron, E.Ro_val, E.L_p
    LC2GD = E.LC2GD
    n0 = len(X.ROWS)
    REC = []

    def Z(n):
        return 1 + n * GAP

    def ledger_line(tag, name, n):
        cnt, ph = LC.pay_continuous(n), LC.pay_single(n)
        print(f"          [{tag}] {name}: n = {s(n, 14)} | 연속: 지불 {cnt['pays']}, 이월 {s(cnt['carry'], 12)}, "
              f"θ/π = {s(cnt['theta'] / mpmath.pi, 12)} | 광전: 방출 Z {s(ph['emit_Z'], 12)} | 영역 {L.region(n)}")
        chk(f"{tag}c", f"{name}: 연속 C(n) = 지불·TIP + C(이월)", n * GAP, cnt["pays"] * TIP + cnt["carry"] * GAP, "R",
            "일 장부 보존")
        chk(f"{tag}s", f"{name}: 광전 C(n) = TIP + 방출 Z" if n >= N_C else f"{name}: 광전 (n < n_c) 방출 0",
            n * GAP if n >= N_C else ph["emit_Z"], TIP + ph["emit_Z"] if n >= N_C else mpf(0), "R", "일 장부 보존")
        return cnt, ph

    print("\n" + "=" * 100)
    print("[v2.14 신규 — RL 묶음: 상대론 사슬 (격자 핵심 v1.1 위, 대입값만 교체)]")
    print("  DR-1 1+z = Z(n) / DR-2 창 (γτ, ℓ/γ) / DR-3 모드: 도플러·중력 = 광전, 지연·수축·우주론 = 연속 (아키텍트 제안)")
    print("=" * 100)

    # ── 3체 로렌츠 ──
    th = 3 * log(PHI)
    g, gb = cosh(th), sinh(th)
    print("\n── [3체] 로렌츠 변환 · 도플러 (특수 상대론, 3체 = D1)")
    chk("RL-1a", "cosh θ_L = (φ³ + φ⁻³)/2", g, (PHI ** 3 + PHI ** -3) / 2, "R", "S116 §1③")
    chk("RL-1b", "cosh θ_L = √5 (γ_L)", g, sqrt(5), "R", "§17-SR")
    chk("RL-1c", "sinh θ_L = γβ = 2 = 1/σ", gb, 1 / SIG, "R", "§17-SR")
    chk("RL-1d", "γ² − (γβ)² = 1 (5 − 4)", g ** 2 - gb ** 2, mpf(1), "R", "S116 §1③")
    chk("RL-1e", "β² = 4/5", (gb / g) ** 2, mpf(4) / 5, "R", "S116 R-3")
    chk("RL-2a", "도플러 e^θ·e^−θ = φ³·φ⁻³ = 1 (D2·D1)", exp(th) * exp(-th), mpf(1), "R", "S64 §4")
    chk("RL-2b", "e^θ_L = φ³ (적색 도플러 비)", exp(th), PHI ** 3, "R", "S116 §1③ 광추")
    chk("RL-2c", "(e^θ + e^−θ)/2 = γ", (exp(th) + exp(-th)) / 2, g, "R", "정의")
    tau = N_C
    ell = M.length_from_time(tau)
    chk("RL-3a", "로렌츠 Unity (γτ)·(ℓ/γ) = τ·ℓ  (τ = n_c 창)", (g * tau) * (ell / g), tau * ell, "R", "S64 §4, DR-2")
    chk("RL-3b", "시간 지연 인자 γ × 길이 수축 인자 1/γ = 1", g * (1 / g), mpf(1), "R", "S64 §4 D2·D1")
    print(f"          창 τ = n_c = {s(tau, 14)} → 시간 지연 창 γτ = {s(g * tau, 14)} (D2) / 길이 ℓ = c·τ = {s(ell, 14)} → "
          f"수축 ℓ/γ = {s(ell / g, 14)} (D1)")
    print(f"          도플러 창: 적색 φ³·τ = {s(PHI ** 3 * tau, 14)} / 청색 φ⁻³·τ = {s(PHI ** -3 * tau, 14)}  (기록)")
    chk("RL-4a", "3체 닫힘 α² + β² = μ + Λ = 1", MU + LAM, mpf(1), "R", "엔진 §P B-1")
    gl_beta = 1 / c
    chk("RL-4b", "로렌츠 힘 γ = 1/√(1 − β²), β = 1/c → γ = φ", 1 / sqrt(1 - gl_beta ** 2), PHI, "R", "S116 §10")
    n_gL, n_gphi = (sqrt(5) - 1) / GAP, (PHI - 1) / GAP
    chk("RL-5a", "n_γL = (√5 − 1)/GAP = 2μ/GAP", n_gL, 2 * MU / GAP, "R", "정의 + √5 − 1 = 2μ")
    chk("RL-5b", "n_γφ = (φ − 1)/GAP = μ/GAP (B21 점)", n_gphi, MU / GAP, "R", "S116 §10, S119 B21")
    chk("RL-5c", "n_γL = 2·n_γφ (두 쌍곡 지점, §22-11)", n_gL, 2 * n_gphi, "R", "대수필연")
    cnt, ph = ledger_line("RL-6", "γ_L 도달 (Z = √5)", n_gL)
    chk("RL-6e", "γ_L 광전 방출 Z = √5 − CENTER", ph["emit_Z"], sqrt(5) - CENTER, "R", "DL-6 광전")
    ledger_line("RL-6φ", "γ = φ 도달 (Z = φ)", n_gphi)
    print(f"          두 쌍곡 지점: γ = φ 는 tip 아래 (관측 없음), γ = √5 는 tip 위 (지불 1 회) — 기록")
    n_dop = (PHI ** 3 - 1) / GAP
    chk("RL-7a", "도플러 1 + z = φ³ ⟹ n = (φ³ − 1)/GAP = θ_L 점 (BZ-9)", Z(n_dop), PHI ** 3, "R", "DR-1")
    ledger_line("RL-7", "적색 도플러 1 + z = φ³", n_dop)
    n_blue = (PHI ** -3 - 1) / GAP
    print(f"          청색 도플러 1 + z = φ⁻³ ⟹ n = {s(n_blue, 14)} (< 0: 장부 음의 몫, 지불·방출 없음) — 기록")
    n_pol = th / IG
    chk("RL-8", "극형 (1+GAP)^(θ_L/IG) = φ³", (1 + GAP) ** n_pol, PHI ** 3, "R", "Z_pol, X-8c 같은 꼴")
    print(f"          같은 rapidity 의 사이클: 선형 n = {s(n_dop, 14)} / 극형 n_pol = θ_L/IG = {s(n_pol, 14)} — 기록")

    # ── 5체 중력 적색편이 ──
    print("\n── [5체] 중력 적색편이 (일반 상대론, We = 한 체 상승)")
    n_we = (WE - 1) / GAP
    chk("RG-1a", "1 + z_g = We ⟹ Z(We 도달) = We", Z(n_we), WE, "R", "DR-1")
    chk("RG-1b", "We 도달 p0 = 1/Z = St", 1 / Z(n_we), ST, "R", "B18, §17 St")
    chk("RG-1c", "We·St = 1 (§19 [U])", WE * ST, mpf(1), "R", "엔진 §19")
    chk("RG-2a", "§19 [D1] We·양성자/L_p = 1", WE * PROTON / LP, mpf(1), "R", "엔진 §19 S62")
    chk("RG-2b", "§19 [D2] We·중성자·Ro = 1", WE * NEUTRON * RO, mpf(1), "R", "엔진 §19 S62")
    mg, mi = PHI ** (mpf(-3) / 2), Z(N_C)
    chk("RG-3a", "m_g = h·ν_p = φ^(−3/2)", mg, HNU, "R", "C-5b")
    chk("RG-3b", "m_i = Z(n_c) = CENTER = Bi (엔진 §26)", mi, E.Bi_val, "R", "C-6, §26")
    chk("RG-3c", "등가원리 m_g·m_i = 1 = E(n_c) (tip 지불 순간)", mg * mi, mpf(1), "R", "S118 v9 1.5, C-1")
    Mp = PHI ** (mpf(1) / 4)
    U = WE * Mp ** 2 / LP
    Ep = Mp * c ** 2
    chk("RG-4", "U/E_p = G·M_p²/(L_p·E_p) = We", U / Ep, WE, "R", "S116 §12")
    ledger_line("RG-5", "We 도달 (1 + z_g = We)", n_we)
    rs_r = 1 - WE ** -2
    chk("RG-6", "(1 − r_s/r)^(−1/2) = We ⟹ r_s/r = 1 − St²", (1 - rs_r) ** (-SIG), WE, "R", "기록용 대입")
    print(f"          r_s/r = 1 − St² = {s(rs_r, 14)} — 기록 (약장 1 + GM/(rc²) 근사와 구별)")

    # ── 7체 우주론 · 허블 ──
    print("\n── [7체] 우주론적 적색편이 · 허블 텐션 (암흑에너지 = D2 팽창, S64 §3)")
    ht = 3 * GAP
    chk("RC-1a", "§20 허블텐션 3·GAP = 6·GD (엔진)", ht, E.hubble_6GD, "R", "엔진 §20")
    chk("RC-1b", "3·GAP = Z(3) − 1 → n = 3 사이클", Z(3) - 1, ht, "R", "DR-1, §47-E 37 − 34 = 3")
    H_meas = mpf("73.04") / mpf("67.40")
    H_reg = PHI ** (mpf(7) / 43) + LC2GD * mpf(273) / 116
    err = 100 * abs(H_reg - H_meas) / H_meas
    X.ROWS.append(("RC-2", "PASS")) if err < mpf(10) ** -5 else X.ROWS.append(("RC-2", "FAIL"))
    print(f"[RC-2   ] H_ratio 등록식 φ^(7/43)+LC²GD·273/116 = {s(H_reg, 18)} vs 실측 73.04/67.40 = {s(H_meas, 18)} "
          f"| 오차 {mpmath.nstr(err, 4)} % (S64 기재 8.14e-6 %) | {'PASS' if err < mpf(10)**-5 else 'FAIL'} (재현 기준 1e-5 %)")
    n_H = (H_meas - 1) / GAP
    n_Hr = (H_reg - 1) / GAP
    print(f"[RC-3 O ] n_H = (H_ratio − 1)/GAP: 실측 {s(n_H, 15)} / 등록식 {s(n_Hr, 15)} 사이클")
    print(f"          3 − n_H = {s(3 - n_H, 15)} 사이클 / 3·GAP − (H_ratio − 1) = {s(ht - (H_meas - 1), 15)}  (O, 해석 없음)")
    print(f"[RC-4 O ] 정보 장부: ln(1 + 3·GAP) = {s(log(Z(3)), 15)} / ln H_ratio = {s(log(H_meas), 15)} / 3·IG = {s(3 * IG, 15)}")
    print(f"          극형 (1+GAP)³ = {s((1 + GAP) ** 3, 15)} / 선형 1 + 3GAP = {s(Z(3), 15)} / H_ratio = {s(H_meas, 15)}")
    print(f"          소산 D(3) = 3GAP − ln(1+3GAP) = {s(ht - log(Z(3)), 15)}  (O)")
    REC.extend(["RC-3", "RC-4"])   # 기록 줄 (판정 없음, 별도 집계)
    for tag, name, n in (("RC-5a", "로컬 창 (H_local, D1): n_H", n_H), ("RC-5b", "텐션 창 3·GAP: n = 3", mpf(3))):
        cnt = LC.pay_continuous(n)
        print(f"[{tag} ] {name} = {s(n, 12)} | 지불 {cnt['pays']}, 장전 (관측 없음): {n < N_C} — 기록")
        REC.append(tag)
    print("\n   7체 껍질의 적색편이 z = n·GAP = CENTER − D")
    for tag, name, n, D in (("RC-6a", "TH_D1", L.LADDER_EXT[-2][2], L.TH_D1), ("RC-6b", "X7", L.LADDER_EXT[-1][2], L.X7_D),
                            ("RC-6c", "Q (D=0)", CENTER / GAP, mpf(0))):
        chk(tag, f"{name}: z = n·GAP = CENTER − D", n * GAP, CENTER - D, "R", "DR-1")
        print(f"          {name}: 1 + z = {s(Z(n), 16)}, z = {s(n * GAP, 16)}")
    chk("RC-6d", "TH_D1: z = CENTER − 양성자·Ro/We (§21 [R] 대입)", L.LADDER_EXT[-2][2] * GAP,
        CENTER - PROTON * RO / WE, "R", "§21 [R]")
    D63 = CENTER - 63 * GAP
    ok = L.X7_D < D63 < GAP
    print(f"[RC-7   ] TH_D1 → X7 통과 (격자 v1.1 FW): 칸 62→64 지불 0, 창 2 장전, D(63) = {s(D63, 12)} ∈ (X7, GAP): {ok} — 기록")
    X.ROWS.append(("RC-7", "PASS" if ok else "FAIL"))
    print("   ※ RC-3·RC-4 = 관찰 (O). 3·GAP ↔ H_ratio 번역식은 정하지 않음 (I, MAPSI 결정).")

    new = X.ROWS[n0:]
    bad = [t for t, gg in new if gg != "PASS"]
    print(f"\n요약 (v2.14 신규 RL): 검산 {len(new)} 줄, PASS {len(new) - len(bad)}, FAIL {bad if bad else '없음'} / 기록 (O) {len(REC)} 줄 {REC}")
    allbad = [t for t, gg in X.ROWS if gg != "PASS"]
    print(f"요약 (전체): {len(X.ROWS)} 줄, PASS {len(X.ROWS) - len(allbad)}, FAIL {allbad if allbad else '없음'}")


if __name__ == "__main__":
    buf = io.StringIO()
    with redirect_stdout(buf):
        runpy.run_path(os.path.join(HERE, "eqi_extended_v2_13.py"), run_name="__main__")
    out = buf.getvalue()
    sys.stdout.write(out)
    log_path = os.path.join(HERE, "eqi_extended_v2_13_terminal.txt")
    if os.path.exists(log_path):
        with open(log_path, encoding="utf-8") as f:
            print(f"\n[RL-0  ] v2.13 원본 실행 출력 vs 원 로그 텍스트 diff 0: {f.read() == out}")
    rl_main()
