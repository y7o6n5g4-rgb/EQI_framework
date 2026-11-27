"""
EQI S119 — 확장 번역 코드 v2.12.1 (표기 수정판, 계산·태그·허용 기준 불변. v2.12 원본·로그 보존)
  v2.12 → v2.12.1 (perplexity v2.12 검토 1건)
    HKr [O 관찰] 문장 정정: "고전 등분배 ħ_ani 는 n̄ ≫ σ 극한값" 은 틀린 표현 → 철회.
    세 자리를 구별해 표기: (1) 고정 기준값 ħ_ani = k_B·T°/k_p (S117 §24, 고정 T°·고정 k_p 의 등분배 값)
                          (2) 양자 T° 점 ⟨x²⟩ = σ·coth(1/2)·ħ_ani (배치 장부, n = 1/((e−1)GAP))
                          (3) 배치 장부가 ħ_ani 값에 닿는 접점 n̄ = σ (n = σ/GAP, HKr-7)
    세 값은 서로 다른 자리이며 극한 관계로 묶지 않음
  ── 아래는 v2.12 머리말 (보존) ──
EQI S119 — 확장 번역 코드 v2.12 (v2.11.1 전체 무수정 + 2차 결정론 법칙 6단계 ψ 파이프라인: 훅)
  v2.11.1 → v2.12 (S119 인수인계 §2.0·§2.1 순서 5 훅, MAPSI S118: 결정론 법칙도 처음부터 6단계)
    · v2.11.1 을 모듈로 import 해서 앞 구간 227 줄을 그대로 다시 실행
    · 같은 born_to_global() · psi_pipeline() · bose_ledger() 장부 재사용
  기등록 (S117 번역 v5 §24): 비율 1 F/(−k·x) = 1, U/(σ·k·x²) = 1, 부호 −1 = e^(iπ) (π_EQI 이면 허수 잔류),
    F_p = E_p/L_p = φ², k_p = F_p/L_p = φ^(11/4) = We, ω_p·T_p = 1, U(L_p)/E_p = σ,
    등분배 ⟨x²⟩ = k_B·T°/k_p = ħ_ani, ⟨x²⟩/L_p² = St = 1/We, F_p(E_p/L_p)/F_p(c⁴/G) = We
  6단계
    ① 비율 1 = F/(−k·x) = 1 (결정론, 관측 후 정적분 1). 진동자 상태의 보른 = 준위 확률 합 Σ_k P(k) = 1
       (가우스 적분의 √π 정규화 대신 이산 준위 합으로 검산 — π 자리 문제를 피하고 흑체 BB-1 과 같은 장부)
    ② 같은 seed ψ0
    ③ [설계 배치, 정의] 결정론 법칙 = 같은 파이프라인의 n = 0 자리 (Z = 1, 이론적 기반 §5 정적분 1)
       사이클이 열리면 부호 틀 Z_s = −Z(n), I = ln Z_s (Im = π, v2.7 S 묶음)
       [설계 배치, 정의] 진동자 = 보스 모드 → 흑체 장부 n̄ = C(n) = n·GAP 를 그대로 사용
         ⟨x²⟩(n) = (ħ_iso/(M_p·ω_p))·(n̄ + σ) = ħ_ani·(n̄ + σ),  ⟨E⟩(n) = ħ_iso·ω_p·(n̄ + σ)
    ④ 부호 위상 π 와 π_EQI 잔류는 별도 위상 장부
    ⑤ We = L_p²/⟨x²⟩ 단서 (S117 §30-3) 를 점별 기록. 격자 = 닫힌 꼴 경계의 membrane_split 세분 절차 검산
    ⑥ S117 §24 기등록 전 항목 대조
  설계 배치 두 가지 (결정론 = n = 0 자리, 진동자 = 보스 장부) 는 문서 등록식이 아님 → 근거 '정의(설계 배치)',
  그 위의 기등록 재현은 별도 검산 줄. 등록·Type 승격 없음. 분류: F / R / O / I
실행: python eqi_extended_v2_12_1.py [--full]
  (같은 폴더에 eqi_extended_v2_11_1.py, v2_10, v2_9, v2_7, eqi_maxwell_layers.py v1.5, eqi_unified_engine_v9_7.py)
기준 환경: mpmath 1.4.0 (CLAUDE.md)
"""
import mpmath
from mpmath import mpf, mpc, log, fabs, exp, coth

import eqi_extended_v2_11_1 as P11     # v2.11.1 (→ v2.10 → v2.9 → v2.7). 모듈 수준 출력 없음

mpmath.mp.dps = 400
P10, P9, X, M = P11.P10, P11.P9, P11.X, P11.M
PHI, GAP, IG = X.PHI, X.GAP, X.IG
SIGMA = mpf(1) / 2
N_C, N_WE = X.N_C, X.N_WE
chk, s = X.chk, X.s
bose_ledger, geom_series = P11.bose_ledger, P11.geom_series
PI_EQI_400 = P9.PI_EQI_400
E_EQI = P11.E_EQI

L_P, T_P, M_P, E_P, C_EQI = X.L_P, X.T_P, X.M_P, X.E_P, X.C_EQI
HBAR_ISO, HBAR_ANI = X.HBAR_ISO, X.HBAR_ANI
K_P = X.WE                              # 플랑크 강성 = We = φ^(11/4) (S117 §24)
OMEGA_P = mpmath.sqrt(K_P / M_P)        # = φ^(5/4) = 1/T_p
X_OSC = HBAR_ISO / (M_P * OMEGA_P)      # 진동자 길이² 척도 (ħ/(Mω))
K0 = X.A_S24 * X.NU_P                   # k_B·T° = h·ν_p = φ^(−3/2)
G_EQI = M.G_EQI                         # φ^(11/4) (§4d)


def hooke_ledger(n_re, n_im=0):
    """③ 진동자 장부: 보스 장부 n̄ = n·GAP 위의 ⟨x²⟩, ⟨E⟩, U. 진폭 장부만."""
    b = bose_ledger(n_re, n_im)
    nb = b["nbar"]
    x2 = X_OSC * (nb + SIGMA)
    E = HBAR_ISO * OMEGA_P * (nb + SIGMA)
    U = SIGMA * K_P * x2
    return dict(nbar=nb, x2=x2, E=E, U=U, We_ratio=L_P ** 2 / x2, Z=b["Z"], q=b["q"], p0=b["p0"])


HPTS = [
    ("n=0 결정론 (영점)", mpf(0)),
    ("n=σ/GAP (n̄ = σ)", SIGMA / GAP),
    ("n=1/((e−1)GAP) (T°)", 1 / ((E_EQI - 1) * GAP)),
    ("n=1/GAP 1비트", 1 / GAP),
    ("n=n_c tip", N_C),
    ("n=We 도달", N_WE),
]


def hk_checks():
    print("\n" + "=" * 100)
    print("v2.12 신규 — 2차 결정론 법칙 6단계 ψ 파이프라인 [훅] (비율 1 F/(−kx) = 1 → n = 0 자리 → 보스 진동자 장부)")
    print("=" * 100)
    print("\n── HK. ①②③ 비율 1 → seed → 결정론 n = 0 자리와 진동자 장부")
    X.LAWS["hooke"] = dict(title="훅 법칙 F = −kx", ratio="F/(−k·x) = 1 → Z_s(n) = −Z(n)", X="F/x", X0=K_P, Y="x", Y0=mpf(1),
                           sign=-1, cycle="[설계 배치] 결정론 n = 0 자리에서 사이클이 열림. 부호 −1 = 복원 위상 π")
    st0 = X.state("hooke", 0)
    chk("HK-1", "① n = 0: F/(−k·x) = −Z_s(0) = 1 (결정론 정적분 1)", -st0["Z"].real, mpf(1), "F", "S117 §24 / 이론적 기반 §5",
        basis="정의")
    chk("HK-2", "③ n = 0: Im I = Im ln Z_s = π (복원 위상 반전)", st0["info"].imag, mpmath.pi, "R", "S117 §24 부호 −1 / S-1")
    stt = X.state("hooke", N_C)
    chk("HK-3", "③ tip: |Z_s(n_c)| = Z(n_c) = m_i (부호와 진폭 분리)", fabs(stt["Z"]), X.M_I, "R", "C-6")
    b = bose_ledger(N_C)
    S, Psum, kmean, nt = geom_series(b["q"])
    chk("HK-4", f"① 진동자 보른 Σ_k P(k) = 1 [tip, 급수 {nt}항]", Psum, mpf(1), "R", "BB-1 과 같은 장부", basis="급수항등식")
    chk("HK-5", "진동자 길이² 척도 ħ_iso/(M_p·ω_p) = ħ_ani", X_OSC, HBAR_ANI, "R", "S24 세트·§4d")
    chk("HK-6", "ω_p = √(k_p/M_p) = 1/T_p (ω_p·T_p = 1)", OMEGA_P * T_P, mpf(1), "R", "S117 §24 P")
    h0 = hooke_ledger(0)
    chk("HK-7", "[배치] n = 0 영점: ⟨x²⟩ = σ·ħ_ani", h0["x2"], SIGMA * HBAR_ANI, "R", "n̄ = 0")
    chk("HK-8", "[배치] n = 0 영점: ⟨E⟩ = σ·ħ_iso·ω_p = σ·m_g", h0["E"], SIGMA * X.M_G, "R", "ħ_iso·ω_p = φ^(−3/2) = h·ν_p")
    chk("HK-9", "T° 의 진동자 x: k_B·T°/(ħ_iso·ω_p) = 1 → n = 1/((e−1)GAP) (BBr-3 점)", K0 / (HBAR_ISO * OMEGA_P), mpf(1), "R",
        "S116 §14 x(ν_p, T°) = 1")
    hT = hooke_ledger(1 / ((E_EQI - 1) * GAP))
    chk("HK-10", "[배치] T° 점: ⟨x²⟩ = ħ_ani·(1/(e−1) + σ) = ħ_ani·σ·coth(1/2)", hT["x2"], HBAR_ANI * SIGMA * coth(SIGMA), "R",
        "1/(e−1) + 1/2 = coth(1/2)/2")
    chk("HK-11", "비리얼: U/⟨E⟩ = σ (위치 에너지 = 전체의 절반) [tip]", hooke_ledger(N_C)["U"] / hooke_ledger(N_C)["E"], SIGMA, "R",
        "S116 비리얼 σ")
    ht = hooke_ledger(N_C)
    chk("HK-12", "[배치 귀결] ⟨x²⟩(n)/⟨x²⟩(0) = 1 + n̄/σ = 1 + 2·n·GAP [tip]", ht["x2"] / h0["x2"], 1 + 2 * N_C * GAP, "R", "", basis="정의")
    print("          설계 배치 두 가지: (가) 결정론 법칙 = n = 0 자리 (Z = 1), (나) 진동자 = 보스 모드 (n̄ = n·GAP). 둘 다 문서 등록식 아님")


def hkr_checks():
    print("\n── HKr. ⑥ S117 §24 기등록 대조")
    F_P = E_P / L_P
    chk("HKr-1", "F_p = E_p/L_p = φ² = 1/Λ", F_P, PHI ** 2, "R", "S117 §24 P")
    chk("HKr-2", "k_p = F_p/L_p = φ^(11/4) = We = G", F_P / L_P, X.WE, "R", "S117 §24 P (반복 간극 5번째)")
    chk("HKr-2b", "  k_p = G (§4d)", F_P / L_P, G_EQI, "R", "")
    chk("HKr-3", "U(L_p)/E_p = σ·k_p·L_p²/E_p = σ", SIGMA * K_P * L_P ** 2 / E_P, SIGMA, "R", "S117 §24 P")
    x2_cl = K0 / K_P
    chk("HKr-4", "고전 등분배 ⟨x²⟩ = k_B·T°/k_p = ħ_ani", x2_cl, HBAR_ANI, "R", "S117 §24 P (진성 ħ)")
    chk("HKr-5", "⟨x²⟩_고전/L_p² = St = 1/We", x2_cl / L_P ** 2, 1 / X.WE, "R", "S117 §24 P")
    chk("HKr-6", "F_p(E_p/L_p)/F_p(c⁴/G) = We (두 플랑크 힘 정의 사이 간극)", F_P / (C_EQI ** 4 / G_EQI), X.WE, "R", "S117 §24 I (반복 간극 6번째)")
    hT = hooke_ledger(1 / ((E_EQI - 1) * GAP))
    r = hT["x2"] / x2_cl
    print(f"          [O 관찰] T° 점 양자 ⟨x²⟩ / 고전 등분배 ħ_ani = σ·coth(1/2) = {s(r, 16)}"
          "\n              세 자리 구별: (1) 고정 기준값 ħ_ani = k_B·T°/k_p (S117 §24 등분배)"
          "\n                            (2) 양자 T° 점 = σ·coth(1/2)·ħ_ani (배치 장부, n = 1/((e−1)GAP))"
          "\n                            (3) 배치 장부가 ħ_ani 에 닿는 접점 = n̄ = σ (HKr-7, n = σ/GAP)"
          "\n              세 값은 서로 다른 자리. 극한 관계로 묶지 않으며 1.0820 배 차이의 해석은 하지 않음 (v2.12 의 'n̄ ≫ σ 극한' 문장 철회)")
    hs = hooke_ledger(SIGMA / GAP)
    chk("HKr-7", "[배치 귀결] 고전 등분배 값 ħ_ani 에 닿는 점 = n̄ = σ (n = σ/GAP = 1비트 점의 절반)", hs["x2"], HBAR_ANI, "R", "", basis="정의")


def hkp_checks():
    print("\n── HKP. ④ 위상 장부 (부호 위상 π, π_EQI 잔류 — 진폭 장부와 따로)")
    st = X.state("hooke", 0)
    chk("HKP-1", "부호 위상: 극형 Im I_pol(n = 0) = π", st["info_pol"].imag, mpmath.pi, "R", "v2.1 부호 위상", basis="정의")
    eps = PI_EQI_400 - mpmath.pi
    z = mpmath.expj(PI_EQI_400)
    chk("HKP-2", "π → π_EQI: 1 + e^(iπ_EQI) 허수부 = −sin ε (복원 위상의 허수 잔류)", (1 + z).imag, -mpmath.sin(eps), "R",
        "S117 §24 F / 슈냐")
    print(f"          허수 잔류 = {s((1 + z).imag, 12)} (π_EQI − π = {s(eps, 6)}) — S117 §24 '9.43e-12' 와 같은 자리. 이월 장부로만 기록")
    stp = X.state("hooke", 10, PI_EQI_400 / IG)
    chk("HKP-3", "극형 점 [n = 10 + i·π_EQI/IG]: Im I_pol = π_EQI + π (부호 위상 + 사이클 위상)", stp["info_pol"].imag,
        PI_EQI_400 + mpmath.pi, "R", "S-5 와 같은 틀", basis="정의")
    print("          [구현 범위] 위상은 별도 장부. 위상이 ⟨x²⟩·⟨E⟩ 에 들어가는 방식은 이 판에서 정하지 않음")


def hkl_checks():
    print("\n── HKL. ⑤ We = L_p²/⟨x²⟩ 단서 (S117 §30-3) 점별 기록 + 닫힌 꼴 경계 세분 검산")
    print(f"            {'점':22s} {'n̄':>14s} {'⟨x²⟩':>16s} {'⟨x²⟩/ħ_ani':>14s} {'L_p²/⟨x²⟩':>14s} {'⟨E⟩':>14s} {'U':>14s}")
    for nm, n in HPTS:
        h = hooke_ledger(n)
        print(f"            {nm:22s} {s(h['nbar'], 10):>14s} {s(h['x2'], 12):>16s} {s(h['x2'] / HBAR_ANI, 10):>14s}"
              f" {s(h['We_ratio'], 10):>14s} {s(h['E'], 10):>14s} {s(h['U'], 10):>14s}")
    h0 = hooke_ledger(0)
    chk("HKL-1", "n = 0 영점: L_p²/⟨x²⟩ = 2·We (= We/σ)", h0["We_ratio"], 2 * X.WE, "R", "", basis="정의")
    n1 = (X.WE - SIGMA) / GAP
    print(f"          [O 기록] L_p²/⟨x²⟩ = 1 (요동 길이 = L_p) 되는 점: n̄ + σ = We → n = (We − σ)/GAP = {s(n1, 12)}"
          f" (We 도달 n = (We − 1)/GAP = {s(N_WE, 12)} 와 다른 점). 해석 없음")
    a, b = mpf(0), mpf(34)
    edge, led = M.membrane_split(a, b, (lambda p: p * GAP >= SIGMA), min_width=0)
    w = (led.steps[-1][2] - led.steps[-1][1]) if led.steps else b - a
    nS = SIGMA / GAP
    chk("HKL-2", "[0, 34] n̄ ≥ σ (고전 등분배 도달) 경계: 최종 칸이 σ/GAP 포함", mpf(1 if (edge - w < nS <= edge) else 0), mpf(1), "F",
        "닫힌 꼴 경계 세분 절차", basis="정의")
    sm = led.summary()
    print(f"          단계 {sm['steps']} (μ {sm['kept_mu (길이)']}, Λ {sm['kept_lam (시간)']}), 최종 칸 [{s(edge - w, 12)}, {s(edge, 12)}]"
          "\n          [구현 범위] 경계는 설계 배치의 닫힌 꼴에서 온 알려진 점. 독립 발견 아님, 사이클 n 과 실제 시간 τ 동일시 안 함")


if __name__ == "__main__":
    print("=" * 100)
    print(f"EQI 확장 번역 v2.12.1 (mp.dps = {mpmath.mp.dps}, mpmath {mpmath.__version__})  = v2.11.1 무수정 + 6단계 ψ 파이프라인 [훅] (표기 수정판)")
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
    marks = [len(X.ROWS)]
    print(f"\n요약 (v2.7 구간): 검산 {marks[0]} 줄")
    print("\n[v2.8~2.9 구간 — 볼츠만, 무수정 재실행]")
    for f in (P9.ps_checks, P9.bg_checks, P9.pr_checks, P9.ph_checks, P9.lt_checks, P9.cm_checks, P9.bz_compare):
        f()
    marks.append(len(X.ROWS))
    print(f"\n요약 (v2.8~2.9 구간): 검산 {marks[1] - marks[0]} 줄")
    print("\n[v2.10 구간 — 란다우어, 무수정 재실행]")
    for f in (P10.la_checks, P10.lp_checks, P10.ll_checks, P10.ldpsi_checks):
        f()
    marks.append(len(X.ROWS))
    print(f"\n요약 (v2.10 구간): 검산 {marks[2] - marks[1]} 줄")
    print("\n[v2.11.1 구간 — 흑체, 무수정 재실행]")
    for f in (P11.bb_checks, P11.bb_registered, P11.fd_checks, P11.sb_checks, P11.bl_checks, P11.bb_table):
        f()
    marks.append(len(X.ROWS))
    bad = [t for t, g in X.ROWS if g != "PASS"]
    print(f"\n요약 (v2.11.1 구간): 검산 {marks[3] - marks[2]} 줄 / 앞 구간 누계 {marks[3]} 줄, FAIL {bad if bad else '없음'}")
    hk_checks()
    hkr_checks()
    hkp_checks()
    hkl_checks()
    new = X.ROWS[marks[3]:]
    badn = [t for t, g in new if g != "PASS"]
    print(f"\n요약 (v2.12 신규): 검산 {len(new)} 줄, PASS {len(new) - len(badn)}, FAIL {badn if badn else '없음'}")
    bad = [t for t, g in X.ROWS if g != "PASS"]
    print(f"요약 (전체): 검산 {len(X.ROWS)} 줄, PASS {len(X.ROWS) - len(bad)}, FAIL {bad if bad else '없음'}")
