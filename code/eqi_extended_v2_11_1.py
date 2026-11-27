"""
EQI S119 — 확장 번역 코드 v2.11.1 (표기 수정판, 계산·태그·허용 기준 불변. v2.11 원본·로그 보존)
  v2.11 → v2.11.1 (perplexity v2.11 검토 2건)
    ① π_EQI 표기: "400회 고정점" → "§90a 고정점 (반복 상한 400, 정지 1e−395, 실제 반복 수 출력)"
    ② "응축" 표기: 이 판의 계산 범위 (유한 n, q < 1) 에 맞춰 "q → 1 방향 (n̄ 증가)" 로 정밀화.
       q = 1 (n̄ → ∞) 극한과 보스 응축의 물리 대응은 이 판에서 계산·판정하지 않음
  ── 아래는 v2.11 머리말 (보존) ──
EQI S119 — 확장 번역 코드 v2.11 (v2.10 전체 무수정 + 확률·통계 법칙 6단계 ψ 파이프라인: 흑체 = 보스 통계, 신규)
  v2.10 → v2.11 (S119 인수인계 §2.0 1차 확률·통계 법칙 세 번째, v2.10 원본·로그 보존)
    · v2.10 을 모듈로 import 해서 v2.7 111 줄 + 볼츠만 65 줄 + 란다우어 22 줄을 그대로 다시 실행
    · 볼츠만·란다우어와 같은 born_to_global() · psi_pipeline() 장부 재사용
  기등록 (S116 번역 v4): §14 흑체 비율 1 n̄·(eˣ − 1) = 1, x = ln φ → n̄ = φ, x = 3 ln φ → n̄ = σμ, x(ν_p, T°) = 1,
    슈테판-볼츠만 φ 지수 φ^(−7/4) (CUR05 현행), σ_SB(EQI) = 2π_EQI⁵/15·c^(−7/2) = 17.5776061644526
    §18-E 페르미 = D2, 보스 = D1 (MAPSI S116): 1/n̄_F − 1/n̄_B = 1/σ, n̄_F(x) + n̄_F(−x) = 1, 7/8 = 1 − σ³, 3/4 = 1 − σ²,
    일반형 1 − σ^(s−1) (S118 §7 대수필연 상향)
  6단계
    ① 비율 1 = 보른: 점유수 k = 0, 1, 2, … 의 확률 합 Σ_k P(k) = 1 (무한급수로 검산)
    ② seed ψ0 (볼츠만·란다우어와 같은 대입)
    ③ 보스 분배함수 Z_B = Σ_k q^k = 1/(1 − q) = 1 + n̄,  q = e^(−x)
       [설계 배치, 정의] n̄ = born_to_global 의 열린 몫 C(n) = n·GAP  → Z_B = Z(n) = |Ψ|²
       이 배치에서 q = n·GAP/Z = p1 (볼츠만 들뜬 점유), P(0) = 1 − q = p0, x = ln(Z/(Z − 1))
       배치 자체는 문서 등록식이 아니라 S119 설계 → 근거 '정의(설계 배치)'. 그 위에서 기등록 값 재현을 검산 줄로 분리
    ④ 위상 장부 별도. σ_SB 의 π⁵ 자리는 π_EQI (§90a 고정점, 반복 상한 400 / 실제 반복 수는 출력)
    ⑤ 격자: 알려진 점 (n̄ = φ, n = φ/GAP) 의 membrane_split 세분 절차 검산. 독립 발견 아님, n ≠ τ
    ⑥ §14·§18-E 기등록 대조. 페르미 Z_F = 1 + q (k ∈ {0, 1})
  등록·Type 승격 없음. 분류: F (정의) / R (대수필연) / O (관찰, 보류) / I (해석)
실행: python eqi_extended_v2_11_1.py [--full]
  (같은 폴더에 eqi_extended_v2_10.py, v2_9, v2_7, eqi_maxwell_layers.py v1.5, eqi_unified_engine_v9_7.py)
기준 환경: mpmath 1.4.0 (CLAUDE.md)
"""
import mpmath
from mpmath import mpf, log, fabs, exp

import eqi_extended_v2_10 as P10       # v2.10 (→ v2.9 → v2.7). 모듈 수준 출력 없음

mpmath.mp.dps = 400
P9, X, M = P10.P9, P10.X, P10.M
PHI, GAP, IG = X.PHI, X.GAP, X.IG
MU, LAM = 1 / PHI, PHI ** -2
SIGMA = mpf(1) / 2
N_C = X.N_C
chk, s = X.chk, X.s
born_to_global, psi_pipeline = P9.born_to_global, P9.psi_pipeline
PI_EQI_400 = P9.PI_EQI_400
E_EQI = M.e_eqi()                      # e = Σ exp(−ln k!) (공통 모듈 [J])
SER_TOL = mpf(10) ** -405              # 급수 절단 (dps 400 아래)


def bose_ledger(n_re, n_im=0):
    """③ 설계 배치 n̄ = C(n) 위의 보스 장부. 진폭 장부만 (위상은 별도 필드)."""
    g = born_to_global(n_re, n_im)
    st = psi_pipeline(n_re, n_im)
    Z = st["lift_norm"]
    nbar = g["C"]                                          # [설계 배치] n̄ = n·GAP
    q = nbar / Z                                           # e^(−x)
    x = log(Z / nbar) if nbar != 0 else mpmath.inf
    return dict(Z=Z, nbar=nbar, q=q, x=x, p0=st["p0"], p1=st["p1"], phase=g["phase"])


def geom_series(q):
    """Σ_k q^k, Σ_k (1 − q)·q^k, Σ_k k·(1 − q)·q^k 를 무한급수로 (항 < 1e−405 에서 절단). 항 수 함께 반환."""
    t, k = mpf(1), 0
    s0, s1 = [], []
    while t > SER_TOL:
        s0.append(t)
        s1.append(k * t)
        t *= q
        k += 1
    S = mpmath.fsum(s0)
    return S, (1 - q) * S, (1 - q) * mpmath.fsum(s1), k


def nB(x):
    return 1 / (exp(x) - 1)


def nF(x):
    return 1 / (exp(x) + 1)


def bb_checks():
    print("\n" + "=" * 100)
    print("v2.11 신규 — 확률·통계 법칙 6단계 ψ 파이프라인 [흑체 = 보스 통계] (보른 1 → ψ → Z(n) 장부 위 보스 분배함수)")
    print("=" * 100)
    print("\n── BB. ①②③ 보른 Σ P(k) = 1 → seed → Z_B = 1 + n̄ 를 Z(n) 장부에 배치")
    print("          [설계 배치, 정의] n̄ = C(n) = n·GAP → Z_B = 1/(1 − q) = Z(n), q = e^(−x) = n·GAP/Z")
    b = bose_ledger(N_C)
    S, Psum, kmean, nt = geom_series(b["q"])
    chk("BB-1", f"① 보른 Σ_k P(k) = 1 [tip, 무한급수 {nt}항]", Psum, mpf(1), "R", "기하 분포 정규화", basis="급수항등식")
    chk("BB-2", "③ Σ_k q^k = Z_B = |Ψ|² [tip]", S, b["Z"], "R", "보스 분배함수 = Z(n) 장부", basis="급수항등식")
    chk("BB-3", "⟨k⟩ = Σ k·P(k) = n̄ = C(n_c) = TIP [tip]", kmean, M.TIP, "R", "BG-7", basis="급수항등식")
    b1 = bose_ledger(1 / GAP)
    S1, P1, k1, nt1 = geom_series(b1["q"])
    chk("BB-4", f"1비트 점: n̄ = 1, q = σ, Z_B = 2 [급수 {nt1}항]", S1, mpf(2), "R", "BZ-5·LA", basis="급수항등식")
    chk("BB-5", "배치 귀결: q = e^(−x) = 볼츠만 p1 [tip]", b["q"], b["p1"], "R", "같은 노름 장부", basis="정의")
    chk("BB-6", "배치 귀결: P(0) = 1 − q = 볼츠만 p0 = m_g [tip]", 1 - b["q"], X.M_G, "R", "BZ-3")
    chk("BB-7", "x 장부 = −ln p1, 비율 1 n̄·(eˣ − 1) = 1 [tip]", b["nbar"] * (exp(b["x"]) - 1), mpf(1), "R", "S116 §14 비율 1")
    print(f"          tip: n̄ = TIP = {s(b['nbar'], 14)}, q = {s(b['q'], 14)}, x = {s(b['x'], 14)}")
    print("          급수 항 수는 q 가 클수록 늘어남 (q → 1 은 n̄ 증가 방향. q = 1 극한과 보스 응축의 물리 대응은 이 판 계산 범위 밖). 무한급수 = 근거, 유한 부분합 = 수치 검산")


def bb_registered():
    print("\n── BBr. ⑥ S116 §14 기등록 값이 배치 위에서 재현되는지")
    nA = PHI / GAP                                         # n̄ = φ
    b = bose_ledger(nA)
    chk("BBr-1", "x = ln φ ↔ n = φ/GAP (BZ-8): n̄ = φ", b["nbar"], PHI, "R", "S116 §14 S")
    chk("BBr-1b", "  같은 점 x 장부 = ln φ", b["x"], log(PHI), "R", "Z/(Z−1) = φ²/φ")
    chk("BBr-1c", "  (n̄ + 1)/n̄ = eˣ = 1 + 1/φ (공리 2 자기참조)", (b["nbar"] + 1) / b["nbar"], 1 + 1 / PHI, "R", "S116 §14 S / §118 공리 2")
    chk("BBr-1d", "  Z_B = φ² (BZ-8 Z_aniso 값과 같은 점)", b["Z"], PHI ** 2, "R", "v3.4 1680행 (유도 미완)")
    nS = SIGMA * MU / GAP                                  # n̄ = σμ
    b = bose_ledger(nS)
    chk("BBr-2", "x = 3 ln φ ↔ n = σμ/GAP: x 장부 = θ_L", b["x"], 3 * log(PHI), "R", "S116 §14 R")
    chk("BBr-2b", "  n̄(3 ln φ) = 1/(φ³ − 1) = σμ", nB(3 * log(PHI)), SIGMA * MU, "R", "φ³ − 1 = 2φ")
    ne = 1 / ((E_EQI - 1) * GAP)                           # n̄ = 1/(e − 1)
    b = bose_ledger(ne)
    chk("BBr-3", "x(ν_p, T°) = 1 ↔ n = 1/((e_EQI − 1)·GAP): x 장부 = 1", b["x"], mpf(1), "R", "S116 §14 P (e_EQI)")
    print(f"          세 기등록 점의 사이클 위치: n = φ/GAP = {s(nA, 12)}, σμ/GAP = {s(nS, 12)}, 1/((e−1)GAP) = {s(ne, 12)}")
    print(f"          [기록] 볼츠만 e 계 n_e = (e−1)/GAP = {s((E_EQI - 1) / GAP, 12)} 와 흑체 x = 1 점 n̄ = 1/(e−1) 은 n̄ 가 서로 역수."
          " 해석 없음")


def fd_checks():
    print("\n── FD. 페르미 (D2) / 보스 (D1) — 같은 x 장부, Z_F = 1 + q (k ∈ {0, 1})")
    b = bose_ledger(N_C)
    x = b["x"]
    chk("FD-1", "1/n̄_F − 1/n̄_B = 2 = 1/σ [tip 의 x]", 1 / nF(x) - 1 / nB(x), 1 / SIGMA, "R", "S116 §18-E")
    chk("FD-2", "입자-구멍 n̄_F(x) + n̄_F(−x) = 1 (보른 합) [tip 의 x]", nF(x) + nF(-x), mpf(1), "R", "S116 §18-E")
    chk("FD-3", "페르미 준위 x = 0: n̄_F = σ", nF(mpf(0)), SIGMA, "R", "S116 §18-E")
    chk("FD-4", "n̄_F = q/(1 + q) = q/Z_F [tip, 같은 q 장부]", nF(x), b["q"] / (1 + b["q"]), "R", "", basis="정의")
    xl = log(PHI)
    chk("FD-5a", "x = ln φ: n̄_F = Λ", nF(xl), LAM, "R", "S116 §18-E S")
    chk("FD-5b", "x = ln φ: n̄_B·n̄_F = μ", nB(xl) * nF(xl), MU, "R", "S116 §18-E S")
    chk("FD-5c", "x = ln φ: n̄_B − n̄_F = 2μ", nB(xl) - nF(xl), 2 * MU, "R", "S116 §18-E S")
    chk("FD-6", "x = 3 ln φ: n̄_F = σΛ", nF(3 * log(PHI)), SIGMA * LAM, "R", "S116 §18-E R")
    for s_, tgt, tag in ((3, 1 - SIGMA ** 2, "FD-7a"), (4, 1 - SIGMA ** 3, "FD-7b")):
        chk(tag, f"페르미/보스 적분 비 η({s_})/ζ({s_}) = 1 − σ^{s_ - 1}", mpmath.altzeta(s_) / mpmath.zeta(s_), tgt, "R",
            "S118 §7 사다리 (Γ(s) 약분)")
    print("          s = 3 → 3/4 (수 밀도), s = 4 → 7/8 (에너지 밀도). 적분 ∫x^(s−1)/(eˣ ∓ 1) = Γ(s)·{ζ(s), η(s)} 에서 Γ(s) 약분")


def sb_checks():
    print("\n── SB. ④ 슈테판-볼츠만 (π⁵ 자리 = π_EQI, 위상 장부는 별도)")
    e_kb4 = 4 * (mpf(-9) / 4)                              # k_B = φ^(−9/4) (S24)
    e_h3 = -3 * (mpf(-11) / 4)                             # h = φ^(−11/4) (S24)
    e_c2 = -1 * mpf(1)                                     # c² = φ
    chk("SB-1", "k_B⁴/(h³c²) φ 지수 = −7/4 (CUR05 현행)", e_kb4 + e_h3 + e_c2, mpf(-7) / 4, "R", "S48 기등록, S114 §5① 정정")
    sig = 2 * PI_EQI_400 ** 5 / 15 * PHI ** (mpf(-7) / 4)
    chk("SB-2", "σ_SB(EQI) = 2π_EQI⁵/15·c^(−7/2) vs S116 기록 (15자리)", sig, mpf("17.5776061644526"), "F",
        "S116 §14 (기록 자릿수 대조)", basis="기등록", tol=mpf(10) ** -12)
    r = (PI_EQI_400 ** 5 / mpmath.pi ** 5 - 1)
    eps = PI_EQI_400 - mpmath.pi
    print(f"          π⁵ 잔류 (π_EQI⁵/π⁵ − 1) = {s(r, 8)}  vs 5·ε/π = {s(5 * eps / mpmath.pi, 8)}  (S116 '1.50034e-11 (5배)' 와 같은 값)")
    chk("SB-3", "π⁵ 잔류의 선도 배수 = 5 (r/(ε/π) → 5)", r / (eps / mpmath.pi), mpf(5), "R", "(1+δ)⁵ 선도항",
        basis="급수절단", tol=mpf(10) ** -10)
    print(f"          σ_SB(EQI) = {s(sig, 20)}  (π_EQI = §90a 고정점, 반복 상한 400 중 실제 {P9.PI_ITERS}회 수렴)")
    nA = PHI / GAP
    b = bose_ledger(nA, PI_EQI_400 / IG)
    chk("SB-4", "극형 점: 진폭 장부 Z = φ² 유지 [n = φ/GAP + i·π_EQI/IG]", b["Z"], PHI ** 2, "R", "Z_lin·Z_pol 분리")
    print(f"          같은 점 위상 장부 θ = {s(b['phase'], 16)} — 보스 점유·x 는 진폭 장부에서만. [구현 범위] 위상의 역할은 이 판에서 정하지 않음")


def bl_checks():
    print("\n── BL. ⑤ 격자 (알려진 점 n̄ = φ 의 membrane_split 세분 절차 검산)")
    nA = PHI / GAP
    top = M.PHONON_LADDER[-1][2]                           # 껍질 k=5 위치
    edge, led = M.membrane_split(mpf(0), top, (lambda p: p * GAP >= PHI), min_width=0)
    sm = led.summary()
    w = (led.steps[-1][2] - led.steps[-1][1]) if led.steps else top
    chk("BL-1", f"[0, n_k5 = {s(top, 8)}] n̄ = n·GAP ≥ φ 경계: 최종 칸이 φ/GAP 포함", mpf(1 if (edge - w < nA <= edge) else 0), mpf(1),
        "F", "알려진 경계 세분 절차", basis="정의")
    print(f"          단계 {sm['steps']} (μ {sm['kept_mu (길이)']}, Λ {sm['kept_lam (시간)']}), 최종 칸 [{s(edge - w, 12)}, {s(edge, 12)}],"
          f" 막 소거 장부 {s(sm['erased_nat'], 10)} nat")
    ip, fp = M.int_part(nA)
    print(f"          n = φ/GAP: [n] = {s(ip, 4)} (D1 뼈대), {{n}} = {s(fp, 14)} (D2 세포막). 포논 차수 k = {X.state('boltzmann', nA)['k']}"
          "\n          [구현 범위] 독립 발견 아님, 사이클 n 과 실제 시간 τ 동일시 안 함. 막 소거 장부는 보스 장부와 합산하지 않음")


def bb_table():
    print("\n── 점별 보스·페르미 장부 (같은 Z(n) 장부, 배치 n̄ = n·GAP)")
    print(f"            {'점':22s} {'n̄':>14s} {'q=e^(−x)':>14s} {'x':>14s} {'Z_B':>14s} {'P(0)=p0':>14s} {'n̄_F':>14s}")
    pts = [("n=1 FEYNMAN", mpf(1)), ("n=σμ/GAP (x=3lnφ)", SIGMA * MU / GAP),
           ("n=1/((e−1)GAP) (x=1)", 1 / ((E_EQI - 1) * GAP)), ("n=1/GAP 1비트", 1 / GAP), ("n=n_c tip", N_C),
           ("n=φ/GAP (x=lnφ)", PHI / GAP), ("n=We 도달", X.N_WE)]
    for nm, n in pts:
        b = bose_ledger(n)
        print(f"            {nm:22s} {s(b['nbar'], 10):>14s} {s(b['q'], 10):>14s} {s(b['x'], 10):>14s} {s(b['Z'], 10):>14s}"
              f" {s(1 - b['q'], 10):>14s} {s(nF(b['x']), 10):>14s}")
    print("          n 이 커질수록 x 감소 (q → 1 방향, n̄ 증가. 응축 극한은 이 판 계산 범위 밖). n = 0 은 n̄ = 0, x → ∞ (점유 없음, 보른 접점)")


if __name__ == "__main__":
    print("=" * 100)
    print(f"EQI 확장 번역 v2.11.1 (mp.dps = {mpmath.mp.dps}, mpmath {mpmath.__version__})  = v2.10 무수정 + 6단계 ψ 파이프라인 [흑체] (표기 수정판)")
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
    bad = [t for t, g in X.ROWS if g != "PASS"]
    print(f"\n요약 (v2.7 구간): 검산 {n27} 줄, PASS {n27 - len(bad)}, FAIL {bad if bad else '없음'}")
    print("\n[v2.8~2.9 구간 — 볼츠만, 코드·출력 무수정 재실행]")
    P9.ps_checks()
    P9.bg_checks()
    P9.pr_checks()
    P9.ph_checks()
    P9.lt_checks()
    P9.cm_checks()
    P9.bz_compare()
    n29 = len(X.ROWS)
    bad = [t for t, g in X.ROWS[n27:] if g != "PASS"]
    print(f"\n요약 (v2.8~2.9 구간): 검산 {n29 - n27} 줄, PASS {n29 - n27 - len(bad)}, FAIL {bad if bad else '없음'}")
    print("\n[v2.10 구간 — 란다우어, 코드·출력 무수정 재실행]")
    P10.la_checks()
    P10.lp_checks()
    P10.ll_checks()
    P10.ldpsi_checks()
    n210 = len(X.ROWS)
    bad = [t for t, g in X.ROWS[n29:] if g != "PASS"]
    print(f"\n요약 (v2.10 구간): 검산 {n210 - n29} 줄, PASS {n210 - n29 - len(bad)}, FAIL {bad if bad else '없음'}")
    bb_checks()
    bb_registered()
    fd_checks()
    sb_checks()
    bl_checks()
    bb_table()
    new = X.ROWS[n210:]
    badn = [t for t, g in new if g != "PASS"]
    print(f"\n요약 (v2.11 신규): 검산 {len(new)} 줄, PASS {len(new) - len(badn)}, FAIL {badn if badn else '없음'}")
    bad = [t for t, g in X.ROWS if g != "PASS"]
    print(f"요약 (전체): 검산 {len(X.ROWS)} 줄, PASS {len(X.ROWS) - len(bad)}, FAIL {bad if bad else '없음'}")
