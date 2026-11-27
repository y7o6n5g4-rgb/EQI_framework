"""
EQI S119 — 확장 번역 코드 v2.10 (v2.9 전체 무수정 + 확률·통계 법칙 6단계 ψ 파이프라인: 란다우어)
  v2.9 → v2.10 (S119 인수인계 §2.0 1차 확률·통계 법칙 두 번째, v2.9 원본·로그 보존)
    · v2.9 를 모듈로 import 해서 v2.7 111 줄 + v2.8~2.9 볼츠만 65 줄을 그대로 다시 실행 (코드·출력 무수정)
    · 볼츠만과 같은 인터페이스 born_to_global() · psi_pipeline() 재사용
    · 새 묶음 LA (①②③ 보른 → seed → 재정규화 위의 두 장부), LP (④ 위상 장부), LL (⑤ 격자), LDψ (⑥ 기존 LD 대조)
  두 장부 구분 유지 (S118 v2.6 닫힘, perplexity S119 재확인)
    [고정 K0 장부]   열에너지 K0 = kT° = h·ν_p 고정. 비용 K0·C, 정보 하한 K0·I, 여유 K0·D (C·I·D 는 K0 단위 수)
                    C(n) = born_to_global 의 열린 몫 n·TRANSFER = n·GAP,  I = ln|Ψ|²,  D = C − I
    [확장 K(n) 장부] 열에너지 K(n) = K0·|Ψ|² = K0·Z(n), 1비트 하한 K(n)·ln 2
  볼츠만 점유와의 연결 (같은 노름 장부, 수식만 기록):  I = ln|Ψ|² = −ln p0,  1비트 점 n = 1/GAP 에서 p0 = σ → I = ln 2, C = 1
  구현 범위 (성과 기록에 명시, perplexity S119):
    위상 = 별도 장부 (θ_seed, θ_cycle 기록. 진폭 장부와 합치지 않음)
    격자 = 알려진 경계 (1비트 점, tip) 의 membrane_split 세분 절차 검산. 독립 발견 아님, 사이클 n ≠ 실제 시간 τ
  해석 분리: LD-7 대수 극한 (근거) 과 Jun 2014 준정적 외삽의 동일시 (해석 I) 는 계속 별도 줄
  등록·Type 승격 없음. 분류: F (정의) / R (대수필연) / O (관찰, 보류) / I (해석)
실행: python eqi_extended_v2_10.py [--full]
  (같은 폴더에 eqi_extended_v2_9.py, eqi_extended_v2_7.py, eqi_maxwell_layers.py v1.5, eqi_unified_engine_v9_7.py)
기준 환경: mpmath 1.4.0 (CLAUDE.md)
"""
import mpmath
from mpmath import mpf, mpc, log, nstr, fabs

import eqi_extended_v2_9 as P9         # v2.9 (→ v2.7 포함). 모듈 수준 출력 없음

mpmath.mp.dps = 400
X, M = P9.X, P9.M
PHI, GAP, IG = X.PHI, X.GAP, X.IG
LN2 = log(2)
SIGMA = mpf(1) / 2
N_C, N_WE = X.N_C, X.N_WE
K0 = X.A_S24 * X.NU_P                  # kT° = h·ν_p = φ^(−3/2) (S24)
chk, s = X.chk, X.s
born_to_global, psi_pipeline, PSI0 = P9.born_to_global, P9.psi_pipeline, P9.PSI0
PI_EQI_400 = P9.PI_EQI_400


def landauer_ledger(n_re, n_im=0):
    """보른 1 → Z(n) 장부 위에 란다우어 두 장부를 올림. 진폭 장부만 (위상은 별도 필드)."""
    g = born_to_global(n_re, n_im)
    st = psi_pipeline(n_re, n_im)
    Z = st["lift_norm"]                                    # |Ψ|² = 진폭 장부 Z
    C = g["C"]                                             # 열린 몫 = 일 장부
    I = log(Z)                                             # 정보 장부
    return dict(Z=Z, C=C, I=I, D=C - I,                    # [고정 K0] 단위 수
                K=K0 * Z, Ebit=K0 * Z * LN2,               # [확장 K(n)]
                p0=st["p0"], p1=st["p1"], phase=g["phase"], th_seed=st["th_seed"])


PTS = [
    ("n=0 보른 접점", mpf(0)),
    ("n=1 FEYNMAN", mpf(1)),
    ("n=1/GAP 1비트", 1 / GAP),
    ("n=0.95·n_c", mpf("0.95") * N_C),
    ("n=n_c tip", N_C),
    ("n=We 도달", N_WE),
]


def la_checks():
    print("\n" + "=" * 100)
    print("v2.10 신규 — 확률·통계 법칙 6단계 ψ 파이프라인 [란다우어] (보른 1 → ψ → Z(n) 장부 위 두 장부)")
    print("=" * 100)
    print("\n── LA. ①②③ 보른 1 → seed → 재정규화 위의 [고정 K0] / [확장 K(n)] 장부")
    print("          ① 1비트 대칭 기억의 비율 1 = 보른 |ψ|² = 1 / ② seed ψ0 (볼츠만과 같은 대입) / ③ Z(n) = B_loc + C(n)")
    chk("LA-1", "① seed 보른 노름 = 1 (볼츠만 PS-1 과 같은 seed)", fabs(PSI0) ** 2, mpf(1), "F", "이론적 기반 §8", basis="정의")
    g = landauer_ledger(1 / GAP)
    chk("LA-2", "[고정 K0] C(1/GAP) = born_to_global 열린 몫 = 1", g["C"], mpf(1), "R", "BG 장부")
    chk("LA-3", "[고정 K0] I(1/GAP) = ln|Ψ|² = ln 2 (1비트)", g["I"], LN2, "R", "LD 1비트")
    chk("LA-4", "[고정 K0] D(1/GAP) = C − I = 1 − ln 2", g["D"], 1 - LN2, "R", "P-S3")
    chk("LA-5", "볼츠만 연결: I = −ln p0 [1비트, p0 = σ]", g["I"], -log(g["p0"]), "R", "같은 노름 장부", basis="정의")
    gt = landauer_ledger(N_C)
    chk("LA-6", "볼츠만 연결: I = −ln p0 [tip, p0 = m_g]", gt["I"], -log(X.M_G), "R", "BZ-3·C-5b")
    chk("LA-7", "[확장 K(n)] K(n) = K0·|Ψ|² = state landauer K [tip]", gt["K"], K0 * X.state("landauer", N_C)["Z"].real, "R",
        "v2.7 LD 장부")
    chk("LA-8", "[확장 K(n)] 1비트 하한 K(n)·ln 2 = state X [tip]", gt["Ebit"], X.state("landauer", N_C)["X"].real, "R", "v2.7 LD 장부")
    print("          두 장부 나란히 (볼츠만 p0 열은 같은 노름 장부의 관측 몫):")
    print(f"            {'점':16s} {'p0':>14s} {'C':>14s} {'I=−ln p0':>14s} {'D':>14s} | {'K0·C':>12s} {'K0·I':>12s} {'K0·D':>12s} | {'K(n)':>12s} {'K(n)·ln2':>12s}")
    for nm, n in PTS:
        q = landauer_ledger(n)
        print(f"            {nm:16s} {s(q['p0'], 10):>14s} {s(q['C'], 10):>14s} {s(q['I'], 10):>14s} {s(q['D'], 10):>14s} |"
              f" {s(K0 * q['C'], 8):>12s} {s(K0 * q['I'], 8):>12s} {s(K0 * q['D'], 8):>12s} | {s(q['K'], 8):>12s} {s(q['Ebit'], 8):>12s}")
    print("          [고정 K0] 장부와 [확장 K(n)] 장부는 합치지 않음 (S118 v2.6). kT 단위 수와 에너지 혼합 없음 (NOW13)")


def lp_checks():
    print("\n── LP. ④ 위상 장부 (별도 장부: 진폭 장부와 합치지 않음)")
    n_im = PI_EQI_400 / IG
    g = landauer_ledger(1 / GAP, n_im)
    chk("LP-1", "극형 1비트 점: 진폭 |Ψ|² = 2 [n = 1/GAP + i·π_EQI/IG]", g["Z"], mpf(2), "R", "Z_lin·Z_pol 분리")
    chk("LP-2", "극형 1비트 점: 정보 장부 I = ln 2 (진폭 장부 기준)", g["I"], LN2, "R", "")
    chk("LP-3", "같은 점 위상 장부 θ = π_EQI", g["phase"], PI_EQI_400, "R", "", basis="정의")
    print(f"          θ_seed = {s(g['th_seed'], 16)}, θ_cycle = {s(g['phase'], 16)} — 두 위상 모두 기록만. 1비트 하한 K(n)·ln 2 는 진폭 장부에서만 계산")
    print("          [구현 범위] 이 판의 위상은 별도 장부. 위상이 란다우어 비용에 들어가는 방식은 이 판에서 정하지 않음")


def ll_checks():
    print("\n── LL. ⑤ 격자 (알려진 경계의 membrane_split 세분 절차 검산)")
    for tag, nm, thr, target in (("LL-1", "1비트 경계 C(n) = n·GAP ≥ 1", mpf(1), 1 / GAP),
                                 ("LL-2", "tip 경계 C(n) = n·GAP ≥ TIP", M.TIP, N_C)):
        crossed = (lambda p, t=thr: p * GAP >= t)
        edge, led = M.membrane_split(mpf(0), mpf(34), crossed, min_width=0)
        sm = led.summary()
        w = (led.steps[-1][2] - led.steps[-1][1]) if led.steps else mpf(34)
        left = edge - w
        chk(tag, f"[0, 34] {nm}: 최종 칸이 경계를 포함", mpf(1 if (left < target <= edge) else 0), mpf(1), "F",
            "알려진 경계 세분 절차", basis="정의")
        print(f"          단계 {sm['steps']} (μ {sm['kept_mu (길이)']}, Λ {sm['kept_lam (시간)']}), 최종 칸 [{s(left, 12)}, {s(edge, 12)}],"
              f" 막 소거 장부 {s(sm['erased_nat'], 10)} nat = {s(sm['erased_bit'], 10)} bit")
    ip, fp = M.int_part(1 / GAP)
    chk("LL-3", "[1/GAP] + {1/GAP} = 1/GAP (§4b)", ip + fp, 1 / GAP, "F", "§4b", basis="정의")
    print(f"          1비트 점 [n] = {s(ip, 4)} (D1 뼈대), {{n}} = {s(fp, 14)} (D2 세포막)")
    print("          [구현 범위] 막 소거 장부 (lnφ·2lnφ 단위) 는 세분 절차의 기록이며 란다우어 K0 장부와 합산하지 않음."
          "\n              독립 발견 아님, 사이클 n 과 실제 시간 τ 동일시 안 함")


def ldpsi_checks():
    print("\n── LDψ. ⑥ 기존 LD 묶음과 대조 (파이프라인 끝에서 재현되는지)")
    chk("LDψ-1", "kT° = K0 = φ^(−3/2) (LD-1)", K0, PHI ** (mpf(-3) / 2), "R", "S116 §2")
    chk("LDψ-2", "[확장 K(n)] n=0: K(0)·ln 2 = K0·ln 2 (LD-2)", landauer_ledger(0)["Ebit"], K0 * LN2, "R", "S48 §17.3")
    chk("LDψ-3", "[확장 K(n)] tip: K(n_c) = 1 (LD-3)", landauer_ledger(N_C)["K"], mpf(1), "R", "C-1")
    chk("LDψ-4", "[확장 K(n)] 1비트: K·ln 2 = 2·K0·ln 2 (LD-4)", landauer_ledger(1 / GAP)["Ebit"], 2 * K0 * LN2, "R", "")
    gt = landauer_ledger(N_C)
    chk("LDψ-5", "[고정 K0] tip: I + D = C = TIP (LD-5, BG-7)", gt["I"] + gt["D"], M.TIP, "R", "", basis="정의")
    g1 = landauer_ledger(1 / GAP)
    chk("LDψ-6", "[고정 K0] 1비트: C/I = 1/ln 2 (LD-6)", g1["C"] / g1["I"], 1 / LN2, "R", "")
    e = mpf("1e-30")
    ge = landauer_ledger(e)
    chk("LDψ-7", "[고정 K0] η = I/C (n→0) → 1 (LD-7 대수 극한)", ge["I"] / ge["C"], mpf(1), "R", "ln(1+x)/x",
        basis="대수극한", tol=mpf(10) ** -29)
    chk("LDψ-8", "§4d: ħ_ani·ω_p·|Ψ|²(n_c)·ln 2 = K0·ln 2 (LD-8)", X.HBAR_ANI * X.NU_P * gt["Z"] * LN2, K0 * LN2, "R",
        "ani(n_c) = iso(0)")
    ratio = gt["D"] / LN2
    print(f"          [O 기록 유지] tip: D(n_c)/ln 2 = {s(ratio, 12)} vs p0(n_c) = m_g {s(X.M_G, 12)} → {s((ratio - X.M_G) / X.M_G * 100, 6)} %"
          " (v2.7 과 같은 값, 해석 없음)")
    print("          [해석 I 유지] Jun 2014 준정적 외삽 ↔ LD-7·LDψ-7 대수 극한: 근거 아닌 대응, 별도 등록")


if __name__ == "__main__":
    print("=" * 100)
    print(f"EQI 확장 번역 v2.10 (mp.dps = {mpmath.mp.dps}, mpmath {mpmath.__version__})  = v2.9 무수정 + 6단계 ψ 파이프라인 [란다우어]")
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
    print("\n[v2.8~2.9 구간 — 볼츠만, 코드·출력 무수정 재실행]")
    P9.ps_checks()
    P9.bg_checks()
    P9.pr_checks()
    P9.ph_checks()
    P9.lt_checks()
    P9.cm_checks()
    P9.bz_compare()
    n29 = len(X.ROWS)
    bad29 = [t for t, g in X.ROWS[n27:] if g != "PASS"]
    print(f"\n요약 (v2.8~2.9 구간): 검산 {n29 - n27} 줄, PASS {n29 - n27 - len(bad29)}, FAIL {bad29 if bad29 else '없음'}")
    la_checks()
    lp_checks()
    ll_checks()
    ldpsi_checks()
    new = X.ROWS[n29:]
    badn = [t for t, g in new if g != "PASS"]
    print(f"\n요약 (v2.10 신규): 검산 {len(new)} 줄, PASS {len(new) - len(badn)}, FAIL {badn if badn else '없음'}")
    bad = [t for t, g in X.ROWS if g != "PASS"]
    print(f"요약 (전체): 검산 {len(X.ROWS)} 줄, PASS {len(X.ROWS) - len(bad)}, FAIL {bad if bad else '없음'}")
