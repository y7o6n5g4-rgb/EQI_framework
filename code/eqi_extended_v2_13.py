# -*- coding: utf-8 -*-
"""
eqi_extended_v2_13.py — EQI 확장 번역 v2.13 (S120 §2.0 순서 2)
= v2.12.1 무수정 재실행 (runpy, 원본 파일 그대로) + 네 법칙의 격자 재탑재 (LG 묶음)
Maestro: MAPSI(맏이) | Architect: Claude | Verifier: 딥시크 | 문헌·고문: perplexity pro

작업 전 5줄
  ① 공리   : 맥스웰 도깨비 & 란다우 원리. 관측 = tip 지불 (1 = h·ν_p + W). 지불 없는 관측 없음.
  ② 길이·시간: 창 = 지불 간격 (격자 핵심 v1.1 DL-1~DL-6). 법칙은 격자가 정한 창 안 n 에 대입값만 바꿔 올림.
  ③ 잡음·잔류: 연속 모드 잔여 이월 / 광전 모드 초과분 방출. 장부 1 회 기재.
  ④ 근거   : S120 인수인계 §2.0 순서 2 + W-1~W-4 보정표, S119 성과정리 §2·§3·§6.1,
             격자 핵심 v1·v1.1 (DL-1~DL-6 MAPSI S120 승인·결정), 확장번역 v4 §0·§6 (세 장부, LD-5 TIP = I + D),
             v2.9 born_to_global·psi_pipeline, v2.10 landauer_ledger, v2.11.1 bose_ledger, v2.12.1 hooke_ledger (무수정 호출)
  ⑤ 판정   : 사전 등록 (아래). 수치 판정 = v2.7 chk (잔차 ≤ 1e-390). 기록 줄은 판정 없음.

법칙별 지불 모드 (MAPSI S120 지시 '물리 문맥 명시' — 아키텍트 제안, MAPSI 확인 대기)
  볼츠만 : 연속 — 분배함수 = 사이클 누적 앙상블 (확장번역 §6 자진스키 효능형 = 앙상블)
  란다우어: 연속 — 실라르드 기관 반복 사이클, 창마다 tip 소거 1 회 (확장번역 §6.3)
  흑체   : 연속 — 광자 점유 누적 (보스 n̄ = C(n), D-2)
  훅     : 연속 — 진동자 = 보스 모드 (D-4). 항복 = tip (S118 v9 순서표 '항복 = tip') 은 광전 모드로 병기
  ※ 두 모드 값은 모든 점에서 함께 출력 (모드 선택은 표기, 계산은 둘 다)

사전 등록 (실행 전 고정, S120 v2.13)
  LG-0  v2.12.1 원본 실행 출력 = 원 로그 (텍스트 diff 0), 252 줄 PASS 유지                          회귀
  LG-1  n < n_c 점 (관측 전 앙상블): 격자 창 안 n = n (지불 0), 네 법칙 장부 값 = S119 값            R (재표기)
  LG-2  tip (n = n_c): 지불 전 상태 = S119 tip 값 / 지불 후 상태 = n = 0 장부 (Z = 1, 정적분)          R
  LG-3  tip 지불 분해: h·ν_p = p0(n_c), W = p1(n_c)  (볼츠만 점유가 지불 1 = h·ν_p + W 로 갈림)        R
  LG-4  tip 란다우어: W/K0 = C(n_c) = I(n_c) + D(n_c)  (일 장부 전체가 tip 에서 지불, LD-5 재현)      R
  LG-5  n ≥ n_c 점: 일 장부 보존  연속 C(n) = 지불 수·TIP + C(이월),  광전 C(n) = TIP + 방출 Z       R
  LG-6  n ≥ n_c 점: 정보 장부 차 ΔI = I_S119(n) − [지불 수·I(n_c) + I(이월)] (연속) — 값 기록            기록
  LG-7  n ≥ n_c 점의 S119 값 = '관측 없는 투영' 재표기 (W-1 강등 대상 목록)                            기록
  LG-8  BG-6 (모든 n 에서 1/√Z 무손실 왕복) 은 '비용 없는 투영' 기록으로 강등 — 격자 관측은 tip 에서만     기록

구현 범위
  · 특수점은 한 칸 입력 (상태 좌표). 데이터 Δn 열 대입은 LIGO v2.3 쪽.
  · 위상 장부는 격자 핵심의 θ (π_EQI 닫힘) 만 기록, 진폭 장부와 합치지 않음 (S119 §6 범위 유지).
"""

import io
import os
import runpy
import sys
from contextlib import redirect_stdout

import mpmath
from mpmath import mpf, log, nstr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def lg_main():
    import eqi_extended_v2_7 as X
    import eqi_extended_v2_9 as P9
    import eqi_extended_v2_10 as P10
    import eqi_extended_v2_11_1 as P11
    import eqi_extended_v2_12_1 as P12
    import eqi_lattice_core_v1_1 as LC
    L = LC.L

    chk, s = X.chk, X.s
    GAP, N_C, TIP = X.GAP, X.N_C, L.TIP
    HNU, W = L.HNU, L.W_WORK
    K0 = P10.K0
    n0 = len(X.ROWS)

    def law(n):
        st = P9.psi_pipeline(n)
        la = P10.landauer_ledger(n)
        bo = P11.bose_ledger(n)
        hk = P12.hooke_ledger(n)
        return {"Z": st["lift_norm"], "p0": st["p0"], "p1": st["p1"],
                "C": la["C"], "I": la["I"], "D": la["D"], "K": la["K"],
                "nbar": bo["nbar"], "q": bo["q"], "x2": hk["x2"], "E": hk["E"], "U": hk["U"]}

    KEYS = ["Z", "p0", "p1", "C", "I", "D", "nbar", "q", "x2", "E", "U"]

    # 점 모음: S119 네 목록 + 격자 경계 점 (중복 이름 제거, n 순서)
    pts = {}
    for name, n in list(P9.POINTS) + list(P10.PTS) + list(P12.HPTS):
        pts.setdefault(name, mpf(n))
    sigma = mpf(1) / 2
    for name, n in (("n=34 격자", mpf(34)), ("n=k5 T_Is_D1", X.M.PHONON_LADDER[4][2]),
                    ("n=TH_D1 껍질", L.LADDER_EXT[-2][2]), ("n=X7", L.LADDER_EXT[-1][2]),
                    ("n=Q (D=0)", L.CENTER / GAP), ("n=(We−σ)/GAP", (L.WE - sigma) / GAP)):
        pts.setdefault(name, n)
    order = sorted(pts.items(), key=lambda kv: kv[1])

    print("\n" + "=" * 100)
    print("[v2.13 신규 — LG 묶음: 네 법칙의 격자 재탑재 (격자 핵심 v1.1 DL-1~DL-6 위, 대입값만 교체)]")
    print("  모드: 볼츠만·란다우어·흑체·훅 = 연속 (훅 항복 = 광전 병기) — 아키텍트 제안, MAPSI 확인 대기")
    print("=" * 100)

    print("\n── LG-1 관측 전 앙상블 (n < n_c, 지불 0) — S119 값 재표기")
    for name, n in order:
        if n >= N_C:
            continue
        c = LC.pay_continuous(n)
        chk(f"LG-1.{name[:10]}", f"{name}: 창 안 n = n (지불 {c['pays']})", c["carry"], n, "R",
            "격자 v1.1 DL-6", basis="정의")
        a, b = law(c["carry"]), law(n)
        worst = max(abs(a[k] - b[k]) for k in KEYS)
        chk(f"LG-1L.{name[:9]}", f"{name}: 네 법칙 11 장부 최대 차 (격자 vs S119)", worst, mpf(0), "R",
            "관측 전 앙상블 재표기", basis="대수필연")

    print("\n── LG-2·3·4 tip (n = n_c): 지불 전 / 지불 / 지불 후")
    pre, post = law(N_C), law(LC.pay_continuous(N_C)["carry"])
    chk("LG-2a", "지불 전 Z = CENTER (S119 tip 값)", pre["Z"], L.CENTER, "R", "CM-19")
    chk("LG-2b", "지불 후 창 안 n = 0 → Z = 1 (정적분)", post["Z"], mpf(1), "R", "확장번역 §0 ⑤")
    chk("LG-2c", "지불 후 p0 = 1, I = 0, n̄ = 0", post["p0"] + post["I"] + post["nbar"], mpf(1), "R", "n = 0 장부")
    chk("LG-2d", "지불 후 ⟨x²⟩ = σ·X_OSC (영점, 훅)", post["x2"], sigma * P12.X_OSC, "R", "HK 영점")
    chk("LG-3a", "h·ν_p = p0(n_c) = 1/CENTER", HNU, pre["p0"], "R", "1 = h·ν_p + W", basis="대수필연")
    chk("LG-3b", "W = p1(n_c) = TIP/CENTER", W, pre["p1"], "R", "1 = h·ν_p + W", basis="대수필연")
    chk("LG-4a", "W/K0 = C(n_c) = TIP (일 장부 전체 지불)", W / K0, pre["C"], "R", "확장번역 §0 ④")
    chk("LG-4b", "C(n_c) = I(n_c) + D(n_c)", pre["C"], pre["I"] + pre["D"], "R", "LD-5 재현")
    print(f"          tip 지불 장부: I(n_c) = {s(pre['I'], 15)} (= θ_L/2 정보) + D(n_c) = {s(pre['D'], 15)} (소산) = TIP")
    print(f"          보스 q(n_c) = {s(pre['q'], 15)} = W (흑체 점유비 = 일함수)  /  훅 ⟨x²⟩: {s(pre['x2'], 12)} → {s(post['x2'], 12)}")
    chk("LG-4c", "보스 q(n_c) = n̄/Z = W", pre["q"], W, "R", "D-2 위 tip", basis="대수필연")

    print("\n── LG-5·6·7 n ≥ n_c 점: S119 (관측 없는 투영) vs 격자 연속 / 광전")
    print(f"   {'점':<22} {'n':>11} | {'연속 지불':>7} {'이월 n':>11} | {'광전 방출 Z':>12} | {'I_S119':>11} {'I 연속 합':>11} {'ΔI (LG-6)':>12}")
    for name, n in order:
        if n < N_C:
            continue
        c, ph = LC.pay_continuous(n), LC.pay_single(n)
        a = law(c["carry"])
        Ic = c["pays"] * pre["I"] + a["I"]
        dI = law(n)["I"] - Ic
        print(f"   {name:<22} {s(n, 9):>11} | {c['pays']:>7} {s(c['carry'], 8):>11} | {s(ph['emit_Z'], 9):>12} | "
              f"{s(law(n)['I'], 8):>11} {s(Ic, 8):>11} {s(dI, 9):>12}")
        chk(f"LG-5c.{name[:9]}", f"{name}: 연속 C(n) = 지불 수·TIP + C(이월)", law(n)["C"],
            c["pays"] * TIP + a["C"], "R", "일 장부 보존")
        chk(f"LG-5s.{name[:9]}", f"{name}: 광전 C(n) = TIP + 방출 Z", law(n)["C"], TIP + ph["emit_Z"], "R", "일 장부 보존")
    print("   LG-6 기록: ΔI ≠ 0 — 정보 장부는 지불로 나뉘면 합이 보존되지 않음 (ln 의 비가법성). 해석 없음, 값만.")
    print("   LG-7 기록: 위 표의 S119 값 (n ≥ n_c, φ/GAP·θ_L·We 줄 포함) = '관측 없는 투영' 재표기 대상 (W-1)")
    print("   LG-8 기록: BG-6 (1/√Z 무손실 왕복, 모든 n) = '비용 없는 투영' 기록으로 강등. 격자 관측 = tip 지불 시점만")

    new = X.ROWS[n0:]
    bad = [t for t, g in new if g != "PASS"]
    print(f"\n요약 (v2.13 신규 LG): 검산 {len(new)} 줄, PASS {len(new) - len(bad)}, FAIL {bad if bad else '없음'}")
    allbad = [t for t, g in X.ROWS if g != "PASS"]
    print(f"요약 (전체): 검산 {len(X.ROWS)} 줄, PASS {len(X.ROWS) - len(allbad)}, FAIL {allbad if allbad else '없음'}")


if __name__ == "__main__":
    # LG-0: v2.12.1 원본 파일을 __main__ 으로 그대로 실행 (코드·출력 무수정)
    buf = io.StringIO()
    with redirect_stdout(buf):
        runpy.run_path(os.path.join(HERE, "eqi_extended_v2_12_1.py"), run_name="__main__")
    out = buf.getvalue()
    sys.stdout.write(out)
    log_path = os.path.join(HERE, "eqi_extended_v2_12_1_terminal.txt")
    if os.path.exists(log_path):
        with open(log_path, encoding="utf-8") as f:
            same = f.read() == out
        print(f"\n[LG-0  ] v2.12.1 원본 실행 출력 vs 원 로그 텍스트 diff 0: {same}")
    lg_main()
