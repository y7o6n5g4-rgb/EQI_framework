# -*- coding: utf-8 -*-
"""
eqi_lattice_core_v1_1.py — EQI 격자 핵심 v1.1 (S120)
v1 을 import 하여 v1 구간을 무수정 재실행한 뒤, MAPSI S120 결정 사항을 덧붙인다.
Maestro: MAPSI(맏이) | Architect: Claude | Verifier: 딥시크 | 문헌·고문: perplexity pro

[v1 → v1.1] MAPSI S120 결정
  · DL-1~DL-5 설계 배치 승인 (근거 표기: '정의(설계 배치), MAPSI S120 승인')
  · LC-7b 원 기록 유지, LC-7c (τ_k = n_c + o_k − o_(k−1)) 정식 검산 줄
  · θ_L 점 누적 창 수 = CENTER + 1 : 등급 없이 기록 (O)
  · DL-6 두 지불 모드 (MAPSI S120 결정)
      연속/데이터 누적 모드 (while n ≥ n_c) : 넘은 횟수 [n/n_c] 만큼 순차 지불·위상 누적, 잔여 {n/n_c}·n_c 이월
      단일 사건/광전 모드  (if n ≥ n_c)    : 1 회 지불 1 = h·ν_p + W, 초과분 전체 → 방출 장부 (이월 0)
      → v1 DL-3 의 '넘친 몫 1 회 기재' 는 모드별로 장부가 갈림: 연속 = 이월 장부, 광전 = 방출 장부
  · §21 [R] 전방 통과 장부 (62 → 63 → 64 칸, TH_D1 62.58 → X7 63.10), 역산 맞춤 금지

작업 전 5줄
  ① 공리   : 맥스웰 도깨비 & 란다우 원리. 관측 = tip 지불. 지불 없는 관측 없음.
  ② 길이·시간: 창 = 지불 간격. 칸 = 기울기 GAP 1 걸음 (DL-1). 큰 Δn 은 모드 (DL-6) 로 처리.
  ③ 잡음·잔류: 연속 모드 잔여 이월, 광전 모드 초과분 방출. 어느 쪽도 버리지 않고 한 장부에 1 회.
  ④ 근거   : v1 머리말 ④ 전부 + MAPSI S120 결정 (DL 승인, DL-6, 전방 장부 지시)
             LIGO v2.2 지불 루프 (while A ≥ A_CRIT), 확장번역 X-6 (광전 K_max), 엔진 §21·§27 (Q = Bi/GAP), v3.4 §47
  ⑤ 판정   : 사전 등록 (아래, 실행 전 고정). 대수필연 = 기호 관계 + 400자리 절대차 < 1e-390. 기록 = 등급 없음.

사전 등록 (실행 전 고정, S120 v1.1)
  LM-1  연속 모드에 Δn = 1 열을 넣으면 v1 run_windows 와 창 수·닫힘 칸·이월값 전부 같음          R
  LM-2  연속 모드 한 칸 n: 지불 수 = [n/n_c], 이월 = {n/n_c}·n_c, 위상 = [n/n_c]·π_EQI   (특수점 전부)   R
  LM-3  광전 모드: h·ν_p·Z(n) = (h·ν_p + W) + K,  K = h·ν_p·(n − n_c)·GAP  (n ≥ n_c 특수점)            R
  LM-4  두 모드 장부 보존: 연속 (지불 수·n_c + 이월) = n,  광전 (n_c + 방출 사이클) = n                    R
  FW-1  전방 장부 (DL-1 기울기, 0 에서 출발, 연속 모드): 칸 62·63·64 마다
        누적 n, 누적 지불 수, 창 번호, 창 안 n, 창 안 Z, 남은 D 좌표 D(N) = CENTER − N·GAP,
        D(N) < GAP 여부, 그 칸에서 가로지른 껍질 (TH_D1·X7) 과 껍질 위 잔류 {N − n_껍질} (사이클·Z 단위)   기록
  FW-2  칸 62 → 64 사이 지불 횟수                                                                       기록
  FW-3  TH_D1 껍질 점의 창 상태: 연속 모드 (지불 수, 창 안 n = (1 − TH_D1)/GAP, 장전 여부) /
        광전 모드 (방출 Z = 1 − TH_D1)                                                                   R
  FW-4  X7 점의 같은 창 상태                                                                             R
  FW-5  D(N) 부호 전환 점 n = CENTER/GAP 의 위치 (어느 칸) 와 그 점의 연속 모드 창 안 n                     기록 / R
  FW-6  §21 [R] 을 FW-3 창 상태에 놓기: 창 안 n = (1 − 양성자·Ro/We)/GAP,
        광전 방출 Z = 1 − 양성자·Ro/We                                                                 R (대입)

구현 범위
  · 전방 장부는 DL-1 단위 기울기 1 경로. 데이터·법칙별 Δn 열은 순서 2 이후.
  · §21 [R] 은 창 상태에 '놓는' 것까지 (FW-6). [R] 이 창 장부에서 새로 나온다는 주장 아님.
"""

import os
import sys

import mpmath
from mpmath import mp, mpf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eqi_lattice_core_v1 as L  # noqa: E402
import eqi_maxwell_layers as M   # noqa: E402

mp.dps = 400
show, alg, rec, split = L.show, L.alg, L.rec, L.split
PHI, GAP, CENTER, TIP, N_C, HNU = L.PHI, L.GAP, L.CENTER, L.TIP, L.N_C, L.HNU
ROWS = L.ROWS


# ── DL-6 두 지불 모드 ─────────────────────────────────────────────────
def pay_continuous(n_in, n0=mpf(0), theta0=mpf(0)):
    """연속/데이터 누적 모드: while n ≥ n_c → 순차 지불, 잔여 이월."""
    n, theta, pays = mpf(n0) + mpf(n_in), mpf(theta0), 0
    while n >= N_C:
        n -= N_C
        theta += M.PI_EQI
        pays += 1
    return {"pays": pays, "carry": n, "theta": theta, "emit_cycles": mpf(0)}


def pay_single(n_in):
    """단일 사건/광전 모드: if n ≥ n_c → 1 회 지불, 초과분 전체 방출, 이월 0."""
    n = mpf(n_in)
    if n >= N_C:
        o = n - N_C
        return {"pays": 1, "carry": mpf(0), "theta": M.PI_EQI, "emit_cycles": o,
                "emit_Z": o * GAP, "emit_E": HNU * o * GAP}
    return {"pays": 0, "carry": n, "theta": mpf(0), "emit_cycles": mpf(0), "emit_Z": mpf(0), "emit_E": mpf(0)}


def run_stream_continuous(steps):
    """Δn 열을 칸마다 연속 모드로 처리 (v1 run_windows 와 비교용)."""
    n, theta, cells, closes = mpf(0), mpf(0), 0, []
    for dn in steps:
        cells += 1
        r = pay_continuous(dn, n, theta)
        n, theta = r["carry"], r["theta"]
        for _ in range(r["pays"]):
            closes.append((cells, r["carry"]))
    return closes, n, theta


def main():
    # ── v1 구간 무수정 재실행 ──
    L.main()

    print("\n" + "=" * 96)
    print(" ▶▶ v1.1 추가 구간 (MAPSI S120 결정 반영)")
    print("=" * 96)
    print(" [승인 표기] DL-1~DL-5 = 정의(설계 배치), MAPSI S120 승인. LC-7c = 정식 검산 줄 (LC-7b 원 기록 유지).")
    thl = (PHI ** 3 - 1) / GAP
    print(f" [O 기록] θ_L 점 누적 창 수 (φ³−1)/GAP ÷ n_c = {show(thl / N_C, 25)}  /  CENTER + 1 = {show(CENTER + 1, 25)}"
          f"  / 절대차 {mpmath.nstr(abs(thl / N_C - (CENTER + 1)), 3)}  (등급 없음)")
    ROWS.append(("O-θL", "기록"))

    # ── LM-1 ──
    print("-" * 96, "\n ▶ LM-1 연속 모드 = v1 창 장부 (Δn = 1)")
    wins_v1, _ = L.run_windows([mpf(1)] * 1400)
    closes, _, _ = run_stream_continuous([mpf(1)] * 1400)
    same = len(closes) == len(wins_v1) and all(
        c[0] == w["close_cell"] and abs(c[1] - w["overflow"]) < mpf(10) ** -390 for c, w in zip(closes, wins_v1))
    ROWS.append(("LM-1", "대수필연" if same else "불일치"))
    print(f"[LM-1] 창 수 {len(closes)} = {len(wins_v1)}, 닫힘 칸·이월 전부 일치: {same} | 코드 동일성 | DL-6")

    # ── LM-2~4 특수점 ──
    print("-" * 96, "\n ▶ LM-2~4 두 모드 장부 (특수점, 한 칸 입력)")
    sigma = mpf(1) / 2
    pts = [("n_c (tip)", N_C), ("k5 T_Is_D1", M.PHONON_LADDER[4][2]),
           ("TH_D1 껍질", L.LADDER_EXT[-2][2]), ("X7", L.LADDER_EXT[-1][2]),
           ("Q = CENTER/GAP", CENTER / GAP), ("We 도달", (L.WE - 1) / GAP),
           ("θ_L 점", thl), ("(We−σ)/GAP", (L.WE - sigma) / GAP)]
    print(f"   {'점':<16} {'n':>12} | {'연속: 지불':>9} {'이월':>12} {'θ/π':>14} | {'광전: 방출 사이클':>16} {'방출 Z':>12} {'방출 E':>12}")
    for name, n in pts:
        c = pay_continuous(n)
        s = pay_single(n)
        ip, fp = split(n / N_C)
        print(f"   {name:<16} {show(n, 10):>12} | {c['pays']:>9} {show(c['carry'], 8):>12} {show(c['theta'] / mpmath.pi, 12):>14} | "
              f"{show(s['emit_cycles'], 10):>16} {show(s['emit_Z'], 8):>12} {show(s['emit_E'], 8):>12}")
        ok_p = (mpf(c["pays"]) == ip)
        ROWS.append((f"LM-2p.{name}", "대수필연" if ok_p else "불일치"))
        alg(f"LM-2c.{name}", "연속 이월 = {n/n_c}·n_c", c["carry"], fp * N_C, "DL-6 연속")
        alg(f"LM-2θ.{name}", "연속 위상 = [n/n_c]·π_EQI", c["theta"], ip * M.PI_EQI, "DL-6 연속")
        alg(f"LM-3.{name}", "광전 h·ν_p·Z(n) = (h·ν_p + W) + K", HNU * (1 + n * GAP),
            (HNU + L.W_WORK) + s["emit_E"], "확장번역 X-6, DL-6 광전")
        alg(f"LM-4c.{name}", "연속 보존 지불 수·n_c + 이월 = n", c["pays"] * N_C + c["carry"], n, "DL-6")
        alg(f"LM-4s.{name}", "광전 보존 n_c + 방출 사이클 = n", N_C + s["emit_cycles"], n, "DL-6")

    # ── FW 전방 통과 장부 ──
    print("-" * 96, "\n ▶ FW-1·2 전방 통과 장부 (DL-1 기울기, 0 에서 출발, 연속 모드) — 칸 60~66")
    n_th, n_x7, n_q = L.LADDER_EXT[-2][2], L.LADDER_EXT[-1][2], CENTER / GAP
    marks = {"TH_D1": n_th, "X7": n_x7, "Q(D=0)": n_q}
    print(f"   {'칸':>3} {'누적 n':>6} {'지불':>4} {'창':>3} {'창 안 n':>12} {'창 안 Z':>12} {'D(N)=CENTER−N·GAP':>20} {'D<GAP':>6}  가로지른 껍질 (껍질 위 잔류 사이클 / ×GAP)")
    n_loc, pays, theta = mpf(0), 0, mpf(0)
    pays_at = {}
    for N in range(1, 67):
        r = pay_continuous(1, n_loc, theta)
        n_loc, theta = r["carry"], r["theta"]
        pays += r["pays"]
        pays_at[N] = pays
        if N >= 60:
            D = CENTER - N * GAP
            crossed = [f"{k} ({show(N - v, 8)} / {show((N - v) * GAP, 8)})" for k, v in marks.items() if N - 1 < v <= N]
            print(f"   {N:>3} {N:>6} {pays:>4} {pays + 1:>3} {show(n_loc, 9):>12} {show(1 + n_loc * GAP, 9):>12} "
                  f"{show(D, 10):>20} {str(D < GAP):>6}  {', '.join(crossed) if crossed else '-'}")
    ROWS.append(("FW-1", "기록"))
    rec("FW-2", "칸 62 → 64 사이 지불 횟수 (연속 모드)", pays_at[64] - pays_at[62],
        f"창 2 닫힘 칸 = 66 (v1 표)")
    print(f"        D(63) = {show(CENTER - 63 * GAP, 12)} : X7 좌표 φ^(−7.5) = {show(L.X7_D, 12)} 와 GAP = {show(GAP, 12)} 사이에 놓임 "
          f"(X7 < D(63) < GAP: {L.X7_D < CENTER - 63 * GAP < GAP})")
    ROWS.append(("FW-1b", "기록"))

    print("-" * 96, "\n ▶ FW-3·4·5 껍질 점의 창 상태 (두 모드)")
    for tag, name, n, Dk in (("FW-3", "TH_D1", n_th, L.TH_D1), ("FW-4", "X7", n_x7, L.X7_D)):
        c, s = pay_continuous(n), pay_single(n)
        alg(f"{tag}a", f"{name} 연속: 창 안 n = (1 − D)/GAP", c["carry"], (1 - Dk) / GAP, "DL-6, CENTER − TIP = 1")
        alg(f"{tag}b", f"{name} 광전: 방출 Z = 1 − D", s["emit_Z"], 1 - Dk, "DL-6, X-6")
        rec(f"{tag}c", f"{name} 연속: 지불 수 / 창 안 n < n_c (장전, 관측 없음)",
            f"{c['pays']} / {c['carry'] < N_C} (창 안 n = {show(c['carry'], 12)})", "기록")
    c = pay_continuous(n_q)
    rec("FW-5a", "D = 0 점 n = CENTER/GAP 위치 (칸)", f"n = {show(n_q, 15)} → 칸 {show(split(n_q)[0] + 1, 3)}",
        "엔진 §27 Q = Bi/GAP 와 같은 값")
    alg("FW-5b", "D = 0 점 연속 창 안 n = 1/GAP (1비트 점)", c["carry"], 1 / GAP, "CENTER − TIP = 1")
    from eqi_unified_engine_v9_7 import EQIConstants
    alg("FW-5c", "D = 0 점 n = CENTER/GAP = 엔진 §27 Q_val (= Bi/GAP)", n_q, EQIConstants().Q_val, "엔진 §27 S65")

    print("-" * 96, "\n ▶ FW-6 §21 [R] 을 TH_D1 창 상태에 놓기 (대입)")
    r_D = L.PROTON * L.RO / L.WE
    c, s = pay_continuous(n_th), pay_single(n_th)
    alg("FW-6a", "연속: 창 2 안 n = (1 − 양성자·Ro/We)/GAP", c["carry"], (1 - r_D) / GAP, "§21 [R] 대입")
    alg("FW-6b", "광전: 방출 Z = 1 − 양성자·Ro/We", s["emit_Z"], 1 - r_D, "§21 [R] 대입")
    alg("FW-6c", "연속: 창 2 안 Z = 2 − 양성자·Ro/We", 1 + c["carry"] * GAP, 2 - r_D, "§21 [R] 대입")
    print("        읽기 범위: [R] 은 TH_D1 껍질 점이 '창 2 장전 중 (지불 1 회 후, 관측 없음)' 에 놓인다는 위치 기록. 새 유도 아님.")

    print("=" * 96)
    bad = [t for t, g in ROWS if g not in ("대수필연", "기록")]
    print(f" v1 + v1.1 집계: 대수필연 {sum(1 for _, g in ROWS if g == '대수필연')} / 기록 {sum(1 for _, g in ROWS if g == '기록')}"
          f" / 미달 {len(bad)} {bad}  (LC-7b = v1 사전 등록 식 오기, 원 기록 유지)")
    print("=" * 96)


if __name__ == "__main__":
    main()
