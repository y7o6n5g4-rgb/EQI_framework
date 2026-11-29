# -*- coding: utf-8 -*-
"""
eqi_ligo_emergence_v2_3_1.py — LIGO 출현 v2.3.1 지불 간격 묶음 창 (S121)
Maestro: MAPSI(맏이) | Architect: Claude | Verifier: Google AI | 문헌: perplexity pro

[v2.3 -> v2.3.1] MAPSI S121 결정 1 (최종 승인)
  · v2.3 (eqi_ligo_emergence_v2_3.py) 을 runpy 로 원본 그대로 실행 → v2.3 JSON·터미널 출력 그대로 (병렬 기록 ①, 1 간격 창)
  · 그 JSON 의 지불 창 (L 연속 장부, 창 = 지불 간격) 위에 묶음 창을 얹음 (병렬 기록 ②, m 간격 창)
      묶음 창 = 연속한 지불 간격 m 개, m = T·B_k ≥ [x] = 24 를 처음 만족하는 최소 개수
      묶음 경계 ⊂ 지불 시점 (관측 = tip 지불, 원칙 ②). 지불 장부·칸·껍질·슈냐 장부는 v2.3 그대로 (재계산 없음)
  · 창 통계 (D1 투과, D2 투과, T/2 이동 쌍) 를 묶음 창 단위로 다시 계산 → P6·P7 을 묶음 창으로 다시 기록
  · v2.3 import·실행만, 수정 없음 (공통 모듈 v1.6, 격자 v1.1, v2.2 도 그대로)

작업 전 5줄
  ① 공리   : 맥스웰 도깨비 & 란다우 원리. 관측 = 지불 시점. 묶음은 지불 경계를 옮기지 않고 정수 개를 잇기만 함
  ② 길이·시간: 창 = 지불 간격 m 개 (상전이 단위의 정수배). m 은 데이터가 정함 (고정 길이 없음)
  ③ 잡음·잔류: 끝에 24 에 못 미친 지불 간격 묶음 = 미완 묶음 (장전, 관측 없음) 으로 장부에 기록. 열린 창 이월 그대로
  ④ 근거   : 설계서 v4 §2.2 (측정 가능 칸 규칙 T·B_k ≥ [x]), §3.2 D-1 ([x] = 24 = 3D 뼈대 자유도, 창마다 독립 표본 24),
             S118 v9 1.5·S120 DL-6 (창 = 지불 간격), 인수인계 v4.3 §2.1, v2.3 머리말 SD-1~SD-6 (MAPSI S121 승인),
             GW150914 v1.2.1 ⑧ (T·B 구간별 D2 중앙 ≈ 이동 쌍 D2 중앙: ≤μ 0.9888/0.9950 … ≥24 0.2656/0.2805)
  ⑤ 판정   : 사전 등록 (아래, GW170817 실행 전 고정). 데이터 값 = 기록. 검산 줄 = 구성 동일성 확인

순서 기록 (원칙 V)
  BD-0 이 보정은 GW150914 v2.3 결과 (⑦·⑧) 를 본 뒤 정함 → GW150914 의 v2.3.1 값 = 사후 기록 (병렬 기록).
       첫 블라인드 시험 = GW170817 (이 머리말 고정 후 실행)

설계 배치 (정의(설계 배치))
  BD-1 묶음 방향 = 시간 순 (기록 시작 → 끝, 누적 방향). 첫 지불 창부터 묶음
  BD-2 기저층 B = φ·f_anchor (v2.3 과 같음, 기저층 대역 (0, φ) Hz)
  BD-3 묶음 안 칸 = 첫 지불 창 start_cell ~ 마지막 지불 창 close_cell (P7 근처 칸)

사전 등록 — 검산 (구성 동일성)
  BD-C1 묶음 경계 ⊂ 지불 창 경계 (모든 묶음 s0·s1 가 지불 창 s0·s1)                         R (구성)
  BD-C2 지불 창 연속성: 다음 창 s0 = 앞 창 s1 (빈틈 0)                                       R (구성)
  BD-C3 완성 묶음 T·B ≥ 24, 마지막 지불 간격을 빼면 < 24 (최소성)                           R (구성)
  BD-C4 묶음 안 지불 수 합 + 미완 묶음 지불 수 = 층의 지불 창 지불 수 합 (보존)              R (구성)
  BD-C5 v2.3 출력 대조: --v23-log 를 주면 v2.3 구간 터미널 줄 차이 개수 (저장 경로 줄 제외)  기록

사전 등록 — 예측 (묶음 창, 문장은 v2.3 과 같고 '창' = 묶음 창)
  P6* t_event 포함 묶음 창: k = 7~11 층 D2 투과 / 기저층·k ≤ 4 층 D2 그림자
  P7* t_event 포함 묶음 창의 중력파 대역 층에서 k ≥ 3 껍질 도달 칸이 몰리고 X7 도달 칸은 없다
  (P1~P5·P7′ 는 창 단위가 아니므로 v2.3 값 그대로)
  기록 ⑧* 묶음 창 T·B 구간별 D2 중앙 / T/2 이동 쌍 D2 중앙 (구조 기록)

사용
  python eqi_ligo_emergence_v2_3_1.py H.txt L.txt --event GW170817 --t-event <GPS> [--gps-start <GPS>] [--v23-log <v2.3 로그>]
  → eqi_ligo_emergence_v2_3_<EVENT>.json (v2.3, 병렬 ①) + eqi_ligo_emergence_v2_3_1_<EVENT>.json (묶음, 병렬 ②)
"""

import argparse
import contextlib
import io
import json
import os
import runpy
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import eqi_ligo_emergence_v2_3 as V23   # noqa: E402  (import 만, 수정 없음)

VERSION = "v2.3.1 (지불 간격 묶음 창, S121)"
X_INT = V23.X_INT
MU, LAM = V23.MU, V23.LAM
SHELL_RANK = V23.SHELL_RANK
P6_K = V23.P6_K
ROWS = []


def rec(tag, label, val, grade):
    ROWS.append((tag, grade))
    print(f"[{tag}] {label} | {val} | {grade}")


class Tee(io.TextIOBase):
    def __init__(self, *s):
        self.s = s

    def write(self, x):
        for t in self.s:
            t.write(x)
        return len(x)

    def flush(self):
        for t in self.s:
            t.flush()


def run_v23(argv):
    """v2.3 을 원본 그대로 __main__ 으로 실행. 출력은 화면 + 버퍼."""
    buf = io.StringIO()
    old = sys.argv
    sys.argv = [os.path.join(HERE, "eqi_ligo_emergence_v2_3.py")] + argv
    try:
        with contextlib.redirect_stdout(Tee(sys.stdout, buf)):
            runpy.run_path(sys.argv[0], run_name="__main__")
    finally:
        sys.argv = old
    return buf.getvalue()


def v23_block(text):
    """'사건 GPS' 또는 첫 구분선부터 '저장:' 전까지, 끝 공백 제거·빈 줄 제외."""
    out, on = [], False
    for ln in text.replace("\r", "").splitlines():
        s = " ".join(ln.split())
        if not on and ("사건 GPS" in s or s.startswith("▶ 사전 검산")):
            on = True
        if on:
            if s.startswith("저장:"):
                break
            if s:
                out.append(s)
    return out


def bundle(wins, B):
    """연속 지불 창을 T·B ≥ [x] 가 될 때까지 시간 순으로 묶음 (BD-1)."""
    done, cur, acc = [], [], 0.0
    for w in wins:
        cur.append(w)
        acc += w["len_s"] * B
        if acc >= X_INT:
            done.append((cur, acc))
            cur, acc = [], 0.0
    return done, (cur, acc)


def main():
    ap = argparse.ArgumentParser(description="EQI LIGO 출현 v2.3.1")
    ap.add_argument("h_file")
    ap.add_argument("l_file")
    ap.add_argument("--event", default="EVENT")
    ap.add_argument("--fs", type=float, default=4096.0)
    ap.add_argument("--t-event", type=float, default=None)
    ap.add_argument("--gps-start", type=float, default=None)
    ap.add_argument("--v23-log", default=None, help="v2.3 단독 실행 터미널 로그 (대조용, 선택)")
    a = ap.parse_args()

    # ── 병렬 기록 ①: v2.3 원본 실행 ──
    j23 = f"eqi_ligo_emergence_v2_3_{a.event}.json"
    argv = [a.h_file, a.l_file, "--event", a.event, "--fs", str(a.fs), "--out", j23]
    if a.t_event is not None:
        argv += ["--t-event", repr(a.t_event)]
    if a.gps_start is not None:
        argv += ["--gps-start", repr(a.gps_start)]
    out23 = run_v23(argv)
    with open(j23, encoding="utf-8") as f:
        o = json.load(f)

    print("\n" + "=" * 96)
    print(f" ▶▶ {VERSION} — 병렬 기록 ② (묶음 창). BD-0: GW150914 = 사후 기록, GW170817 = 첫 블라인드")
    print("=" * 96)
    if a.v23_log:
        with open(a.v23_log, encoding="utf-8", errors="ignore") as f:
            ref = v23_block(f.read())
        cur = v23_block(out23)
        nd = sum(1 for x, y in zip(ref, cur) if x != y) + abs(len(ref) - len(cur))
        rec("BD-C5", "v2.3 구간 터미널 줄 대조 (차이 줄 수 / 줄 수 ref·cur)", f"{nd} / {len(ref)}·{len(cur)}", "기록")

    # 같은 입력으로 v2.3 분할 다시 구성 (v2.3 함수 그대로)
    h, l = V23.load_strain(a.h_file), V23.load_strain(a.l_file)
    n = min(len(h), len(l))
    h, l = h[:n], l[:n]
    _, (s, e) = V23.nan_ledger(h, l)
    h, l = h[s:e], l[s:e]
    fs, T = a.fs, len(h) / a.fs
    lad = V23.ladder(fs, T)
    zH, _ = V23.partition(h, fs, lad)
    zL, _ = V23.partition(l, fs, lad)
    half = len(h) // 2
    t_ev = o["t_event_rel_s"]
    Bk = {str(b["k"]): b["B_k"] for b in lad["bins"]}
    Bk["base"] = lad["base"]["f_hi"]

    res, c1, c2, c3, c4 = {}, True, True, True, True
    print(f" {'층':>4} {'지불창':>6} {'묶음':>5} {'m 중앙':>6} {'m 최대':>6} {'미완(창)':>8} | {'사건 묶음 t0':>11} {'t1':>8} {'m':>3} {'T·B':>6} "
          f"{'D1':>7} {'D2':>7} {'상태':>4} | {'쌍 D2':>7} | {'근처칸':>5} {'k≥3 H/L':>8} {'X7':>3}")
    for key, Ly in o["layers"].items():
        wins = Ly["windows"]["list"]
        B = Bk[key]
        for w0, w1 in zip(wins, wins[1:]):
            if w1["s0"] != w0["s1"]:
                c2 = False
        done, (rest, racc) = bundle(wins, B)
        ws = V23.WindowStats(zH[V23_key(key)], zL[V23_key(key)], fs)
        wsp = V23.WindowStats(zH[V23_key(key)], np.roll(zL[V23_key(key)], half), fs)
        bl = []
        bounds = {w["s0"] for w in wins} | {w["s1"] for w in wins}
        for ws_list, acc in done:
            s0, s1 = ws_list[0]["s0"], ws_list[-1]["s1"]
            if s0 not in bounds or s1 not in bounds:
                c1 = False
            if not (acc >= X_INT and acc - ws_list[-1]["len_s"] * B < X_INT):
                c3 = False
            st, sp = ws.stat(s0, s1), wsp.stat(s0, s1)
            t0, t1 = s0 / fs, s1 / fs
            b = {"t0": t0, "t1": t1, "m": len(ws_list), "TB": acc, "pays": sum(w["pays"] for w in ws_list),
                 "start_cell": ws_list[0]["start_cell"], "close_cell": ws_list[-1]["close_cell"],
                 "stat": st, "stat_shift_T2": sp,
                 "kind": V23.kind(st["D1"], st["D2"]) if st else None, "D2_state": V23.classify(st["D2"]) if st else None,
                 "contains_t_event": t_ev is not None and t0 <= t_ev < t1}
            bl.append(b)
        pays_all = sum(w["pays"] for w in wins)
        if sum(b["pays"] for b in bl) + sum(w["pays"] for w in rest) != pays_all:
            c4 = False
        rows = Ly["rows"]
        evb = next((b for b in bl if b["contains_t_event"]), None)
        near = rows[evb["start_cell"]: evb["close_cell"] + 1] if evb else []
        p7 = {ch: {"near_cells": len(near),
                   "k>=3": sum(1 for r in near if SHELL_RANK[r["shunya"][ch]["shell"]] >= SHELL_RANK["k3"]),
                   "X7": sum(1 for r in near if SHELL_RANK[r["shunya"][ch]["shell"]] >= SHELL_RANK["X7"])} for ch in ("H", "L")}
        ms = [b["m"] for b in bl]
        res[key] = {"payment_windows": len(wins), "bundles": len(bl),
                    "m": {"median": float(np.median(ms)) if ms else None, "max": max(ms) if ms else None,
                          "hist": {str(m): ms.count(m) for m in sorted(set(ms))}},
                    "incomplete": {"windows": len(rest), "TB": racc, "state": "장전 (관측 없음)"},
                    "kinds": {k: sum(1 for b in bl if str(b["kind"]) == k) for k in sorted({str(b["kind"]) for b in bl})},
                    "P6*": ({"window": [evb["t0"], evb["t1"]], "m": evb["m"], "TB": evb["TB"],
                             "D1": evb["stat"]["D1"], "D2": evb["stat"]["D2"], "tau_ms": evb["stat"]["tau_ms"],
                             "D2_state": evb["D2_state"], "kind": evb["kind"],
                             "shift_D1": evb["stat_shift_T2"]["D1"], "shift_D2": evb["stat_shift_T2"]["D2"]}
                            if evb else {"window": "미완 묶음 또는 열린 창 (장전, 관측 없음)"}),
                    "P7*": p7, "list": bl}
        m_med = res[key]["m"]["median"]
        if evb:
            print(f" {key:>4} {len(wins):6d} {len(bl):5d} {m_med:6.1f} {res[key]['m']['max']:6d} {len(rest):8d} | "
                  f"{evb['t0']:11.4f} {evb['t1']:8.4f} {evb['m']:3d} {evb['TB']:6.1f} {evb['stat']['D1']:7.4f} {evb['stat']['D2']:7.4f} "
                  f"{evb['D2_state']:>4} | {evb['stat_shift_T2']['D2']:7.4f} | {len(near):5d} {p7['H']['k>=3']:>3}/{p7['L']['k>=3']:<4} "
                  f"{p7['H']['X7'] + p7['L']['X7']:3d}")
        else:
            print(f" {key:>4} {len(wins):6d} {len(bl):5d} {(m_med or 0):6.1f} {(res[key]['m']['max'] or 0):6d} {len(rest):8d} | "
                  f"{'사건 시각 = 미완 묶음/열린 창 (장전, 관측 없음)':>60}")

    print("-" * 96)
    rec("BD-C1", "묶음 경계 ⊂ 지불 창 경계", c1, "R (구성)" if c1 else "불일치")
    rec("BD-C2", "지불 창 연속 (다음 s0 = 앞 s1)", c2, "R (구성)" if c2 else "불일치")
    rec("BD-C3", "완성 묶음 T·B ≥ 24 이고 최소 m", c3, "R (구성)" if c3 else "불일치")
    rec("BD-C4", "지불 수 보존 (묶음 + 미완 = 전체)", c4, "R (구성)" if c4 else "불일치")

    print("-" * 96, "\n ⑧* 묶음 창 T·B 구간별 D2 중앙 / T/2 이동 쌍 D2 중앙 (구조 기록)")
    edges, lab = [24, 32, 48, 72, 1e12], ["24~32", "32~48", "48~72", "≥72"]
    tb = {l_: ([], []) for l_ in lab}
    for r in res.values():
        for b in r["list"]:
            if not b["stat"]:
                continue
            i = next(j for j in range(len(lab)) if edges[j] <= b["TB"] < edges[j + 1])
            tb[lab[i]][0].append(b["stat"]["D2"])
            tb[lab[i]][1].append(b["stat_shift_T2"]["D2"])
    med = lambda x: float(np.median(x)) if x else float("nan")
    for l_ in lab:
        print(f"   T·B {l_:>6} | 묶음 {len(tb[l_][0]):5d} | D2 중앙 {med(tb[l_][0]):.4f} | 쌍 D2 중앙 {med(tb[l_][1]):.4f}")
    print("-" * 96)
    print(" P6* (사건 묶음 창 D2 상태): " + ", ".join(f"{k} {res[k]['P6*'].get('D2_state')}" for k in res))
    bad = [t for t, g in ROWS if g == "불일치"]
    print(f" 집계: 구성 검산 {sum(1 for _, g in ROWS if g.startswith('R'))} / 기록 {sum(1 for _, g in ROWS if g == '기록')} / 불일치 {len(bad)} {bad}")
    print("=" * 96)

    out = {"event": a.event, "version": VERSION, "v23_json": j23, "t_event_rel_s": t_ev, "x_int": X_INT,
           "BD-0": "GW150914 = 사후 기록 (v2.3 ⑦·⑧ 본 뒤 보정), GW170817 = 첫 블라인드",
           "design": ["BD-1 시간 순 묶음", "BD-2 기저층 B = φ", "BD-3 묶음 안 칸 = start_cell~close_cell"],
           "checks": [list(r) for r in ROWS],
           "predictions_registered": {"P6*": "t_event 포함 묶음 창: k = 7~11 D2 투과 / 기저층·k ≤ 4 D2 그림자",
                                      "P7*": "t_event 포함 묶음 창의 중력파 대역 층에서 k ≥ 3 껍질 도달 칸이 몰리고 X7 도달 칸은 없다"},
           "structure_TB": {l_: {"n": len(tb[l_][0]), "D2_median": med(tb[l_][0]), "shift_D2_median": med(tb[l_][1])} for l_ in lab},
           "layers": res}
    path = f"eqi_ligo_emergence_v2_3_1_{a.event}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1, default=lambda x: bool(x) if isinstance(x, np.bool_) else float(x))
    print(f" 저장: {path} (병렬 ②) / {j23} (병렬 ①)")


def V23_key(key):
    return "base" if key == "base" else int(key)


if __name__ == "__main__":
    main()
