# -*- coding: utf-8 -*-
"""
eqi_ligo_json_analyzer_v1_2_1.py — LIGO 출현 v2.3 JSON 분석기 (S121)
[v1.2 -> v1.2.1] 출력만 추가 (계산·JSON 무변경, v1.2 보존): ⑦ 사건 창 절 — T·B_k, D2·τ, T/2 이동 쌍 D1·D2 (D-3 기록),
                  P4 합병 ↔ 가장 가까운 지불 시각 차, ⑧ 전 창 T·B_k 구간별 D2 중앙값 (창 길이 ↔ D2 구조 기록, 결정 1 자료)
Maestro: MAPSI(맏이) | Architect: Claude | Verifier: Google AI | 문헌: perplexity pro

[v1.1 -> v1.2] v2.3 층 분해 JSON 전용 (v2.2 JSON 은 v1.1 사용)
  ① 층 장부 표 (모든 층 같은 열)   ② 교차표 (주파수 층 × 껍질)   ③ 슈냐 이중 장부 절
  ④ 창 절 (창 = 지불 간격, T·B_k)   ⑤ 사전 등록 예측 값   ⑥ family 절 (JSON 여러 개: 이벤트별 잔류 누적 장부, L-6)
판정 문장 없음 — 값만. family 절의 되먹임 배정 문장은 [I] 로 표기하고 값 [O] 과 분리.

사용
  python eqi_ligo_json_analyzer_v1_2.py a.json                 # 한 이벤트 (internal ↔ external, Unity)
  python eqi_ligo_json_analyzer_v1_2.py a.json b.json ...      # family 절 추가 (external ↔ family, Multiplicity)
"""

import json
import sys

SHELLS = ["장전", "k1", "k2", "k3", "k4", "k5", "TH_D1", "X7"]


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def bar(t):
    print("-" * 110)
    print(f" {t}")
    print("-" * 110)


def f(x, w=8, d=4):
    return f"{'—':>{w}}" if x is None else f"{x:{w}.{d}f}"


def one(o):
    print("=" * 110)
    print(f" {o['event']} | {o['version']} | {o['samples']:,} 표본 @ {o['fs']} Hz | T = {o['T_s']:.3f} s | t_event(rel) = {o['t_event_rel_s']}")
    print(f" 모듈: {o['module']}")
    print("=" * 110)
    bad = [r for r in o["prechecks"] if r[1] not in ("대수필연", "기록")]
    print(f" 사전 검산 {len(o['prechecks'])} 줄, 미달 {len(bad)} {bad}")
    nl = o["nan_ledger"]
    print(f" NaN/Inf 장부: H {nl['nonfinite_H']} / L {nl['nonfinite_L']} → 유지 구간 [{nl['kept_start']}, {nl['kept_end']}) 길이 {nl['kept_len']}")
    for ch in ("H", "L"):
        p = o["partition"][ch]
        print(f" 분할 [{ch}] Unity 오차 {p['unity_err']:.3e}, 직류 m = {p['dc_m']:.4e}, 직류 파워 {p['power_fraction']['dc']:.4g}, "
              f"기저층 파워 {p['power_fraction']['base']:.4g}")
    print(f" 직류 기억 (사건 후 − 전, v2.2 칸 평균): {o['dc_memory(post−pre)']}")

    bar("① 층 장부 표 (C 장부 = 공식 창 경계 L / A 장부 = v2.2 회귀)")
    print(f" {'층':>4} {'칸':>5} {'lnN':>6} {'L지불':>6} {'창':>5} {'이월L':>8} {'A지불':>5} {'H지불':>6} {'S지불':>6} "
          f"{'합병':>5} {'로렌츠':>6} {'오일러H/L':>10} {'flip H/L':>11} {'분할':>5} {'병합':>5} {'X7정지':>6}")
    for k, v in o["layers"].items():
        c, s, lg = v["ledger_C"], v["shunya"], v["lattice_ledger"]
        print(f" {k:>4} {v['cells']:5d} {f(v['ln_N_cells'], 6, 3)} {c['L']['pays']:6d} {v['windows']['count']:5d} {f(c['L']['carry'], 8, 3)} "
              f"{v['ledger_A(v2.2 회귀)']['pays']:5d} {c['H']['pays']:6d} {c['S']['pays']:6d} {v['pred']['P2']['merger']:5d} "
              f"{v['pred']['P2']['lorentz']:6d} {s['H']['euler_points']:>4}/{s['L']['euler_points']:<5} {s['H']['flips']:>5}/{s['L']['flips']:<5} "
              f"{lg['splits']:5d} {lg['merges']:5d} {lg['x7_stops']:6d}")

    bar("§2.4 기울기 부호 묶음 (층) · 계면 · 막 비용")
    for ch in ("H", "L"):
        sl = o["slope_layers"][ch]
        print(f" [{ch}] 층: " + " | ".join(f"{g['sign']} k{g['k'][0]}~k{g['k'][-1]}" for g in sl["layers"]))
        print(f"      계면 칸: {sl['interfaces']}  막 비용 합 {sl['membrane_cost_total']:.6e}")
    print(f" H·L 계면 일치: {o['slope_interfaces_HL_agree']}")

    bar("② 교차표 (주파수 층 × 껍질, 칸 수) — H / L")
    print(f" {'층':>4} | " + " ".join(f"{s:>11}" for s in SHELLS))
    for k, v in o["layers"].items():
        print(f" {k:>4} | " + " ".join(f"{v['shell_counts']['H'][s]:>5}/{v['shell_counts']['L'][s]:<5}" for s in SHELLS))
    print(" 껍질 위 이동 비율 ↔ P_tunnel (L 채널, 칸 k 에서 출발한 이동 중 위로 간 비율)")
    for k, v in o["layers"].items():
        u = v["shell_up_vs_P_tunnel"]["L"]
        print(f" {k:>4} | " + " ".join(f"{kk} {f(u[kk]['ratio'], 5, 3)}({u[kk]['from']})" for kk in ("k1", "k2", "k3", "k4", "k5")))

    bar("③ 슈냐 이중 장부 (페르마 D1 / 파인만 D2) — 층별 끝 상태")
    print(f" {'층':>4} {'Θ_H':>12} {'Θ_L':>12} {'n_im H':>12} {'n_im L':>12} {'잔류 위상 H':>11} {'잔류 위상 L':>11} {'θ_닫힘/π_EQI':>13}")
    for k, v in o["layers"].items():
        s = v["shunya"]
        print(f" {k:>4} {s['H']['Theta_total']:12.3f} {s['L']['Theta_total']:12.3f} {s['H']['n_im_total']:12.1f} {s['L']['n_im_total']:12.1f} "
              f"{s['H']['Theta_carry_phase']:11.5f} {s['L']['Theta_carry_phase']:11.5f} {v['ledger_C']['L']['theta_over_pi_eqi']:13.1f}")

    bar("④ 창 절 (창 = 지불 간격) — 길이·T·B_k·종류")
    print(f" {'층':>4} {'창':>5} {'길이 min':>9} {'중앙':>8} {'max':>8} {'T·B 중앙':>9} {'T·B<24':>7} {'T·B≤μ':>7}  종류")
    for k, v in o["layers"].items():
        w = v["windows"]
        ls, tb = w["len_s"], w["TB_k"]
        print(f" {k:>4} {w['count']:5d} {f(ls['min'], 9, 4)} {f(ls['median'], 8, 4)} {f(ls['max'], 8, 3)} {f(tb['median'], 9, 3)} "
              f"{tb['below_x(24)']:7d} {tb['below_phi_inv(eigenperiod)']:7d}  {w['kinds']}")

    bar("⑤ 사전 등록 예측 — 값")
    for key, txt in o["predictions_registered"].items():
        print(f" {key}: {txt}")
    print(f" {'층':>4} {'P1 H':>7} {'P1 L':>7} {'P3 C_H/C_L':>11} {'P4 L지불':>8} {'P5 L/H':>8} {'P6 D2':>8} {'P6 상태':>7} {'P6 종류':>10} "
          f"{'P7 근처칸':>8} {'k≥3 H/L':>9} {'X7':>4} {'P7′ 사건칸 k3·k5 L':>17} {'비사건 k≤1 L':>12}")
    for k, v in o["layers"].items():
        p = v["pred"]
        p6 = p["P6"] or {}
        ev = p["P7′"]["L"]["event_cells"]
        print(f" {k:>4} {f(p['P1']['H'], 7, 3)} {f(p['P1']['L'], 7, 3)} {f(p['P3']['median_C_H/C_L'], 11, 4)} {p['P4']['pays_L']:8d} "
              f"{p['P5']['L_lead']:>3}/{p['P5']['H_lead']:<4} {f(p6.get('D2'), 8, 4)} {str(p6.get('D2_state')):>7} {str(p6.get('kind')):>10} "
              f"{p['P7']['L']['near_cells']:8d} {p['P7']['H']['k>=3']:>4}/{p['P7']['L']['k>=3']:<4} {p['P7']['H']['X7'] + p['P7']['L']['X7']:4d} "
              f"{ev['k3']:>8}·{ev['k5']:<8} {f(p['P7′']['L']['nonevent_k<=1_fraction'], 12, 3)}")
    print(f" 전 대역 v2.2 회귀: 칸 {o['v22_regression']['cells']}, A 지불 {o['v22_regression']['payments_A']}, "
          f"{o['v22_regression']['prediction_values']['P2_counts']}")


def event_windows(o):
    bar("⑦ 사건 창 절 (t_event 포함 지불 창) — T·B_k · D2 · T/2 이동 쌍 (D-3 기록만)")
    print(f" {'층':>4} {'t0':>8} {'t1':>8} {'칸':>4} {'T·B_k':>7} {'D1':>7} {'D2':>7} {'τ ms':>6} {'τ다중':>5} | {'쌍 D1':>7} {'쌍 D2':>7} | {'P4 합병':>6} {'지불Δt 중앙 s':>13}")
    for k, v in o["layers"].items():
        w = next((x for x in v["windows"]["list"] if x.get("contains_t_event")), None)
        dts = [d for d in v["pred"]["P4"]["nearest_pay_dt"] if d is not None]
        mdt = sorted(dts)[len(dts) // 2] if dts else None
        if w is None or w.get("stat") is None:
            print(f" {k:>4} {'열린 창 (장전, 관측 없음)':>40} | {len(dts):6d} {f(mdt, 13, 4)}")
            continue
        st, sh = w["stat"], w.get("stat_shift_T2") or {}
        print(f" {k:>4} {w['t0']:8.4f} {w['t1']:8.4f} {w['n_cells']:4d} {f(w.get('TB_k'), 7, 3)} {f(st['D1'], 7, 4)} {f(st['D2'], 7, 4)} "
              f"{st['tau_ms']:6.2f} {st['tau_multi']:5d} | {f(sh.get('D1'), 7, 4)} {f(sh.get('D2'), 7, 4)} | {len(dts):6d} {f(mdt, 13, 4)}")


def tb_structure(o):
    bar("⑧ 전 창 T·B_k 구간별 D2 중앙값 / 이동 쌍 D2 중앙값 (창 = 지불 간격의 구조 기록)")
    edges = [0, 0.618, 1, 2, 4, 8, 16, 24, 1e9]
    lab = ["≤μ", "μ~1", "1~2", "2~4", "4~8", "8~16", "16~24", "≥24"]
    rows = {i: ([], []) for i in range(len(lab))}
    for v in o["layers"].values():
        for w in v["windows"]["list"]:
            tb, st, sh = w.get("TB_k"), w.get("stat"), w.get("stat_shift_T2")
            if tb is None or not st:
                continue
            i = next(j for j in range(len(lab)) if edges[j] <= tb < edges[j + 1])
            rows[i][0].append(st["D2"])
            if sh:
                rows[i][1].append(sh["D2"])
    med = lambda a: sorted(a)[len(a) // 2] if a else None
    print(f" {'T·B_k':>7} {'창 수':>6} {'D2 중앙':>8} {'쌍 D2 중앙':>10}")
    for i, l in enumerate(lab):
        print(f" {l:>7} {len(rows[i][0]):6d} {f(med(rows[i][0]), 8, 4)} {f(med(rows[i][1]), 10, 4)}")


def family(objs):
    bar("⑥ family 절 (external ↔ family, Multiplicity / D2) — 이벤트별 잔류 누적 장부 [O]")
    keys = list(objs[0]["family_ledger(이벤트 잔류)"].keys())
    print(f" {'층':>4} | " + " | ".join(f"{o['event']:>30}" for o in objs) + f" | {'누적 이월 L':>12}")
    print(f" {'':>4} | " + " | ".join(f"{'이월L':>9} {'잔류위상L':>9} {'n_im L':>10}" for _ in objs) + " |")
    for k in keys:
        cells, tot = [], 0.0
        for o in objs:
            fl = o["family_ledger(이벤트 잔류)"].get(k)
            if fl is None:
                cells.append(f"{'—':>30}")
                continue
            tot += fl["carry_L"]
            cells.append(f"{fl['carry_L']:9.3f} {fl['Theta_carry_phase_L']:9.4f} {fl['n_im_total_L']:10.1f}")
        print(f" {k:>4} | " + " | ".join(cells) + f" | {tot:12.3f}")
    print(" [I] 되먹임 배정 (family → external) · CMB 누적 해석은 위 값과 분리하여 MAPSI 결정 후 기록 (L-6)")


def main():
    paths = sys.argv[1:]
    if not paths:
        sys.exit(__doc__)
    objs = [load(p) for p in paths]
    for o in objs:
        one(o)
        event_windows(o)
        tb_structure(o)
    if len(objs) > 1:
        family(objs)
    print("=" * 110)


if __name__ == "__main__":
    main()
