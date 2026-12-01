# -*- coding: utf-8 -*-
"""
eqi_gwosc_trim_v1.py — GWOSC 긴 txt 에서 32 s 구간을 잘라 32 s 파일과 같은 머리말 형식으로 저장 (S121)
Maestro: MAPSI(맏이) | Architect: Claude | Verifier: Google AI | 문헌·고문: perplexity pro

성격: 자료 준비 전용. 분석 코드 (eqi_ligo_emergence_v2_3_1.py 등) 는 손대지 않는다.
      표본 값은 바꾸지 않는다 (보간·필터·창 함수 없음). 잘라내기와 머리말 쓰기만 한다.

사전 고정 (GW170817 CLN 대조, 기록 문서 §2)
  · 입력: GWOSC O1_O2-Preliminary/GW170817/v2 CLN 2048 s · 4 KHz TXT (시작 GPS 1187007040)
  · 자를 구간: [1187008867, 1187008899) = 글리치 판 32 s 파일과 같은 구간, 131,072 표본
  · 출력 이름: H-H1_GWOSC_CLN_4KHZ_R1-1187008867-32.txt / L-L1_GWOSC_CLN_4KHZ_R1-1187008867-32.txt
  · 머리말: '# starting GPS 1187008867 duration 32' 를 포함 (v2.3 read_gps_start 가 읽는 형식)

실행
  python eqi_gwosc_trim_v1.py <CLN 2048s txt> <출력 txt> [--start 1187008867] [--dur 32] [--compare <글리치 판 32s txt>]
"""

import argparse
import hashlib
import re
import sys

import numpy as np


def read_header(path, nmax=50):
    hdr, gps, dur, fs = [], None, None, None
    with open(path, encoding="utf-8", errors="ignore") as f:
        for _ in range(nmax):
            line = f.readline()
            if not line.startswith("#"):
                break
            hdr.append(line.rstrip("\n"))
            m = re.search(r"GPS\s+([0-9]+(?:\.[0-9]+)?)", line)
            if m and gps is None:
                gps = float(m.group(1))
            m = re.search(r"duration\s+([0-9]+(?:\.[0-9]+)?)", line)
            if m and dur is None:
                dur = float(m.group(1))
            m = re.search(r"([0-9]+)\s+samples per second", line)
            if m and fs is None:
                fs = float(m.group(1))
    return hdr, gps, dur, fs


def load_values(path):
    import pandas as pd
    df = pd.read_csv(path, comment="#", header=None, sep=r"\s+", float_precision="round_trip")
    col = df.iloc[:, 1] if df.shape[1] > 1 else df.iloc[:, 0]
    return np.asarray(col.values, dtype=float)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--start", type=float, default=1187008867.0)
    ap.add_argument("--dur", type=float, default=32.0)
    ap.add_argument("--compare", default=None)
    a = ap.parse_args()

    hdr, g0, dur, fs = read_header(a.src)
    print(f"[T-1] 입력 머리말: 시작 GPS {g0}, 길이 {dur} s, 표본률 {fs} Hz")
    for h in hdr:
        print("      " + h)
    if g0 is None or fs is None:
        sys.exit("머리말에서 시작 GPS 또는 표본률을 찾지 못함 — 중단")
    x = load_values(a.src)
    print(f"[T-2] 입력 표본 수 {len(x)} (기대 {int(round((dur or 0) * fs))}) | NaN {int(np.isnan(x).sum())} | Inf {int(np.isinf(x).sum())}")

    off = a.start - g0
    i0 = int(round(off * fs))
    n = int(round(a.dur * fs))
    if abs(i0 - off * fs) > 1e-6 or i0 < 0 or i0 + n > len(x):
        sys.exit(f"자를 구간이 표본 격자·입력 범위와 맞지 않음 (i0 = {off * fs}) — 중단")
    y = x[i0:i0 + n]
    print(f"[T-3] 자른 구간: 표본 [{i0}, {i0 + n}) = GPS [{a.start:.0f}, {a.start + a.dur:.0f}) | 표본 {len(y)} | NaN {int(np.isnan(y).sum())}")

    tag = "unknown"
    if hdr:
        m = re.search(r"for\s+(\S+)", hdr[0])
        tag = m.group(1) if m else tag
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(f"# Gravitational wave strain for {tag} (trimmed by eqi_gwosc_trim_v1.py from {a.src.split('/')[-1].split(chr(92))[-1]})\n")
        f.write(f"# This file has {int(fs)} samples per second\n")
        f.write(f"# starting GPS {a.start:.0f} duration {a.dur:.0f}\n")
        np.savetxt(f, y, fmt="%.16e")
    back = load_values(a.out)
    same = bool(np.array_equal(back, y))
    print(f"[T-4] 쓴 파일 다시 읽기: 표본 {len(back)} | 원값과 비트 동일 {same}")
    print(f"[T-5] 출력 SHA-256 {sha256(a.out)}")

    if a.compare:
        z = load_values(a.compare)
        hz, gz, _, _ = read_header(a.compare)
        print(f"[T-6] 비교 파일 (글리치 판) 시작 GPS {gz} 표본 {len(z)}")
        if len(z) == len(y) and gz == a.start:
            d = y - z
            rel = np.max(np.abs(d)) / np.max(np.abs(z))
            t = np.arange(len(y)) / fs
            k = int(np.argmax(np.abs(d)))
            print(f"      max|CLN − 글리치판| / max|글리치판| = {rel:.3e} | 최대 차 위치 상대 {t[k]:.4f} s")
            for lo, hi in ((0, 14.0), (14.0, 15.0), (15.0, 32.0)):
                s = (t >= lo) & (t < hi)
                print(f"      구간 [{lo:>5.1f}, {hi:>5.1f}) s: max|차| / max|글리치판| = {np.max(np.abs(d[s])) / np.max(np.abs(z)):.3e}")
        else:
            print("      길이 또는 시작 GPS 가 달라 비교 생략")
    print("[T-7] 표본 값 변경 없음 (잘라내기·머리말만). 분석 코드 무수정.")


if __name__ == "__main__":
    main()
