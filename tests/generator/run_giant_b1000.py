#!/usr/bin/env python3
"""Giant benchmark sweep with CPU Dynnikov plateau step budget = 1000 (flat).

Re-runs the giant sweep from tests/uva11767-giant.summary.txt with
UVA_DYNNIKOV_STEP_BUDGET=1000 on the CPU solver. CUDA and hybrid binaries
are unchanged; CUDA kernel time comes from UVA_CUDA_STATS=1 (gpu_total).

Each case runs as a single-case invocation, 3 reps, median of 3.
CPU wall = process wall of the CPU binary; CUDA wall = process wall of the
CUDA binary; kernel speedup = CPU wall / CUDA gpu_total.
"""
import json
import os
import re
import statistics
import subprocess
import sys
import time

BASE = "/home/jaherrero/uva11767"
CPU = "/tmp/dyn1000"
CUDA = "/tmp/cuda-dynnikov"
HYB = "/home/jaherrero/uva11767/hyb-cpu"
REPS = 3
NS = [58, 80, 100, 120, 150, 200, 250, 300]


def parse_cases(path):
    with open(path) as f:
        lines = f.read().splitlines()
    cases, i = [], 0
    while i < len(lines):
        r, c = map(int, lines[i].split())
        if r == 0 and c == 0:
            break
        rows = lines[i + 1:i + 1 + r]
        assert len(rows) == r, path
        cases.append("\n".join([lines[i]] + rows + ["0 0"]) + "\n")
        i += 1 + r
    return cases


def parse_expected(path):
    out = []
    with open(path) as f:
        for line in f:
            m = re.match(r"Case \d+: (\w+).*crossings=(\d+)", line)
            if m:
                out.append((m.group(1), int(m.group(2))))
    return out


def run_once(binary, inp, env_extra):
    env = dict(os.environ)
    env.update(env_extra)
    t0 = time.perf_counter()
    p = subprocess.run([binary], input=inp, capture_output=True, text=True,
                       env=env)
    wall = (time.perf_counter() - t0) * 1000.0
    verdict = None
    m = re.search(r"Case 1: (\w+)", p.stdout)
    if m:
        verdict = m.group(1)
    gpu = None
    m = re.search(r"gpu_total=([\d.]+) ms", p.stderr)
    if m:
        gpu = float(m.group(1))
    return wall, verdict, gpu, p.returncode


def main():
    results = {}
    for name in ("knotted", "unknot"):
        cases = parse_cases(os.path.join(BASE, "tests",
                                         "uva11767-giant-%s.in" % name))
        expected = parse_expected(os.path.join(BASE, "tests",
                                               "uva11767-giant-%s.expected" % name))
        assert len(cases) == len(expected) == 8, (name, len(cases))
        rows = []
        for idx, (case_inp, (exp_verdict, crossings)) in enumerate(
                zip(cases, expected), 1):
            cpu_walls, cuda_walls, cuda_gpus, hyb_walls = [], [], [], []
            cpu_v = cuda_v = hyb_v = None
            for _ in range(REPS):
                w, v, _, rc = run_once(
                    CPU, case_inp, {"UVA_DYNNIKOV_STEP_BUDGET": "1000"})
                assert rc == 0, "cpu rc=%d" % rc
                cpu_walls.append(w)
                cpu_v = v
                w, v, g, rc = run_once(CUDA, case_inp, {"UVA_CUDA_STATS": "1"})
                assert rc == 0, "cuda rc=%d" % rc
                assert g is not None, "no gpu_total in cuda stderr"
                cuda_walls.append(w)
                cuda_v = v
                cuda_gpus.append(g)
                w, v, _, rc = run_once(HYB, case_inp, {})
                assert rc == 0, "hyb rc=%d" % rc
                hyb_walls.append(w)
                hyb_v = v
            row = {
                "case": idx,
                "n": NS[idx - 1],
                "crossings": crossings,
                "expected": exp_verdict,
                "cpu_verdict": cpu_v,
                "cuda_verdict": cuda_v,
                "hyb_verdict": hyb_v,
                "cpu_wall_ms": round(statistics.median(cpu_walls), 2),
                "cuda_wall_ms": round(statistics.median(cuda_walls), 2),
                "cuda_gpu_ms": round(statistics.median(cuda_gpus), 2),
                "hyb_wall_ms": round(statistics.median(hyb_walls), 2),
            }
            row["kernel_speedup"] = (round(row["cpu_wall_ms"] / row["cuda_gpu_ms"], 2)
                                     if row["cuda_gpu_ms"] else None)
            rows.append(row)
            print("%s case %d (n=%d, x=%d): exp=%s cpu=%s cuda=%s hyb=%s "
                  "cpu=%.2fms cuda_wall=%.2fms gpu=%.2fms speedup=%sx hyb=%.2fms"
                  % (name, idx, NS[idx - 1], crossings, exp_verdict,
                     cpu_v, cuda_v, hyb_v, row["cpu_wall_ms"],
                     row["cuda_wall_ms"], row["cuda_gpu_ms"],
                     row["kernel_speedup"], row["hyb_wall_ms"]), flush=True)
        results[name] = rows
    with open("/tmp/giant-b1000-results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("WROTE /tmp/giant-b1000-results.json")


main()
