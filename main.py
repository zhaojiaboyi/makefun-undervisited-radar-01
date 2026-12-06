#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Ensemble of logistic regression + ridge regression on log(outcome) +
gradient-boosted trees, fitted on the 12 public practice snapshots.
Features are spike-robust growth estimates (median day-over-day log
ratio, early-window log-linear slope), level, staying-power proxies
(favorites ratio, session length), and week drift estimated from
established games. List length is chosen to maximize expected score
under the competition's discounted-gain formula; weeks whose drift
indicates no breakouts get an empty list.

Standard library only. Deterministic. Never crashes: any failure on a
case yields an empty ranked list for that case.
"""

import json
import math
import os
import statistics
import sys

W = [1.0 / math.log2(i + 2) for i in range(10)]
DRIFT_GATE = -0.017
TARGET = 100000


def linfit(pts):
    """Least-squares fit of log-visits vs day index. Returns (a, b)."""
    if len(pts) < 2:
        return (pts[0][1] if pts else 0.0), 0.0
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den > 0 else 0.0
    return my - b * mx, b


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def game_feats(g, drift):
    dv = g.get("daily_visits") or []
    dv = [float(v) for v in dv]
    n = len(dv)
    visits = float(g.get("visits") or 0)
    pts = [(i, math.log(v + 1)) for i, v in enumerate(dv) if v > 0]
    nz = len(pts)
    a, b = linfit(pts)
    early = [p for p in pts if p[0] <= 9]
    a_e, b_e = linfit(early) if len(early) >= 2 else (a, b)
    ratios = [
        math.log(dv[i] / dv[i - 1])
        for i in range(1, n)
        if dv[i] > 0 and dv[i - 1] > 0
    ]
    k = len(ratios)
    mr_raw = statistics.median(ratios) if ratios else 0.0
    mr = clamp(mr_raw * k / (k + 2.0), -0.2, 0.35)
    if k >= 4:
        sr = sorted(ratios)
        tr = sr[1:-1]
        tmr_raw = sum(tr) / len(tr)
    elif k:
        tmr_raw = sum(ratios) / k
    else:
        tmr_raw = 0.0
    tmr = clamp(tmr_raw * k / (k + 2.0), -0.2, 0.35)
    b_shrunk = clamp(b * nz / (nz + 2.0), -0.2, 0.35)
    se = clamp(b_e * len(early) / (len(early) + 2.0) if early else 0.0, -0.2, 0.35)
    cons = sum(1 for r in ratios if r > 0.02) / k if k else 0.0
    nzvals = [v for v in dv if v > 0]
    med3 = statistics.median(nzvals[-3:]) if nzvals else 0.0
    med_all = statistics.median(nzvals) if nzvals else 0.0
    last3 = sum(dv[-3:]) / 3 if n >= 3 else 0.0
    pre = sum(dv[-7:-3]) / 4 if n >= 7 else med_all
    mom = (last3 + 1) / (pre + 1) if pre > 0 else 1.0
    spike_ratio = (max(dv) + 1) / (med_all + 1) if dv else 0.0
    fav_abs = float(g.get("favorites") or 0)
    fav = fav_abs / visits if visits > 0 else 0.0
    sess = float(g.get("avg_session_min") or 0)
    lvl_e = math.exp(a_e + b_e * (n - 1)) - 1 if nz >= 2 else med3
    lvl_all = math.exp(a + b * (n - 1)) - 1 if nz >= 2 else med3
    recent_share = sum(dv) / visits if visits > 0 else 0.0
    last5 = [p for p in pts if p[0] >= n - 5]
    _, b_last5 = linfit(last5) if len(last5) >= 2 else (0.0, 0.0)
    accel = b_last5 - b_e
    lastday = dv[-1] if dv else 0.0
    fade = (lastday + 1) / (med3 + 1) if med3 > 0 else 1.0
    return dict(
        mr=mr, tmr=tmr, b=b_shrunk, se=se, cons=cons, med3=med3,
        lvl_e=lvl_e, lvl_all=lvl_all, mom=mom, spike_ratio=spike_ratio,
        fav=fav, sess=sess, dsr=float(g.get("days_since_release") or 0),
        nz=nz, visits=visits, lastday=lastday, drift=drift,
        recent_share=recent_share, accel=accel, fade=fade, fav_abs=fav_abs,
    )


def proj_decay(visits, lvl, g0, tau):
    tot = visits
    cum = 0.0
    for t in range(1, 31):
        cum += g0 * math.exp(-t / tau) if tau > 0 else g0
        tot += lvl * math.exp(cum)
    return tot


def vec(r):
    stay = r["fav"] * 10 + r["sess"] / 10
    launch = 1.0 if r["nz"] <= 4 else 0.0
    damp = 1.0 / (1.0 + math.exp(-(stay - 1.6)))
    g_eff = r["mr"] * (0.3 + 0.7 * damp) + r["drift"]
    lvl = max(r["med3"], 1.0)
    proj = r["visits"] + sum(
        lvl * math.exp(clamp(g_eff, -0.05, 0.3) * t) for t in range(1, 31)
    )
    tau = 4 + 26 * damp
    proj_d = proj_decay(
        r["visits"], lvl, clamp(r["b"], -0.05, 0.3) + r["drift"], tau
    )
    return [
        r["mr"] * 10, r["tmr"] * 10, r["b"] * 10, r["se"] * 10, r["cons"],
        math.log(r["med3"] + 1), math.log(r["lvl_e"] + 1),
        math.log(r["lvl_all"] + 1),
        min(r["mom"], 6.0), math.log(r["spike_ratio"] + 1),
        r["fav"] * 10, r["sess"] / 10,
        r["mr"] * 10 * stay / 2, r["se"] * 10 * stay / 2,
        r["b"] * 10 * stay / 2,
        math.log(r["visits"] + 1), r["drift"] * 30,
        r["mr"] * 10 * r["drift"] * 30 / 3,
        min(r["dsr"], 90.0) / 30, r["nz"] / 14, math.log(r["lastday"] + 1),
        launch, launch * r["fav"] * 10, launch * r["sess"] / 10,
        launch * math.log(r["med3"] + 1),
        launch * stay, r["recent_share"], r["accel"] * 5,
        math.log(r["fade"] + 0.1),
        math.log(r["fav_abs"] + 1), math.log(proj / TARGET + 1e-9),
        math.log(proj_d / TARGET + 1e-9),
        stay, stay * stay / 4,
    ]


def week_drift(games):
    ss = []
    for g in games:
        if float(g.get("visits") or 0) >= 25000:
            dv = [float(v) for v in (g.get("daily_visits") or [])]
            pts = [(i, math.log(v + 1)) for i, v in enumerate(dv) if v > 0]
            ss.append(linfit(pts)[1])
    return statistics.median(ss) if ss else 0.0


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def phi(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def lin_prob(params, v, kind):
    w = params["w"]
    mu = params["mu"]
    sd = params["sd"]
    z = sum(wi * (vi - mi) / si for wi, vi, mi, si in zip(w, v, mu, sd))
    if kind == "logistic":
        return sigmoid(z + params["b"])
    ml = z + params["ym"]
    return 1.0 - phi((math.log(TARGET) - ml) / params["rsd"])


def tree_eval(node, v):
    while len(node) > 1:
        node = node[2] if v[node[0]] <= node[1] else node[3]
    return node[0]


def gbm_prob(params, v):
    f = params["base"]
    lr = params["lr"]
    for tree in params["trees"]:
        f += lr * tree_eval(tree, v)
    return sigmoid(f)


def rank_norm(pairs):
    """pairs: list of (id, prob). Returns dict id -> normalized rank (0=best)."""
    ordered = sorted(pairs, key=lambda x: (-x[1], x[0]))
    n = len(ordered)
    return {gid: i / max(n - 1, 1) for i, (gid, _) in enumerate(ordered)}


def choose_picks(ranked, drift):
    """ranked: list of (id, prob) best-first. Returns chosen ids."""
    if drift < DRIFT_GATE or not ranked:
        return []
    ps = [p for _, p in ranked]
    t_est = max(1, min(10, round(sum(ps))))
    p_empty = 1.0
    for p in ps:
        p_empty *= 1.0 - p
    best_k, best_e = 0, p_empty
    gain = 0.0
    for k in range(1, 11):
        if k > len(ps):
            break
        gain += ps[k - 1] * W[k - 1]
        denom = sum(W[: max(k, t_est)])
        e = gain / denom
        if e > best_e:
            best_e, best_k = e, k
    return [gid for gid, _ in ranked[:best_k]]


def solve_case(data, model):
    games = data.get("games") or []
    drift = week_drift(games)
    eligible = []
    for g in games:
        try:
            if float(g.get("visits") or 0) < 25000 and g.get("id"):
                eligible.append(g)
        except Exception:
            continue
    if not eligible:
        return []
    rows = []
    for g in eligible:
        fe = game_feats(g, drift)
        v = vec(fe)
        p_log = lin_prob(model["logistic"], v, "logistic")
        p_ridge = lin_prob(model["ridge"], v, "ridge")
        p_gbm = gbm_prob(model["gbm"], v)
        rows.append((str(g["id"]), p_log, p_ridge, p_gbm))
    rn_log = rank_norm([(r[0], r[1]) for r in rows])
    rn_ridge = rank_norm([(r[0], r[2]) for r in rows])
    rn_gbm = rank_norm([(r[0], r[3]) for r in rows])
    scored = []
    for gid, p_log, p_ridge, p_gbm in rows:
        # The GBM captures the nonlinear launch / staying-power
        # interactions the two linear models miss (it alone ranked the
        # launch-heavy breakouts of the weak dev cases high), so its
        # rank counts three times in the blend, and the probability
        # handed to the list-length choice weights it the same way.
        score = -(rn_log[gid] + rn_ridge[gid] + 3.0 * rn_gbm[gid])
        p_mean = (p_log + p_ridge + 3.0 * p_gbm) / 5.0
        scored.append((gid, p_mean, score))
    scored.sort(key=lambda x: (-x[2], x[0]))
    ranked = [(gid, p) for gid, p, _ in scored]
    return choose_picks(ranked, drift)


def load_model():
    here = os.path.dirname(os.path.abspath(__file__))
    for cand in (os.path.join(here, "model.json"), "model.json"):
        try:
            with open(cand, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            continue
    return None


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        os.makedirs(out_dir, exist_ok=True)
    except Exception:
        pass
    model = load_model()
    try:
        names = sorted(os.listdir(in_dir))
    except Exception:
        names = []
    for name in names:
        if not name.endswith(".in"):
            continue
        case_id = name[: -len(".in")]
        picks = []
        if model is not None:
            try:
                with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                picks = solve_case(data, model)
            except Exception:
                picks = []
        try:
            with open(
                os.path.join(out_dir, case_id + ".out"), "w", encoding="utf-8"
            ) as fh:
                json.dump({"ranked": picks}, fh)
                fh.write("\n")
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
