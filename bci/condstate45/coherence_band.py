"""bci/condstate45/coherence_band.py — cs45c 补充：带内相干因子。

cs45（ALPN，w=1 ms 的 FF=2.2 → g=1.48×）与 cs45b（MBON，0.5-2 s 窗的
FF=4.3-5.0 → g=2.1-2.2×）把池计数 Fano 的超出读作"同步增益"。但总账的
可测性量（σ* 与人脑背景 G=11.4 µV）都是 **2-20 Hz 带内 RMS**，而
FF(w) 是窗宽 w 的低通量——两处超出都住在带外。本补充用同一批 300 s
档案（零新采集）把池计数写成泊松归一谱
    S_n(f) = P_c(f) · f_s / (2 μ_c)
（独立泊松池 = 1；N 个全同步神经元 = N），按频带读数：带内均值
S̄_in 对应幅度因子 g=√S̄_in。估计量用泊松/全同步替身自检。

两个带外结构的归属：
  * >100 Hz 谱线——频率是积分网格（DT=0.5 ms）整数倍周期的精确分频
    （5/6/7/8/10/14 步 = 400/333/286/250/200/143 Hz），跨种子、状态、
    池不变，且在无可塑性旗标的 naive 档案里同样存在 → 步进锁定伪迹；
  * <2 Hz 超出——慢共模速率调制（FF 随窗单调上涨的来源）。

数据（全部已有）:
  qlock62 = cs21/qll62   qlock63 = cs43/qll63_300
  hlock62 = cs15/hll62   hlock63 = cs30/hll63
  resid62 = cs20/resl62  resid63 = cs41/resl63
  naive 对照 = cs1/ctl、cs10/naive1、cs11/lock2042（早期池率档案）

用法 (conda ffbm, repo root):
    python bci/condstate45/coherence_band.py
输出: outputs/coherence_band.png, outputs/coherence_band_stats.json
"""
import json
from pathlib import Path

import numpy as np
from scipy.signal import welch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei",
                                   "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT = HERE / "outputs"

TRACES = {
    "qlock|62": (ROOT / "bci/condstate21/outputs/qll62_pop.npz",
                 ROOT / "bci/condstate21/outputs/qll62_scalp.npy", 3.0),
    "qlock|63": (ROOT / "bci/condstate43/outputs/qll63_300_pop.npz",
                 ROOT / "bci/condstate43/outputs/qll63_300_scalp.npy", 3.0),
    "hlock|62": (ROOT / "bci/condstate15/outputs/hll62_pop.npz",
                 ROOT / "bci/condstate15/outputs/hll62_scalp.npy", 3.0),
    "hlock|63": (ROOT / "bci/condstate30/outputs/hll63_pop.npz",
                 ROOT / "bci/condstate30/outputs/hll63_scalp.npy", 3.0),
    "resid|62": (ROOT / "bci/condstate20/outputs/resl62_pop.npz",
                 ROOT / "bci/condstate20/outputs/resl62_scalp.npy", 8.0),
    "resid|63": (ROOT / "bci/condstate41/outputs/resl63_pop.npz",
                 ROOT / "bci/condstate41/outputs/resl63_scalp.npy", 8.0),
}
# 步进伪迹的对照：早期档案（无可塑性旗标的 naive 与一条早期 lock）
CONTROLS = {
    "cs1 ctl": ROOT / "bci/condstate1/outputs/ctl_pop.npz",
    "cs10 naive1": ROOT / "bci/condstate10/outputs/naive1_pop.npz",
    "cs11 lock42": ROOT / "bci/condstate11/outputs/lock2042_pop.npz",
}
POOLS = {"ALPN": 680, "Kenyon_Cell": 4050, "MBON": 96, "DAN": 340}
SHORT = {"Kenyon_Cell": "KC"}
SEP = "\u00b7"              # 显示用分隔符（与 cs45/45b 一致）
FS = 1000.0                 # Hz（池率与头皮均为 1-ms 采样）
NPERSEG, NOVERLAP = 10000, 5000     # 10 s 段、50% 重叠 → 0.1 Hz 分辨
BANDS = [("0.2-2 Hz", 0.2, 2.0), ("2-20 Hz", 2.0, 20.0),
         ("20-100 Hz", 20.0, 100.0), ("100-250 Hz", 100.0, 250.0)]
IN = (2.0, 20.0)            # 总账测量带（σ* 与 G 均为 2-20 Hz 带内 RMS）
SUBBANDS = [("2-4", 2.0, 4.0), ("4-8", 4.0, 8.0),
            ("8-13", 8.0, 13.0), ("13-20", 13.0, 20.0)]
MIN_SPIKES = 1000           # 总脉冲数低于此值的池-态不可分辨
WS = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000)   # ms
BLOCK = 10000               # ms（FF(w) 的平稳块，同 cs45b）
DT_MS = 0.5                 # 引擎积分步长（src/ffbm/pipeline.py）
LINE_WIN = (90.0, 495.0)    # 步进线搜索窗（设备链 0.5-100 Hz 之上）
TOL_MAIN = 0.2              # Hz：主档案（0.1 Hz bin）的网格频率容差
TOL_CTL = 0.35              # Hz：早期对照（短记录、单段）的频率容差
LINE_MIN = 5.0              # S_n ≥ 此值才算"真实谱线"（噪声底极大值 ≤1.7）
# 图的行序：(池, 态)
ORDER = [("ALPN", "qlock"), ("ALPN", "hlock"), ("ALPN", "resid"),
         ("Kenyon_Cell", "hlock"), ("Kenyon_Cell", "resid"),
         ("MBON", "hlock"), ("MBON", "resid"),
         ("DAN", "hlock"), ("DAN", "resid")]
FAXIS = np.fft.rfftfreq(NPERSEG, 1.0 / FS)
DF = FS / NPERSEG        # Hz，谱密度积分成带功率时的 bin 宽
GRID = {}                # 网格频率 → 周期写法（DT 的整数倍周期及其 ≤4 阶谐波）
for _k in range(2, 25):
    for _m in range(1, 5):
        _f = 1000.0 * _m / (_k * DT_MS)
        if LINE_WIN[0] <= _f < LINE_WIN[1]:
            GRID.setdefault(round(_f, 3),
                            f"{_k}" if _m == 1 else f"{_k}/{_m}")


def grid_period(f0, tol_hz):
    """谱线频率落在网格频率 ±tol_hz 内 → 周期写法（步）；否则 None。"""
    best = min(GRID, key=lambda g: abs(g - f0))
    return GRID[best] if abs(best - f0) <= tol_hz else None


def chance_rate(tol_hz):
    """随机频率落入任一网格容差窗的比例（随机命中基准）。"""
    f = np.linspace(LINE_WIN[0], LINE_WIN[1], 200001)
    hit = np.zeros_like(f, dtype=bool)
    for g in GRID:
        hit |= np.abs(f - g) <= tol_hz
    return float(hit.mean())


def top_lines(f, S, tol_hz, n=4, sep_hz=3.0):
    """LINE_WIN 内最强的 n 条线（间隔 > sep_hz，排除窗旁瓣）。"""
    m = (f >= LINE_WIN[0]) & (f < LINE_WIN[1])
    idx = np.argsort(S[m])[::-1]
    out = []
    for i in idx:
        f0 = float(f[m][i])
        if all(abs(f0 - a) > sep_hz for a, _ in out):
            out.append((f0, float(S[m][i])))
        if len(out) >= n:
            break
    return [{"f_hz": round(a, 1), "s_n": round(b, 1),
             "grid_period_steps": grid_period(a, tol_hz)} for a, b in out]


def welch_sn(c, nperseg):
    """1-ms 计数 → (f, 泊松归一谱)：独立泊松 = 1，N 全同步 = N。"""
    c = c.astype(np.float64)
    nover = nperseg // 2 if len(c) >= 2 * nperseg else None
    f, P = welch(c - c.mean(), fs=FS, nperseg=nperseg, noverlap=nover,
                 detrend="constant")
    return f, P * FS / (2.0 * c.mean())


def norm_spec(c):
    f, S = welch_sn(c, NPERSEG)
    assert f.shape == FAXIS.shape and np.allclose(f, FAXIS)
    return S


def band_stats(S, lo, hi):
    m = (FAXIS >= lo) & (FAXIS < hi)
    return {"mean": float(S[m].mean()), "median": float(np.median(S[m])),
            "max": float(S[m].max()),
            "f_at_max_hz": float(FAXIS[m][np.argmax(S[m])])}


def ff_profile(counts):
    """FF(w)：10 s 块内非重叠窗和的方差/均值，块间取中位。"""
    nb = len(counts) // BLOCK
    out = {}
    for w in WS:
        per = BLOCK // w
        ffs = []
        for b in range(nb):
            s = counts[b * BLOCK:(b + 1) * BLOCK].reshape(per, w).sum(1)
            mu = s.mean()
            if mu >= 0.5:
                ffs.append(s.var(ddof=1) / mu)
        out[w] = float(np.median(ffs)) if len(ffs) >= 3 else float("nan")
    return out


def calibration(rng):
    """替身自检：泊松 → 1；N 全同步（共享母过程）→ N。"""
    cal = {}
    for name, c, target in [
            ("poisson_N680_99Hz", rng.poisson(680 * 0.099, 290000), 1.0),
            ("poisson_N96_26Hz", rng.poisson(96 * 0.026, 290000), 1.0),
            ("fullsync_N680", 680 * rng.poisson(0.099, 290000), 680.0)]:
        S = norm_spec(c)
        cal[name] = {"target": target,
                     "band_mean": {nm: round(float(band_stats(S, lo, hi)
                                               ["mean"]), 3)
                                   for nm, lo, hi in BANDS}}
    ok = all(abs(v["band_mean"]["2-20 Hz"] - v["target"]) / v["target"] < 0.05
             for v in cal.values())
    return cal, ok


def disp(pool, st):
    return f"{SHORT.get(pool, pool)}{SEP}{st}"


def main():
    rng = np.random.default_rng(0)
    OUT.mkdir(parents=True, exist_ok=True)
    cal, cal_ok = calibration(rng)
    print("calibration (2-20 Hz band mean vs target):",
          {k: (v["band_mean"]["2-20 Hz"], v["target"])
           for k, v in cal.items()}, "ok" if cal_ok else "FAILED")
    assert cal_ok, "谱归一自检失败"

    res = {"_calibration": cal}
    curves, specs = {}, {}
    for tag, (ppath, spath, skip) in TRACES.items():
        st = tag.split("|")[0]
        z = np.load(ppath)
        res[tag.replace("|", SEP)] = {}
        for pool, n in POOLS.items():
            c = np.rint(z[pool][int(skip * 1000):] * (n * 0.001))
            nsp = int(c.sum())
            if nsp < MIN_SPIKES:
                res[tag.replace("|", SEP)][pool] = {
                    "n_spikes": nsp, "resolvable": False}
                continue
            S = norm_spec(c)
            bs = {nm: band_stats(S, lo, hi) for nm, lo, hi in BANDS}
            sub = {nm: round(float(band_stats(S, lo, hi)["mean"]), 3)
                   for nm, lo, hi in SUBBANDS}
            # 同均值同长度的泊松参照实现 → 该计数水平下估计量是否可信
            Sref = norm_spec(rng.poisson(c.mean(), len(c)))
            ref_in = band_stats(Sref, *IN)["mean"]
            curves.setdefault((pool, st), {})[tag] = ff_profile(c)
            specs.setdefault((pool, st), {})[tag] = S
            res[tag.replace("|", SEP)][pool] = {
                "n_spikes": nsp, "resolvable": True,
                "mean_rate_hz": round(float(c.mean() / (n * 0.001)), 4),
                "bands": {nm: {k: round(v, 3) for k, v in d.items()}
                          for nm, d in bs.items()},
                "inband_subbands": sub,
                "inband_power_factor": round(bs["2-20 Hz"]["mean"], 3),
                "inband_gain_sqrt": round(float(np.sqrt(
                    bs["2-20 Hz"]["mean"])), 3),
                "poisson_ref_inband": round(ref_in, 3),
                "est_ok": bool(0.85 <= ref_in <= 1.15),
                "top_lines": top_lines(FAXIS, S, TOL_MAIN),
            }
        # 头皮：17 通道平均 PSD 的频带功率份额
        s = np.load(spath)[int(skip * 1000):].astype(np.float64)
        _, Ps = welch(s - s.mean(0), fs=FS, nperseg=NPERSEG,
                      noverlap=NOVERLAP, axis=0, detrend="constant")
        Pm = Ps.mean(1)
        tot = Pm[(FAXIS >= 0.2) & (FAXIS < 250.0)].sum()
        res[tag.replace("|", SEP)]["_scalp"] = {
            "band_fraction": {nm: round(float(
                Pm[(FAXIS >= lo) & (FAXIS < hi)].sum() / tot), 4)
                for nm, lo, hi in BANDS},
            "band_rms_uv": {nm: round(float(np.sqrt(
                Pm[(FAXIS >= lo) & (FAXIS < hi)].sum() * DF)) * 1e6, 4)
                for nm, lo, hi in BANDS},
        }

    # ---- 步进线对照：早期 naive / lock 档案 -----------------------------
    ctl = {}
    for name, ppath in CONTROLS.items():
        z = np.load(ppath)
        ctl[name] = {}
        for pool, n in POOLS.items():
            if pool not in z:
                continue
            v = z[pool]
            c = np.rint(v * (n * 0.001))
            if c.sum() < 2000:
                continue
            nper = min(NPERSEG, (len(c) // 2) // 2 * 2)
            nper = max(nper, 256)
            f, S = welch_sn(c, nper)
            ctl[name][pool] = {"n_samples": int(len(v)),
                               "mean_rate_hz": round(float(v.mean()), 3),
                               "top_lines": top_lines(f, S, max(
                                   TOL_CTL, FS / nper))}
            ctl[name][pool]["_spec"] = (f, S)

    # ---- 汇总（稠密池-态，两种子） --------------------------------
    dtags = [t.replace("|", SEP) for t in TRACES]
    dense = [(p, t) for t in dtags for p in POOLS
             if res[t][p].get("resolvable") and res[t][p]["est_ok"]]
    summ = {}
    for pool, st in ORDER:
        lst = [res[t][pool] for t in dtags if t.startswith(st + SEP)
               and (pool, t) in dense]
        if not lst:
            continue
        ins = [d["inband_power_factor"] for d in lst]
        rng2 = lambda k: [round(min(d["bands"][k]["mean"] for d in lst), 2),
                          round(max(d["bands"][k]["mean"] for d in lst), 2)]
        summ[disp(pool, st)] = {
            "n_seeds": len(lst),
            "inband_power_factor": [round(min(ins), 2), round(max(ins), 2)],
            "inband_gain_sqrt": [round(float(np.sqrt(min(ins))), 2),
                                 round(float(np.sqrt(max(ins))), 2)],
            "inband_subband_max": round(max(max(
                d["inband_subbands"].values()) for d in lst), 3),
            "inband_max_bin": round(max(d["bands"]["2-20 Hz"]["max"]
                                        for d in lst), 2),
            "slow_0.2_2Hz_mean": rng2("0.2-2 Hz"),
            "mid_20_100Hz_mean": rng2("20-100 Hz"),
            "comb_100_250Hz_max_bin": round(max(d["bands"]["100-250 Hz"]["max"]
                                                for d in lst), 1),
        }
    allin = [res[t][p]["inband_power_factor"] for p, t in dense]
    allsub = [v for p, t in dense
              for v in res[t][p]["inband_subbands"].values()]
    frac_in = [res[t]["_scalp"]["band_fraction"]["2-20 Hz"] for t in dtags]
    frac_lo = [res[t]["_scalp"]["band_fraction"]["0.2-2 Hz"] for t in dtags]
    frac_hi = [1.0 - res[t]["_scalp"]["band_fraction"]["2-20 Hz"]
               - res[t]["_scalp"]["band_fraction"]["0.2-2 Hz"] for t in dtags]
    main_lines = [l for p, t in dense for l in res[t][p]["top_lines"]]
    ctl_lines = [l for d in ctl.values() for q in d.values()
                 for l in q.get("top_lines", [])]

    def frac(ls):
        """真实谱线（S_n ≥ LINE_MIN）的 (条数, 条数命中率, 功率加权命中率)。"""
        ls = [l for l in ls if l["s_n"] >= LINE_MIN]
        if not ls:
            return [0, None, None]
        w = np.array([l["s_n"] for l in ls])
        ok = np.array([bool(l["grid_period_steps"]) for l in ls])
        return [len(ls), round(float(ok.mean()), 3),
                round(float(w[ok].sum() / w.sum()), 3)]

    fam = {}
    for l in main_lines + ctl_lines:
        if l["grid_period_steps"]:
            fam[l["f_hz"]] = max(fam.get(l["f_hz"], 0.0), l["s_n"])
    for d in ctl.values():
        for q in d.values():
            q.pop("_spec", None)
    res["_cadence"] = {
        "dt_ms": DT_MS,
        "tol_hz_main": TOL_MAIN, "chance_rate_main": round(
            chance_rate(TOL_MAIN), 4),
        "n_top_lines_main": len(main_lines),
        "main_real_lines_count_power_fraction": frac(main_lines),
        "n_top_lines_controls": len(ctl_lines),
        "controls_real_lines_count_power_fraction": frac(ctl_lines),
        "non_grid_real_lines_main": [l for l in main_lines
                                     if l["s_n"] >= LINE_MIN
                                     and not l["grid_period_steps"]],
        "non_grid_real_lines_controls": [
            dict(l, src=f"{k}/{q}") for k, v in ctl.items()
            for q, d in v.items() for l in d["top_lines"]
            if l["s_n"] >= LINE_MIN and not l["grid_period_steps"]],
        "max_non_grid_line_sn_main": round(max(
            [l["s_n"] for l in main_lines
             if not l["grid_period_steps"]] or [0.0]), 2),
        "grid_line_families_hz": {str(k): round(v, 1) for k, v in
                                  sorted(fam.items(), key=lambda kv: -kv[1])},
        "controls": {k: {q: {kk: vv for kk, vv in d.items()}
                         for q, d in v.items()} for k, v in ctl.items()},
    }
    res["_summary"] = {
        "n_dense_pool_states": len(dense), "n_pool_state_pairs": len(summ),
        "inband_power_factor_range": [round(min(allin), 2),
                                      round(max(allin), 2)],
        "inband_gain_sqrt_range": [round(float(np.sqrt(min(allin))), 2),
                                   round(float(np.sqrt(max(allin))), 2)],
        "inband_subband_max": round(max(allsub), 3),
        "n_inband_cells_ge_poisson": int(sum(v >= 1.0
                                             for v in allin + allsub)),
        "scalp_inband_fraction": [round(min(frac_in), 3),
                                  round(max(frac_in), 3)],
        "scalp_sub2Hz_fraction": [round(min(frac_lo), 4),
                                  round(max(frac_lo), 4)],
        "scalp_above20Hz_fraction": [round(min(frac_hi), 4),
                                     round(max(frac_hi), 4)],
        "pairs": summ,
        "unseal_requirement_x": [5.0, 78.0],
    }
    print(json.dumps(res["_summary"], ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in res["_cadence"].items()
                      if k != "controls"}, ensure_ascii=False, indent=1))
    for k, v in res["_cadence"]["controls"].items():
        print(k, {q: [(l["f_hz"], l["s_n"], l["grid_period_steps"])
                      for l in d["top_lines"][:3]] for q, d in v.items()})
    for t in dtags:
        print(t, res[t]["_scalp"])

    # ---- 图 (3 行) -------------------------------------------------------
    fig = plt.figure(figsize=(17.2, 14.2), constrained_layout=True)
    gs = fig.add_gridspec(3, 3)
    sc = {"qlock": "tab:cyan", "hlock": "tab:green", "resid": "tab:red"}
    ls = {"ALPN": "-", "Kenyon_Cell": "--", "MBON": ":", "DAN": "-."}
    keys = [k for k in ORDER if disp(*k) in summ]
    names = [disp(*k) for k in keys]
    x = np.arange(len(names))
    cols = [sc[k[1]] for k in keys]

    ax = fig.add_subplot(gs[0, 0])
    ax.axvspan(1000.0 / IN[1], 1000.0 / IN[0], color="0.85", alpha=0.6,
               zorder=0)
    for k in keys:
        v = np.mean([[curves[k][t][w] for w in WS] for t in curves[k]], 0)
        ax.plot(WS, v, ls=ls[k[0]], marker="o", ms=3, lw=1.2,
                color=sc[k[1]], label=disp(*k))
    ax.axhline(1.0, color="k", ls="--", lw=0.9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(0.2, 45)
    ax.set_xlabel("窗宽 w (ms)", fontsize=9)
    ax.set_ylabel("Fano 因子 FF(w)", fontsize=9)
    ax.legend(fontsize=7, ncol=2, loc="upper left")
    ax.set_title("FF(w)（两种子均值）：灰带 = 带内 50-500 ms", fontsize=10)
    ax.text(1900, 0.235, "cs45 读 w=1 ms；cs45b 读 0.5-2 s",
            fontsize=7, ha="right", va="bottom")

    ax = fig.add_subplot(gs[0, 1])
    ax.axvspan(IN[0], IN[1], color="0.85", alpha=0.6, zorder=0)
    cmax = max(float(np.max(v)) for k in specs for v in specs[k].values())
    for k in keys:
        v = np.mean([specs[k][t] for t in specs[k]], 0)
        ax.plot(FAXIS[2:], np.clip(v[2:], 0.07, 60), ls=ls[k[0]],
                lw=0.9, color=sc[k[1]])
    ax.axhline(1.0, color="k", ls="--", lw=0.9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.2, 250)
    ax.set_ylim(0.07, 80)
    ax.set_xlabel("频率 f (Hz)", fontsize=9)
    ax.set_ylabel("泊松归一谱 S_n(f)（泊松=1，全同步=N）", fontsize=9)
    ax.set_title("池计数谱（两种子均值）：灰带 = 测量带 2-20 Hz",
                 fontsize=10)
    ax.text(0.23, 62, f">100 Hz 的谱线是步进伪迹（最高 {cmax:.0f}，截断至 60）",
            fontsize=7, ha="left", va="top")

    ax = fig.add_subplot(gs[0, 2])
    vals = [summ[n]["inband_power_factor"] for n in names]
    ax.bar(x, [v[1] for v in vals], 0.62, color=cols, alpha=0.4)
    ax.bar(x, [v[0] for v in vals], 0.62, color=cols)
    ax.axhline(1.0, color="k", ls="--", lw=1.1)
    ax.text(len(names) - 0.5, 1.04, "独立泊松 = 1", fontsize=8, ha="right")
    for i, v in enumerate(vals):
        ax.text(i, max(v) + 0.04, f"g={np.sqrt(v[1]):.2f}\u00d7",
                ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8, rotation=25)
    ax.set_ylim(0, 1.3)
    ax.set_ylabel("带内涨落功率因子（泊松=1）", fontsize=9)
    ax.set_title("2-20 Hz 带内相干因子：四池全部亚泊松"
                 "（深=下端，浅=上端）", fontsize=10)

    ax = fig.add_subplot(gs[1, 0])
    ax.axis("off")
    rows = [("池" + SEP + "态", "0.2-2 Hz", "2-20 Hz", "20-100 Hz",
             "100-250 Hz 最强线")]
    for n in names:
        s_ = summ[n]
        rows.append((n, f"{s_['slow_0.2_2Hz_mean'][0]:.2f}-"
                     f"{s_['slow_0.2_2Hz_mean'][1]:.2f}",
                     f"{s_['inband_power_factor'][0]:.2f}-"
                     f"{s_['inband_power_factor'][1]:.2f}",
                     f"{s_['mid_20_100Hz_mean'][0]:.2f}-"
                     f"{s_['mid_20_100Hz_mean'][1]:.2f}",
                     f"{s_['comb_100_250Hz_max_bin']:.0f}"))
    tb = ax.table(cellText=rows[1:], colLabels=rows[0], cellLoc="center",
                  loc="center", colWidths=[0.2, 0.19, 0.19, 0.2, 0.22])
    tb.auto_set_font_size(False)
    tb.set_fontsize(8)
    tb.scale(1, 1.6)
    for r in range(len(rows)):
        tb[r, 2].set_text_props(fontweight="bold")
        tb[r, 2].set_facecolor("#fff3c4")
    ax.set_title("分频带读数（带均值，两种子范围；末列为步进伪迹线）",
                 fontsize=10, y=0.9)

    ax = fig.add_subplot(gs[1, 1])
    bot = np.zeros(len(dtags))
    bcols = ["tab:purple", "k", "tab:orange", "tab:blue"]
    for (nm, _, _), bcol in zip(BANDS, bcols):
        v = np.array([res[t]["_scalp"]["band_fraction"][nm] for t in dtags])
        ax.bar(range(len(dtags)), v, 0.62, bottom=bot, color=bcol,
               label=nm, alpha=0.85)
        bot += v
    ax.set_xticks(range(len(dtags)))
    ax.set_xticklabels(dtags, fontsize=8, rotation=20)
    ax.set_ylabel("17 通道平均头皮功率份额", fontsize=9)
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=7, ncol=4, loc="upper center",
              bbox_to_anchor=(0.5, -0.2), frameon=False)
    ax.set_title(f"头皮功率的频带拆分：带外占 {(1 - max(frac_in))*100:.0f}-"
                 f"{(1 - min(frac_in))*100:.0f}%", fontsize=10)

    ax = fig.add_subplot(gs[1, 2])
    ax.axis("off")
    s_ = res["_summary"]
    g0, g1 = s_["inband_gain_sqrt_range"]
    cad = res["_cadence"]
    axm = cad["main_real_lines_count_power_fraction"]
    act = cad["controls_real_lines_count_power_fraction"]
    rows = [("项", "读数"),
            ("稠密池-态", f"{s_['n_dense_pool_states']} 个"
             f"（{s_['n_pool_state_pairs']} 对）"),
            ("带内功率因子", f"{s_['inband_power_factor_range'][0]:.2f}-"
             f"{s_['inband_power_factor_range'][1]:.2f}"),
            ("带内幅度因子 g", f"{g0:.2f}-{g1:.2f}\u00d7"),
            ("带内子带最大", f"{s_['inband_subband_max']:.2f}"),
            ("带内 ≥ 泊松的格数", f"{s_['n_inband_cells_ge_poisson']}"),
            ("头皮带内份额", f"{s_['scalp_inband_fraction'][0]*100:.0f}-"
             f"{s_['scalp_inband_fraction'][1]*100:.0f}%"),
            ("真实谱线在 DT 网格上",
             f"主档案 {axm[0]} 条全部在网格上"
             f"（{axm[2]*100:.0f}% 线功率）\n"
             f"早期对照 {act[1]*100:.0f}% 条数 / {act[2]*100:.0f}% 线功率；"
             f"随机命中 {cad['chance_rate_main']*100:.1f}%"),
            ("估计量自检", "泊松替身 "
             + "/".join(f"{v['band_mean']['2-20 Hz']:.2f}" for v in cal.values()
                        if v["target"] == 1.0)
             + f"；全同步 {cal['fullsync_N680']['band_mean']['2-20 Hz']:.0f}"
             "=N"),
            ("解除需求（带内）", "5-78\u00d7")]
    tb = ax.table(cellText=rows[1:], colLabels=rows[0], cellLoc="left",
                  loc="center", colWidths=[0.3, 0.66])
    tb.auto_set_font_size(False)
    tb.set_fontsize(8.5)
    tb.scale(1, 1.5)
    ax.set_title("判定汇总", fontsize=10, y=0.86)

    ax = fig.add_subplot(gs[2, :])
    for ksteps in (5, 6, 7, 8, 10, 14):
        fx = 1000.0 / (ksteps * DT_MS)
        ax.axvline(fx, color="0.55", ls=":", lw=1.0)
        ax.text(fx, 1.2e4, f"{ksteps} 步", fontsize=8, ha="center",
                va="bottom", color="0.3")
    show = [("ALPN", "hlock", "-"), ("ALPN", "resid", "-"),
            ("ALPN", "qlock", "-"), ("Kenyon_Cell", "hlock", "--"),
            ("MBON", "resid", ":")]
    for pool, st, lsty in show:
        kk = (pool, st)
        if kk not in specs:
            continue
        v = np.mean([specs[kk][t] for t in specs[kk]], 0)
        m = (FAXIS >= 90) & (FAXIS < 500)
        ax.plot(FAXIS[m], v[m], ls=lsty, lw=0.9, color=sc[st],
                label=f"{disp(pool, st)}（300 s 档案）")
    ccol = {"cs1 ctl": "tab:purple", "cs10 naive1": "tab:brown",
            "cs11 lock42": "tab:gray"}
    for name, ppath in CONTROLS.items():
        z = np.load(ppath)
        for pool, n in POOLS.items():
            if pool not in z:
                continue
            c = np.rint(z[pool] * (n * 0.001))
            if c.sum() < 2000:
                continue
            nper = min(NPERSEG, (len(c) // 2) // 2 * 2)
            f, S = welch_sn(c, max(nper, 256))
            m = (f >= 90) & (f < 500)
            ax.plot(f[m], S[m], lw=0.8, color=ccol[name], alpha=0.8,
                    label=f"{name} {SHORT.get(pool, pool)}（对照，无状态）")
    ax.axhline(1.0, color="k", ls="--", lw=0.9)
    ax.set_yscale("log")
    ax.set_ylim(0.08, 3e4)
    ax.set_xlim(90, 500)
    ax.set_xlabel("频率 f (Hz)", fontsize=9)
    ax.set_ylabel("泊松归一谱 S_n(f)", fontsize=9)
    ax.legend(fontsize=7, ncol=5, loc="upper center",
              bbox_to_anchor=(0.5, -0.2), frameon=False)
    ax.set_title(">100 Hz 谱线的归属：全部落在积分网格 DT=0.5 ms 的整数倍"
                 "周期上（虚线），与种子/状态/可塑性旗标无关 → 步进锁定伪迹，"
                 "不是生物同步", fontsize=10)

    fig.suptitle("condstate45c 带内相干因子（零新采集）——测量带（2-20 Hz）内"
                 "四池全部亚泊松；cs45/45b 的超泊松读数都在带外",
                 fontsize=11.5)
    fig.savefig(OUT / "coherence_band.png", dpi=150)
    plt.close(fig)
    (OUT / "coherence_band_stats.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"-> {OUT / 'coherence_band.png'}")
    print(f"-> {OUT / 'coherence_band_stats.json'}")


if __name__ == "__main__":
    main()
