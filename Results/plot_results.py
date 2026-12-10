"""Parse Buck_Converter.raw (LTspice binary transient) and produce plots + metrics.
Run:  python plot_results.py   (from the Results folder or anywhere)
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "Buck_Converter.raw")


def read_raw(path):
    data = open(path, "rb").read()
    marker = "Binary:\n".encode("utf-16-le")
    idx = data.find(marker)
    header = data[:idx].decode("utf-16-le")
    body = data[idx + len(marker):]
    nvars = npts = None
    names = []
    flags = ""
    lines = header.splitlines()
    for i, ln in enumerate(lines):
        if ln.startswith("No. Variables:"):
            nvars = int(ln.split(":")[1])
        elif ln.startswith("No. Points:"):
            npts = int(ln.split(":")[1])
        elif ln.startswith("Flags:"):
            flags = ln
        elif ln.startswith("Variables:"):
            for v in lines[i + 1:i + 1 + nvars]:
                names.append(v.split("\t")[2])
    if "double" in flags:
        dt = np.dtype([("time", "<f8")] + [(n, "<f8") for n in names[1:]])
    else:
        dt = np.dtype([("time", "<f8")] + [(n, "<f4") for n in names[1:]])
    arr = np.frombuffer(body, dtype=dt, count=npts)
    out = {n: arr[n].astype(float) for n in names}
    out["time"] = np.abs(out["time"])  # LTspice uses sign bit as a flag
    return out


def tavg(t, y, t0, t1):
    m = (t >= t0) & (t <= t1)
    return np.trapezoid(y[m], t[m]) / (t[m][-1] - t[m][0])


d = read_raw(RAW)
t = d["time"]
vout, il, vsw = d["V(vout)"], d["I(L1)"], d["V(sw)"]

ss = (t >= 14e-3) & (t <= 15e-3)
vfinal = tavg(t, vout, 10e-3, 15e-3)
vout_pp = vout[ss].max() - vout[ss].min()
il_min, il_max = il[ss].min(), il[ss].max()
il_pp = il_max - il_min
peak_v = vout.max()
t_peak = t[np.argmax(vout)]
overshoot_pct = (peak_v - vfinal) / vfinal * 100
outside = np.abs(vout - vfinal) > 0.02 * vfinal
t_settle = t[np.where(outside)[0][-1] + 1] if outside.any() else 0.0
il_ss_min_all = il[(t >= 10e-3)].min()
mode = "CCM (IL never reaches zero)" if il_ss_min_all > 0 else "DCM (IL reaches zero)"

lines = [
    f"Vout final (avg 10-15 ms)       : {vfinal:.4f} V",
    f"Vout ripple p-p (14-15 ms)      : {vout_pp*1e3:.2f} mV",
    f"IL min / max (14-15 ms)         : {il_min:.4f} A / {il_max:.4f} A",
    f"IL ripple p-p (14-15 ms)        : {il_pp:.4f} A",
    f"Peak Vout during startup        : {peak_v:.4f} V at {t_peak*1e3:.3f} ms",
    f"Overshoot vs final              : {overshoot_pct:.2f} %",
    f"Settling time (2% band)         : {t_settle*1e3:.3f} ms",
    f"IL min over 10-15 ms            : {il_ss_min_all:.4f} A",
    f"Conduction mode                 : {mode}",
]
report = "\n".join(lines)
print(report)
open(os.path.join(HERE, "metrics.txt"), "w").write(report + "\n")

# (a) startup
fig, ax1 = plt.subplots(figsize=(10, 5))
ax1.plot(t * 1e3, vout, color="tab:blue", lw=0.8, label="V(vout)")
ax1.set_xlabel("Time (ms)")
ax1.set_ylabel("V(vout) (V)", color="tab:blue")
ax1.axhspan(vfinal * 0.98, vfinal * 1.02, color="tab:blue", alpha=0.08)
ax2 = ax1.twinx()
ax2.plot(t * 1e3, il, color="tab:red", lw=0.5, alpha=0.7, label="I(L1)")
ax2.set_ylabel("I(L1) (A)", color="tab:red")
ax1.set_xlim(0, 15)
ax1.grid(alpha=0.3)
ax1.set_title("Buck converter startup: V(vout) and I(L1), 0-15 ms")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "startup_vout_il.png"), dpi=150)
plt.close(fig)

# (b) steady-state zoom
z = (t >= 14.95e-3) & (t <= 15.0e-3)
fig, axs = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
axs[0].plot(t[z] * 1e6, vsw[z], color="tab:green", lw=0.9)
axs[0].set_ylabel("V(sw) (V)")
axs[1].plot(t[z] * 1e6, il[z], color="tab:red", lw=0.9)
axs[1].set_ylabel("I(L1) (A)")
axs[2].plot(t[z] * 1e6, vout[z], color="tab:blue", lw=0.9)
axs[2].set_ylabel("V(vout) (V)")
lo, hi = vout[z].min(), vout[z].max()
pad = (hi - lo) * 0.2 or 1e-3
axs[2].set_ylim(lo - pad, hi + pad)
axs[2].set_xlabel("Time (µs)")
for a in axs:
    a.grid(alpha=0.3)
axs[0].set_title("Steady state, 14.95-15.0 ms")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "steady_state_zoom.png"), dpi=150)
plt.close(fig)
