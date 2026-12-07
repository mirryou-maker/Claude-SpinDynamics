"""Download the published muMAG Standard Problem #4 (field 1) submissions from
NIST and extract <mx>(1 ns) and the first zero crossing of <mx>.

Source index: https://www.ctcms.nist.gov/~rdm/std4/results.html
muMAG gives no single reference value; the submissions are compared directly.
Run:  py -3 benchmarks/sp4_200x50/fetch_mumag_sp4.py   (needs internet)
Writes mumag_sp4_field1_submissions.json next to this script; raw files are
cached in _mumag_raw/.
"""
import json, pathlib, re, urllib.request
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
RAW = HERE / "_mumag_raw"; RAW.mkdir(exist_ok=True)
BASE = "https://www.ctcms.nist.gov/~rdm/std4/"

# (label, path, cell description, parser)
SUBS = [
    ("Albuquerque, Miltat, Thiaville", "albuq/FIELD_1_SM_DT25.TXT", "2 nm", "cols"),
    ("Albuquerque, Miltat, Thiaville", "albuq/FIELD_1_LM_DT25.TXT", "4 nm", "cols"),
    ("McMichael et al. (OOMMF 1.1)", "nist/prob4a.odt", "2.5 nm", "mcmichael"),
    ("Buda et al.", "buda/Evolution_200X50X1_H1new", "2.5 nm", "buda"),
    ("Martinez, Torres, Lopez-Diaz", "torres/m_vs_t_h1_2-5nmcell.out", "2.5 nm", "cols"),
    ("Roy, Svedlindh", "Roy/mvstf1_2p5.gz", "2.5 nm", "cols"),
    ("Roy, Svedlindh", "Roy/mvstf1_5p0.gz", "5 nm", "cols"),
    ("d'Aquino, Serpico, Miano", "dAquino/mumag4_170_2p5", "2.5 nm", "cols"),
    ("d'Aquino, Serpico, Miano", "dAquino/mumag4_170_3p125", "3.125 nm", "cols"),
    ("Berkov (MicroMagus)", "Berkov/MicroMagus_TimeDep_AllMagnProj_Field1.txt", "2.5 nm", "cols"),
    ("Donahue, Porter (OOMMF 1.2)", "Donahue/stdprob4a.odt", "1 nm", "oxs"),
    ("Martins, Rocha", "martins/avmag_p4_f1_1nm.dat", "1 nm (2 cells thick)", "cols"),
    ("Martins, Rocha", "martins/avmag_p4_f1_2nm.dat", "2 nm (2 cells thick)", "cols"),
]


def fetch(path):
    f = RAW / path.replace("/", "_")
    if not f.exists():
        req = urllib.request.Request(BASE + path, headers={"User-Agent": "Mozilla/5.0"})
        f.write_bytes(urllib.request.urlopen(req, timeout=60).read())
    data = f.read_bytes()
    if path.endswith(".gz"):
        import gzip
        data = gzip.decompress(data)
    return data.decode("latin-1")


def numrows(txt, ncol=None):
    out = []
    for line in txt.splitlines():
        try:
            r = [float(x) for x in line.replace("D", "E").split()]
        except ValueError:
            continue
        if r and (ncol is None or len(r) == ncol):
            out.append(r)
    return np.array(out)


def series(kind, txt):
    if kind == "cols":            # t[ns] mx my mz
        a = numrows(txt); a = a[a.shape[1] >= 4] if a.ndim == 1 else a[:, :4]
        return a[:, 0], a[:, 1]
    if kind == "buda":            # 10 columns, <mx> is column 8
        a = numrows(txt, 10); return a[:, 0], a[:, 7]
    if kind == "mcmichael":       # field applied from row 2; file frame rotated 90 deg: spec x = file My
        a = numrows(txt, 19); return a[:, 2] - a[1, 2], a[:, 11]
    if kind == "oxs":
        cols = re.findall(r"\{[^}]*\}|\S+", re.findall(r"# Columns:(.*)", txt)[0])
        it = next(i for i, c in enumerate(cols) if "Simulation time" in c)
        ix = next(i for i, c in enumerate(cols) if c.endswith("::mx"))
        a = numrows(txt, len(cols)); return a[:, it] * 1e9, a[:, ix]
    raise ValueError(kind)


res = []
for label, path, cell, kind in SUBS:
    t, mx = series(kind, fetch(path))
    i = int(np.argmin(abs(t - 1.0)))
    z = np.where((mx[:-1] > 0) & (mx[1:] <= 0))[0]
    k = z[0]
    tsw = t[k] + (t[k + 1] - t[k]) * mx[k] / (mx[k] - mx[k + 1])
    res.append(dict(submission=label, cell=cell, file=BASE + path, t_ns=float(t[i]),
                    mx=float(mx[i]), t_sw_ps=float(tsw * 1e3),
                    reaches_1ns=bool(t.max() >= 0.999)))
    print(f"{label:34s} {cell:22s} t={t[i]:.4f} ns  <mx>={mx[i]:+.4f}  t_sw={tsw*1e3:.1f} ps")

ok = [r for r in res if r["reaches_1ns"]]
c25 = [r["mx"] for r in ok if r["cell"] == "2.5 nm"]
summary = dict(n_series_to_1ns=len(ok),
               mx_range_all=[min(r["mx"] for r in ok), max(r["mx"] for r in ok)],
               mx_range_2p5nm=[min(c25), max(c25)], n_2p5nm=len(c25),
               tsw_range_ps=[min(r["t_sw_ps"] for r in ok), max(r["t_sw_ps"] for r in ok)])
print(json.dumps(summary, indent=1))
(HERE / "mumag_sp4_field1_submissions.json").write_text(
    json.dumps(dict(source=BASE + "results.html", summary=summary, submissions=res), indent=1))
