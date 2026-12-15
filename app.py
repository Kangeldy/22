"""ML Modeling: Regresi Linear, KNN, Naive Bayes (Flask).
Semua perhitungan dilakukan di server dengan Python murni (tanpa numpy)."""
import json, math, os
from pathlib import Path
from flask import Flask, abort, redirect, render_template, request, send_from_directory, url_for

BASE = Path(__file__).parent
D = json.loads((BASE / "data.json").read_text())
app = Flask(__name__, static_folder="public", static_url_path="")

N = ["Iris-setosa", "Iris-versicolor", "Iris-virginica"]
COL = ["#2dd4bf", "#a78bfa", "#fb923c"]
IRIS = [("Panjang Sepal (cm)", 4.3, 7.9), ("Lebar Sepal (cm)", 2, 4.4),
        ("Panjang Petal (cm)", 1, 6.9), ("Lebar Petal (cm)", 0.1, 2.5)]
REG = [("Luas Rumah (m²)", 4.091, 36, 250), ("Jumlah Kamar", 50.432, 1, 6),
       ("Jumlah Kamar Mandi", 59.622, 1, 4), ("Usia Rumah (tahun)", -5.24, 0, 30),
       ("Jarak ke Kota (km)", -3.204, 0.8, 20)]
B0 = 208.71

num = lambda rows: [{"label": r[0], "ph": "0.0"} for r in rows]
PAGES = {
    "regresi": dict(nav="Regresi Linear", title="Prediksi Harga Rumah", nv=5,
                    sub="Silahkan masukkan karakteristik rumah untuk diprediksi", fields=num(REG)),
    "knn": dict(nav="K-Nearest Neighbors", title="Klasifikasi Bunga Iris (KNN)", nv=4,
                sub="Silahkan masukkan ukuran bunga iris dan jumlah tetangga (K) untuk diprediksi",
                fields=num(IRIS) + [{"label": "Jumlah Tetangga (K)", "ph": "5", "value": "5", "step": "1"}]),
    "nb": dict(nav="Naive Bayes", title="Klasifikasi Bunga Iris (Naive Bayes)", nv=4,
               sub="Silahkan masukkan ukuran bunga iris untuk diprediksi",
               fields=num(IRIS) + [{"label": "Proporsi Data Uji", "options": [
                   ("0.2", "20% (120 latih, 30 uji)"), ("0.4", "40% (90 latih, 60 uji)")]}]),
}

# ---------- util ----------
fm = lambda n: f"{math.floor(n + 0.5):,}".replace(",", ".")
signed = lambda v: f"{'+' if v >= 0 else '−'}{abs(v):.1f}"
short = lambda n: n.replace("Iris-", "")

def scale(v, i):
    return (v - D["mins"][i]) / (D["maxs"][i] - D["mins"][i])

TRAIN = [{"i": i, "s": [scale(v, j) for j, v in enumerate(D["rows"][i])], "l": D["labels"][i]} for i in D["train"]]

def warn_count(x, ranges):
    return sum(1 for v, (lo, hi) in zip(x, ranges) if v < lo or v > hi)

# ---------- model ----------
def knn(v, k):
    q = [scale(x, i) for i, x in enumerate(v)]
    d = sorted(({**t, "d": math.dist(t["s"], q)} for t in TRAIN), key=lambda t: t["d"])
    nb = d[:k]
    votes = [0, 0, 0]
    for n in nb:
        votes[n["l"]] += 1
    return nb, votes, votes.index(max(votes))

def nb_pred(v, sp):
    m = D["nb"][sp]
    ll = [math.log(m["prior"][c]) + sum(
        -0.5 * math.log(2 * math.pi * m["var"][c][i]) - (x - m["mean"][c][i]) ** 2 / (2 * m["var"][c][i])
        for i, x in enumerate(v)) for c in range(3)]
    mx = max(ll)
    e = [math.exp(l - mx) for l in ll]
    z = sum(e)
    p = [x / z for x in e]
    return p, p.index(max(p))

def bar(pcts):
    return [{"w": p, "color": COL[i], "label": short(N[i]), "txt": f"{p:.1f}"} for i, p in enumerate(pcts)]

def cm_ctx(cm):
    mx = max(max(r) for r in cm) or 1
    rows = [(short(N[i]), [(c, f"rgba(255,193,7,{c / mx * .75:.2f})", "#111" if c / mx > .55 else "#fff") for c in r])
            for i, r in enumerate(cm)]
    return {"head": [short(n) for n in N], "rows": rows}

# ---------- hasil & info ----------
def result(name, x, extra):
    if name == "regresi":
        c = [r[1] * x[i] for i, r in enumerate(REG)]
        p = B0 + sum(c)
        rows = [("Nilai dasar (intercept)", signed(B0))] + [(r[0], signed(c[i])) for i, r in enumerate(REG)]
        return dict(kind="regresi", price=fm(p), miliar=f"{p / 1000:.2f}".replace(".", ","),
                    lo=fm(p - 90.7), hi=fm(p + 90.7), rows=rows,
                    warn=warn_count(x, [(r[2], r[3]) for r in REG]))
    w = warn_count(x, [(r[1], r[2]) for r in IRIS])
    if name == "knn":
        k = extra
        nb, votes, best = knn(x, k)
        return dict(kind="knn", best=N[best], color=COL[best], top=votes[best], k=k,
                    bar=bar([v / k * 100 for v in votes]), warn=w,
                    nb=[dict(n=j + 1, sp=short(N[t["l"]]), vals=[f"{v:.1f}" for v in D["rows"][t["i"]]], d=f"{t['d']:.3f}")
                        for j, t in enumerate(nb)])
    p, best = nb_pred(x, extra)
    pc = [v * 100 for v in p]
    return dict(kind="nb", best=N[best], color=COL[best], top=f"{pc[best]:.1f}", bar=bar(pc), warn=w)

def info(name, a=None):
    if name == "regresi":
        return dict(kind="regresi", reg=[(r[0], f"{'+' if r[1] > 0 else '−'}{abs(r[1]):.3f}", f"{r[2]} – {r[3]}") for r in REG])
    if name == "knn":
        k = a if isinstance(a, int) and 1 <= a <= 20 else 5
        return dict(kind="knn", k=k, acc=f"{D['acc'][k - 1] * 100:.1f}", cm=cm_ctx(D["cms"][str(k)]),
                    spark=[dict(h=max(8, (v - .9) / .1 * 100), on=i + 1 == k, t=f"K={i + 1}: {v * 100:.1f}%") for i, v in enumerate(D["acc"])])
    sp = a if a in D["nb"] else "0.2"
    m = D["nb"][sp]; cm = m["cm"]
    col = lambda j: sum(r[j] for r in cm); rw = lambda i: sum(cm[i]); tot = sum(map(sum, cm))
    rows = [dict(sp=short(n), prior=f"{m['prior'][c]:.2f}",
                 ms=[f"{u:.2f}±{math.sqrt(m['var'][c][i]):.2f}" for i, u in enumerate(m["mean"][c])],
                 prec=f"{cm[c][c] / (col(c) or 1):.2f}", rec=f"{cm[c][c] / (rw(c) or 1):.2f}") for c, n in enumerate(N)]
    return dict(kind="nb", acc=f"{m['acc'] * 100:.1f}", split="120 / 30" if tot == 30 else "90 / 60", rows=rows, cm=cm_ctx(cm))

# ---------- route ----------
@app.route("/")
def home():
    return redirect(url_for("page", name="regresi"))

@app.route("/style.css")
def css():  # di Vercel file ini dilayani CDN dari public/; route ini untuk jalan lokal
    return send_from_directory(BASE / "public", "style.css")

@app.route("/<name>", methods=["GET", "POST"])
def page(name):
    if name not in PAGES:
        abort(404)
    pg, fields = PAGES[name], PAGES[name]["fields"]
    form = request.form if request.method == "POST" else {}
    err = res = None
    a = None
    if request.method == "POST":
        n = pg["nv"]
        try:
            x = [float(form.get(f"i{i}", "").strip().replace(",", ".")) for i in range(n)]
            if not all(map(math.isfinite, x)):
                raise ValueError
        except ValueError:
            x = None
            err = "Lengkapi semua kolom dengan angka."
        if x is not None and any(v < 0 for v in x):
            err = "Nilai tidak boleh negatif."
        if not err and name == "knn":
            try:
                kv = float(form.get(f"i{n}", "").strip().replace(",", "."))
                ok = kv.is_integer() and 1 <= kv <= 20
            except ValueError:
                ok = False
            if ok:
                a = int(kv)
            else:
                err = "K harus bilangan bulat 1 sampai 20."
        if not err and name == "nb":
            a = form.get(f"i{n}", "0.2")
            a = a if a in D["nb"] else "0.2"
        if not err:
            res = result(name, x, a)
    for i, f in enumerate(fields):
        f["cur"] = form.get(f"i{i}", f.get("value", "")) if form else f.get("value", "")
    return render_template("page.html", pages=PAGES, cur=name, pg=pg, fields=fields, err=err, res=res, info=info(name, a))

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
