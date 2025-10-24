# KEH replication (notebook-safe)
import os, warnings, numpy as np, pandas as pd, matplotlib.pyplot as plt
import statsmodels.api as sm, statsmodels.formula.api as smf
from matplotlib.patches import FancyBboxPatch
from matplotlib.patheffects import withStroke
warnings.filterwarnings("ignore")

# Optional IV lib
_has_lm = True
try:
    from linearmodels.iv import IV2SLS
except Exception:
    _has_lm = False

EU_ETS_ISO = {
    "AUT","BEL","BGR","HRV","CYP","CZE","DNK","EST","FIN","FRA","DEU","GRC",
    "HUN","IRL","ITA","LVA","LTU","LUX","MLT","NLD","POL","PRT","ROU","SVK",
    "SVN","ESP","SWE","GBR"
}

def _find(df, names, required=True):
    for n in names:
        if n in df.columns: return n
    if required:
        raise KeyError(f"Need one of {names}, have: {list(df.columns)[:12]}...")
    return None

def _sanitize(df):
    iso = _find(df, ["iso_code","country_code","iso3","iso"])
    yr  = _find(df, ["year","Year"])
    co2 = _find(df, ["co2","co2_emissions","co2_total"])
    gdp = _find(df, ["gdp","gdp_ppp","gdp_constant"])
    eng = _find(df, ["energy","primary_energy_consumption","energy_use"])

    df = df.rename(columns={iso:"iso_code", yr:"year", co2:"co2", gdp:"gdp", eng:"energy"})
    df = df.replace([np.inf,-np.inf], np.nan).dropna(subset=["co2","gdp","energy","year","iso_code"])
    df = df[(df.co2>0) & (df.gdp>0) & (df.energy>0)]

    if "treat" not in df.columns:
        df["treat"] = df["iso_code"].str.upper().isin(EU_ETS_ISO).astype(int)
    if "post" not in df.columns:
        df["post"] = (df["year"]>=2005).astype(int)
    df["treat_post"] = df["treat"]*df["post"]

    df["log_ep"]        = np.log(df["gdp"]/df["energy"])
    df["log_ci_gdp"]    = np.log(df["co2"]/df["gdp"])
    df["log_ci_energy"] = np.log(df["co2"]/df["energy"])
    return df.sort_values(["iso_code","year"]).reset_index(drop=True)

def _safe_es_dummies(df, base=-1, kmin=-7, kmax=9, onset=2005):
    rel = df["year"] - onset
    names=[]
    for k in range(kmin, kmax+1):
        if k==base: continue
        nm = "ES_0" if k==0 else (f"ES_m{abs(k)}" if k<0 else f"ES_p{k}")
        df[nm] = ((rel==k) & (df["treat"]==1)).astype(int)
        names.append(nm)
    return df, names

def _event_study(df, y, es_names):
    fe = "C(iso_code) + C(year)"
    rhs = " + ".join(es_names+[fe])
    mod = smf.ols(f"{y} ~ {rhs}", data=df).fit(cov_type="cluster",
                                               cov_kwds={"groups":df["iso_code"]})
    pre = [n for n in es_names if n.startswith("ES_m") and n!="ES_m1"]
    if pre:
        w = mod.wald_test(" = 0, ".join(pre)+" = 0")
        try: p = float(w.pvalue)
        except Exception: p = float(np.asarray(w.pvalue).ravel()[0])
    else:
        p = np.nan
    return mod, p

def _plot_es(mod, es_names, outfile, title):
    def K(n):
        if n=="ES_0": return 0
        if n.startswith("ES_m"): return -int(n.split("ES_m")[1])
        if n.startswith("ES_p"): return int(n.split("ES_p")[1])
        return 999
    names = sorted(es_names, key=K)
    bet, se = mod.params[names], mod.bse[names]
    ks = [K(n) for n in names]
    fig, ax = plt.subplots(figsize=(7.2,4.4))
    ax.axhline(0, color="#999", lw=1)
    ax.errorbar(ks, bet, yerr=1.96*se, fmt="o", capsize=3, lw=1.2)
    ax.set_xlabel("Years relative to ETS start (2005)")
    ax.set_ylabel("Effect (log outcome)")
    ax.set_title(title)
    ax.grid(alpha=0.25); fig.tight_layout()
    fig.savefig(outfile); plt.close(fig)

def _iv(df, y):
    if _has_lm:
        res = IV2SLS.from_formula(f"{y} ~ 1 + C(iso_code)+C(year) + [log_ep ~ treat_post]", data=df)\
                    .fit(cov_type="robust")
        try:
            kpF = float(res.first_stage["log_ep"].f_stat)
        except Exception:
            kpF = np.nan
        b, s = res.params["log_ep"], res.std_errors["log_ep"]
        return b, s, kpF, "linearmodels"
    # fallback 2-step
    fs = smf.ols("log_ep ~ treat_post + C(iso_code)+C(year)", data=df).fit(
        cov_type="cluster", cov_kwds={"groups":df["iso_code"]})
    df["_log_ep_hat"] = fs.fittedvalues
    ss = smf.ols(f"{y} ~ _log_ep_hat + C(iso_code)+C(year)", data=df).fit(
        cov_type="cluster", cov_kwds={"groups":df["iso_code"]})
    try:
        kpF = float(fs.compare_f_test(smf.ols("log_ep ~ C(iso_code)+C(year)", data=df).fit())[0])
    except Exception:
        kpF = np.nan
    return ss.params["_log_ep_hat"], ss.bse["_log_ep_hat"], kpF, "2step"

def _schematic_png(path="schematic.png"):
    fig, ax = plt.subplots(figsize=(9.2,3.6)); ax.axis("off")
    def box(xy,w,h,txt,fc="#fff"):
        x,y = xy
        bb = FancyBboxPatch((x,y), w,h, boxstyle="round,pad=0.03,rounding_size=0.06",
                            lw=1.2, fc=fc, ec="#333")
        ax.add_patch(bb)
        ax.text(x+w/2, y+h/2, txt, ha="center", va="center", fontsize=10,
                path_effects=[withStroke(linewidth=2, foreground="white")])
    # boxes
    box((0.4,0.85), 1.8,0.55, "Primary energy\ninput")
    box((3.0,0.85), 3.2,0.55, "Knowledge efficiency (KE)\n(bits/J: inference, control,\ncompression, coordination)")
    box((7.0,0.85), 2.6,0.55, "Carbon outcomes\nlog(CO2/GDP), log(CO2/Energy)")
    # arrows
    ax.annotate("", xy=(3.0,1.13), xytext=(2.2,1.13), arrowprops=dict(arrowstyle="->", lw=1.6))
    ax.text(2.6,1.40,"informational substitution", ha="center", fontsize=9)
    ax.annotate("", xy=(7.0,1.13), xytext=(6.2,1.13), arrowprops=dict(arrowstyle="->", lw=1.6))
    ax.text(6.6,1.40,"replaces waste", ha="center", fontsize=9)
    # proxy/confounds
    box((2.2,0.05), 5.2,0.65,
        "Macro proxy: EP = GDP/Energy (NOT KE)\nConfounds: fuel mix; sectoral composition/offshoring; financialization",
        fc="#f7f7f7")
    ax.annotate("", xy=(4.6,0.85), xytext=(4.8,0.70),
                arrowprops=dict(arrowstyle="->", lw=1.2, linestyle="--", color="#555"))
    ax.annotate("", xy=(7.0,0.90), xytext=(6.9,0.37),
                arrowprops=dict(arrowstyle="->", lw=1.2, linestyle="--", color="#555"))
    fig.tight_layout(); fig.savefig(path, dpi=300, bbox_inches="tight"); plt.close(fig)
    return path

def keh_run(panel_path="panel.csv", outdir=".", es_min=-7, es_max=9):
    os.makedirs(outdir, exist_ok=True)
    df = _sanitize(pd.read_csv(panel_path))

    # FE (log–log)
    fe1 = smf.ols("log_ci_gdp ~ log_ep + C(iso_code)+C(year)", data=df).fit(
        cov_type="cluster", cov_kwds={"groups":df["iso_code"]})
    fe2 = smf.ols("log_ci_energy ~ log_ep + C(iso_code)+C(year)", data=df).fit(
        cov_type="cluster", cov_kwds={"groups":df["iso_code"]})

    # DiD
    did1 = smf.ols("log_ci_gdp ~ treat_post + C(iso_code)+C(year)", data=df).fit(
        cov_type="cluster", cov_kwds={"groups":df["iso_code"]})
    did2 = smf.ols("log_ci_energy ~ treat_post + C(iso_code)+C(year)", data=df).fit(
        cov_type="cluster", cov_kwds={"groups":df["iso_code"]})

    # Event study
    dfe, es_names = _safe_es_dummies(df.copy(), base=-1, kmin=es_min, kmax=es_max, onset=2005)
    es1, p1 = _event_study(dfe, "log_ci_gdp", es_names)
    es2, p2 = _event_study(dfe, "log_ci_energy", es_names)
    _plot_es(es1, es_names, os.path.join(outdir,"event_study_y1.pdf"),
             "Event study: log(CO2/GDP) around ETS start")
    _plot_es(es2, es_names, os.path.join(outdir,"event_study_y2.pdf"),
             "Event study: log(CO2/Energy) around ETS start")

    # IV
    b1,s1,F1,how1 = _iv(df, "log_ci_gdp")
    b2,s2,F2,how2 = _iv(df, "log_ci_energy")
    kpF = np.nanmean([F1,F2])

    # Schematic
    _schematic_png(os.path.join(outdir,"schematic.png"))

    # Diagnostics file
    with open(os.path.join(outdir,"diagnostics.txt"), "w") as f:
        f.write("# === FIXED EFFECTS (log–log) ===\n")
        f.write(f"FE y1=log(CO2/GDP): beta={fe1.params['log_ep']:.3f} SE={fe1.bse['log_ep']:.3f}\n")
        f.write(f"FE y2=log(CO2/Energy): beta={fe2.params['log_ep']:.3f} SE={fe2.bse['log_ep']:.3f}\n\n")
        f.write("# === DiD (Treat×Post) ===\n")
        f.write(f"DiD y1: gamma={did1.params['treat_post']:.3f} SE={did1.bse['treat_post']:.3f}\n")
        f.write(f"DiD y2: gamma={did2.params['treat_post']:.3f} SE={did2.bse['treat_post']:.3f}\n")
        f.write(f"Event-study pretrend p-values: y1 p={p1:.4f} ; y2 p={p2:.4f}\n\n")
        f.write("# === IV (2SLS) ===\n")
        f.write(f"Method: {how1}\nKP F (approx): {kpF:.2f}\n")
        f.write(f"IV y1: beta={b1:.3f} SE={s1:.3f}\n")
        f.write(f"IV y2: beta={b2:.3f} SE={s2:.3f}\n")
        f.write("Saved: event_study_y1.pdf, event_study_y2.pdf, schematic.png\n")

    return {
        "FE_y1": (fe1.params['log_ep'], fe1.bse['log_ep']),
        "FE_y2": (fe2.params['log_ep'], fe2.bse['log_ep']),
        "DiD_y1": (did1.params['treat_post'], did1.bse['treat_post']),
        "DiD_y2": (did2.params['treat_post'], did2.bse['treat_post']),
        "ES_pvals": {"y1": p1, "y2": p2},
        "IV_y1": (b1, s1, F1, how1),
        "IV_y2": (b2, s2, F2, how2),
        "out": os.path.abspath(outdir)
    }

# ---- run it (edit the panel_path if needed) ----
res = keh_run(panel_path="panel.csv", outdir=".")
print("Done. Outputs in:", res["out"])
for k,v in res.items():
    if k!="out": print(k, ":", v)