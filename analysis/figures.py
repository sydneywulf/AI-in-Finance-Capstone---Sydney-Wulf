"""Manuscript figures 1-4 (black and white)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def fig1():
    # Figure 1: measurement pipeline
    from matplotlib.patches import FancyBboxPatch
    steps = [("10-K Item 1\n7,899 filings\nFY2020–25", ""), ("Parse & phrases\nspaCy lemmas,\n2 phrase passes", ""),
             ("word2vec\n300 dims, window 5\n2.3M sentences", ""), ("Seed expansion\n7 AI / 6 digital seeds\ntop 500 each", ""),
             ("Removal rule,\nblind N rule,\ncuration (N = 50)", ""), ("Dictionaries\n40 AI / 29 digital\nwords", ""),
             ("tf-idf per 1,000\nwords, winsorised,\nstandardised", ""), ("Human audit\n125 sentences,\n2 raters", "")]
    fig, ax = plt.subplots(figsize=(7.2, 2.6)); ax.axis("off"); ax.set_xlim(0, 4); ax.set_ylim(0, 2)
    for i, (txt, _) in enumerate(steps):
        x, y = (i % 4) + 0.08, 1.1 if i < 4 else 0.1
        ax.add_patch(FancyBboxPatch((x, y), 0.84, 0.78, boxstyle="round,pad=0.02", fc="white", ec="black", lw=0.8))
        ax.text(x + 0.42, y + 0.39, txt, ha="center", va="center", fontsize=7.5)
        if i % 4 < 3: ax.annotate("", xy=(x + 1.0, y + 0.39), xytext=(x + 0.86, y + 0.39), arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.annotate("", xy=(0.5, 0.9), xytext=(3.5, 1.08), arrowprops=dict(arrowstyle="->", lw=0.8, connectionstyle="arc3,rad=0"))
    fig.tight_layout(); fig.savefig("outputs/figures/fig1_pipeline.png", dpi=200)


def fig2():
    # Figure 2: share of firms mentioning AI and digital terms
    s = pd.read_parquet("data/processed/scores.parquet").query("variant == 'main'")
    g = s.groupby("fy").agg(ai=("ai_count", lambda x: (x > 0).mean() * 100), dig=("digital_count", lambda x: (x > 0).mean() * 100))
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(g.index, g.ai, "k-o", label="AI dictionary"); ax.plot(g.index, g.dig, "k--s", mfc="white", label="Digital dictionary")
    ax.axvline(2021.5, color="grey", lw=0.8, ls=":"); ax.text(2021.55, 5, "ChatGPT release\n(30 Nov 2022)", fontsize=8, color="0.3")
    ax.set_ylim(0, 70); ax.set_ylabel("% of firms with at least one match"); ax.set_xlabel("Fiscal year of the 10-K")
    ax.legend(frameon=False, loc="upper left"); fig.tight_layout(); fig.savefig("outputs/figures/fig2_prevalence.png", dpi=200)


def fig3():
    # Figure 3: year-by-year panel coefficient with 95% CI
    y = pd.read_csv("outputs/tables/dml_by_year.csv"); yr = y[y.kind == "year"].copy(); yr["group"] = yr.group.astype(float).astype(int)
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.errorbar(yr.group, yr.theta * 100, yerr=1.96 * yr.se * 100, fmt="ko", capsize=3)
    ax.axhline(0, color="k", lw=0.6); ax.axvline(2021.5, color="grey", lw=0.8, ls=":")
    ax.set_xticks(yr.group); ax.set_xlabel("Fiscal year of the 10-K (sales growth measured over the following year)")
    ax.set_ylabel("Effect on sales growth (pp per SD)"); fig.tight_layout(); fig.savefig("outputs/figures/fig3_by_year.png", dpi=200)


def fig4():
    # Figure 4: cumulative long-short portfolio returns
    m = pd.read_csv("outputs/tables/portfolio_monthly.csv").sort_values("ym")
    d = pd.to_datetime(m.ym.astype(str), format="%Y%m")
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.plot(d, ((1 + m.ew_ls).cumprod() - 1) * 100, "k-", label="Equal-weighted")
    ax.plot(d, ((1 + m.vw_ls).cumprod() - 1) * 100, "k--", label="Value-weighted")
    ax.axhline(0, color="k", lw=0.6); ax.axvline(pd.Timestamp("2022-11-30"), color="grey", lw=0.8, ls=":")
    ax.set_ylabel("Cumulative return, high minus low AI (%)"); ax.legend(frameon=False); fig.tight_layout()
    fig.savefig("outputs/figures/fig4_portfolio.png", dpi=200)


def run():
    fig1(); fig2(); fig3(); fig4()


if __name__ == "__main__":
    run()
