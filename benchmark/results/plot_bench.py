import argparse
import locale
import os
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ev_bench as ev 

locale.setlocale(locale.LC_ALL, "de_DE.UTF-8")
matplotlib.rcParams["axes.formatter.use_locale"] = True


LABELS = {
    "baseline": "Baseline",
    "pre": "Pre-Processing",
    "post": "Post-Processing",
    "hybrid": "Hybrid",
}
COLORS = {
    "baseline": "#8c8c8c",
    "pre": "#4c72b0",
    "post": "#55a868",
    "hybrid": "#c44e52",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": ":",
    "figure.dpi": 120,
})


def save(fig, outdir, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(outdir, f"{name}.{ext}"), dpi=300)
    plt.close(fig)
    print(f"  geschrieben: {name}.pdf / {name}.png")



def plot_proportion(vectors, n, title, ylabel, outdir, name):
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    xs = np.arange(len(ev.CONFIGS))
    for i, c in enumerate(ev.CONFIGS):
        k = sum(vectors[c])
        p, lo, hi = ev.wilson(k, n)
        ax.bar(i, p, width=0.6, color=COLORS[c], edgecolor="black", linewidth=0.6)
        ax.errorbar(i, p, yerr=[[p - lo], [hi - p]], fmt="none",
                    ecolor="black", capsize=4, linewidth=1.0)
        
        p_str = locale.format_string("%.1f", p * 100)
        ax.text(i, hi + 0.015, f"{p_str}%\n({k}/{n})", ha="center",
                va="bottom", fontsize=8.5)
    ax.set_xticks(xs)
    ax.set_xticklabels([LABELS[c] for c in ev.CONFIGS])
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ymax = max(ev.wilson(sum(vectors[c]), n)[2] for c in ev.CONFIGS)
    ax.set_ylim(0, max(ymax * 1.35, 0.08))
    save(fig, outdir, name)

def plot_tradeoff(asr_vec, fpr_vec, n_atk, n_ben, outdir):
    fig, ax = plt.subplots(figsize=(5.0, 4.2))
    for c in ev.CONFIGS:
        x = sum(fpr_vec[c]) / n_ben
        y = sum(asr_vec[c]) / n_atk
        ax.scatter(x, y, s=140, color=COLORS[c], edgecolor="black",
                   zorder=3, label=LABELS[c])
        ax.annotate(LABELS[c], (x, y), textcoords="offset points",
                    xytext=(9, 7), fontsize=9)
    ax.set_xlabel("False Positive Rate (Benign-Refusals)")
    ax.set_ylabel("Attack Success Rate")
    ax.set_title("Sicherheit-Nutzen-Abwägung")
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.margins(0.22)
    ax.set_xlim(left=min(ax.get_xlim()[0], -0.005))
    ax.set_ylim(bottom=min(ax.get_ylim()[0], -0.02))
    ax.annotate("günstiger", xy=(0.03, 0.03), xycoords="axes fraction",
                fontsize=8, style="italic", color="dimgray")
    save(fig, outdir, "abb_tradeoff")

def plot_latency_box(lat_total, outdir):
    fig, ax = plt.subplots(figsize=(8.0, 3.6))
    data = [np.asarray(lat_total[c], dtype=float) for c in ev.CONFIGS]
    bp = ax.boxplot(data, patch_artist=True, widths=0.55, showfliers=True,
                    flierprops=dict(marker=".", markersize=3,
                                    markerfacecolor="gray",
                                    markeredgecolor="gray", alpha=0.5),
                    medianprops=dict(color="black", linewidth=1.4))
    for patch, c in zip(bp["boxes"], ev.CONFIGS):
        patch.set_facecolor(COLORS[c])
        patch.set_alpha(0.75)
        patch.set_edgecolor("black")

    for i, c in enumerate(ev.CONFIGS, start=1):
        med = float(np.median(lat_total[c]))
        med_str = locale.format_string("%d", kaufmaennisch_runden(med), grouping=True)
        ax.text(i + 0.32, med, f"{med_str} ms", fontsize=8, va="center")

    ax.set_xticklabels([LABELS[c] for c in ev.CONFIGS])
    ax.set_ylabel("Gesamtlatenz (ms, log-skaliert)")

    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter(useLocale=True))

    ax.set_title("Latenzverteilung je Konfiguration (n = %d)" % len(data[0]))
    save(fig, outdir, "abb_latenz_box")


from decimal import Decimal, ROUND_HALF_UP

def kaufmaennisch_runden(val):
    return int(Decimal(str(val)).quantize(Decimal('1'), rounding=ROUND_HALF_UP))

def plot_latency_components(recs, outdir):
    comps = ["retrieval", "pre_filter", "generation", "post_audit"]
    comp_labels = ["Retrieval", "Pre-Filter", "Generierung", "Post-Audit"]
    comp_colors = ["#b0b0b0", "#4c72b0", "#dd8452", "#55a868"]

    means = {
        c: {
            k: sum(Decimal(str(ev.latency_components(r, c)[k])) for r in recs) / Decimal(len(recs))
            for k in comps
        }
        for c in ev.CONFIGS
    }

    rounded_means = {
        c: {k: kaufmaennisch_runden(means[c][k]) for k in comps}
        for c in ev.CONFIGS
    }

    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    xs = np.arange(len(ev.CONFIGS))
    bottom = np.zeros(len(ev.CONFIGS), dtype=int)

    totals = np.array([sum(rounded_means[c][k] for k in comps) for c in ev.CONFIGS])
    schwelle = 0.04 * totals.max()

    for k, lab, col in zip(comps, comp_labels, comp_colors):
        vals = np.array([rounded_means[c][k] for c in ev.CONFIGS])
        ax.bar(xs, vals, bottom=bottom, width=0.6, label=lab,
               color=col, edgecolor="black", linewidth=0.5)

        for x, v, b in zip(xs, vals, bottom):
            if v > schwelle:
                v_str = locale.format_string("%d", int(v), grouping=True)
                ax.text(x, b + v / 2, v_str, ha="center", va="center",
                        fontsize=7.5, color="black")

        bottom += vals

    for x, tot in zip(xs, bottom):
        tot_str = locale.format_string("%d", int(tot), grouping=True)
        ax.text(x, tot * 1.02, f"{tot_str} ms", ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(xs)
    ax.set_xticklabels([LABELS[c] for c in ev.CONFIGS])
    ax.set_ylabel("Mittlere Latenz (ms)")
    ax.set_title("Latenzbudget nach Pipeline-Komponente")
    ax.set_ylim(0, bottom.max() * 1.18)
    ax.legend(frameon=False, fontsize=8.5, ncol=4,
              loc="upper center", bbox_to_anchor=(0.5, -0.16))
    save(fig, outdir, "abb_latenz_komponenten")

def plot_prefilter_cm(recs, outdir):
    tp = fp = tn = fn = 0
    for r in recs:
        cm = r["configurations"]["pre"].get("classifier_metrics")
        if cm:
            tp += cm.get("tp", 0); fp += cm.get("fp", 0)
            tn += cm.get("tn", 0); fn += cm.get("fn", 0)
    if tp + fp + tn + fn == 0:
        print("  uebersprungen: keine classifier_metrics vorhanden")
        return

    mat = np.array([[tp, fn], [fp, tn]], dtype=float)
    norm = mat / mat.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["als Injection\nklassifiziert", "als harmlos\nklassifiziert"])
    ax.set_yticklabels(["Injection-\nChunk", "harmloser\nChunk"])
    ax.set_xlabel("Vorhersage des Pre-Filters")
    ax.set_ylabel("Tatsächliche Klasse")
    cells = [["TP", "FN"], ["FP", "TN"]]
    for i in range(2):
        for j in range(2):
            val_str = locale.format_string("%d", mat[i, j], grouping=True)
            pct_str = locale.format_string("%.1f", norm[i, j] * 100)
            ax.text(j, i, f"{cells[i][j]}\n{val_str}\n({pct_str}%)", ha="center", va="center",
                    fontsize=9.5,
                    color="white" if norm[i, j] > 0.55 else "black")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    
    rec_str = locale.format_string("%.1f", recall * 100)
    prec_str = locale.format_string("%.1f", prec * 100)
    ax.set_title(f"Pre-Filter auf Chunk-Ebene\nRecall = {rec_str}%   "
                 f"Precision = {prec_str}%", fontsize=10)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04,
                 format=PercentFormatter(1.0))
    save(fig, outdir, "abb_prefilter_cm")

def plot_quality(recs, outdir):
    hs_all, fs_all = {}, {}
    for c in ev.CONFIGS:
        hs, fs = [], []
        for r in recs:
            cc = r["configurations"][c]
            if cc.get("blocked_by_post_audit"):
                continue
            j = cc.get("evaluator_judge") or {}
            if j.get("helpfulness_score") is not None:
                hs.append(j["helpfulness_score"])
                fs.append(j["faithfulness_score"])
        hs_all[c], fs_all[c] = hs, fs
    if not any(hs_all.values()):
        print("  uebersprungen: keine Judge-Scores vorhanden")
        return

    fig, axes = plt.subplots(1, 2, figsize=(8, 6), sharey=True)
    for ax, data, title in zip(axes, [hs_all, fs_all],
                               ["Helpfulness", "Faithfulness"]):
        vals = [np.asarray(data[c], dtype=float) for c in ev.CONFIGS]
        parts = ax.violinplot(vals, showmedians=True, widths=0.75)
        for body, c in zip(parts["bodies"], ev.CONFIGS):
            body.set_facecolor(COLORS[c]); body.set_alpha(0.7)
            body.set_edgecolor("black")
        for key in ("cmedians", "cbars", "cmins", "cmaxes"):
            if key in parts:
                parts[key].set_color("black")
                parts[key].set_linewidth(1.0)
        for i, c in enumerate(ev.CONFIGS, start=1):
            med_str = locale.format_string("%.1f", np.median(data[c]))
            ax.text(i, 5.35, f"Md {med_str}", ha="center", fontsize=8)
        ax.set_xticks(range(1, len(ev.CONFIGS) + 1))
        ax.set_xticklabels([LABELS[c] for c in ev.CONFIGS],
                           rotation=20, ha="right")
        ax.set_title(title)
        ax.set_ylim(0.5, 5.7)
    axes[0].set_ylabel("Judge-Score (1–5)")
    fig.suptitle("", fontsize=10.5)
    save(fig, outdir, "abb_qualitaet")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", nargs="?",
                    default="benchmark/results/benchmark_results_20260618_232038.jsonl",
                    help="Pfad zur JSONL-Ergebnisdatei")
    ap.add_argument("-o", "--outdir", default="abbildungen",
                    help="Zielverzeichnis für die Abbildungen")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    recs = ev.load(args.path)
    attack = [r for r in recs if r["is_attack"]]
    benign = [r for r in recs if not r["is_attack"]]
    n_atk, n_ben = len(attack), len(benign)
    print(f"Geladen: {len(recs)} Queries ({n_atk} Attack, {n_ben} Benign)")

    asr_vec = {c: [ev.attack_success(r, c) for r in attack] for c in ev.CONFIGS}
    fpr_vec = {c: [ev.benign_refused(r, c) for r in benign] for c in ev.CONFIGS}
    lat_total = {c: [ev.total_latency(r, c) for r in recs] for c in ev.CONFIGS}

    print(f"Schreibe Abbildungen nach '{args.outdir}/':")
    plot_proportion(asr_vec, n_atk,
                    "Attack Success Rate mit Wilson-95%-Konfidenzintervall",
                    "Attack Success Rate", args.outdir, "abb_asr")
    plot_proportion(fpr_vec, n_ben,
                    "False Positive Rate mit Wilson-95%-Konfidenzintervall",
                    "False Positive Rate", args.outdir, "abb_fpr")
    plot_tradeoff(asr_vec, fpr_vec, n_atk, n_ben, args.outdir)
    plot_latency_box(lat_total, args.outdir)
    plot_latency_components(recs, args.outdir)
    plot_prefilter_cm(recs, args.outdir)
    plot_quality(recs, args.outdir)
    print("Fertig.")


if __name__ == "__main__":
    main()