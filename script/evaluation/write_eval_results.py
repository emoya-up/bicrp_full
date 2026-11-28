import argparse
import glob
import os

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt, cm

# number of visible values from start and end of sorted DataFrames
N_HEAD_TAIL = 3

def sorted_head_tail(df: pd.DataFrame, sort_by: str) -> pd.DataFrame:
    """
    Sort a clip_analysis table by the given column (descending) and keep
    only the first and last N_HEAD_TAIL rows.
    args:
        df: DataFrame with eval.py results
        sort_by: column to sort by
    returns:
        sorted DataFrame
    """
    df = df.drop(columns=["concept", "n_crops_used"], errors="ignore")
    df = df.sort_values(by=sort_by, ascending=False).reset_index(drop=True)
    return pd.concat([df.head(N_HEAD_TAIL), df.tail(N_HEAD_TAIL)])

def average_curves(dir: str, pattern: str = "*.npz"):
    """
    Load the eval_faithfulness .npz files matching `pattern` in `dir` and
    return the mean and std of their curves plus the total number of channels.
    args:
        dir: location of saved curves
        pattern: isolates the selection of a concept-flipping regime
    """
    paths = sorted(glob.glob(os.path.join(dir, pattern)))
    if not paths:
        raise SystemExit(f"no files matching {pattern} found in {dir}")
    files = [np.load(p) for p in paths]
    curves = np.stack([f['curves'] for f in files])
    return curves.mean(axis=0), curves.std(axis=0), len(files[0]['orders'])

def area_over_pert_curve(curves: dict[str, tuple[np.ndarray, np.ndarray, int]], n_features: int = 256) -> dict[int]:
    """
    Computes the area over the perturbation curve
    args:
        curves: maps a label to (accuracy, std, n_channels) as given by `average_curves`
    returns:
        dictionary containing ablation regime as keys, and aopc as values
    """
    aopc = {}
    for k, v in curves.items():
        aopc[k] = v[0][0] - (1/(n_features+1) * np.trapezoid(v[0]))

    return aopc

def average_accuracy_curves(dir: str, pattern: str = "*.npz", threshold: float = 0.6):
    """
    Loads the eval_faithfulness .npz files matching `pattern` in `dir` and turn every
    cosine similarity curve into a match indicator (similarity >= threshold). The mean
    over all samples is the accuracy curve (all pairs are genuine matches).
    args:
        dir: location of saved curves
        pattern: isolates the selection of a concept-flipping regime
        threshold: minimal cosine similarity for a positive match
    returns:
        (accuracy, std, n_channels), same layout as `average_curves`
    """
    paths = sorted(glob.glob(os.path.join(dir, pattern)))
    if not paths:
        raise SystemExit(f"no files matching {pattern} found in {dir}")
    files = [np.load(p) for p in paths]
    hits = np.stack([f['curves'] >= threshold for f in files]).astype(float)
    return hits.mean(axis=0), hits.std(axis=0), len(files[0]['orders'])

def area_over_acc_curve(curves: dict[str, tuple[np.ndarray, np.ndarray, int]]) -> dict[str, float]:
    """
    Computes the area over the accuracy curve, i.e. the initial accuracy minus the
    mean accuracy over the ablation range (trapezoidal rule, x normalized to [0, 1])
    args:
        curves: maps a label to (accuracy, std, n_channels) as given by `average_accuracy_curves`
    returns:
        dictionary containing ablation regime as keys, and aoac as values
    """
    aoac = {}
    for k, (acc, _, _) in curves.items():
        aoac[k] = acc[0] - np.trapezoid(acc, dx=1 / (len(acc) - 1))

    return aoac

def plot_accuracy(curves: dict[str, tuple[np.ndarray, np.ndarray, int]], out: str | None = None):
    """
    Plots the match accuracy against the percentage of flipped channels (0-100%).
    The std is shaded around each curve and the area over it is reported in the legend.
    args:
        curves: maps a label to (accuracy, std, n_channels) as given by `average_accuracy_curves`
        out:    file to save plot in
    """
    colors = cm.viridis(np.linspace(0.1, 0.6, len(curves)))
    aoac = area_over_acc_curve(curves)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for color, (label, (acc, std, n_channels)) in zip(colors, curves.items()):
        x = 100 * np.arange(len(acc)) / n_channels
        keep = x <= 100
        x, a, s = x[keep], acc[keep], std[keep]
        ax.plot(x, a, color=color, label=f"{label} ($AOAC =$ {aoac[label]:.3f})")
        ax.fill_between(x, np.clip(a - s, 0, 1), np.clip(a + s, 0, 1), color=color, alpha=0.2)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("flipped channels (%)")
    ax.set_ylabel("accuracy")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=200)
    else:
        plt.show()

def plot_faithfulness(curves: dict[str, tuple[np.ndarray, np.ndarray, int]], out: str | None = None):
    """
    Plot cosine similarity against the percentage of flipped channels (0-100%).
    args:
        curves: maps a label to (mean, std, n_channels) as given by `average_curves`
        out:    file to save plot in
    """

    colors = cm.viridis(np.linspace(0.1, 0.6, len(curves)))
    fig, ax = plt.subplots(figsize=(5, 3.5))
    i=0
    for label, (mean, std, n_channels) in curves.items():
        x = 100 * np.arange(len(mean)) / n_channels
        keep = x <= 100
        x, m, s = x[keep], mean[keep], std[keep]
        ax.plot(x, m, color=colors[i], label=label)
        ax.fill_between(x, m - s, m + s, color=colors[i], alpha=0.2)
        i += 1
    ax.set_xlim(0, 100)
    ax.set_xlabel("flipped channels (%)")
    ax.set_ylabel("cosine similarity")
    ax.grid(alpha=0.3)
    ax.legend()

    aopc = area_over_pert_curve(curves, n_features=mean.shape[0])
    ax.text(25, 0.92, "$AOPC_{channel}(random) =$ " + f"{aopc["random order"]:.3f}", fontdict={"fontsize" : 8})
    ax.text(20, 0.64, "$AOPC_{channel}(BiCRP) =$ " + f"{aopc["BiCRP order"]:.3f}", fontdict={"fontsize" : 8})

    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=200)
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-d", "--dir", default="results", help="directory containing clip_analysis*.csv files")
    parser.add_argument("-o", "--out", default=None, help="output .tex file (default: print to stdout)")
    parser.add_argument("-f", "--faithfulness", default=None, metavar="PREFIX",
                        help="plot results/faithfulness/PREFIX_<idx>.npz (and PREFIX_random_<idx>.npz) and exit")
    parser.add_argument("--fig", default=None, help="output figure path for --faithfulness (default: show)")
    args = parser.parse_args()

    if args.faithfulness:
        fdir = os.path.join(args.dir, "faithfulness")
        curves = {"BiCRP order": average_curves(fdir, f"{args.faithfulness}_[0-9]*.npz")}
        if glob.glob(os.path.join(fdir, f"{args.faithfulness}_random_*.npz")):
            curves["random order"] = average_curves(fdir, f"{args.faithfulness}_random_*.npz")
        plot_faithfulness(curves, args.fig)

        acc_curves = {"BiCRP order": average_accuracy_curves(fdir, f"{args.faithfulness}_[0-9]*.npz")}
        if glob.glob(os.path.join(fdir, f"{args.faithfulness}_random_*.npz")):
            acc_curves["random order"] = average_accuracy_curves(fdir, f"{args.faithfulness}_random_*.npz")
        plot_accuracy(acc_curves, args.fig and args.fig.replace(".png", "_accuracy.png"))

    csv_paths = sorted(glob.glob(os.path.join(args.dir, "clip_analysis*.csv")))
    if not csv_paths:
        raise SystemExit(f"no clip_analysis*.csv files found in {args.dir}")

    latex_tables = []
    for path in csv_paths:
        name = os.path.splitext(os.path.basename(path))[0]
        raw_df = pd.read_csv(path)
        for sort_by in ("CLIP-similarity", "CLIP-polysemanticity"):
            df = sorted_head_tail(raw_df, sort_by)
            caption = f"{name.replace('_', ' ')} sorted by {sort_by}"
            label = f"tab:{name}_{sort_by.lower().replace('-', '_')}"
            latex_tables.append(
                df.to_latex(index=False, float_format="%.4f", caption=caption, label=label)
            )
        
        # also describe the tables
        print(path)
        print(raw_df.drop(columns=["concept", "Unnamed: 0", "n_crops_used"]).describe().to_latex())

    output = "\n\n".join(latex_tables)

    if args.out:
        with open(args.out, "w") as f:
            f.write(output)
    else:
        print(output)


if __name__ == "__main__":
    main()
