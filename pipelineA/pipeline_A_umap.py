"""
UMAP --> to see the scikit learn decision boundary

source: https://umap-learn.readthedocs.io/en/latest/
umap is a dimension reduction technique that can be used for visualization

3 assumptions of the data:
The data is uniformly distributed on Riemannian manifold;
The Riemannian metric is locally constant (or can be approximated as such);
The manifold is locally connected.

features are already standardized


"""
import argparse
import matplotlib.pyplot as plt
import pandas as pd
import umap
color_map= {
    'Class 0: Selective': '#1f77b4',
    'Class 1: Pure Hemolytic': '#2ca02c',
    'Class 2: Both Active/Toxic': '#d62728',
    'Class 3: Inactive': '#999999'
}
plot_order = ['Class 0: Selective','Class 1: Pure Hemolytic','Class 3: Inactive', 'Class 2: Both Active/Toxic']
# hardcoded
n_neighbors=15 #local vs global manifold structure, assume local flat patch
seed = 42 #reproducibility
META = ["SequenceIndex", "Sequence", "Class", "log10hc50", "log10mic", "Split"]
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--features")
    p.add_argument("--labels")
    p.add_argument("--label-col", default="Class")
    p.add_argument("--drop-cols", nargs="*", default=META)
    args=p.parse_args()
    df= pd.read_csv(args.features)
    y= (pd.read_csv(args.labels) if args.labels else df)[args.label_col].to_numpy()
    drop = set(args.drop_cols) | {args.label_col}
    X = df.drop(columns=[c for c in drop if c in df.columns]).select_dtypes("number")

    emb = umap.UMAP(n_neighbors=n_neighbors, random_state=seed).fit_transform(X)
    fig, ax = plt.subplots(figsize=(7, 6))
    for cls in plot_order:
        m = y == cls
        ax.scatter(emb[m, 0], emb[m, 1], s=6, c=color_map[cls], label=cls,
                   alpha=0.6, linewidths=0)
    ax.set_xlabel("UMAP1")
    ax.set_ylabel("UMAP2")
    ax.set_title(f"UMAP (n_neighbors={n_neighbors})")
    ax.legend(markerscale=2, frameon=False)
    fig.tight_layout()
    fig.savefig("umap_projection_nov30.png", dpi=200)

    print("done")
if __name__ == "__main__":
    main()
