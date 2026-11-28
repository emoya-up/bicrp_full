import os
import torch
import clip
import random
from PIL import Image
from itertools import combinations

import argparse
import pandas as pd
import numpy as np
from torch import load as tload
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from sklearn.cluster import KMeans
import umap

#zennit imports
from zennit.composites import EpsilonGammaBox, EpsilonPlusFlat
from zennit.torchvision import VGGCanonizer

from bicrp.helper import get_layer_names, load_maximization
from bicrp.concepts import ChannelConcept
from bicrp.attribution import CondAttribution
from bicrp.visualization import FeatureVisualization
from bicrp.image import vis_opaque_img, vis_img_heatmap, vis_crop_img, imgify, plot_grid_sim

# internal
from script.data_operations.dataset import BiometricsDataset, transform, transform_norm, inverse_norm
from script.evaluation.eval import emb_polysemanticity, emb_similarity, get_clip_embedding
from models.VGGFace import VGGFace

device = "cuda" if torch.cuda.is_available() else "cpu"
clip_model, clip_preprocess = clip.load("ViT-B/32", device=device)

def cluster(concept_crops: dict[int, list[Image.Image]], n_clusters=4, thumbnail_zoom=0.18, legend=True):
    """
    clusters the feature vectors, reduces their dimensionality with umap and returns a plottable object
    """
    embeddings = {
        cid: torch.stack([get_clip_embedding(crop) for crop in crops])
        for cid, crops in concept_crops.items()
    }
    cids = list(embeddings.keys())
    V = torch.stack([embeddings[cid] for cid in cids])
    flat_images = [crop for cid in cids for crop in concept_crops[cid]]

    n_concepts, n_crops, dim = V.shape
    flat = V.reshape(-1, dim).detach().cpu().numpy()

    reducer = umap.UMAP(n_components=2)
    embedding_2d = reducer.fit_transform(flat)

    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=42).fit(flat)
    cluster_labels = kmeans.labels_

    concept_labels = np.repeat(cids, n_crops)
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]

    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    # evenly spaced viridis colors; the range stops short of the pale yellow end for contrast on white
    cluster_colors = plt.get_cmap("viridis")(np.linspace(0.0, 0.9, max(n_clusters, 2)))
    for i, cid in enumerate(cids):
        concept_mask = concept_labels == cid
        marker = markers[i % len(markers)]
        for cluster_id in range(n_clusters):
            mask = concept_mask & (cluster_labels == cluster_id)
            if not mask.any():
                continue
            ax.scatter(
                embedding_2d[mask, 0],
                embedding_2d[mask, 1],
                color=cluster_colors[cluster_id],
                marker=marker,
                s=25,
                alpha=0.85,
                edgecolors="white",
                linewidths=0.4,
                zorder=3,
            )

    # legend for concepts (by marker) and clusters (by color), placed below the axes
    if legend:
        concept_handles = [
            plt.Line2D([], [], color="0.3", marker=markers[i % len(markers)], linestyle="", markersize=5, label=f"Concept {cid}")
            for i, cid in enumerate(cids)
        ]
        cluster_handles = [
            plt.Line2D([], [], color=cluster_colors[c], marker="o", linestyle="", markersize=6, label=f"Cluster {c}")
            for c in range(n_clusters)
        ]
        legend1 = ax.legend(handles=concept_handles, loc="upper left", bbox_to_anchor=(0.0, -0.02),
                            fontsize="x-small", title="Concept (marker)", frameon=False, alignment="left",
                            ncol=max(1, len(cids)))
        ax.add_artist(legend1)
        ax.legend(handles=cluster_handles, loc="upper right", bbox_to_anchor=(1.0, -0.02),
                  fontsize="x-small", title="Cluster (color)", frameon=False, alignment="left",
                  ncol=max(1, n_clusters))

    # one representative crop (closest to the cluster centroid) per cluster, stacked vertically
    # on whichever side of the plot is closer to the cluster; ordered by centroid height per side
    x_mid = (embedding_2d[:, 0].min() + embedding_2d[:, 0].max()) / 2
    sides = {"left": [], "right": []}
    for cluster_id in range(n_clusters):
        mask = cluster_labels == cluster_id
        if not mask.any():
            continue
        cluster_points = embedding_2d[mask]
        centroid = cluster_points.mean(axis=0)
        dists = np.linalg.norm(cluster_points - centroid, axis=1)
        rep = (centroid[1], cluster_id, np.flatnonzero(mask)[np.argmin(dists)])
        sides["left" if centroid[0] < x_mid else "right"].append(rep)

    for side, reps in sides.items():
        reps.sort(key=lambda r: -r[0])
        ys = np.linspace(0.85, 0.15, len(reps)) if len(reps) > 1 else [0.5]
        x = -0.12 if side == "left" else 1.12
        for y, (_, cluster_id, rep_idx) in zip(ys, reps):
            thumb = OffsetImage(np.array(flat_images[rep_idx]), zoom=thumbnail_zoom)
            ab = AnnotationBbox(
                thumb,
                embedding_2d[rep_idx],
                xybox=(x, y),
                xycoords="data",
                boxcoords="axes fraction",
                frameon=False,
                annotation_clip=False,
                arrowprops=dict(arrowstyle="-", color=cluster_colors[cluster_id], linewidth=1.2, alpha=0.8),
                pad=0,
                zorder=4,
            )
            ax.add_artist(ab)

    ax.margins(0.04)

    ax.set_title(f"UMAP projection for channel {', '.join(str(c) for c in cids)}", fontsize=10, pad=4)
    # UMAP coordinates carry no absolute meaning: no ticks or axis labels, just a black frame
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(1.2)

    return fig

def main():
    # concept_crops from approach 2
    parser = argparse.ArgumentParser()
    parser.add_argument('-d', '--data_dir')
    parser.add_argument('-f', '--feature_viz')
    parser.add_argument('-m', '--mode')
    parser.add_argument('--no_legend', dest='legend', action='store_false', help='omit the concept/cluster legend')
    args = parser.parse_args()

    os.makedirs(f"results/approach2/{args.mode}_", exist_ok=True)

    print(f"using device: {device}")

    # LOAD MODEL WEIGHTS #
    model_weights = "vggfaceepoch_2_loss_0.41_tri.pth"
    print(f'Loading model: {model_weights}')
    checkpoint = tload(f'checkpoints/{model_weights}')

    models = [VGGFace() for x in range(2)]
    for model in models:
        model.to(device=device)
        keys = model.load_state_dict(checkpoint)
        print(f'The following are incompatible or missing keys: {keys}')
        model.train(False)


    # Zennit setup #
    low, high = transform_norm(torch.tensor([[[[[0.]]] * 3], [[[[1.]]] * 3]]))
    canonizer = VGGCanonizer()
    composite = EpsilonPlusFlat([canonizer])


    # model input from dataset
    dataset = BiometricsDataset(f'{args.data_dir}/ID_dataset/selfie_id.csv',
                                f'{args.data_dir}/ID_dataset/Selfies ID Images dataset',
                                transform)

    ### Feature Visualizationmax_
    cc = ChannelConcept()

    layer_names = get_layer_names(model, [torch.nn.Conv2d, torch.nn.Linear, torch.nn.ReLU, torch.nn.MaxPool2d, torch.nn.AvgPool2d])
    layer_map = {layer : cc for layer in layer_names}

    attribution = CondAttribution(models[0])
    attribution_id = CondAttribution(models[1])

    fv = FeatureVisualization(attribution, attribution_id, dataset, layer_map, path=args.feature_viz)

    # MAIN EVALUATION
    n_crops = 10
    n_clusters = 4
    concept = 367

    df = pd.DataFrame({"concept": [], "CLIP-similarity": [], "CLIP-polysemanticity": [], "n_crops_used": []})
    ref_c = {}
    if args.mode == "random":
        # get reference images and receptive field positions
        d_c_sorted, _, rf_c_sorted = load_maximization(fv.SimMax.PATH, "features.conv_5_3")

        # get random sample
        random_refs = random.sample(range(10), n_crops)
        d_indices = d_c_sorted[random_refs, concept]
        n_indices = rf_c_sorted[random_refs, concept]

        ref_c[concept] = fv._load_ref_and_sim(d_indices, concept, n_indices, "features.conv_5_3", composite, rf=True, plot_fn=vis_crop_img, batch_size=1)

    else:
        # get max reference for compuation of metrics and for display
        ref_c = fv.get_max_reference(concept, "features.conv_5_3", args.mode, (0, n_crops), rf=True, composite=composite, plot_fn=vis_crop_img)

    # convert to images and select crops only
    img_dict = {}
    for k, v in ref_c.items():
        # only get cropped images (every other)
        cropped = False
        for selfie_img, id_img in zip(v["selfie"], v["id"]):
            if cropped:
                if k in img_dict.keys():
                    img_dict[k].append(imgify(selfie_img))
                    img_dict[k].append(imgify(id_img))
                else:
                    img_dict[k] = [imgify(selfie_img)]
                    img_dict[k].append(imgify(id_img))
            cropped = not cropped

    # compute metrics based on CLIP embeddings
    polysemanticity = emb_polysemanticity(img_dict)
    avg_similarity = emb_similarity(img_dict)

    fig = cluster(img_dict, n_clusters=n_clusters, legend=args.legend)
    # fig.suptitle(f"Number of crops used for computation: {n_crops*2}, CLIP-cos-similarity: {avg_similarity[concept]:.4f}, CLIP-polysemanticity= {polysemanticity[concept]:.6f}")
    fname = f"results/approach2/{args.mode}_/cluster_{concept}_{args.feature_viz}_{n_clusters}centroids.png"
    fig.savefig(fname, bbox_inches='tight', pad_inches=0.02)
    

if __name__ == "__main__":
    main()