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

#zennit imports
from zennit.composites import EpsilonGammaBox, EpsilonPlusFlat
from zennit.torchvision import VGGCanonizer

from semanticlens.scores import similarity_score, polysemanticity_score

from bicrp.helper import get_layer_names, load_maximization
from bicrp.concepts import ChannelConcept
from bicrp.attribution import CondAttribution
from bicrp.visualization import FeatureVisualization
from bicrp.image import vis_opaque_img, vis_img_heatmap, vis_crop_img, imgify, plot_grid_sim

# internal
from script.data_operations.dataset import BiometricsDataset, transform, transform_norm, inverse_norm
from models.VGGFace import VGGFace

device = "cuda" if torch.cuda.is_available() else "cpu"
clip_model, clip_preprocess = clip.load("ViT-B/32", device=device)

def get_clip_embedding(image: Image.Image) -> torch.Tensor:
    """Compute a normalized CLIP embedding for a single PIL image crop."""
    img_input = clip_preprocess(image).unsqueeze(0).to(device)
    with torch.no_grad():
        emb = clip_model.encode_image(img_input)
    emb = emb / emb.norm(dim=-1, keepdim=True)
    return emb.squeeze(0).cpu()


def concept_embedding(crops: list[Image.Image]) -> torch.Tensor:
    """
    Given the top-k receptive-field crops of one concept (from CRP
    feature visualization / Approach 2), return the mean CLIP embedding
    as a representative vector for that concept.
    """
    embeddings = torch.stack([get_clip_embedding(c) for c in crops])
    mean_emb = embeddings.mean(dim=0)
    mean_emb = mean_emb / mean_emb.norm()
    return mean_emb


def concept_similarity(concept_a_crops: list[Image.Image],
                        concept_b_crops: list[Image.Image]) -> float:
    """Cosine similarity between two concepts' mean CLIP embeddings."""
    emb_a = concept_embedding(concept_a_crops)
    emb_b = concept_embedding(concept_b_crops)
    return torch.dot(emb_a, emb_b).item()


def pairwise_concept_similarity_matrix(concept_crops: dict[int, list[Image.Image]]) -> dict:
    """
    concept_crops: {concept_id: [PIL.Image, ...]} - top-k receptive field
    crops per concept, e.g. obtained from approach 2 sampling.

    Returns a dict mapping (concept_id_1, concept_id_2) -> cosine similarity.
    """
    embeddings = {cid: concept_embedding(crops) for cid, crops in concept_crops.items()}
    sims = {}
    for c1, c2 in combinations(embeddings.keys(), 2):
        sims[(c1, c2)] = torch.dot(embeddings[c1], embeddings[c2]).item()
    return sims

def emb_similarity(concept_crops: dict[int, list[Image.Image]]) -> dict:
    """
    concept_crops: {concept_id: [PIL.Image, ...]} - top-k receptive field
    crops per concept, e.g. obtained from approach 2 sampling.

    Returns a dict mapping (concept_id_1, concept_id_2) -> cosine similarity.
    """
    embeddings = {
        cid: torch.stack([get_clip_embedding(crop) for crop in crops])
        for cid, crops in concept_crops.items()
    }
    scores = {}
    for cid, imgs in embeddings.items():
        score = 0
        for selfie_img, id_img in zip(imgs[::2], imgs[1::2]):
            score += similarity_score(selfie_img, id_img)
        scores[cid] = score / (len(imgs) / 2)
    return scores

def emb_polysemanticity(concept_crops: dict[int, list[Image.Image]]) -> dict:
    """
    concept_crops: {concept_id: [PIL.Image, ...]} - top-k receptive field
    crops per concept, e.g. obtained from approach 2 sampling.

    Returns a dict mapping (concept_id_1, concept_id_2) -> cosine similarity.
    """
    embeddings = {
        cid: torch.stack([get_clip_embedding(crop) for crop in crops])
        for cid, crops in concept_crops.items()
    }
    cids = list(embeddings.keys())
    V = torch.stack([embeddings[cid] for cid in cids])  # (n_concepts, n_samples, n_features)
    scores = polysemanticity_score(V)
    return dict(zip(cids, scores.tolist()))

def main():
    # concept_crops from approach 2
    parser = argparse.ArgumentParser()
    parser.add_argument('-d', '--data_dir')
    parser.add_argument('-f', '--feature_viz')
    parser.add_argument('-m', '--mode')
    parser.add_argument("--show_all_crops", action='store_true')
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

    df = pd.DataFrame({"concept": [], "CLIP-similarity": [], "CLIP-polysemanticity": [], "n_crops_used": []})
    for concept in range(512):
        ref_c = {}
        ref_c_display = {}
        if args.mode == "random":
            # get reference images and receptive field positions
            d_c_sorted, _, rf_c_sorted = load_maximization(fv.SimMax.PATH, "features.conv_5_3")

            # get random sample
            random_refs = random.sample(range(10), n_crops)
            d_indices = d_c_sorted[random_refs, concept]
            n_indices = rf_c_sorted[random_refs, concept]

            ref_c[concept] = fv._load_ref_and_sim(d_indices, concept, n_indices, "features.conv_5_3", composite, rf=True, plot_fn=vis_crop_img, batch_size=1)

            # get reduced sample for display
            random_refs = random_refs[:5]

            d_indices = d_c_sorted[random_refs, concept]
            n_indices = rf_c_sorted[random_refs, concept]

            ref_c_display[concept] = fv._load_ref_and_sim(d_indices, concept, n_indices, "features.conv_5_3", composite, rf=True, plot_fn=vis_opaque_img, batch_size=1)

        else:
            # get max reference for compuation of metrics and for display
            ref_c = fv.get_max_reference(concept, "features.conv_5_3", args.mode, (0, n_crops), rf=True, composite=composite, plot_fn=vis_crop_img)
            ref_c_display = fv.get_max_reference(concept, "features.conv_5_3", args.mode, (0, 5), rf=True, composite=composite, plot_fn=vis_opaque_img)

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

        result = plot_grid_sim(ref_c_display, figsize=(15, 5), padding=False)

        result.suptitle(f"Number of crops used for computation: {n_crops*2}, CLIP-cos-similarity: {avg_similarity[concept]:.4f}, CLIP-polysemanticity= {polysemanticity[concept]:.6f}")
        df.loc[len(df)] = [concept, avg_similarity[concept].item(), polysemanticity[concept], n_crops*2]
        fname = f"results/approach2/{args.mode}_/channel_{concept}_{args.feature_viz}.png"
        result.savefig(fname, bbox_inches='tight', pad_inches=0.05)
        plt.close()
        
        if args.show_all_crops:
            crops_used = img_dict[concept]
            n_rows = 4
            n_cols = int(np.ceil(len(crops_used) / n_rows))
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(2 * n_cols, 2 * n_rows), squeeze=False)
            for i, ax in enumerate(axes.flat):
                if i < len(crops_used):
                    ax.imshow(crops_used[i])
                ax.axis('off')

            fig.suptitle(f"All crops used for concept {concept}")
            fig.savefig(f"results/approach2/{args.mode}_/all_crops_{concept}_{args.feature_viz}.png",
                        bbox_inches='tight', pad_inches=0.05)
            plt.close(fig)

    if not args.show_all_crops:
        df.to_csv(f"results/clip_analysis_{args.mode}_{args.feature_viz}.csv")

if __name__ == "__main__":
    main()