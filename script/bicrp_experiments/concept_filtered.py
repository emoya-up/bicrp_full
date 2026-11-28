
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch
import re
import logging
import time

from argparse import ArgumentParser
from PIL import Image
from torch import cuda
from torch import nn
from torch import load as tload
from torch.utils.data import DataLoader
from torchvision.models import vgg11, vgg16 #, resnet18, vgg11_bn
from torchvision.models import VGG11_Weights
from facenet_pytorch import InceptionResnetV1

# zennit imports
from zennit.attribution import Gradient
from zennit.rules import Gamma, ZBox, Pass, Epsilon, ZPlus
from zennit.types import Convolution, Activation, AvgPool, Linear# ,MaxPool
from zennit.composites import EpsilonGammaBox, EpsilonPlusFlat
from zennit.composites import SpecialFirstLayerMapComposite, NameMapComposite
from zennit.torchvision import VGGCanonizer, ResNetCanonizer
from zennit.image import imgify, interval_norm_bounds

# adapted CRP imports
from models.VGGFace import VGGFace
from bicrp.helper import get_layer_names, vgg11_output_sizes
from bicrp.concepts import ChannelConcept
from bicrp.attribution import CondAttribution
from bicrp.visualization import FeatureVisualization
from bicrp.visualize import pool, clip, get_alpha, plot_mult_heatmap_pair, plot_mult_relevances, plot_relevances
from bicrp.hooks import SimHook

# internal imports
from script.data_operations.dataset import BiometricsDataset, transform, transform_norm, inverse_norm

if cuda.is_available():
    device = "cuda"
else:
    device = "cpu"
print(f"using device: {device}")

run_id = "ducktoller"

def bicrp_channel_similarity(model, img1, img2, dicts_rel, inspected_layer,
                             composite, concept=None, device=device):
    """Sum of per-output-node tensordot products of the concept relevances of two images."""
    concept = concept 

    for img, dict_rel in zip((img1, img2), dicts_rel):
        with composite.context(model) as similarity_model:
            # with this hook, relevance analysis is performed during the backward pass
            hook = SimHook(concept, inspected_layer, {}, dict_rel, device, reduce_spatial=True)
            sim_composite = NameMapComposite([([inspected_layer], hook)])
            sim_composite.register(similarity_model)

            data = img.to(device=device).requires_grad_(True)
            output = similarity_model(data)
            grad_out = torch.eye(output.shape[-1], device=device)

            # one backward pass per output node
            try:
                for k in range(output.shape[-1]):
                    torch.autograd.grad(output, data, grad_out[k:k+1], retain_graph=True)
            finally:
                sim_composite.remove()


    # reduce the spatial dimension of concept relevances
    reduced_rel = []
    for rel in dicts_rel:
        reduced_rel.append([r.numpy() for r in rel[inspected_layer]])  # already reduced on CPU by SimHook

    # tensor product for both images reveals channel-wise similarity
    R = [np.tensordot(x, y, axes=(0, 0)) for x, y in zip(*reduced_rel)]
    return np.sum(np.array(R), axis=0)

def main():
    # WORKFLOW SETUP #
    parser = ArgumentParser(prog='concept_filtered',
                            description='Visualizes similarity between concept-filtered models activations',
                            epilog='Implement whatever you are missing')

    # the registered arguments modify the workflow or output
    parser.add_argument('-w', '--weights')
    parser.add_argument('-l', '--layer')

    args = parser.parse_args()  # parse arguments

    # custom variables
    inspected_layer = args.layer # last convolution layer, e. g., ResNet: "repeat_3.0.conv2d"# 
    n_samples = 3

    # MODEL INSTANTIATION
    model_weights = args.weights
    print(f'Loading model with weights: {model_weights}')
    checkpoint = tload(f'checkpoints/{model_weights}')

    # model instantiation
    # models = [InceptionResnetV1(pretrained='vggface2') for x in range(2)]
    models = [VGGFace() for x in range(2)]
    # models = [vgg11() for x in range(2)]
    for model in models:
        model.to(device=device)
        keys = model.load_state_dict(checkpoint)
        print(f'The following are incompatible or missing keys: {keys}')
        model.train(False)

    # ZENNIT SETUP
    handles = []

    epsilon=1e-4
    gamma=0.3
    stabilizer=1e-5
    low, high = transform_norm(torch.tensor([[[[[0.]]] * 3], [[[[1.]]] * 3]]))
    #canonizer = ResNetCanonizer()
    canonizer=None

    composite = EpsilonPlusFlat()

    # DATASET AND SAMPLE DEFINITION
    dataset = BiometricsDataset('data/ID_dataset/selfie_id.csv',
                                'data/ID_dataset/Selfies ID Images dataset',
                                transform)
    dataloader1 = DataLoader(dataset, shuffle=True)

    iterator = iter(dataloader1)
    selfie, ID, labels = next(iterator)
    # selfie, ID, labels = dataset.getitem_by_label("0001ca9b9a--61ac9cfdd211124f5daebd40", 7)
    labels_org = labels
    originals = [selfie, ID]

    # SET UP LOGGING FOR RESULTS
    if os.path.exists(f'results/approach1/{model_weights[:-4]}_{labels_org[0]}.log'):
        os.remove(f'results/approach1/{model_weights[:-4]}_{labels_org[0]}.log')
    logger = logging.getLogger(__name__)
    logging.basicConfig(filename=f'results/approach1/{model_weights[:-4]}_{labels_org[0]}_{run_id}.log', level=logging.INFO)
    start = time.time()
    logger.info('Started')
    logger.info(f'model weights: {model_weights}')
    logger.info(f'composite: {composite}')
    logger.info(f'composite layer map: {composite.layer_map}')
    logger.info(f'Check composite class to verify which of the following parameters are used')
    logger.info(f'epsilon: {epsilon}')
    logger.info(f'gamma: {gamma}')
    logger.info(f'stabilizer: {stabilizer}')
    logger.info(f'sample: {labels_org[0]}')

    os.makedirs("results/approach1", exist_ok=True)

    # LOOP FOR MAXIMUM INTERMEDIATE RELEVANCE
    layer_names = get_layer_names(models[0], [torch.nn.Conv2d, torch.nn.Linear, torch.nn.ReLU, torch.nn.MaxPool2d, torch.nn.AvgPool2d])
    cc = ChannelConcept()
    layer_map = {layer : cc for layer in layer_names}

    dicts_rel = [{}, {}]
    R = bicrp_channel_similarity(models[0], originals[0], originals[1], dicts_rel, inspected_layer=inspected_layer, composite=composite, concept=cc)

    # only keep identical channel pairs
    R = np.triu(R, 0)
    R = np.tril(R, 0)

    # get indices of the maximally relevant channel pair
    max_concept = np.argmax(R)
    max_concept = np.unravel_index(max_concept, R.shape)
    max_concept = max_concept[0]

    logger.info(f'most relevant concept: {max_concept}')

    # BiCRP COMPUTATION
    max_R = []
    R2 = []
    for i, (model, img) in enumerate(zip(models, originals)):
        data = img.to(device=device)
        data.requires_grad = True

        cattribution = CondAttribution(model)

        conditions = [{"y": None, inspected_layer: [max_concept]}]

        attribution, _, _, _ = cattribution(data, conditions, composite, mask_map=cc.mask, compute_similarity=True)

        R2.append(np.array([r.detach().cpu().numpy() for r in attribution]))

    for x, y in zip(R2[0], R2[1]):
        max_R.append(np.tensordot(pool(x[None, ...],[8]),pool(y[None, ...],[8]), axes=(0,0)))

    max_R = np.array(max_R).sum(0)

    indices = np.indices(max_R.shape)
    inds_all = [(i, max_R[i[0], i[1], i[2], i[3]]) for i in indices.reshape((4, np.prod(indices.shape[1:]))).T] 

    # VISUALIZATION
    fig = plt.figure(figsize=(n_samples * 5.5, 6.75)) 
    gs = fig.add_gridspec(
        2, n_samples,
        width_ratios=[1] * n_samples,
        wspace=0.06,     
        hspace=0.02,     
        top=0.88, bottom=0.04, left=0.02, right=0.98  
    )
    fig.suptitle(
        f"Most relevant concept on layer {inspected_layer}: #{max_concept}",
        fontsize=18, fontweight='bold', y=0.99,
        fontfamily='serif'
    )
    ax_top = []
    ax_bottom = []
    for i in range(n_samples):
        ax_top.append(fig.add_subplot(gs[0, i]))        # top row
        ax_bottom.append(fig.add_subplot(gs[1, i]))     # bottom row

    ax_top[0].set_ylabel("BiCRP", fontsize=11, fontfamily="serif")
    ax_bottom[0].set_ylabel("CRP", fontsize=11, fontfamily="serif")

    norm_ceiling = (max_R/(np.mean(max_R**4)**0.25)).max() # prevent relevance cutoff
    plot_mult_relevances(inds_all,
                    np.moveaxis(inverse_norm(originals[0][0].detach().cpu()).numpy(), 0, -1),
                    np.moveaxis(inverse_norm(originals[1][0].detach().cpu()).numpy(), 0, -1),
                    curvefac=0.5,
                    axis=ax_top[0],
                    clip_func=lambda x: get_alpha(clip(x,clim1=[-0.25,0.25], clim2= [-norm_ceiling,norm_ceiling]), p=4), stride=[8],
                    title="Primary sample")
                    
    # compute CRP for primary sample
    heatmaps = []
    for i, (model, img) in enumerate(zip(models, originals)):
        data = img.to(device=device)
        data.requires_grad = True

        conditions = [{"y": None, inspected_layer: [max_concept]}]

        single_cattribution = CondAttribution(model)
        s_attribution, _, _, _ = single_cattribution(data, conditions, composite, mask_map=cc.mask)
        s_attribution = s_attribution.cpu().detach().numpy()
        
        attr_viz = np.squeeze(s_attribution)
        heatmaps.append(attr_viz)

    # visualize CRP for primary sample
    plot_mult_heatmap_pair(ax_bottom[0], heatmaps)

    # provide supplementary samples for clarity
    for sample in range(1, n_samples):
        selfie, ID, labels = next(iterator)
        originals = [selfie, ID]

        R = []
        R2 = []
        heatmaps = []
        for i, (model, img) in enumerate(zip(models, originals)):

            data = img.to(device=device)
            data.requires_grad = True
            
            cattribution = CondAttribution(model)

            conditions = [{"y": None, inspected_layer: [max_concept]}]
            
            attribution, _, _, _ = cattribution(data, conditions, composite, mask_map=cc.mask, compute_similarity=True)

            R2.append(np.array([r.detach().cpu().numpy() for r in attribution]))

            single_cattribution = CondAttribution(model)
            s_attribution, _, _, _ = single_cattribution(data, conditions, composite, mask_map=cc.mask)
            s_attribution = s_attribution.cpu().detach().numpy()
            #s_attribution = s_attribution.sum(1)    # sum relevance over color channels
            attr_viz = np.squeeze(s_attribution)
            heatmaps.append(attr_viz)

            for h in handles:
                h.remove()

        for x, y in zip(R2[0], R2[1]):
            R.append(np.tensordot(pool(x[None, ...],[8]),pool(y[None, ...],[8]), axes=(0,0)))

        # sum the tensor products
        R = np.array(R).sum(0)

        indices = np.indices(R.shape)
        inds_all = [(i, R[i[0], i[1], i[2], i[3]]) for i in indices.reshape((4, np.prod(indices.shape[1:]))).T] 
        inds_all.sort(key=lambda x: x[1])
        # visualize CRP heatmaps
        plot_mult_heatmap_pair(ax_bottom[sample], heatmaps)

        norm_ceiling = (R/(np.mean(R**4)**0.25)).max()
        # visualize BiCRP
        if sample == n_samples-1:
            # save final visualization
            plot_mult_relevances(inds_all,
                            np.moveaxis(inverse_norm(originals[0][0].detach().cpu()).numpy(), 0, -1),
                            np.moveaxis(inverse_norm(originals[1][0].detach().cpu()).numpy(), 0, -1),
                            axis=ax_top[sample],
                            clip_func=lambda x: get_alpha(clip(x,clim1=[-0.25,0.25], clim2= [-norm_ceiling,norm_ceiling]), p=4), stride=[8],
                            fname=f"approach1/{model_weights[:-4]}_{labels_org[0]}_{run_id}.png")#{min_loss[:-4]}
            print(f"output file: approach1/{model_weights[:-4]}_{labels_org[0]}_{run_id}.png")#{min_loss[:-4]}
        else:
            plot_mult_relevances(inds_all,
                            np.moveaxis(inverse_norm(originals[0][0].detach().cpu()).numpy(), 0, -1),
                            np.moveaxis(inverse_norm(originals[1][0].detach().cpu()).numpy(), 0, -1),
                            axis=ax_top[sample],
                            clip_func=lambda x: get_alpha(clip(x,clim1=[-0.25,0.25], clim2= [-norm_ceiling,norm_ceiling]), p=4), stride=[8])
    
    end = time.time()
    logger.info(f'Finished at {end - start} seconds')

if __name__ == "__main__":
    main()
