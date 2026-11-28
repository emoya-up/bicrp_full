import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch
import argparse
import random

from PIL import Image
from torch import cuda
from torch import nn
from torch import load as tload
from torch.utils.data import DataLoader, ConcatDataset
from torchvision.models import vgg11 #, resnet18, vgg11_bn
from torchvision.models import VGG11_Weights

#zennit imports
from zennit.attribution import Gradient
from zennit.rules import Gamma, ZBox, Pass, Epsilon
from zennit.types import Convolution, Activation, AvgPool, Linear
from zennit.composites import EpsilonGammaBox, EpsilonPlusFlat
from zennit.composites import SpecialFirstLayerMapComposite, NameMapComposite
from zennit.torchvision import VGGCanonizer
#from zennit.image import imgify

from crp.helper import get_layer_names
from bicrp.concepts import ChannelConcept
from bicrp.attribution import AttributionGraph, CondAttribution
from bicrp.visualization import FeatureVisualization
from bicrp.image import plot_grid, plot_grid_sim, vis_opaque_img, vis_img_heatmap, vis_crop_img, imgify

# internal
from script.data_operations.dataset import BiometricsDataset, MIDVDataset, transform, transform_norm, inverse_norm
from models.VGGFace import VGGFace

parser = argparse.ArgumentParser()
parser.add_argument('-d', '--data_dir')
parser.add_argument('-f', '--feature_viz')
parser.add_argument('-g', '--generate_random', action='store_true')

args = parser.parse_args()

if cuda.is_available():
    device = "cuda"
else:
    device = "cpu"
print(f"using device: {device}")

# LOAD MODEL WEIGHTS #
checkpoints = os.listdir('checkpoints') # get checkpoint with max Average Cosine Similarity
max_acs = max(checkpoints, key=lambda x: float(x.split('_')[3][:6]))
max_acs = "vggfaceepoch_2_loss_0.41_tri.pth"
print(f'Loading model with maximum ACS of: {max_acs}')
checkpoint = tload(f'checkpoints/{max_acs}')

models = [VGGFace() for x in range(2)]
for model in models:
    model.to(device=device)
    keys = model.load_state_dict(checkpoint)
    print(f'The following are incompatible or missing keys: {keys}')
    model.train(False)

# Zennit setup #
handles = []

low, high = transform_norm(torch.tensor([[[[[0.]]] * 3], [[[[1.]]] * 3]]))
canonizer = VGGCanonizer()

composite = EpsilonPlusFlat([canonizer])

print(f'{args.data_dir}/ID_dataset/selfie_id.csv')
# model input from dataset
# dataset = ConcatDataset(
#     [
#         BiometricsDataset('data/ID_dataset/selfie_id.csv', 'data/ID_dataset/Selfies ID Images dataset', transform),
#         MIDVDataset('data/MIDV', margin=0.1, transform=transform)
#     ]
# )
dataset = BiometricsDataset('data/ID_dataset/selfie_id.csv', 'data/ID_dataset/Selfies ID Images dataset', transform)

### Feature Visualization
cc = ChannelConcept()

layer_names = get_layer_names(model, [torch.nn.Conv2d, torch.nn.Linear, torch.nn.ReLU, torch.nn.MaxPool2d, torch.nn.AvgPool2d])
layer_map = {layer : cc for layer in layer_names}

attribution = CondAttribution(models[0])
attribution_id = CondAttribution(models[1])

fv_path = args.feature_viz
fv = FeatureVisualization(attribution, attribution_id, dataset, layer_map, path=fv_path)
print("got to featurevisualization definition")

saved_files = fv.run(composite, 'features.conv_5_3', 0, 376, batch_size=1, checkpoint=5) # batch size needs to be 1 because anything else is too expensive on VRAM

if args.generate_random:
    os.makedirs("results/approach2", exist_ok=True)
    for itera in range(20):
        random_concepts = random.sample([x for x in range(512)], 3)
        random_concepts.sort()

        ref_c = fv.get_max_reference(random_concepts, "features.conv_5_3", "similarity", (0, 4), rf=True, composite=composite, plot_fn=vis_opaque_img)
        result = plot_grid_sim(ref_c, figsize=(12, 10), padding=False)
        result.savefig(f'results/approach2/feature_viz_{itera}_sim.png', bbox_inches="tight")

        ref_c = fv.get_max_reference(random_concepts, "features.conv_5_3", "relevance", (0, 4), rf=True, composite=composite, plot_fn=vis_opaque_img)
        result = plot_grid_sim(ref_c, figsize=(12, 10), padding=False)
        result.savefig(f'results/approach2/feature_viz_{itera}_rel.png', bbox_inches="tight")


