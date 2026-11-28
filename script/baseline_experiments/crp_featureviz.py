import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch
import argparse

from PIL import Image
from torch import cuda
from torch import nn
from torch import load as tload
from torch.utils.data import DataLoader
from torchvision.models import vgg11 #, resnet18, vgg11_bn
from torchvision.models import VGG11_Weights

#zennit imports
from zennit.attribution import Gradient
from zennit.rules import Gamma, ZBox, Pass, Epsilon
from zennit.types import Convolution, Activation, AvgPool, Linear
from zennit.composites import EpsilonGammaBox, EpsilonPlusFlat
from zennit.composites import SpecialFirstLayerMapComposite, NameMapComposite
from zennit.torchvision import VGGCanonizer
from zennit.image import imgify

from crp.helper import get_layer_names
from crp.graph import trace_model_graph
from crp.concepts import ChannelConcept
from crp.attribution import AttributionGraph, CondAttribution
from crp.visualization import FeatureVisualization
from bicrp.image import plot_grid, vis_opaque_img

from models.VGGFace import VGGFace

# internal
from script.data_operations.dataset import SelfieOnlyDataset, transform, transform_norm, inverse_norm
from bicrp.visualize import pool, clip, get_alpha, plot_relevances, plot_mult_relevances

parser = argparse.ArgumentParser()
parser.add_argument('-d', '--data_dir')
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

    projection = nn.Sequential(
        nn.ReLU(),
        nn.Linear(7, 100),
        ).to(device=device)
    projection.train(False) 

# Zennit setup #
handles = []

low, high = transform_norm(torch.tensor([[[[[0.]]] * 3], [[[[1.]]] * 3]]))
canonizer = VGGCanonizer()

composite = SpecialFirstLayerMapComposite(
    layer_map=[
    (Activation, Pass()),
    (AvgPool, Pass()),
    (Convolution, Gamma(0.09)),
    (Linear, Epsilon())
    ],
    first_map=[(Linear, ZBox(low, high))],
    canonizers=[canonizer]
)
print("got to model definition")

print(f'{args.data_dir}/ID_dataset/selfie_id.csv')
# model input from dataset
dataset = SelfieOnlyDataset(f'{args.data_dir}/ID_dataset/selfie_id.csv',
                            f'{args.data_dir}/ID_dataset/Selfies ID Images dataset',
                            transform)
print("got to data definition")

### Feature Visualization
cc = ChannelConcept()

layer_names = get_layer_names(model, [torch.nn.Conv2d, torch.nn.Linear])
layer_map = {layer : cc for layer in layer_names}

attribution = CondAttribution(models[0])

fv_path = "feature_viz"
fv = FeatureVisualization(attribution, dataset, layer_map, path=fv_path)
print("got to featurevisualization definition")

#saved_files = fv.run(composite, 0, 10, 10, 5)
print("ran featurevisualization")

ref_c = fv.get_max_reference([1], "features.conv_5_3", "relevance", (0, 8), rf=True, composite=composite, plot_fn=vis_opaque_img)

result = plot_grid(ref_c, figsize=(6, 5), padding=False)
result.savefig('results/feature_viz_1_regular.png')
print("got to output results")