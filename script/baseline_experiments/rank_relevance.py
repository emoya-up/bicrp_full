import os
import numpy as np
import torch
import argparse

from PIL import Image
from torch import cuda
from torch import nn
from torch import load as tload
from torchvision.models import vgg11 #, resnet18, vgg11_bn

#zennit imports
from zennit.rules import Gamma, ZBox, Pass, Epsilon
from zennit.types import Convolution, Activation, AvgPool, Linear
from zennit.composites import SpecialFirstLayerMapComposite
from zennit.torchvision import VGGCanonizer
#from zennit.image import imgify

from crp.helper import get_layer_names
from crp.graph import trace_model_graph
from bicrp.concepts import ChannelConcept
from bicrp.attribution import AttributionGraph, CondAttribution

# internal
from script.data_operations.dataset import transform, transform_norm

parser = argparse.ArgumentParser()
parser.add_argument('-d', '--data_dir')
args = parser.parse_args()

if cuda.is_available():
    device = "cuda"
else:
    device = "cpu"
print(f"using device: {device}")

# LOAD MODEL WEIGHTS #
while True: # there are some models in the checkpoints list with incompatible architecture which this catches
    checkpoints = os.listdir('checkpoints') # get checkpoint with minimum loss
    checkpoints = [x for x in checkpoints if float(x[-10:-4]) > 0.001]
    min_loss = min(checkpoints, key=lambda x: float(x[-10:-4]))
    print(f'Loading model with minimum loss of of: {min_loss}')
    checkpoint = tload(f'checkpoints/{min_loss}')

    models = [vgg11() for x in range(2)]
    for model in models:
        model.to(device=device)
        try:
            keys = model.load_state_dict(checkpoint)
        except:
            continue
        print(f'The following are incompatible or missing keys: {keys}')
        model.train(False)

        projection = nn.Sequential(
            nn.ReLU(),
            nn.Linear(7, 100),
            ).to(device=device)
        projection.train(False)
    break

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

print(f'{args.data_dir}/ID_dataset/selfie_id.csv')
# model input from dataset
image = Image.open(f'{args.data_dir}/ID_dataset/Selfies ID Images dataset/11_sets_Hispanics/0001cc1e1e--61af8513667cba1b47349869_age_25_name_Weslley/Selfie_1.jpg')
sample = transform(image).unsqueeze(0).to(device)
sample.requires_grad = True

### Attribution
cc = ChannelConcept()

layer_names = get_layer_names(models[0], [nn.Conv2d, nn.Linear, nn.AdaptiveAvgPool2d, nn.MaxPool2d, nn.ReLU, nn.Dropout])
print(layer_names)

attribution = CondAttribution(models[0])
graph = trace_model_graph(models[0], sample, layer_names)


layer_map = {name: cc for name in layer_names}
attgraph = AttributionGraph(attribution, graph, layer_map)

# decompose concept 71 in features.40 w.r.t. target 46 (lizard class)
# width=[5, 2] returns first the 5 most relevant concepts in the previous lower-level layer
# and in the second iteration returns for each of the 5 most relevant concepts again the two
# most relevant concepts in the previous lower-level layer
nodes, connections = attgraph(sample, composite, 0, "features.18", 46, width=[5, 2], abs_norm=True)
print("Nodes:\n", nodes, "\nConnections:\n", connections)