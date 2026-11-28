
import time
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch

from PIL import Image
from torch import cuda
from torch import nn
from torch import load as tload
from torch.utils.data import DataLoader
from torchvision.models import vgg11 #, resnet18, vgg11_bn
from torchvision.models import VGG11_Weights

#zennit imports
from zennit.attribution import Gradient
from zennit.rules import Gamma, ZBox, Pass
from zennit.types import Convolution, Activation, AvgPool, Linear
from zennit.composites import EpsilonGammaBox, EpsilonPlusFlat
from zennit.composites import SpecialFirstLayerMapComposite, NameMapComposite
from zennit.torchvision import VGGCanonizer
from zennit.image import imgify

# internal
from script.data_operations.dataset import BiometricsDataset, transform, transform_norm, inverse_norm
from bicrp.visualize import pool, clip, get_alpha, plot_relevances

if cuda.is_available():
    device = "cuda"
else:
    device = "cpu"
print(f"using device: {device}")

# LOAD MODEL WEIGHTS #
checkpoints = os.listdir('checkpoints') # get checkpoint with max Average Cosine Similarity
max_acs = max(checkpoints, key=lambda x: float(x[-9:-4]))
print(f'Loading model with maximum ACS of: {max_acs}')
checkpoint = tload('checkpoints/epoch_1_loss_0.7687.pth')#f'checkpoints/{max_acs}')

models = [vgg11() for x in range(2)]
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
    (Linear, Gamma(0.09))
    ],
    first_map=[(Linear, ZBox(low, high))],
    canonizers=[canonizer]
)

# alternative composite for the projection layer
#proj_composite = EpsilonGammaBox(low=low, high=high,canonizers=[canonizer])

# model input streamed from dataset
dataset = BiometricsDataset('data/ID_dataset/selfie_id.csv',
                            'data/ID_dataset/Selfies ID Images dataset',
                            transform)
dataloader1 = DataLoader(dataset, shuffle=True)
dataloader2 = DataLoader(dataset, shuffle=True)

selfie, ID, labels = next(iter(dataloader1))
originals = [selfie, ID]

t0 = time.time()
R = []
for x in range(1000):
    relevance = []
    for i, (model, img) in enumerate(zip(models, originals)):

        with composite.context(model) as similarity_model, Gradient(projection, create_graph=True) as proj:
            data = img.to(device=device)
            data.requires_grad = True

            # optional region-wise calculation commented out for now
            output = similarity_model(data)

            # Attribution calculation
            grad_out = torch.zeros_like(output)
            grad_out[0][x] = 1
            attribution, = torch.autograd.grad(output, data, grad_out)
            
            relevance.append(attribution)


    # see Eberle et al. (2020) for source and
    attr = [r.sum(1).cpu().numpy() for r in relevance]
    R.append(np.tensordot(pool(attr[0],[8]),pool(attr[1],[8]), axes=(0,0)))

R = np.array(R)
R = R.sum(0)

t1 = time.time()
print(f"Time to compute BiLRP: {t1-t0}")

indices = np.indices(R.shape)
inds_all = [(i, R[i[0], i[1], i[2], i[3]]) for i in indices.reshape((4, np.prod(indices.shape[1:]))).T] 

plot_relevances(inds_all,
                np.moveaxis(inverse_norm(originals[0][0].cpu()).numpy(), 0, -1),
                np.moveaxis(inverse_norm(originals[1][0].cpu()).numpy(), 0, -1),
                clip_func=lambda x: get_alpha(clip(x,clim1=[-0.25,0.25], clim2= [-13,13]), p=4), stride=[8])


plt.show()
plt.pause(30)

# fig, axes = plt.subplots(1, 2)
# for ax, inp, relevance in zip(axes, originals, attr):
#     img = inp * normalize_attribution(relevance.cpu().numpy())
#     img = imgify(img, grid=True)
#     img = np.asarray(img)
#     ax.imshow(img)
