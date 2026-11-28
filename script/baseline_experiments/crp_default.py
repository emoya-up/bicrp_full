import torch
from torch import load as tload
from torch.utils.data import DataLoader
from torchvision.models.vgg import vgg16_bn
import torchvision.transforms as T
from PIL import Image

from models.VGGFace import VGGFace
from script.data_operations.dataset import BiometricsDataset, transform, inverse_norm

from zennit.composites import EpsilonPlusFlat
from zennit.canonizers import SequentialMergeBatchNorm
from crp.attribution import CondAttribution
from crp.concepts import ChannelConcept
from crp.image import imgify
from crp.helper import get_layer_names

import matplotlib.pyplot as plt
import numpy as np
from bicrp.visualize import plot_references, plot_mult_heatmap_pair

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# MODEL INSTANTIATION
pretrained = "vggfaceepoch_2_loss_0.41_tri.pth" 
print(f'Loading model: {pretrained}')
checkpoint = tload(f'checkpoints/{pretrained}')

model = VGGFace()
keys = model.load_state_dict(checkpoint)
print(f'The following are incompatible or missing keys: {keys}')

model.train(False)
model.to(device=device)

# DATASET DEFINITION
dataset = BiometricsDataset('data/ID_dataset/selfie_id.csv',
                            'data/ID_dataset/Selfies ID Images dataset',
                            transform)
dataloader = DataLoader(dataset, shuffle=True)

# CRP PREREQUISITES
composite = EpsilonPlusFlat()
attribution = CondAttribution(model)
cc = ChannelConcept()

# MAIN SCRIPT
# compute heatmap wrt. concept 5 on medium feature layer
conditions = [{"y": [1], "features.conv_5_3": [413]}]

# zennit requires gradients
sample, ID, label = dataset.getitem_by_label("0001ca9b9a--61ad04a074501f072eccf903", 7)#next(iter(dataloader))
sample_display = inverse_norm(sample).cpu().numpy()[0]
ID_display = inverse_norm(ID).cpu().numpy()[0]

sample = sample.to(device=device)
sample.requires_grad = True
ID = ID.to(device=device)
ID.requires_grad = True

# generate heatmaps
attr, _, _, _ = attribution(sample, conditions, composite, mask_map=cc.mask)
attr_ID, _, _, _ = attribution(ID, conditions, composite, mask_map=cc.mask)

# visualize
fig = plt.figure(figsize=(5.5, 6.75)) 
gs = fig.add_gridspec(
    2, 1,
    width_ratios=[1],
    wspace=0.06,     
    hspace=0.02,     
    top=0.88, bottom=0.04, left=0.02, right=0.98  
)
ax_top = fig.add_subplot(gs[0])     # top row
ax_bottom = fig.add_subplot(gs[1])  # bottom row

plot_references(sample_display, ID_display, ax_top)
plot_mult_heatmap_pair(ax_bottom, [np.squeeze(attr.cpu().detach().numpy()), np.squeeze(attr_ID.cpu().detach().numpy())])

fig.savefig(f"results/crp_{label[0]}.png")

# img = imgify(attr, symmetric=True)
# img.save("results/view_crp.png")