
import os
import numpy as np
import torch
import re
import logging

from argparse import ArgumentParser
from torch import cuda
from torch import nn
from torch import load as tload
from torch.utils.data import DataLoader
from torchvision.models import vgg11 #, resnet18, vgg11_bn
from torchvision.models import VGG11_Weights

 #zennit imports
from zennit.attribution import Gradient
from zennit.rules import Gamma, ZBox, Pass, ZPlus, Epsilon
# from zennit.types import Convolution, Activation, AvgPool, Linear, MaxPool
from zennit.composites import SpecialFirstLayerMapComposite, NameMapComposite, EpsilonPlusFlat, EpsilonGammaBox
from zennit.torchvision import VGGCanonizer

# adapted CRP imports
from bicrp.attribution import CondAttribution
from bicrp.visualize import plot_dual_rf, plot_multisample_rf
from bicrp.helper import get_layer_names
from bicrp.concepts import ChannelConcept
from bicrp.hooks import SimHook
from bicrp.visualization import FeatureVisualization
from bicrp.image import vis_opaque_img, imgify

# internal imports
from script.data_operations.dataset import BiometricsDataset, transform, transform_norm, inverse_norm
from models.VGGFace import VGGFace

if cuda.is_available():
    device = "cuda"
else:
    device = "cpu"
print(f"using device: {device}")

# WORKFLOW SETUP #
parser = ArgumentParser(prog='concept_filtered',
                        description='Visualizes similarity between concept-filtered models activations',
                        epilog='Implement whatever you are missing')

# the registered arguments modify the workflow or output
parser.add_argument('-w', '--weights')
parser.add_argument('-l', '--layer')

args = parser.parse_args()  # parse arguments

# custom variables
inspected_layer = args.layer
num_channels = 2
num_samples = 5

# MODEL INSTANTIATION
model_weights = args.weights
print(f'Loading model with maximum ACS of: {model_weights}')
checkpoint = tload(f'checkpoints/{model_weights}')

# models = [InceptionResnetV1(pretrained='vggface2') for x in range(2)]
models = [VGGFace() for x in range(2)]
# models = [vgg11() for x in range(2)]

for model in models:
    model.to(device=device)
    keys = model.load_state_dict(checkpoint)
    print(f'The following are incompatible or missing keys: {keys}')
    model.train(False)

# ZENNIT SETUP
low, high = transform_norm(torch.tensor([[[[[0.]]] * 3], [[[[1.]]] * 3]]))
canonizer = VGGCanonizer()

composite = EpsilonPlusFlat()

# composite = EpsilonGammaBox(low, high)

# DATASET AND SAMPLE DEFINITION
dataset = BiometricsDataset('data/ID_dataset/selfie_id.csv',
                            'data/ID_dataset/Selfies ID Images dataset',
                            transform)
dataloader = DataLoader(dataset, shuffle=True)
selfie, ID, labels = next(iter(dataloader))
# selfie, ID, labels = dataset.getitem_by_label("0001cc1e1e--61af8d2aad9d9c12b4864776", 7)
# _, ID, _ = next(iter(dataloader1))
originals = [selfie, ID]
labels_org = labels

# SET UP LOGGING FOR RESULTS
logger = logging.getLogger(__name__)
logging.basicConfig(filename=f'results/approach3b/{model_weights[:-4]}_{labels_org[0]}.log', level=logging.INFO)
logger.info('Started')
logger.info(f'model weights: {model_weights}')
logger.info(f'composite: {composite}')
logger.info(f'composite layer map: {composite.layer_map}')
logger.info(f'Check composite class to verify which of the following parameters are used')
# logger.info(f'epsilon: {epsilon}')
# logger.info(f'gamma: {gamma}')
# logger.info(f'stabilizer: {stabilizer}')
logger.info(f'sample: {labels_org[0]}')

os.makedirs("results/approach3b", exist_ok=True)

# LOOP FOR INTERMEDIATE RELEVANCE
layer_names = get_layer_names(model, [torch.nn.Conv2d, torch.nn.Linear, torch.nn.ReLU, torch.nn.MaxPool2d, torch.nn.AvgPool2d])
cc = ChannelConcept()
layer_map = {layer : cc for layer in layer_names}

dicts_rel = [{}, {}]
predictions = []

for i, (model, img, dict_rel) in enumerate(zip(models, originals, dicts_rel)):

    with composite.context(model) as similarity_model:
        name_map, dict_inputs = [], {}
        for l_name, concept in layer_map.items():
            # with this hook, relevance analysis is performed during the backward pass
            if l_name == inspected_layer:
                hook = SimHook(concept, l_name, dict_inputs, dict_rel, device)
                name_map.append(([l_name], hook))

        sim_composite = NameMapComposite(name_map)

        sim_composite.register(similarity_model)

        data = img.to(device=device)
        data.requires_grad = True
        originals[i] = data

        # compute BiLRP for each output node and for both images
        output = similarity_model(data)
        predictions.append(output)
        grad_out = torch.eye(output.shape[-1])[range(output.shape[-1])].to(device=device) #.unsqueeze(1).to(device=device)

        slices = range(0, output.shape[-1]+1, 1)
        for j, k in enumerate(slices[:-1]):
            grad_batch = grad_out[k:slices[j+1]]
            attribution, = torch.autograd.grad(output,
                                            data,
                                            grad_batch,
                                            # is_grads_batched=True,
                                            retain_graph=True)

        sim_composite.remove()


# reduce the spatial dimension of concept relevances
if re.match("features", inspected_layer):
    reduced_rel = [torch.cat(rel[inspected_layer]).sum((0, 2, 3)).detach().cpu().numpy() for rel in dicts_rel]
else:
    reduced_rel = [torch.cat(rel[inspected_layer]).sum((0)).detach().cpu().numpy() for rel in dicts_rel]

# tensor product for both images reveals crop_th=0.8channel-wise similarity
R = np.outer(reduced_rel[0], reduced_rel[1])
# get sum of all relevances
total_R = np.abs(np.sum(R))

# remove inverse channel pairs
R = np.triu(R, 1)

# get indices at a specific quantile: above the median, take the channels immediately below,
# below the median, take the channels immediately above 
quantile = 1
pos = int(quantile * len(np.ravel(R)))
if quantile > 0.5:
    # most relevant (closest to the border) first
    indices = np.argsort(R, axis=None)[max(pos - num_channels, 0): pos][::-1]
else:
    # least relevant (closest to the border) first
    indices = np.argsort(R, axis=None)[pos: pos+num_channels]

indices = np.unravel_index(indices, R.shape)
indices = np.array(indices)

# get relative relevance of top channel pairs, double because the inverse has the same relevance
percentages = [R[ind[0], ind[1]] / total_R * 2 for ind in indices.T]

# highest-activating additional samples come straight from FeatureVisualization,
# which already stores per-channel receptive-field locations
cattribution1 = CondAttribution(models[0])
cattribution2 = CondAttribution(models[1])
fv = FeatureVisualization(cattribution1, cattribution2, dataset, layer_map, path="feature_viz_norm")

n_additional = num_samples - 1  # -1 because main sample already counts

# RECEPTIVE FIELD COMPUTATION (main sample only) + FEATURE VISUALIZATION (additional samples)
for i, dict_rel in enumerate(dicts_rel):
    for k, v in dict_rel.items():
        v = torch.stack(v)
        v = v.sum(dim=0)
        dicts_rel[i][k] = v

def neuron_to_pixel(neuron_idx, feat_shape, img_shape):
    """Maps a flat spatial neuron index at feat_shape=(H_feat, W_feat) to the
    center of its grid cell in pixel coordinates at img_shape=(H, W). This is
    an approximate location (not an exact stride/padding-derived receptive
    field), only meant to seed a fallback highlight."""
    h_feat, w_feat = feat_shape
    h_img, w_img = img_shape
    row, col = divmod(neuron_idx, w_feat)
    return int((row + 0.5) / h_feat * h_img), int((col + 0.5) / w_feat * w_img)

rf_attrs = [[], []]
rf_locations = [[], []]
add_imgs = [[], []]

for concept_i in range(indices.shape[1]):

    concept_selfie, concept_id = int(indices[0, concept_i]), int(indices[1, concept_i])

    with composite.context(model) as similarity_model:

        _, _, add_rf_c_sorted = layer_map[inspected_layer].reference_sampling(dicts_rel[0][inspected_layer], inspected_layer)
        neuron_selfie = int(add_rf_c_sorted[0][concept_selfie])
        _, _, add_rf_c_sorted2 = layer_map[inspected_layer].reference_sampling(dicts_rel[1][inspected_layer], inspected_layer)
        neuron_id = int(add_rf_c_sorted2[0][concept_id])


        # primary sample receptive field, restricted to this concept's channel/neuron
        rf_attr1, _, _, _ = cattribution1(originals[0], [{'y': [x for x in range(predictions[0].shape[-1])], inspected_layer: {concept_selfie: [neuron_selfie]}}], composite, mask_map=ChannelConcept.mask_rf)
        rf_attr2, _, _, _ = cattribution2(originals[1], [{'y': [x for x in range(predictions[0].shape[-1])], inspected_layer: {concept_id: [neuron_id]}}], composite, mask_map=ChannelConcept.mask_rf)

    rf_attrs[0].append(rf_attr1)
    rf_attrs[1].append(rf_attr2)

    rf_locations[0].append(neuron_to_pixel(
        neuron_selfie, dicts_rel[0][inspected_layer].shape[-2:], rf_attr1.shape[-2:]))
    rf_locations[1].append(neuron_to_pixel(
        neuron_id, dicts_rel[1][inspected_layer].shape[-2:], rf_attr2.shape[-2:]))

    # highest-activating crops for the selfie/ID channel pair selected for this concept;
    # a single call handles both channels since _load_ref_and_sim returns selfie and ID
    # crops together for every concept id it is given
    ref_c = fv.get_max_reference(
        [concept_selfie, concept_id], inspected_layer, mode="relevance", r_range=(0, n_additional),
        rf=True, composite=composite, plot_fn=vis_opaque_img)

    # vis_opaque_img returns [orig_0, crop_0, orig_1, crop_1, ...]; keep the crops only
    # and pad them to a uniform size so they can share a grid
    add_imgs[0].append([imgify(crop) for crop in ref_c[concept_selfie]["selfie"][1::2]])
    add_imgs[1].append([imgify(crop) for crop in ref_c[concept_id]["id"][1::2]])

# VISUALIZATION
# plot all receptive fields
main_imgs = [
    inverse_norm(originals[0][0]).cpu().detach().numpy(),
    inverse_norm(originals[1][0]).cpu().detach().numpy()
]

# convert rf_attrs: [img_type][concept_i] tensor -> numpy
for img_type in range(2):
    for concept_i in range(len(rf_attrs[img_type])):
        rf_attrs[img_type][concept_i] = rf_attrs[img_type][concept_i].cpu().detach().numpy()

match = False
similarity = nn.functional.cosine_similarity(predictions[0], predictions[1]).item()
if similarity > 0.6:
    match = True
band = "below" if quantile > 0.5 else "above"
title = f"Channels {band} {quantile:.2f} quantile on layer {inspected_layer}"

plot_multisample_rf(
    indices, rf_attrs, main_imgs, add_imgs, rf_locations, percentages,
    alpha=0.6,
    threshold=0.0001,
    title=title,
    label=True,
    pred=match,
    sim=similarity,
    fname=f"approach3b/{model_weights[:-4]}_{labels_org[0]}_quant_{quantile}.png"
)

print(f"approach3b/{model_weights[:-4]}_{labels_org[0]}_quant{quantile}.png")
logger.info('Finished')
