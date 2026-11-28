import os
import random
import numpy as np
import torch

from argparse import ArgumentParser
from torch import cuda, load as tload
from torch.utils.data import DataLoader
from torch.nn.functional import cosine_similarity
from tqdm import tqdm
from zennit.composites import EpsilonPlusFlat

# internal
from models.VGGFace import VGGFace
from bicrp.concepts import ChannelConcept
from script.data_operations.dataset import BiometricsDataset, transform
from script.bicrp_experiments.concept_filtered import bicrp_channel_similarity

@torch.no_grad()
def flip_concepts(model, layer: str, img1, img2, order, mean, chunk: int = 32, max_channel=None):
    """Disables the channels of `layer` cumulatively in the order given by `order`.

    Returns the cosine similarity of the two embeddings after 0, 1, ..., K flipped
    concepts (K + 1 values), where K = min(max_channel, C) (all C if max_channel is None).
    The same channel is disabled in both branches.
    """
    module = dict(model.named_modules())[layer]
    n_ch = len(order)
    n_flip = n_ch if max_channel is None else min(max_channel, n_ch)
    order = torch.as_tensor(order, device=img1.device)

    # masks[k] has the first k channels of `order` set to their respective mean values
    masks = torch.ones(n_flip + 1, n_ch, device=img1.device)
    for k in range(1, n_flip + 1):
        masks[k:, order[k - 1]] = 0.

    state = {}
    mean = torch.as_tensor(mean, device=img1.device)

    def ablate(m, i, out):
        shape = (-1, n_ch) + (1,) * (out.dim() - 2)
        mask = state['mask'].to(out.dtype).view(shape)
        return out * mask + (1 - mask) * mean.to(out.dtype).view(shape)  # flipped channels -> mean activation

    handle = module.register_forward_hook(ablate)
    sims = []
    try:
        for start in range(0, n_flip + 1, chunk):
            state['mask'] = masks[start:start + chunk]
            n = len(state['mask'])
            emb1 = model(img1.expand(n, -1, -1, -1))
            emb2 = model(img2.expand(n, -1, -1, -1))
            sims.append(cosine_similarity(emb1, emb2, dim=-1).cpu())
    finally:
        handle.remove()
    return torch.cat(sims).numpy()

def order_channel_similarity(R):
    """Concept indices sorted by descending column sum of R."""
    return np.argsort(-R.sum(axis=0))

@torch.no_grad()
def get_mean_activation(model: VGGFace, dataset: BiometricsDataset, random_loader: DataLoader, layer_name: str) -> np.ndarray:
    """
    get the mean activation for every channel
    args:
        model:          The model used for computation
        dataset:        The training dataset
        random_loader:  The shuffled dataloader for non-matches
        layer_name:     The inspected layer
    returns:
        mean: np.ndarray with mean for every channel on given layer
    """
    module = dict(model.named_modules())[layer_name]
    device = next(model.parameters()).device
    random_iter = iter(random_loader)
    total = torch.zeros(module.out_channels, dtype=torch.float64, device=device)
    n_images = 0

    def accumulate(m, i, out):
        total.add_(out.mean(dim=(2, 3)).sum(dim=0, dtype=torch.float64))  # per-image spatial mean, summed over batch

    handle = module.register_forward_hook(accumulate)
    try:
        for data1, data2, label in tqdm(dataset, desc='mean activation'):
            model(torch.stack([data1, data2]).to(device))
            sign = torch.ones(1)
            while sign.item() > 0:
                # prevents iterator depletion
                try:
                    _, data2, label_neg = next(random_iter)
                except StopIteration:
                    random_iter = iter(random_loader)
                    _, data2, label_neg = next(random_iter)
                data2 = data2[0]
                sign = torch.ones(1) if label==label_neg.item() else -1 * torch.ones(1)
            model(torch.stack([data1, data2]).to(device))
            n_images += 3
    finally:
        handle.remove()
    return (total / n_images).cpu().numpy()

def main():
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
    parser.add_argument('-c', '--chunk', type=int, default=32)
    parser.add_argument('-m', '--max_channel', type=int, default=None,
                        help='flip at most this many concepts (default: all)')
    parser.add_argument('--non_matches', action='store_true')
    parser.add_argument('-r', '--random', action='store_true',
                        help='flip random concepts for baseline')

    args = parser.parse_args()  # parse arguments

    # MODEL INSTANTIATION
    model_weights = args.weights
    print(f'Loading model with weights: {model_weights}')
    checkpoint = tload(f'checkpoints/{model_weights}')

    model = VGGFace()
    model.to(device=device)
    keys = model.load_state_dict(checkpoint)
    print(f'The following are incompatible or missing keys: {keys}')
    model.train(False)

    # DATASET DEFINITION
    composite = EpsilonPlusFlat()

    # DATASET AND SAMPLE DEFINITION
    dataset = BiometricsDataset('data/ID_dataset/selfie_id.csv',
                                'data/ID_dataset/Selfies ID Images dataset',
                                transform)
    dataset_neg = BiometricsDataset('data/ID_dataset/selfie_id.csv',
                            'data/ID_dataset/Selfies ID Images dataset',
                            transform)
    loader_neg = DataLoader(dataset_neg, shuffle=True)
    iter_neg = iter(loader_neg)

    # MAIN IMPLEMENTATION
    cc = ChannelConcept()
    os.makedirs('results/faithfulness', exist_ok=True)
    out_name = f'results/faithfulness/{model_weights[:-4]}_{args.layer}{'_neg' if args.non_matches else ''}'

    # get mean activation per channel
    mean = get_mean_activation(model, dataset, loader_neg, args.layer)

    # curves, orders = [], []
    for idx in tqdm(range(len(dataset))):
        selfie, ID, label = dataset[idx]
        if args.non_matches:
            sign = torch.ones(1)
            while sign.item() > 0:
                # prevents iterator depletion
                try:
                    _, ID, label_neg = next(iter_neg)
                except StopIteration:
                    iter_neg = iter(loader_neg)
                    _, ID, label_neg = next(iter_neg)
                ID = ID[0]
                sign = torch.ones(1) if label==label_neg.item() else -1 * torch.ones(1)
        selfie, ID = selfie[None].to(device), ID[None].to(device)

        if args.random:
            out_channels = model.features[args.layer.split('.')[-1]].out_channels
            order = random.sample(range(out_channels), out_channels)
        else:
            if os.path.exists(f'{out_name}{'_random' if args.random else ''}_{idx}.npz'):
                order = np.load(f'{out_name}{'_random' if args.random else ''}_{idx}.npz')['orders']
            else:
                R = bicrp_channel_similarity(model, selfie, ID, [{}, {}], inspected_layer=args.layer,
                                        composite=composite, concept=cc)
                order = order_channel_similarity(R)

        curves = flip_concepts(model, args.layer, selfie, ID, order, mean, args.chunk, args.max_channel)

        np.savez(f'{out_name}{'_random' if args.random else ''}_{idx}.npz', curves=np.array(curves), orders=order)

if __name__ == "__main__":
    main()
