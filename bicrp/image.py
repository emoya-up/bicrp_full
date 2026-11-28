
from typing import Dict, List, Union, Any, Tuple, Iterable
from PIL import Image
import torch
from torchvision.transforms.functional import gaussian_blur
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import zennit.image as zimage
from bicrp.helper import max_norm


import matplotlib.pyplot as plt

def get_crop_range(heatmap, crop_th):
    """
    Returns indices in order to crop the supplied heatmap where relevance is greater than heatmap > crop_th.

    Parameters:
    ----------
    heatmaps: torch.Tensor
        ouput heatmap tensor of the CondAttribution call
    crop_th: between [0 and 1)
        Cropping Threshold: Crops the image in regions where relevance is smaller than max(relevance)*crop_th. 
        Cropping is only applied, if receptive field 'rf' is set to True.
    """

    crop_mask = np.abs(heatmap) > crop_th
    rows, columns = torch.where(crop_mask)

    if len(rows) == 0 or len(columns) == 0:
        # rf is empty
        return 0, -1, 0, -1

    row1, row2 = rows.min(), rows.max() 
    col1, col2 = columns.min(), columns.max()

    row1 = row1 - 10 if row1 - 10 >= 0 else row1
    row2 = row2 + 10 if row2 + 10 <= heatmap.shape[0] else row2
    col1 = col1 - 10 if col1 - 10 >= 0 else col1
    col2 = col2 + 10 if col2 + 10 <= heatmap.shape[1] else col2

    if (row1 >= row2) and (col1 >= col2):
        # rf is empty
        return 0, -1, 0, -1

    return row1, row2, col1, col2


@torch.no_grad()
def vis_opaque_img(data_batch, heatmaps, rf=False, alpha=0.3, vis_th=0.2, crop_th=0.1, kernel_size=19) -> Image.Image:
    """
    Draws reference images. The function lowers the opacity in regions with relevance lower than max(relevance)*vis_th.
    In addition, the reference image can be cropped where relevance is less than max(relevance)*crop_th by setting 'rf' to True.

    Parameters:
    ----------
    data_batch: torch.Tensor
        original images from dataset without FeatureVisualization.preprocess() applied to it
    heatmaps: torch.Tensor
        ouput heatmap tensor of the CondAttribution call
    rf: boolean
        Computes the CRP heatmap for a single neuron and hence restricts the heatmap to the receptive field.
        The amount of cropping is further specified by the 'crop_th' argument.
    alpha: between [0 and 1]
        Regulates the transparency in low relevance regions.
    vis_th: between [0 and 1)
        Visualization Threshold: Increases transparency in regions where relevance is smaller than max(relevance)*vis_th.
    crop_th: between [0 and 1)
        Cropping Threshold: Crops the image in regions where relevance is smaller than max(relevance)*crop_th. 
        Cropping is only applied, if receptive field 'rf' is set to True.
    kernel_size: scalar
        Parameter of the torchvision.transforms.functional.gaussian_blur function used to smooth the CRP heatmap.

    Returns:
    --------
    image: list of PIL.Image objects
        If 'rf' is True, reference images have different shapes.

    """

    if alpha > 1 or alpha < 0:
        raise ValueError("'alpha' must be between [0, 1]")
    if vis_th >= 1 or vis_th < 0:
        raise ValueError("'vis_th' must be between [0, 1)")
    if crop_th >= 1 or crop_th < 0:
        raise ValueError("'crop_th' must be between [0, 1)")

    imgs = []
    for i in range(len(data_batch)):

        img = data_batch[i]
        imgs.append(img)

        filtered_heat = max_norm(gaussian_blur(heatmaps[i].unsqueeze(0), kernel_size=kernel_size)[0])
        
        # ensure opaque area by lowering required relevance gradually
        vis_mask = torch.zeros_like(filtered_heat)
        vis_variable = vis_th
        while vis_mask.sum() == 0:
            vis_mask = np.abs(filtered_heat) > vis_variable
            vis_variable *= 0.1

        if rf:
            row1, row2, col1, col2 = get_crop_range(filtered_heat, crop_th)
            
            img_t = img[..., row1:row2, col1:col2]
            vis_mask_t = vis_mask[row1:row2, col1:col2]

            if img_t.sum() != 0:
                # check whether img_t or vis_mask_t is not empty
                img = img_t
                vis_mask = vis_mask_t

        inv_mask = ~vis_mask
        vis_mask = vis_mask.to(device=img.device)
        inv_mask = inv_mask.to(device=img.device)

        img = img * vis_mask + img * inv_mask * alpha
        #img = zimage.imgify(img.detach().cpu())

        imgs.append(img)
    
    return imgs

@torch.no_grad()
def vis_crop_img(data_batch, heatmaps, rf=False, alpha=0.3, vis_th=0.2, crop_th=0.1, kernel_size=19, min_size=90) -> Image.Image:
    """
    Draws reference images. The function lowers the opacity in regions with relevance lower than max(relevance)*vis_th.
    In addition, the reference image can be cropped where relevance is less than max(relevance)*crop_th by setting 'rf' to True.

    Parameters:
    ----------
    data_batch: torch.Tensor
        original images from dataset without FeatureVisualization.preprocess() applied to it
    heatmaps: torch.Tensor
        ouput heatmap tensor of the CondAttribution call
    rf: boolean
        Computes the CRP heatmap for a single neuron and hence restricts the heatmap to the receptive field.
        The amount of cropping is further specified by the 'crop_th' argument.
    alpha: between [0 and 1]
        Regulates the transparency in low relevance regions.
    vis_th: between [0 and 1)
        Visualization Threshold: Increases transparency in regions where relevance is smaller than max(relevance)*vis_th.
    crop_th: between [0 and 1)
        Cropping Threshold: Crops the image in regions where relevance is smaller than max(relevance)*crop_th. 
        Cropping is only applied, if receptive field 'rf' is set to True.
    kernel_size: scalar
        Parameter of the torchvision.transforms.functional.gaussian_blur function used to smooth the CRP heatmap.

    Returns:
    --------
    image: list of PIL.Image objects
        If 'rf' is True, reference images have different shapes.

    """

    if alpha > 1 or alpha < 0:
        raise ValueError("'alpha' must be between [0, 1]")
    if vis_th >= 1 or vis_th < 0:
        raise ValueError("'vis_th' must be between [0, 1)")
    if crop_th >= 1 or crop_th < 0:
        raise ValueError("'crop_th' must be between [0, 1)")

    imgs = []
    for i in range(len(data_batch)):

        img = data_batch[i]
        imgs.append(img)

        filtered_heat = max_norm(gaussian_blur(heatmaps[i].unsqueeze(0), kernel_size=kernel_size)[0], stabilize=1e-8)

        if rf:
            row1, row2, col1, col2 = get_crop_range(filtered_heat, crop_th)
            if row2 - row1 < min_size:
                vertical_pad = int((min_size - (row2 - row1)) / 2)
                row1 = max(row1 - vertical_pad, 0)
                row2 = min(row2 + vertical_pad, img.shape[1])
            if col2 - col1 < min_size:
                horizontal_pad = int((min_size - (col2 - col1)) / 2)
                col1 = max(col1 - horizontal_pad, 0)
                col2 = min(col2 + horizontal_pad, img.shape[2])
            
            img_t = img[..., row1:row2, col1:col2]

        #img = zimage.imgify(img.detach().cpu())
        imgs.append(img_t)
    
    return imgs


@torch.no_grad()
def vis_img_heatmap(data_batch, heatmaps, rf=False, crop_th=0.05, kernel_size=19, cmap="bwr", vmin=None, vmax=None, symmetric=True) -> list[torch.Tensor]:
    """
    Draws reference images and their conditional heatmaps. The function illustrates images using zennit.imgify and applies the supplied 'cmap' to heatmaps.
    In addition, the reference images and heatmaps can be cropped where relevance is less than max(relevance)*crop_th by setting 'rf' to True.

    Parameters:
    ----------
    data_batch: torch.Tensor
        original images from dataset without FeatureVisualization.preprocess() applied to it
    heatmaps: torch.Tensor
        ouput heatmap tensor of the CondAttribution call
    rf: boolean
        Computes the CRP heatmap for a single neuron and hence restricts the heatmap to the receptive field.
        The amount of cropping is further specified by the 'crop_th' argument.
    crop_th: between [0 and 1)
        Cropping Threshold: Crops the image in regions where relevance is smaller than max(relevance)*crop_th. 
        Cropping is only applied, if receptive field 'rf' is set to True.
    kernel_size: scalar
        Parameter of the torchvision.transforms.functional.gaussian_blur function used to smooth the CRP heatmap.

    REMAINING PARAMETERS: correspond to zennit.image.imgify 

    Returns:
    --------
    image: list of PIL.Image objects
        If 'rf' is True, reference images have different shapes.

    """

    img_list, heat_list = [], []
    
    for i in range(len(data_batch)):

        img = data_batch[i]
        heat = heatmaps[i]

        # smooth and normalize the heatmap to [0,1]
        heat = max_norm(gaussian_blur(heat.unsqueeze(0), kernel_size=kernel_size)[0])

        # cropping / rf handling uses the filtered (normalized) heatmap
        if rf:
            row1, row2, col1, col2 = get_crop_range(heat, crop_th)
            img_t = img[..., row1:row2, col1:col2]
            heat_t = heat[row1:row2, col1:col2]

            if img_t.sum() != 0 and heat_t.sum() != 0:
                img = img_t
                heat = heat_t

        # ensure heat is single-channel normalized tensor (H,W) and broadcast to image channels
        if heat.ndim == 2:
            heat_c = heat.unsqueeze(0).repeat(img.shape[0], 1, 1)  # (C,H,W)
        else:
            heat_c = heat

        # safety clamp on broadcasted heat
        heat_c = heat_c.clamp(0.0, 1.0)
        heat_c = heat_c.to(device=img.device)

        # multiply with heat_c as alpha
        out = img * heat_c

        # heat = imgify(heat, cmap=cmap, vmin=vmin, vmax=vmax, symmetric=symmetric)
        # img = imgify(img)

        img_list.append(img)
        img_list.append(out)

    return img_list

def imgify(
        tensor: torch.Tensor, cmap: str = "bwr", vmin=None, vmax=None, symmetric=True, resize=(224, 224),
        padding=True) -> Image:

    if type(tensor) == list:
        tensor = tensor[0]
        print(tensor.shape, type(tensor))
        
    img = zimage.imgify(tensor.detach().cpu(), cmap=cmap, vmin=vmin, vmax=vmax, symmetric=symmetric)

    if resize:
        ratio = max(resize)/max(img.size)
        new_size = tuple([int(x*ratio) for x in img.size])

        img = img.resize(new_size, Image.NEAREST)

    if resize:
        ratio = max(resize)/max(img.size)
        new_size = tuple([int(x*ratio) for x in img.size])

        img = img.resize(new_size, Image.NEAREST)

        if padding:
            new_im = Image.new("RGBA", (resize[0], resize[1]))
            new_im.putalpha(0)
            new_im.paste(img, ((resize[0]-new_size[0])//2, (resize[1]-new_size[1])//2))

            return new_im

    return img


def plot_grid(ref_c: Dict[int, List[torch.Tensor]], cmap="bwr", vmin=None, vmax=None, symmetric=False, resize=(448, 448), padding=True, figsize=None):

    nrows = len(ref_c)
    ncols = len(next(iter(ref_c.values())))

    fig, axs = plt.subplots(nrows, ncols, figsize=figsize)
    plt.subplots_adjust(wspace=0.05, hspace=0.15)

    for r, key in enumerate(ref_c):

        for c, img in enumerate(ref_c[key]):

            img = imgify(img, cmap=cmap, vmin=vmin, vmax=vmax, symmetric=symmetric, resize=resize, padding=padding)

            if len(axs.shape) == 1:
                ax = axs[c]
            else:
                ax = axs[r, c]

            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(key)

    return fig

def plot_grid_sim(
        ref_c: Dict[int, Dict[str, List[torch.Tensor]]], cmap="bwr", vmin=None, vmax=None, symmetric=False,
        resize=(448, 448), padding=True, figsize=None, group_gap=0.4):
    """
    Plots reference samples returned by FeatureVisualization.get_max_reference(..., mode="similarity"),
    i.e. ref_c = {concept_id: {"selfie": [...], "id": [...]}}.

    Each concept is drawn as a pair of rows (Selfie on top, ID below), with a larger gap
    separating concept groups from each other than the gap between the two rows of a group.
    """

    concept_ids = list(ref_c.keys())
    n_concepts = len(concept_ids)
    ncols = len(ref_c[concept_ids[0]]["selfie"])

    height_ratios = []
    row_map = []
    for i in range(n_concepts):
        height_ratios += [1, 1]
        row_map += [(i, "selfie"), (i, "id")]
        if i != n_concepts - 1:
            height_ratios.append(group_gap)
            row_map.append(None)

    nrows = len(height_ratios)
    if figsize is None:
        figsize = (ncols * 2, sum(height_ratios) * 1.2)

    fig = plt.figure(figsize=figsize)
    gs = gridspec.GridSpec(nrows, ncols, height_ratios=height_ratios, wspace=0.05, hspace=0.05)

    for r, mapping in enumerate(row_map):
        if mapping is None:
            continue
        concept_idx, row_name = mapping
        key = concept_ids[concept_idx]

        for c, img in enumerate(ref_c[key][row_name]):
            img = imgify(img, cmap=cmap, vmin=vmin, vmax=vmax, symmetric=symmetric, resize=resize, padding=padding)

            ax = fig.add_subplot(gs[r, c])
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])

            if c == 0:
                ax.set_ylabel("Selfie" if row_name == "selfie" else "ID", fontsize=9)
                if row_name == "selfie":
                    ax.set_title(f"Concept {key}", loc="left", fontsize=10, y=1.05)

    return fig


def get_each(ref_c: Dict[int, List[torch.Tensor]], cmap="bwr", vmin=None, vmax=None, symmetric=False, resize=(448, 448), padding=True, figsize=None):
    # get each single output from feature visualization

    nrows = len(ref_c)
    ncols = len(next(iter(ref_c.values())))

    fig, axs = plt.subplots(nrows, ncols, figsize=figsize)
    plt.subplots_adjust(wspace=0.05, hspace=0.15)

    for r, key in enumerate(ref_c):

        for c, img in enumerate(ref_c[key]):

            img = imgify(img, cmap=cmap, vmin=vmin, vmax=vmax, symmetric=symmetric, resize=resize, padding=padding)

            if len(axs.shape) == 1:
                ax = axs[c]
            else:
                ax = axs[r, c]

            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(key)

    return fig