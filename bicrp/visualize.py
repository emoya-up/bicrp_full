import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import zennit.image as zimage

from torch import nn
from PIL import Image
from matplotlib.figure import Figure
from typing import Any, Union
from torchvision.transforms.functional import gaussian_blur
from skimage import data, color, io, img_as_float

from matplotlib.path import Path
import matplotlib.patches as patches


def normalize_attribution(attribution: np.ndarray) -> np.ndarray:
    '''
    normalizes the relevance to a value in [-1, 1]
    '''
    normalized = np.ones_like(attribution)
    rmax = attribution.max()
    rmin = np.abs(attribution.min())

    pos = attribution >= 0
    normalized = np.where(pos, attribution / rmax, attribution / rmin)
    
    return normalized

def clip(R, clim1, clim2):
    delta = list(np.array(clim2) -  np.array(clim1))
    R = R/(np.mean(R**4)**0.25) # normalization
    R = R-np.clip(R,clim1[0], clim1[1]) # sparsification
    print(np.sum(R[R>delta[1]]))
    R = np.clip(R,delta[0], delta[1])/delta[1] #thresholding
    return R


def get_alpha(x, p=1):
    x = x**p
    return x

def max_norm(rel, stabilize=1e-10):
    
    return rel / (rel.max() + stabilize)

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

    crop_mask = heatmap > crop_th
    rows, columns = torch.where(crop_mask)

    if len(rows) == 0 or len(columns) == 0:
        # rf is empty
        return 0, -1, 0, -1

    row1, row2 = rows.min(), rows.max() 
    col1, col2 = columns.min(), columns.max()

    if (row1 >= row2) and (col1 >= col2):
        # rf is empty
        return 0, -1, 0, -1

    return row1, row2, col1, col2

def plot_relevances(c, x1,x2,clip_func, stride, fname=None, curvefac=1.):
    h,w,channels = x1.shape if len(x1.shape)==3 else list(x1.shape)+[1]
    wgap,hpad = int(0.05*w), int(0.6*w)

    fig,ax = plt.subplots(figsize=(10,8))
    plt.ylim(-hpad,h+hpad-1)
    plt.xlim(0,w*2+wgap-1)
    
    mid = np.zeros([h,wgap, channels]).squeeze()
    X = np.concatenate([x1.reshape(h,w, channels).squeeze(),mid,x2.reshape(h,w, channels).squeeze()],axis=1)[::-1]
    plt.imshow(X,cmap='gray',vmin=-1,vmax=1)

    if len(stride)==2:
        stridex =  stride[0]
        stridey = stride[1]
    else:
        stridex = stridey = stride[0]
    
    relevance_array = np.array([i[1] for i in c])
    indices = [i[0] for i in c]
    
    alphas = clip_func(relevance_array)
    inds_plotted = []

    for indx, alpha, s  in zip(indices, alphas, relevance_array):
        i,j,k,l = indx[0],indx[1],indx[2],indx[3]

        if alpha > 0.:
            xm = int(w/2) + 6
            xa = stridey*j+(stridey/2 - 0.5)-xm 
            xb = stridey*l+(stridey/2 - 0.5)-xm+w+wgap
            ya = h-(stridex*i+(stridex/2 - 0.5))
            yb = h-(stridex*k+(stridex/2 - 0.5))
            ym = (0.8*(ya+yb)-curvefac*int(h/6)) 
            ya -= ym
            yb -= ym
            lin = np.linspace(0,1,25)
            plt.plot(xa*lin+xb*(1-lin)+xm,ya*lin**2+yb*(1-lin)**2+ym, color='red' if s > 0 else 'blue',alpha=alpha)

        inds_plotted.append(((i,j,k,l),s))
                      
    plt.axis('off')      
            
    if fname:
        plt.savefig(f"results/{fname}",dpi=200)
    else:
        plt.show()
    plt.pause(10)

def plot_references(x1, x2, axis):
    if x1.ndim == 3 and x1.shape[0] in (1, 3):
        x1 = np.transpose(x1, (1, 2, 0))
        x2 = np.transpose(x2, (1, 2, 0))
    h, w, channels = x1.shape if len(x1.shape) == 3 else list(x1.shape) + [1]
    wgap = max(3, int(0.02 * w))
    hpad = int(0.14 * h)        

    mid = np.ones([h, wgap, channels]).squeeze() * 0.85
    X = np.concatenate([
        x1.reshape(h, w, channels).squeeze(),
        mid,
        x2.reshape(h, w, channels).squeeze()
    ], axis=1)
    X_display = np.clip((X + 1) / 2 if X.min() < 0 else X, 0, 1)

    total_w = w * 2 + wgap - 1
    axis.set_xlim(0, total_w)
    axis.set_ylim(h - 1 + hpad, -hpad)   # top-padded, less space
    axis.imshow(X_display, interpolation='lanczos',
                extent=[0, total_w, h - 1, 0],
                aspect='auto')           

    # full-height column separator (spans into hpad area)
    axis.axvline(x=w + wgap / 2, color='#888888', linewidth=1.0,
                 linestyle='--', alpha=0.8,
                 ymin=0, ymax=1)        

    axis.text(w / 2, -hpad * 0.9, "Selfie",
              ha='center', va='top', fontsize=14,
              color='#333333', fontfamily='serif', style='italic')
    axis.text(w + wgap + w / 2, -hpad * 0.9, "ID",
              ha='center', va='top', fontsize=14,
              color='#333333', fontfamily='serif', style='italic')

    axis.axis('off')

def plot_mult_relevances(c, x1, x2, clip_func, stride, axis,
                         fname=None, curvefac=1., title=None):
    h, w, channels = x1.shape if len(x1.shape) == 3 else list(x1.shape) + [1]
    wgap = max(3, int(0.02 * w))
    hpad = int(0.14 * h)        

    mid = np.ones([h, wgap, channels]).squeeze() * 0.85
    X = np.concatenate([
        x1.reshape(h, w, channels).squeeze(),
        mid,
        x2.reshape(h, w, channels).squeeze()
    ], axis=1)
    X_display = np.clip((X + 1) / 2 if X.min() < 0 else X, 0, 1)

    total_w = w * 2 + wgap - 1
    axis.set_xlim(0, total_w)
    axis.set_ylim(h - 1 + hpad, -hpad)   # top-padded, less space
    axis.imshow(X_display, interpolation='lanczos',
                extent=[0, total_w, h - 1, 0],
                aspect='auto')           

    # black border
    # axis.add_patch(patches.Rectangle((0, 0), w, h-1, fill=False, edgecolor='black', linewidth=1.2))
    # axis.add_patch(patches.Rectangle((w + wgap, 0), w, h-1, fill=False, edgecolor='black', linewidth=1.2))

    # full-height column separator (spans into hpad area)
    axis.axvline(x=w + wgap / 2, color='#888888', linewidth=1.0,
                 linestyle='--', alpha=0.8,
                 ymin=0, ymax=1)        

    axis.text(w / 2, -hpad * 0.9, "Selfie",
              ha='center', va='top', fontsize=14,
              color='#333333', fontfamily='serif', style='italic')
    axis.text(w + wgap + w / 2, -hpad * 0.9, "ID",
              ha='center', va='top', fontsize=14,
              color='#333333', fontfamily='serif', style='italic')

    if title:
        axis.set_title(title, fontsize=16, fontweight='bold', pad=4, fontfamily='serif')

    stridex = stridey = stride[0] if len(stride) == 1 else stride

    relevance_array = np.array([i[1] for i in c])
    indices = [i[0] for i in c]
    alphas = clip_func(relevance_array)

    for indx, alpha, s in zip(indices, alphas, relevance_array):
        i, j, k, l = indx
        if alpha > 0.:
            xm = int(w / 2) + 6
            xa = stridex * j + (stridex / 2 - 0.5) - xm
            xb = stridex * l + (stridex / 2 - 0.5) - xm + w + wgap
            ya = stridey * i + (stridey / 2 - 0.5)
            yb = stridey * k + (stridey / 2 - 0.5)
            ym = (0.8 * (ya + yb) - curvefac * int(h / 6))
            ya -= ym
            yb -= ym
            lin = np.linspace(0, 1, 30)
            axis.plot(
                xa * lin + xb * (1 - lin) + xm,
                ya * lin ** 2 + yb * (1 - lin) ** 2 + ym,
                color='red' if s > 0 else 'blue',
                alpha=float(alpha) * 0.85,
                linewidth=0.9,
                solid_capstyle='round'
            )

    axis.axis('off')
    if fname:
        os.makedirs("results", exist_ok=True)
        plt.savefig(f"results/{fname}", bbox_inches='tight', dpi=300, facecolor='white')


def plot_mult_relevances_exp(c, x1, x2, clip_func, stride, axis,
                         fname=None, curvefac=1., title=None):
    h, w, channels = x1.shape if len(x1.shape) == 3 else list(x1.shape) + [1]
    wgap = max(3, int(0.02 * w))
    hpad = int(0.14 * h)        

    mid = np.ones([h, wgap, channels]).squeeze() * 0.85
    X = np.concatenate([
        x1.reshape(h, w, channels).squeeze(),
        mid,
        x2.reshape(h, w, channels).squeeze()
    ], axis=1)
    X_display = np.clip((X + 1) / 2 if X.min() < 0 else X, 0, 1)

    total_w = w * 2 + wgap - 1
    axis.set_xlim(0, total_w)
    axis.set_ylim(h - 1 + hpad, -hpad)   # top-padded, less space
    axis.imshow(X_display, interpolation='lanczos',
                extent=[0, total_w, h - 1, 0],
                aspect='auto')           

    # full-height column separator (spans into hpad area)
    axis.axvline(x=w + wgap / 2, color='#888888', linewidth=1.0,
                 linestyle='--', alpha=0.8,
                 ymin=0, ymax=1)        

    axis.text(w / 2, -hpad * 0.85, "Selfie",
              ha='center', va='top', fontsize=11,
              color='#333333', fontfamily='serif', style='italic')
    axis.text(w + wgap + w / 2, -hpad * 0.85, "ID",
              ha='center', va='top', fontsize=11,
              color='#333333', fontfamily='serif', style='italic')

    if title:
        axis.set_title(title, fontsize=14, fontweight='bold', pad=4, fontfamily='serif')

    stridex = stridey = stride[0] if len(stride) == 1 else stride
    if len(stride) == 2:
        stridex, stridey = stride[0], stride[1]

    relevance_array = np.array([i[1] for i in c])
    indices = [i[0] for i in c]
    alphas = clip_func(relevance_array)

    indent=0.8
    for indx, alpha, s in zip(indices, alphas, relevance_array):
        if alpha > 0.2:
            i, j, k, l = (indx+0.01)*stride[0]*2
            #i, j2, k, l2 = rotate_line_90(i, j, k, l)
            color = 'red' if s > 0 else 'blue'
            axis.scatter(np.arange(len(indx)), indx, marker='o', color=color, s=100, zorder=3)
            verts = [(i-250, j), (k+250, l)]
            print(verts)
            codes = [Path.MOVETO] + [Path.CURVE4] * (len(verts) - 1)
            path = Path(verts, codes)
            patch = patches.PathPatch(path, facecolor='none', lw=2, edgecolor=color)
            axis.add_patch(patch)

    axis.axis('off')
    if fname:
        os.makedirs("results", exist_ok=True)
        plt.savefig(f"results/{fname}", bbox_inches='tight', dpi=300, facecolor='white')

def rotate_line_90(x1, y1, x2, y2, clockwise=False):
    mx, my = (x1 + x2) / 2, (y1 + y2) / 2

    def rotate_point(x, y):
        dx, dy = x - mx, y - my  # offset from midpoint
        if clockwise:
            return mx + dy, my - dx
        else:
            return mx - dy, my + dx

    nx1, ny1 = rotate_point(x1, y1)
    nx2, ny2 = rotate_point(x2, y2)
    return nx1, ny1, nx2, ny2

def plot_mult_heatmap_pair(axis, heatmaps, fname=None):
    h, w, channels = heatmaps[0].shape if len(heatmaps[0].shape) == 3 else list(heatmaps[0].shape) + [1]
    wgap = max(3, int(0.02 * w))
    hpad = int(0.14 * h)  

    mid = np.zeros([h, wgap, channels]).squeeze()
    # hmap1 = normalize_attribution(heatmaps[0].reshape(h, w, channels).squeeze())
    # hmap2 = normalize_attribution(heatmaps[1].reshape(h, w, channels).squeeze())
    hmap1 = heatmaps[0].reshape(h, w, channels).squeeze()
    hmap2 = heatmaps[1].reshape(h, w, channels).squeeze()
    X = np.concatenate(
        [hmap1, mid, hmap2],
        axis=1
    )

    total_w = w * 2 + wgap - 1
    abs_max = np.max(np.abs(X))
    axis.set_xlim(0, total_w)
    axis.set_ylim(h - 1 + hpad, -hpad)
    axis.imshow(X,
                cmap='bwr',
                vmin=-abs_max, vmax=abs_max,
                interpolation='lanczos',
                extent=[0, total_w, h - 1, 0],
                aspect='auto')
    
    # black border
    # axis.add_patch(patches.Rectangle((0, 0), w, h-1, fill=False, edgecolor='black', linewidth=1.2))
    # axis.add_patch(patches.Rectangle((w + wgap, 0), w, h-1, fill=False, edgecolor='black', linewidth=1.2))

    # matching separator so it visually connects with the row above
    axis.axvline(x=w + wgap / 2, color='#888888', linewidth=1.0,
                 linestyle='--', alpha=0.8)
    axis.axis('off')

    if fname:
        plt.savefig(f"results/{fname}",dpi=200)

def plot_dual_rf(channels: np.ndarray, rf_heatmaps: list[np.ndarray], imgs: list[np.ndarray], percentages: list[float], alpha: float, title="", fname=None) -> tuple[Figure, Any]:
    """plots 2*n receptive fields on 2 different samples (imgs) with alpha
    parameters:
        channels:       np.ndarray detailing displayed channels with shape (2, top_n<=6)
        rf_heatmaps:    must have two elements with shape (top_n, 1, h, w)
        imgs:           list of two np.ndarrays with 3 color channels
        alpha:          alpha value between [0, 1]
        title:          plot title
        fname:          file name

    returns:
        pyplot figure and axes
    """
    
    img1 = img_as_float(imgs[0])
    img2 = img_as_float(imgs[1])

    # check and alter image dimensions if applicable
    if imgs[0].shape[0] == 3 and imgs[1].shape[0] == 3:
        img1 = np.moveaxis(img1, 0, -1)
        img2 = np.moveaxis(img2, 0, -1)
    elif imgs[0].shape[-1] == 3 and imgs[1].shape[-1] == 3:
        pass
    else:
        raise ValueError("imgs must have 3 channels each")
    
    # check and alter image dimensions if applicable
    if not (channels.shape[1] <= 6 and rf_heatmaps[0].shape[0] == channels.shape[1] and rf_heatmaps[1].shape[0] == channels.shape[1]):
        raise ValueError("channels and rf_heatmaps must be a maximum of 6 each")

    colors = [
        np.array([1.0, 0.0, 0.0]),  # red - concept 1
        np.array([0.0, 1.0, 0.0]),  # green - concept 2
        np.array([0.0, 0.0, 1.0]),  # blue - concept 3
        np.array([1.0, 0.0, 1.0]),  # purple - concept 4
        np.array([1.0, 1.0, 0.0]),  # yellow - concept 5
        np.array([0.0, 1.0, 1.0]),  # turquois - concept 6
    ]

    f, axs = plt.subplots(channels.shape[1],
                          channels.shape[0],
                          subplot_kw={'xticks': [], 'yticks': []},
                          figsize=(8,8))
    f.suptitle(title)
    for concept_i, (rf_attr1, rf_attr2) in enumerate(zip(rf_heatmaps[0], rf_heatmaps[1])):  # collect rf_heatmaps in loop
        axs[concept_i][0].set_ylabel(f"ch {channels[0,concept_i]}")
        axs[concept_i][1].set_ylabel(f"ch {channels[1,concept_i]}: {percentages[concept_i]:.3%}")
        axs[concept_i][1].yaxis.set_label_position("right")
        axs[concept_i][1].yaxis.tick_right()

        for i, (img, rf_attr) in enumerate(zip([img1, img2], [rf_attr1, rf_attr2])):
            overlay = np.zeros_like(img)
            heatmap = np.abs(rf_attr)
            heatmap = np.where(heatmap>1,heatmap,0)
            heatmap = np.moveaxis(heatmap, 0, -1)
            overlay += heatmap * colors[concept_i]

            overlay = np.clip(overlay, 0, 1)

            img_masked = (1 - alpha) * img + alpha * overlay
            img_masked = np.clip(img_masked, 0, 1)

            axs[concept_i][i].imshow(img_masked)

    # Save the output
    plt.savefig(f"results/{fname}")
    return f, axs
            
def plot_multisample_rf(
    channels: np.ndarray,
    rf_heatmaps: list,
    main_imgs: list,
    add_imgs: list,
    rf_locations: list,
    percentages: list[float],
    alpha: float,
    threshold: float,
    title: str = "",
    pred = None,
    label=None,
    sim=None,
    fname: str = None
) -> tuple[Figure, Any]:
    """
    args (non-comprehensive):
        channels:     (2, n_concepts) selfie/ID channel indices, one column per concept
        rf_heatmaps:  [img_type][concept_i] -> attribution heatmap for the single main sample,
                    matching main_imgs[img_type] in size
        main_imgs:    [img_type] -> the single main sample image (selfie/ID under test)
        add_imgs:     [img_type][concept_i] -> list of up to 4 highest-activating reference crops
                    (already cropped and padded to a uniform size, e.g. via FeatureVisualization),
                    drawn as-is in the 2x2 grid without a heatmap overlay
        rf_locations: [img_type][concept_i] -> (row, col) pixel location of the conditioned neuron,
                    used to synthesize a visible highlight if its heatmap turns out empty
                    (e.g. a neuron with exactly zero relevance for this particular sample)
    returns:
        pyplot figure
    """
    n_concepts = channels.shape[1]

    # Normalize main images
    for img_type in range(2):
        img = img_as_float(main_imgs[img_type])
        if img.shape[0] == 3:
            img = np.moveaxis(img, 0, -1)
        main_imgs[img_type] = img

    colors = [
        np.array([1.0, 0.0, 0.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([1.0, 0.0, 1.0]),
        np.array([1.0, 1.0, 0.0]),
        np.array([0.0, 1.0, 1.0]),
    ]

    def blur_and_norm(arr):
        return max_norm(gaussian_blur(torch.tensor(arr).unsqueeze(0), kernel_size=19)[0]).numpy()

    def make_overlay(img, rf, color, fallback_loc=None):
        heatmap = blur_and_norm(np.abs(rf))

        # adaptively lower the threshold until something survives, so marginal
        # (but nonzero) relevance is never thresholded away entirely - mirrors
        # the same trick already used in bicrp.image.vis_opaque_img
        t = threshold
        vis = heatmap > t
        while not vis.any() and t > 1e-12:
            t *= 0.1
            vis = heatmap > t

        if not vis.any() and fallback_loc is not None:
            # the conditioned neuron carried exactly zero relevance for this
            # sample; synthesize a soft circular blob at its location the same
            # way real heatmaps get their look (blur an impulse), so a
            # receptive field is always shown instead of a bare image
            impulse = np.zeros_like(heatmap)
            row, col = fallback_loc
            impulse[..., row, col] = 1.0
            heatmap = blur_and_norm(impulse)
            vis = heatmap > threshold

        heatmap = np.where(vis, heatmap, 0)
        heatmap = np.moveaxis(heatmap, 0, -1)
        overlay = np.clip(heatmap * color, 0, 1)
        return np.clip((1 - alpha) * img + alpha * overlay, 0, 1)

    # Column layout per concept row (using GridSpec nested):
    # [2x2 grid] [main] [ch_label] [pct] [ch_label] [main] [2x2 grid]
    # We use 7 columns with width ratios
    col_ratios = [3, 3, 1.2, 3, 3]
    n_cols = 5

    fig = plt.figure(figsize=(18, 4.5 * n_concepts))
    fig.suptitle(title, fontsize=22, y=1.01)

    outer_gs = fig.add_gridspec(
        n_concepts, 1,
        hspace=0.3
    )

    if pred is not None and label is not None and sim is not None:
        # Determine colors and text
        label_text = "Match" if label else "Non-Match"
        label_color = 'green' if label else 'red'
        
        pred_text = "Match" if pred else "Non-Match"
        pred_color = 'green' if pred else 'red'
        
        # Create figure text with manual positioning
        fig.text(0.3, 0.96, "True Label: ", ha='right', va='top', fontsize=19, fontweight='bold')
        fig.text(0.32, 0.96, label_text, ha='left', va='top', fontsize=19, 
                fontweight='bold', color=label_color)
        
        fig.text(0.5, 0.96, "Prediction: ", ha='right', va='top', fontsize=19, fontweight='bold')
        fig.text(0.52, 0.96, pred_text, ha='left', va='top', fontsize=19, 
                fontweight='bold', color=pred_color)
        
        fig.text(0.7, 0.96, f"Similarity: {sim:.4f}", ha='center', va='top', fontsize=19)

    for concept_i in range(n_concepts):
        inner_gs = outer_gs[concept_i].subgridspec(
            1, n_cols,
            width_ratios=col_ratios,
            wspace=0.05
        )

        color = colors[0]#colors[concept_i % len(colors)]

        # ── LEFT 2x2 grid (highest activating reference crops) ──────────
        grid2x2_left = inner_gs[0].subgridspec(2, 2, hspace=0.05, wspace=0.05)
        crops_left = add_imgs[0][concept_i]
        for idx in range(4):
            r, c = divmod(idx, 2)
            ax = fig.add_subplot(grid2x2_left[r, c])
            if idx < len(crops_left):
                ax.imshow(crops_left[idx])
            ax.set_xticks([]); ax.set_yticks([])
            if idx == 0:
                ax.set_title("Most relevant samples", fontsize=15, pad=3, loc='left')

        # ── LEFT main image ──────────────────────────────────────────────
        ax_main_l = fig.add_subplot(inner_gs[1])
        ax_main_l.imshow(make_overlay(main_imgs[0], rf_heatmaps[0][concept_i], color, rf_locations[0][concept_i]))
        ax_main_l.set_xticks([]); ax_main_l.set_yticks([])
        ax_main_l.set_xlabel(f"Channel {channels[0, concept_i]}", fontsize=16, labelpad=4)
        if concept_i == 0:
            ax_main_l.set_title("Selfie", fontsize=17, pad=6)

        # ── Percentage ───────────────────────────────────────────────────
        ax_pct = fig.add_subplot(inner_gs[2])
        ax_pct.axis('off')
        ax_pct.text(0.5, 0.5, f"{percentages[concept_i]:.2%}",
                    ha='center', va='center', fontsize=16,
                    fontweight='bold', transform=ax_pct.transAxes)

        # ── RIGHT main image ─────────────────────────────────────────────
        ax_main_r = fig.add_subplot(inner_gs[3])
        ax_main_r.imshow(make_overlay(main_imgs[1], rf_heatmaps[1][concept_i], color, rf_locations[1][concept_i]))
        ax_main_r.set_xticks([]); ax_main_r.set_yticks([])
        ax_main_r.set_xlabel(f"Channel {channels[1, concept_i]}", fontsize=16, labelpad=4)
        if concept_i == 0:
            ax_main_r.set_title("ID", fontsize=17, pad=6)

        # ── RIGHT 2x2 grid (highest activating reference crops) ─────────
        grid2x2_right = inner_gs[4].subgridspec(2, 2, hspace=0.05, wspace=0.05)
        crops_right = add_imgs[1][concept_i]
        for idx in range(4):
            r, c = divmod(idx, 2)
            ax = fig.add_subplot(grid2x2_right[r, c])
            if idx < len(crops_right):
                ax.imshow(crops_right[idx])
            ax.set_xticks([]); ax.set_yticks([])
            if idx == 0:
                ax.set_title("Most relevant samples", fontsize=15, pad=3, loc='left')

    os.makedirs("results", exist_ok=True)
    plt.savefig(f"results/{fname}", bbox_inches='tight', dpi=150)
    return fig, fig

def pool(X, stride):
    K = [nn.functional.avg_pool2d(torch.from_numpy(o).unsqueeze(0).unsqueeze(1),kernel_size=stride, stride=stride, padding=0).squeeze().numpy() for o in X]
    return K

@torch.no_grad()
def vis_color_img(data_batch, heatmaps, rf=False, color='green', vis_th=0.2, crop_th=0.1, kernel_size=19) -> Image.Image:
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
    color: string
        Choice of color for relevant crop region.
    vis_th: between [0 and 1)
        Visualization Threshold: Increases tinge in regions where relevance is greater than max(relevance)*vis_th.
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

    if vis_th >= 1 or vis_th < 0:
        raise ValueError("'vis_th' must be between [0, 1)")
    if crop_th >= 1 or crop_th < 0:
        raise ValueError("'crop_th' must be between [0, 1)")

    colors = ['r', 'g', 'b']
    imgs = []
    for i in range(len(data_batch)):

        img = data_batch[i]

        overlay = np.zeros(img.shape())
        overlay[colors.index(color), :, :] = 1

        filtered_heat = max_norm(gaussian_blur(heatmaps[i].unsqueeze(0), kernel_size=kernel_size)[0])
        vis_mask = filtered_heat > vis_th 
       
        if rf:
            row1, row2, col1, col2 = get_crop_range(filtered_heat, crop_th)
            
            img_t = img[..., row1:row2, col1:col2]
            vis_mask_t = vis_mask[row1:row2, col1:col2]

            if img_t.sum() != 0 and vis_mask_t.sum() != 0:
                # check whether img_t or vis_mask_t is not empty
                img = img_t
                vis_mask = vis_mask_t

        img = img * vis_mask * overlay
        img = zimage.imgify(img.detach().cpu())

        imgs.append(img)

    return imgs