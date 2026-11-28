import torch
import numpy as np
import gc
import os
from pathlib import Path
from typing import List, Tuple
from tqdm import tqdm

from bicrp.concepts import Concept
from bicrp.visualize import pool


class Maximization:

    def __init__(self, mode="relevance", max_target="sum", abs_norm=False, path=None, sample_size=40):

        self.d_c_sorted, self.rel_c_sorted, self.rf_c_sorted = {}, {}, {}
        self.SAMPLE_SIZE = sample_size

        self.max_target = max_target
        self.abs_norm = abs_norm

        # generate path string for filenames
        if abs_norm:
            norm_str = "normed"
        else:
            norm_str = "unnormed"

        if mode == "relevance":
            self.sub_folder = Path(f"RelMax_{max_target}_{norm_str}/")
        elif mode == "activation":
            self.sub_folder = Path(f"ActMax_{max_target}_{norm_str}/")
        elif mode == "similarity":
            self.sub_folder = Path(f"SimMax_{max_target}_{norm_str}/")
        else:
            raise ValueError("<mode> must be 'relevance', 'similarity' or 'activation'.")

        self.PATH = Path(path) / self.sub_folder if path else self.sub_folder

        self.PATH.mkdir(parents=True, exist_ok=True)
        # TODO: what happens if rf_c_sorted is empty? In sort and save
        # TODO: activation in save path instead of relevance!
        # TODO: for statistics in other class: make dummy variable for extra datset instead of SDS
        # TODO: how preprocessing?

    def analyze_layer(self, rel, concept: Concept, layer_name: str, data_indices):

        d_c_sorted, rel_c_sorted, rf_c_sorted = concept.reference_sampling(
            rel, layer_name, self.max_target, self.abs_norm)
        # convert batch index to dataset wide index
        data_indices = torch.from_numpy(data_indices).to(d_c_sorted)
        d_c_sorted = torch.take(data_indices, d_c_sorted)

        SZ = self.SAMPLE_SIZE
        self.concatenate_with_results(layer_name, d_c_sorted[:SZ], rel_c_sorted[:SZ], rf_c_sorted[:SZ])
        self.sort_result_array(layer_name)

        return d_c_sorted, rel_c_sorted, rf_c_sorted
    
    def analyze_layer_sim(self, rel, layer_name: str, data_indices, rel_max: "Maximization" = None, mode="inter"):

        # tensor product for both images reveals channel-wise similarity
        R = np.outer(rel[0].detach().cpu().numpy(), rel[1].detach().cpu().numpy())
        total_R = np.sum(R)

        # highly dependent on batch_size 1
        d_c_sorted = torch.zeros((1, rel[0].shape[1]), dtype=torch.long)
        data_indices = torch.from_numpy(data_indices).to(d_c_sorted)
        d_c_sorted = torch.take(data_indices, d_c_sorted)

        if mode == "inter":
            # sum the relevance products for a representation of similarity
            # represents similarity of the channel to all other channels (in the reference sample)
            rel_c_sorted = np.sum(R, axis=1)
        elif mode == "intra":
            # use the relevance product of the channel with itself
            # represents similarity of the channel to itself (in the reference sample)
            rel_c_sorted = np.diagonal(R).copy()
        # normalize and convert channel relevances
        # print(f"data_indices: {data_indices}")
        # print(f"maximal rel: {np.max(rel_c_sorted)}, total_rel: {total_R}")
        # rel_c_sorted = torch.tensor(np.abs(rel_c_sorted) / np.abs(total_R)).unsqueeze(0)
        rel_c_sorted = torch.tensor(rel_c_sorted / np.abs(total_R)).unsqueeze(0)

        # copy the rf index from RelMax's top-K entries for this layer, matched by dataset index
        rf_c_sorted = torch.zeros((1, rel[0].shape[1]), dtype=torch.long)
        if rel_max is not None and layer_name in rel_max.d_c_sorted:
            ref_d = rel_max.d_c_sorted[layer_name].to(d_c_sorted)    # [K, n_channels]
            ref_rf = rel_max.rf_c_sorted[layer_name].to(rf_c_sorted)  # [K, n_channels]

            target = d_c_sorted[0]                      # [n_channels], dataset index per channel
            match = ref_d == target.unsqueeze(0)         # [K, n_channels]
            found = match.any(dim=0)                     # [n_channels]
            first_row = match.long().argmax(dim=0)        # first matching row per channel (0 if none found)

            matched_rf = torch.gather(ref_rf, 0, first_row.unsqueeze(0)).squeeze(0)
            rf_c_sorted[0] = torch.where(found, matched_rf, torch.zeros_like(matched_rf))

        SZ = self.SAMPLE_SIZE
        self.concatenate_with_results(layer_name, d_c_sorted[:SZ], rel_c_sorted[:SZ], rf_c_sorted[:SZ])
        self.sort_result_array(layer_name)

        return d_c_sorted, rel_c_sorted, rf_c_sorted

    def delete_result_arrays(self):

        self.d_c_sorted, self.rel_c_sorted, self.rf_c_sorted = {}, {}, {}
        gc.collect() 

    def concatenate_with_results(self, layer_name, d_c_sorted, rel_c_sorted, rf_c_sorted):

        if layer_name not in self.d_c_sorted:
            self.d_c_sorted[layer_name] = d_c_sorted
            self.rel_c_sorted[layer_name] = rel_c_sorted
            self.rf_c_sorted[layer_name] = rf_c_sorted

        else:
            self.d_c_sorted[layer_name] = torch.cat([d_c_sorted, self.d_c_sorted[layer_name]])
            self.rel_c_sorted[layer_name] = torch.cat([rel_c_sorted, self.rel_c_sorted[layer_name]])
            self.rf_c_sorted[layer_name] = torch.cat([rf_c_sorted, self.rf_c_sorted[layer_name]])

    def sort_result_array(self, layer_name):

        d_c_args = torch.flip(torch.argsort(self.rel_c_sorted[layer_name], dim=0), dims=(0,))
        d_c_args = d_c_args[:self.SAMPLE_SIZE]

        self.rel_c_sorted[layer_name] = torch.gather(self.rel_c_sorted[layer_name], 0, d_c_args)
        self.rf_c_sorted[layer_name] = torch.gather(self.rf_c_sorted[layer_name], 0, d_c_args)
        self.d_c_sorted[layer_name] = torch.gather(self.d_c_sorted[layer_name], 0, d_c_args)

    def sort_result_array_sim(self, layer_name):

        d_c_args = torch.flip(torch.argsort(self.rel_c_sorted[layer_name], dim=0), dims=(0,))
        d_c_args = d_c_args[:self.SAMPLE_SIZE]

        self.rel_c_sorted[layer_name] = torch.gather(self.rel_c_sorted[layer_name], 0, d_c_args)
        self.rf_c_sorted[layer_name] = torch.gather(self.rf_c_sorted[layer_name], 0, d_c_args)
        self.d_c_sorted[layer_name] = torch.gather(self.d_c_sorted[layer_name], 0, d_c_args)

    def _save_results(self, d_index: Tuple[int, int] = None):

        saved_files = []

        for layer_name in self.d_c_sorted:

            if d_index:
                filename = f"{layer_name}_{d_index[0]}_{d_index[1]}_"
            else:
                filename = f"{layer_name}_"
            
            np.save(self.PATH / Path(filename + "data.npy"), self.d_c_sorted[layer_name].detach().cpu().numpy())
            np.save(self.PATH / Path(filename + "rf.npy"), self.rf_c_sorted[layer_name].detach().cpu().numpy())
            np.save(self.PATH / Path(filename + "rel.npy"), self.rel_c_sorted[layer_name].detach().cpu().numpy())

            saved_files.append((layer_name, str(self.PATH / Path(filename))))

        self.delete_result_arrays()

        return saved_files
    
    def _save_sim_results(self, rec_layer, d_index: Tuple[int, int] = None):
        """
        deprecated
        """
        
        saved_files = []

        if d_index:
            filename = f"{rec_layer}_{d_index[0]}_{d_index[1]}_"
        else:
            filename = f"{rec_layer}_"
        
        # np.save(self.PATH / Path(filename + "data.npy"), self.d_c_sorted[layer_name].detach().cpu().numpy())
        # np.save(self.PATH / Path(filename + "rf.npy"), self.rf_c_sorted[layer_name].detach().cpu().numpy())
        np.save(self.PATH / Path(filename + "rel.npy"), self.rel_c_sorted[rec_layer])

        saved_files.append((rec_layer, str(self.PATH / Path(filename))))

        self.delete_result_arrays()

        return saved_files

    def collect_results(self, path_list: List[Tuple[str, str]], d_index: Tuple[int, int] = None):

        self.delete_result_arrays()

        pbar = tqdm(total=len(path_list), dynamic_ncols=True)

        for l_name, path in path_list:

            d_c_sorted = np.load(path + "data.npy")
            rf_c_sorted = np.load(path + "rf.npy")
            rel_c_sorted = np.load(path + "rel.npy")

            d_c_sorted, rf_c_sorted, rel_c_sorted = map(torch.from_numpy, [d_c_sorted, rf_c_sorted, rel_c_sorted])

            self.concatenate_with_results(l_name, d_c_sorted, rel_c_sorted, rf_c_sorted)
            # ensure SimMax is sorted with the correct method
            if self.PATH.parts[1][0] == "S":
                self.sort_result_array_sim(l_name)
            else:
                self.sort_result_array(l_name)

            pbar.update(1)

        for _, path in path_list:
            for suffix in ["data.npy", "rf.npy", "rel.npy"]:
                os.remove(path + suffix)

        pbar.close()

        return self._save_results(d_index)
