import torch
import numpy as np
import math
from typing import List, Union, Dict, Tuple
from bicrp.attribution import CondAttribution
from bicrp.maximization import Maximization
from collections.abc import Iterable
from bicrp.concepts import Concept
from bicrp.statistics import Statistics
from bicrp.hooks import FeatVisHook, FeatVisSimHook, SimHook
from bicrp.image import vis_img_heatmap
from crp.helper import load_maximization, load_statistics, load_stat_targets
from tqdm import tqdm
# from crp.receptive_field import ReceptiveField
from bicrp.concepts import ChannelConcept, Concept

from typing import Callable
from zennit.composites import NameMapComposite, Composite
import concurrent.futures

class FeatureVisualization:

    def __init__(
            self, attribution: CondAttribution, attribution_id: CondAttribution, dataset, layer_map: Dict[str, Concept], preprocess_fn: Callable=None,
            max_target="sum", abs_norm=True, path="FeatureVisualization", device=None):

        self.dataset = dataset
        self.layer_map = layer_map
        self.preprocess_fn = preprocess_fn

        self.attribution = attribution
        self.attribution_id = attribution_id

        self.device = attribution.device if device is None else device

        self.RelMax = Maximization("relevance", max_target, abs_norm, path)
        self.ActMax = Maximization("activation", max_target, abs_norm, path)
        self.SimMax = Maximization("similarity", max_target, abs_norm, path, sample_size=len(self.dataset))

        self.RelStats = Statistics("relevance", max_target, abs_norm, path)
        self.ActStats = Statistics("activation", max_target, abs_norm, path)
        self.SimStats = Statistics("similarity", max_target, abs_norm, path)

        self.ReField = None

    def preprocess_data(self, data):

        if callable(self.preprocess_fn):
            return self.preprocess_fn(data)
        else:
            return data

    def get_data_sample(self, index, preprocessing=True) -> Tuple[torch.tensor, int]:
        """
        returns a data sample from dataset at index.

        Parameter:
            index: integer
            preprocessing: boolean.tqdm
                If True, return the sample after preprocessing. If False, return the sample for plotting.
        """

        data, data2, target = self.dataset[index]
        data = data.to(self.device).unsqueeze(0)
        data2 = data2.to(self.device).unsqueeze(0)

        if preprocessing:
            data = self.preprocess_data(data)
            data2 = self.preprocess_data(data2)
        
        data.requires_grad = True
        data2.requires_grad = True
        return data, data2, target

    def multitarget_to_single(self, multi_target):

        raise NotImplementedError

    def run(self, composite: Composite, rec_layer, data_start, data_end, batch_size=32, checkpoint=500, on_device=None):

        print("Running Analysis...")
        saved_checkpoints = self.run_distributed_sim(composite, rec_layer, data_start, data_end, batch_size, checkpoint, on_device)

        print("Collecting results...")
        saved_files = self.collect_results(saved_checkpoints)

        return saved_files

    def run_distributed(self, composite: Composite, data_start, data_end, batch_size=16, checkpoint=500, on_device=None):
        """
        max batch_size = max(multi_targets) * data_batch
        data_end: exclusively counted
        """

        self.saved_checkpoints = {"r_max": [], "a_max": [], "s_max": [], "r_stats": [], "a_stats": [], "s_stats": []}
        last_checkpoint = 0

        n_samples = data_end - data_start
        samples = np.arange(start=data_start, stop=data_end)

        if n_samples > batch_size:
            batches = math.ceil(n_samples / batch_size)
        else:
            batches = 1
            batch_size = n_samples

        # feature visualization is performed inside forward and backward hook of layers
        name_map, dict_inputs = [], {}
        for l_name, concept in self.layer_map.items():
            # with this hook, relevance analysis is performed during the backward pass
            hook = FeatVisHook(self, concept, l_name, dict_inputs, on_device)
            name_map.append(([l_name], hook))
        fv_composite = NameMapComposite(name_map)

        if composite:
            composite.register(self.attribution.model)
        fv_composite.register(self.attribution.model)

        pbar = tqdm(total=batches, dynamic_ncols=True)

        concat_similarity = []

        for b in range(batches):

            pbar.update(1)

            samples_batch = samples[b * batch_size: (b + 1) * batch_size]
            data_batch, data2_batch, targets_samples = self.get_data_concurrently(samples_batch, preprocessing=True)

            targets_samples = np.array(targets_samples)  # numpy operation needed

            # convert multi target to single target if user defined the method
            data_broadcast, targets, sample_indices = [], [], []
            if batch_size == 1:
                targets_samples = np.expand_dims(targets_samples, axis=0)
            try:
                for i_t, target in enumerate(targets_samples):
                    single_targets = self.multitarget_to_single(target)
                    for st in single_targets:
                        targets.append(st)
                        data_broadcast.append(data_batch[i_t])
                        sample_indices.append(samples_batch[i_t])
                if len(data_broadcast) == 0:
                    continue
                # TODO: test stack
                data_broadcast = torch.stack(data_broadcast, dim=0)
                sample_indices = np.array(sample_indices)

            except NotImplementedError:
                data_broadcast, data2_broadcast, targets, sample_indices = data_batch, data2_batch, targets_samples, samples_batch

            conditions = [{self.attribution.MODEL_OUTPUT_NAME: [t]} for t in targets]
            # dict_inputs is linked to FeatHooks
            dict_inputs["sample_indices"] = sample_indices
            dict_inputs["targets"] = targets
            
            attribution = self.attribution(data_broadcast, conditions, None)

            if b % checkpoint == checkpoint - 1:
                self._save_results((last_checkpoint, sample_indices[-1] + 1))
                last_checkpoint = sample_indices[-1] + 1

        self._save_results((last_checkpoint, sample_indices[-1] + 1))

        if composite:
            composite.remove()
        fv_composite.remove()

        pbar.close()

        return self.saved_checkpoints
    
    def run_distributed_sim(self, composite: Composite, rec_layer, data_start, data_end, batch_size=16, checkpoint=500, on_device=None):
        """
        rec_layer for data minimization
        max batch_size = max(multi_targets) * data_batch
        data_end: exclusively counted
        """

        self.saved_checkpoints = {"r_max": [], "a_max": [], "s_max": [], "r_stats": [], "a_stats": [], "s_stats": []}
        last_checkpoint = 0

        n_samples = data_end - data_start
        samples = np.arange(start=data_start, stop=data_end)

        if n_samples > batch_size:
            batches = math.ceil(n_samples / batch_size)
        else:
            batches = 1
            batch_size = n_samples

        # feature visualization is performed inside forward and backward hook of layers
        dicts_rel = [{}, {}]
        name_maps, dicts_inputs = [[], []], [{}, {}]
        for c_attr, dict_rel, name_map, dict_inputs in \
            zip([self.attribution, self.attribution_id], dicts_rel, name_maps, dicts_inputs):
            
            for l_name, concept in self.layer_map.items():
                # with this hook, relevance analysis is performed during the backward pass
                if l_name == rec_layer:
                    hook = FeatVisSimHook(self, concept, l_name, dict_inputs, dict_rel, on_device)
                else:
                    hook = FeatVisHook(self, concept, l_name, dict_inputs, on_device)
                name_map.append(([l_name], hook))
            fv_composite = NameMapComposite(name_map)

            if composite:
                composite.register(c_attr.model)
            fv_composite.register(c_attr.model)

        pbar = tqdm(total=batches, dynamic_ncols=True)

        concat_similarity = []

        for b in range(batches):

            pbar.update(1)

            samples_batch = samples[b * batch_size: (b + 1) * batch_size]
            data_batch, data2_batch, targets_samples = self.get_data_concurrently(samples_batch, preprocessing=True)

            targets_samples = np.array(targets_samples)  # numpy operation needed

            # convert multi target to single target if user defined the method
            data_broadcast, targets, sample_indices = [], [], []
            if batch_size == 1:
                targets_samples = np.expand_dims(targets_samples, axis=0)
            try:
                for i_t, target in enumerate(targets_samples):
                    single_targets = self.multitarget_to_single(target)
                    for st in single_targets:
                        targets.append(st)
                        data_broadcast.append(data_batch[i_t])
                        sample_indices.append(samples_batch[i_t])
                if len(data_broadcast) == 0:
                    continue
                data_broadcast = torch.stack(data_broadcast, dim=0)
                sample_indices = np.array(sample_indices)

            except NotImplementedError:
                data_broadcast, data2_broadcast, targets, sample_indices = data_batch, data2_batch, targets_samples, samples_batch

            conditions = [{self.attribution.MODEL_OUTPUT_NAME: [t]} for t in targets]
            # dict_inputs is linked to FeatHooks
            dicts_inputs[0]["sample_indices"] = sample_indices
            dicts_inputs[0]["targets"] = targets
            dicts_inputs[1]["sample_indices"] = sample_indices
            dicts_inputs[1]["targets"] = targets

            pred1 = self.attribution.model(data_broadcast)
            pred2 = self.attribution_id.model(data2_broadcast)
            
            # record relevance for every output node through backward in FeatVisSimHook
            _ = self.attribution(data_broadcast, conditions)#, compute_similarity=True)
            _ = self.attribution_id(data2_broadcast, conditions)#, compute_similarity=True)

            # reduce spatial dimension
            reduced_rel = [rel[rec_layer].sum((2, 3)) for rel in dicts_rel]
            self.analyze_similarity(reduced_rel, rec_layer, sample_indices, targets, mode="intra")

            if b % checkpoint == checkpoint - 1:
                self._save_results((last_checkpoint, sample_indices[-1] + 1))
                last_checkpoint = sample_indices[-1] + 1

        # TODO: what happens if result arrays are empty?
        #self.SimMax._save_sim_results(rec_layer, (0, sample_indices[-1] + 1))
        self._save_results((last_checkpoint, sample_indices[-1] + 1))

        if composite:
            composite.remove()
        fv_composite.remove()

        pbar.close()

        return self.saved_checkpoints

    @torch.no_grad()
    def analyze_relevance(self, rel, layer_name, concept, data_indices, targets):
        """
        Finds input samples that maximally activate each neuron in a layer and most relevant samples
        """
        d_c_sorted, rel_c_sorted, rf_c_sorted = self.RelMax.analyze_layer(rel, concept, layer_name, data_indices)

        self.RelStats.analyze_layer(d_c_sorted, rel_c_sorted, rf_c_sorted, layer_name, targets)
        pass

    @torch.no_grad()
    def analyze_similarity(self, rel, layer_name, data_indices, targets, mode="inter"):
        """
        Finds input samples that maximize neuron similarity in a layer and most relevant samples
        """
        d_c_sorted, rel_c_sorted, rf_c_sorted = self.SimMax.analyze_layer_sim(
            rel, layer_name, data_indices, rel_max=self.RelMax, mode=mode)

        pass
        # self.RelStats.analyze_layer_sim(d_c_sorted, rel_c_sorted, rf_c_sorted, layer_name, targets)

    @torch.no_grad()
    def analyze_activation(self, act, layer_name, concept, data_indices, targets):
        """
        Finds input samples that maximally activate each neuron in a layer and most relevant samples
        """

        # activation analysis once per sample if multi target dataset
        unique_indices = np.unique(data_indices, return_index=True)[1]
        data_indices = data_indices[unique_indices]
        act = act[unique_indices]
        targets = targets[unique_indices]

        d_c_sorted, act_c_sorted, rf_c_sorted = self.ActMax.analyze_layer(act, concept, layer_name, data_indices)

        self.ActStats.analyze_layer(d_c_sorted, act_c_sorted, rf_c_sorted, layer_name, targets)

    def _save_results(self, d_index=None):

        self.saved_checkpoints["r_max"].extend(self.RelMax._save_results(d_index))
        self.saved_checkpoints["a_max"].extend(self.ActMax._save_results(d_index))
        self.saved_checkpoints["s_max"].extend(self.SimMax._save_results(d_index))
        self.saved_checkpoints["r_stats"].extend(self.RelStats._save_results(d_index))
        self.saved_checkpoints["a_stats"].extend(self.ActStats._save_results(d_index))

    def collect_results(self, checkpoints: Dict[str, List[str]], d_index: Tuple[int, int] = None):

        saved_files = {}

        saved_files["s_max"] = self.SimMax.collect_results(checkpoints["s_max"], d_index)
        saved_files["r_max"] = self.RelMax.collect_results(checkpoints["r_max"], d_index)
        saved_files["a_max"] = self.ActMax.collect_results(checkpoints["a_max"], d_index)
        saved_files["r_stats"] = self.RelStats.collect_results(checkpoints["r_stats"], d_index)
        saved_files["a_stats"] = self.ActStats.collect_results(checkpoints["a_stats"], d_index)

        return saved_files

    # TODO: write dataloader because of multi target and speed
    def get_data_concurrently(self, indices: Union[List, np.ndarray, torch.tensor], preprocessing=False):

        if len(indices) == 1:
            data, data2, label = self.get_data_sample(indices[0], preprocessing)
            return data, data2, label

        threads = []
        data_returned = []
        data2_returned = []
        labels_returned = []
        with concurrent.futures.ThreadPoolExecutor() as executor:
            for index in indices:
                future = executor.submit(self.get_data_sample, index, preprocessing)
                threads.append(future)

        for t in threads:
            single_data = t.result()[0]
            single_data2 = t.result()[1]
            single_label = t.result()[2]
            data_returned.append(single_data)
            data2_returned.append(single_data2)
            labels_returned.append(single_label)

        data_returned = torch.cat(data_returned, dim=0)
        data2_returned = torch.cat(data2_returned, dim=0)
        return data_returned, data2_returned, labels_returned

    # def add_receptive_field(self, RF: ReceptiveField):

    #     self.ReField = RF

    def get_max_reference(
            self, concept_ids: Union[int,list], layer_name: str, mode="relevance", r_range: Tuple[int, int] = (0, 8), composite: Composite=None,
            rf=False, plot_fn=vis_img_heatmap, batch_size=32)-> Dict:
        """
        Retreive reference samples for a list of concepts in a layer. Relevance, Similarity and Activation Maximization
        are availble if FeatureVisualization was computed for the mode. In addition, conditional heatmaps can be computed on reference samples.
        If the crp.concept class (supplied to the FeatureVisualization layer_map) implements masking for a single neuron in the 'mask_rf' method, 
        the reference samples and heatmaps can be cropped using the receptive field of the most relevant or active neuron.

        Parameters:
        ----------
        concept_ids: int or list
        layer_name: str
        mode: "relevance", "similarity" or "activation"
            Relevance, Similarity or Activation Maximization 
        r_range: Tuple(int, int)
            Range of N-top reference samples. For example, (3, 7) corresponds to the Top-3 to -6 samples.
            Argument must be a closed set i.e. second element of tuple > first element.
        composite: zennit.composites or None
            If set, compute conditional heatmaps on reference samples. `composite` is used for the CondAttribution object.
        rf: boolean
            If True, compute the CRP heatmap for the most relevant/most activating neuron only to restrict the conditonal heatmap
            on the receptive field.
        plot_fn: callable function with signature (samples: torch.Tensor, heatmaps: torch.Tensor, rf: boolean) or None
            Draws reference images. The function receives as input the samples used for computing heatmaps before preprocessing 
            with self.preprocess_data and the final heatmaps after computation. In addition, the boolean flag 'rf' is passed to it.
            The return value of the function should correspond to the Cache supplied to the FeatureVisualization object (if available).
            If None, the raw tensors are returned.
        batch_size: int
            If heatmap is True, describes maximal batch size of samples to compute for conditional heatmaps.

        Returns:
        -------
        ref_c: dictionary.
            Key values correspond to channel index and values are reference samples. The values depend on the implementation of
            the 'plot_fn'.
        """

        ref_c = {}
        if not isinstance(concept_ids, Iterable):
            concept_ids = [concept_ids]
        if mode == "relevance":
            d_c_sorted, _, rf_c_sorted = load_maximization(self.RelMax.PATH, layer_name)
        elif mode == "activation":
            d_c_sorted, _, rf_c_sorted = load_maximization(self.ActMax.PATH, layer_name)
        elif mode == "similarity":
            d_c_sorted, rel_c_sorted, rf_c_sorted = load_maximization(self.SimMax.PATH, layer_name)
        else:
            raise ValueError("`mode` must be `relevance`, `similarity` or `activation`")

        if rf and not composite:
            warnings.warn("The receptive field is only computed, if you fill the 'composite' argument with a zennit Composite.")

        for c_id in concept_ids:

            d_indices = d_c_sorted[r_range[0]:r_range[1], c_id]
            n_indices = rf_c_sorted[r_range[0]:r_range[1], c_id]

            if mode == "similarity":
                ref_c[c_id] = self._load_ref_and_sim(d_indices, c_id, n_indices, layer_name, composite, rf, plot_fn, batch_size)
            else:
                ref_c[c_id] = self._load_ref_and_sim(d_indices, c_id, n_indices, layer_name, composite, rf, plot_fn, batch_size)
                # ref_c[c_id] = self._load_ref_and_attribution(d_indices, c_id, n_indices, layer_name, composite, rf, plot_fn, batch_size)

        return ref_c

    def _load_ref_and_attribution(self, d_indices, c_id, n_indices, layer_name, composite, rf, plot_fn, batch_size):

        data_batch, data_batch2, _ = self.get_data_concurrently(d_indices, preprocessing=False)

        if composite:
            data_p = self.preprocess_data(data_batch)
            heatmaps = self._attribution_on_reference(data_p, c_id, layer_name, composite, rf, n_indices, batch_size)

            if callable(plot_fn):
                return plot_fn(data_batch.detach(), heatmaps.detach(), rf, crop_th=0.33)
            else:
                return data_batch.detach().cpu(), heatmaps.detach().cpu()

        else:
            return data_batch.detach().cpu()

    def _load_ref_and_sim(self, d_indices, c_id, n_indices, layer_name, composite, rf, plot_fn, batch_size):

        data_batch, data_batch2, _ = self.get_data_concurrently(d_indices, preprocessing=False)

        if composite:
            data_p = self.preprocess_data(data_batch)
            heatmaps1 = self._attribution_on_reference(data_p, c_id, layer_name, composite, rf, n_indices, batch_size)

            data_p = self.preprocess_data(data_batch2)
            heatmaps2 = self._attribution_on_reference(data_p, c_id, layer_name, composite, rf, n_indices, batch_size)

            if callable(plot_fn):
                return {
                    "selfie": plot_fn(data_batch.detach(), heatmaps1.detach(), rf, crop_th=0.33),
                    "id": plot_fn(data_batch2.detach(), heatmaps2.detach(), rf, crop_th=0.33)
                    }
            else:
                return [
                    data_batch.detach().cpu(), heatmaps1.detach().cpu(),
                    data_batch2.detach().cpu(), heatmaps2.detach().cpu()
                ]

        else:
            return data_batch.detach().cpu()
        
    def _attribution_on_reference(self, data, concept_id: int, layer_name: str, composite, rf=False, neuron_ids: list=[], batch_size=32):

        n_samples = len(data)
        if n_samples > batch_size:
            batches = math.ceil(n_samples / batch_size)
        else:
            batches = 1
            batch_size = n_samples

        if rf and (len(neuron_ids) != n_samples):
            raise ValueError("length of 'neuron_ids' must be equal to the length of 'data'")

        heatmaps = []
        for b in range(batches):
            data_batch = data[b * batch_size: (b + 1) * batch_size].detach().requires_grad_()
            
            if rf:
                batch_neuron_ids = neuron_ids[b * batch_size: (b + 1) * batch_size]
                conditions = [{layer_name: {concept_id: n_index}} for n_index in batch_neuron_ids]
                attr = self.attribution(data_batch, conditions, composite, mask_map=ChannelConcept.mask_rf, start_layer=layer_name, on_device=self.device)
            else:
                conditions = [{layer_name: [concept_id]}] 
                # initialize relevance with activation before non-linearity (could be changed in a future release)
                attr = self.attribution(data_batch, conditions, composite, start_layer=layer_name, on_device=self.device, exclude_parallel=False)

            heatmaps.append(attr.heatmap)

        return torch.cat(heatmaps, dim=0)

    def compute_stats(self, concept_id, layer_name: str, mode="relevance", top_N=5, mean_N=10, norm=False):

        if mode == "relevance":
            path = self.RelStats.PATH
        elif mode == "activation":
            path = self.ActStats.PATH 
        elif mode == "similarity":
            path = self.SimStats.PATH
        else:
            raise ValueError("`mode` must be `relevance`, `similarity` or `activation`")
        
        targets = load_stat_targets(path)

        rel_target = torch.zeros(len(targets))
        for i, t in enumerate(targets):
            _, rel_c_sorted, _ = load_statistics(path, layer_name, t)
            rel_target[i] = float(rel_c_sorted[:mean_N, concept_id].mean())
        
        
        args = torch.argsort(rel_target, descending=True)[:top_N]

        sorted_t = targets[args]
        sorted_rel = rel_target[args]

        if norm:
            sorted_rel = sorted_rel / sorted_rel[0]
        
        return sorted_t, sorted_rel

    def get_stats_reference( self, concept_id: int, layer_name: str, targets: list, mode="relevance", r_range: Tuple[int, int] = (0, 8),
            heatmap=False, composite=None, batch_size=32, rf=True):

        ref_t = {}

        if mode == "relevance":
            path = self.RelStats.PATH
        elif mode == "activation":
            path = self.ActStats.PATH 
        elif mode == "similarity":
            path = self.SimStats.PATH
        else:
            raise ValueError("`mode` must be `relevance`, `similarity` or `activation`")

        for t in targets:
            
            d_c_sorted, _, rf_c_sorted = load_statistics(path, layer_name, t)
            d_indices = d_c_sorted[r_range[0]:r_range[1], concept_id]

            if heatmap:
                data_batch, data_batch2, _ = self.get_data_concurrently(d_indices, preprocessing=True)
                data_batch = self.attribution_on_reference(data_batch, concept_id, layer_name, composite, batch_size)
            else:
                data_batch, data_batch2, _ = self.get_data_concurrently(d_indices, preprocessing=False)

            if rf and self.ReField:
                neuron_ids = rf_c_sorted[r_range[0]:r_range[1], concept_id]
                data_batch = self.ReField.weight_receptive_field(neuron_ids, data_batch, layer_name)

            ref_t[t] = data_batch

        return ref_t