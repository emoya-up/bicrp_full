#!/bin/bash

uv run -m script.bicrp_experiments.same_concept_similarity -w="vggfaceepoch_2_loss_0.41_tri.pth" -l="features.conv_5_3"
uv run -m script.bicrp_experiments.same_concept_similarity -w="vggfaceepoch_2_loss_0.41_tri.pth" -l="features.conv_5_3"
uv run -m script.bicrp_experiments.same_concept_similarity -w="vggfaceepoch_2_loss_0.41_tri.pth" -l="features.conv_5_3"

uv run -m script.bicrp_experiments.same_concept_similarity -w="vggfaceepoch_5_loss_0.24_tri.pth" -l="features.conv_5_3"
uv run -m script.bicrp_experiments.same_concept_similarity -w="vggfaceepoch_5_loss_0.24_tri.pth" -l="features.conv_5_3"
uv run -m script.bicrp_experiments.same_concept_similarity -w="vggfaceepoch_2_loss_0.41_tri.pth" -l="features.conv_5_3"