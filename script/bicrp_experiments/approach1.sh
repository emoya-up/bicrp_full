#!/bin/bash

uv run -m script.bicrp_experiments.concept_filtered -w="vggfaceepoch_2_loss_0.41_tri.pth" -l="features.conv_5_1"
uv run -m script.bicrp_experiments.concept_filtered -w="vggfaceepoch_2_loss_0.41_tri.pth" -l="features.conv_5_2"
uv run -m script.bicrp_experiments.concept_filtered -w="vggfaceepoch_2_loss_0.41_tri.pth" -l="features.conv_5_3"
uv run -m script.bicrp_experiments.concept_filtered -w="vggfaceepoch_2_loss_0.41_tri.pth" -l="features.conv_5_3"
uv run -m script.bicrp_experiments.concept_filtered -w="vggfaceepoch_2_loss_0.41_tri.pth" -l="features.conv_5_3"


uv run -m script.bicrp_experiments.concept_filtered -w="vggfaceepoch_5_loss_0.24_tri.pth" -l="features.conv_5_1"
uv run -m script.bicrp_experiments.concept_filtered -w="vggfaceepoch_5_loss_0.24_tri.pth" -l="features.conv_5_2"
uv run -m script.bicrp_experiments.concept_filtered -w="vggfaceepoch_5_loss_0.24_tri.pth" -l="features.conv_5_3"
uv run -m script.bicrp_experiments.concept_filtered -w="vggfaceepoch_5_loss_0.24_tri.pth" -l="features.conv_5_3"
uv run -m script.bicrp_experiments.concept_filtered -w="vggfaceepoch_5_loss_0.24_tri.pth" -l="features.conv_5_3"