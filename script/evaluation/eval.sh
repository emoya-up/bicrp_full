#!/bin/bash

uv run -m script.bicrp_experiments.bilrp_featureviz -d="data" -f="feature_viz"

# with absolute relevance
uv run -m script.evaluation.eval -d="data" -f="feature_viz" -m="relevance"
uv run -m script.evaluation.eval -d="data" -f="feature_viz" -m="similarity"
uv run -m script.evaluation.eval -d="data" -f="feature_viz" -m="random"

# with signed relevance
uv run -m script.evaluation.eval -d="data" -f="feature_viz_norm" -m="relevance"
uv run -m script.evaluation.eval -d="data" -f="feature_viz_norm" -m="similarity"
uv run -m script.evaluation.eval -d="data" -f="feature_viz_norm" -m="random"

# faithfulness: first BiCRP-based ablation, then in random order
uv run -m script.evaluation.eval_faithfulness -w="vggfaceepoch_2_loss_0.41_tri.pth" -l="features.conv_5_3"
uv run -m script.evaluation.eval_faithfulness -w="vggfaceepoch_2_loss_0.41_tri.pth" -l="features.conv_5_3" --non_matches
uv run -m script.evaluation.eval_faithfulness -w="vggfaceepoch_2_loss_0.41_tri.pth" -l="features.conv_5_3" -r
uv run -m script.evaluation.eval_faithfulness -w="vggfaceepoch_2_loss_0.41_tri.pth" -l="features.conv_5_3" -r --non_matches

uv run -m script.evaluation.write_eval_results -d="results" --fig="results/faithfulness.png"