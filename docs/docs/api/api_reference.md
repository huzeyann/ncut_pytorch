# API Reference

## Main Interface

::: ncut_pytorch.ncut.Ncut
    options:
      show_root_heading: true
      show_source: true

## Core Ncut Functions

::: ncut_pytorch.ncuts.ncut_nystrom.ncut_fn
::: ncut_pytorch.ncuts.ncut_nystrom.nystrom_propagate
::: ncut_pytorch.ncuts.ncut_kway.kway_ncut
::: ncut_pytorch.ncuts.ncut_kway.axis_align
::: ncut_pytorch.ncuts.ncut_kway.quick_kway
::: ncut_pytorch.ncuts.ncut_click.ncut_click_prompt

## Predictors

::: ncut_pytorch.predictor.predictor.NcutPredictor
::: ncut_pytorch.predictor.vision_predictor.NcutVisionPredictor
::: ncut_pytorch.predictor.dino_predictor.NcutDinov3Predictor
::: ncut_pytorch.predictor.dino_predictor.NcutDinoPredictor
::: ncut_pytorch.predictor.dino_predictor.NcutDinoPredictorFeatUp
::: ncut_pytorch.predictor.dino_predictor.NcutDinoPredictorSR

## Color Utilities

::: ncut_pytorch.color.coloring.mspace_color
::: ncut_pytorch.color.coloring.tsne_color
::: ncut_pytorch.color.coloring.umap_color
::: ncut_pytorch.color.coloring.rotate_rgb_cube

## M-space

::: ncut_pytorch.mspace.train.train_mspace_model
::: ncut_pytorch.mspace.train.MspaceTrainConfig
::: ncut_pytorch.mspace.ritz.ritz_extrapolate

## Math & Utilities

::: ncut_pytorch.utils.math.rbf_affinity
::: ncut_pytorch.utils.math.cosine_affinity
::: ncut_pytorch.utils.math.quantile_normalize
::: ncut_pytorch.utils.sigma.find_sigma_by_degree
