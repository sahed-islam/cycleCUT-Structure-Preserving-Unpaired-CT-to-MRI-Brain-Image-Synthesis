# cycleCUT: Trustworthy Unpaired CT-to-MRI Translation

[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=flat&logo=PyTorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

This repository contains the official PyTorch implementation of **cycleCUT**, a deep learning architecture designed for unpaired medical image translation (CT to MRI). 

This project addresses a critical flaw in standard CycleGAN models: the tendency to "cheat" cycle-consistency metrics by hiding input data as steganographic noise. By combining patchwise contrastive learning (PatchNCE) with a novel **cycle-weight warmup schedule**, this framework eliminates artifact halos and ensures mathematically verifiable structural safety for medical imaging.

## Core Features

* **cycle-Weight Warmup Schedule:** Prevents the generator from hiding data (steganography) during early training epochs by linearly ramping up the cycle-consistency penalty ($\lambda_{cyc}$ 1.0 $\rightarrow$ 10.0).
* **Patchwise Contrastive Learning (PatchNCE):** Forces the model to preserve high-frequency spatial gradients and complex brain textures (gyri and sulci) without relying on paired ground-truth data.
* **Dual Architecture Options:**
  * `CUT`: A one-sided contrastive model optimized for absolute perceptual realism.
  * `cycleCUT`: A hybrid model that pays a modest "cycle tax" (slight smoothing) to guarantee strict anatomical structure preservation.
* **Single-Channel Processing:** Processes 256x256 grayscale tensors directly, bypassing the need for legacy two-channel windowing.

## Quantitative Results

Our models were evaluated on 744 unseen test cases. Because the dataset is unpaired, standard pixel metrics (PSNR) are invalid. We utilized distribution distances (FID/KID) for realism and structural metrics (NCC/Masked SSIM) for anatomical alignment.

| Model | FID (↓) | KID (↓) | Masked SSIM (↑) | NCC (↑) |
| :--- | :---: | :---: | :---: | :---: |
| Baseline (CycleGAN) | 145.32 | 0.0937 | 0.6711 | 0.3293 |
| Best Baseline (Perc+Attn) | 96.80 | 0.0501 | 0.5305 | 0.3408 |
| **CUT (Proposed)** | **54.43** | **0.0147** | N/A | 0.4933 |
| **cycleCUT (Proposed)** | 84.25 | 0.0449 | **0.9632** | **0.5172** |

* **Takeaway:** `CUT` achieves state-of-the-art realism, while `cycleCUT` achieves the highest verified structural safety.

## Architecture & Hyperparameters

* **Generator:** 9-block ResNet (downsamples spatial resolution while upsampling channel depth: 64 $\rightarrow$ 128 $\rightarrow$ 256).
* **Discriminator:** PatchGAN (evaluates realism on localized feature patches rather than the global image).
* **Optimizer:** Adam ($\beta_1 = 0.5$, deliberately lowered to stabilize discriminator momentum).
* **Batch Size:** 1 (optimized for Instance Normalization).
* **Random Seed:** 42 (locked for absolute scientific reproducibility).

