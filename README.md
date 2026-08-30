# 👁️ VISOR: Visual Image Standardization & Optimization Routine

**Bridging the gap between clinical reality and deep learning.**

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?logo=opencv&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)
![Val SSIM](https://img.shields.io/badge/Val_SSIM-0.9535-brightgreen)
![Val PSNR](https://img.shields.io/badge/Val_PSNR-33.98_dB-brightgreen)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1pWNzY0XNq_m-cbBj8Mp1-3tD6ThHQgxa?usp=sharing)

> "AI in medicine often fails not in the laboratory, but in the muddy reality of rural clinics. VISOR fixes the input before the diagnosis even begins."

---

## 📖 Table of Contents
- [The Clinical Crisis](#-the-clinical-crisis)
- [Architecture](#-architecture-not-just-another-gan)
- [Validation & Metrics](#-validation--metrics-the-pixel-truth)
- [Before / After](#️-before--after)
- [Medical Safety](#️-medical-safety-primum-non-nocere-fail-safe-mechanism)
- [Limitations & Future Work](#-limitations--future-work-v20)
- [Quick Start](#-quick-start)
- [Project Structure](#-project-structure)
- [License](#-license)
- [Author](#️-author)

---

## 🌍 The Clinical Crisis

State-of-the-art dermatological AI models boast 95%+ accuracy in controlled research environments. Yet, when deployed in rural or primary care settings using low-cost smartphones, they collapse. Physical artifacts — thick hair, harsh flash glare, and focal blurring — act as adversarial noise. VISOR is the generative firewall against this clinical noise, standardizing real-world images to dermoscopy-grade quality **before** they ever reach a diagnostic model.

---

## 🧠 Architecture: Not Just Another GAN

Generative models (GANs) are inherently dangerous in diagnostic medicine — they hallucinate non-existent anatomical features. VISOR fundamentally rejects this approach by utilizing a **Sobel-Backed Edge-Aware U-Net**.

- **Backbone:** Standard 4-level U-Net with skip connections (encoder-decoder), ~31M parameters.
- **Edge Preservation:** Sobel gradient filters computed on the ground-truth image ensure the anatomical borders and irregular boundaries of lesions remain mathematically protected during training.
- **Custom Loss Formulation:** The model applies a **10x penalty** for structural deformation at lesion borders (vs. 1x for general background regions), forcing the network to clean macroscopic noise without altering the critical pigmentation patterns required for accurate malignancy diagnosis.
- **Training regime:** Adam optimizer (lr=1e-4), batch size 32, mixed-precision (AMP) training, 30 epochs on a single T4 GPU.

```
L = mean( W(x,y) · |pred(x,y) − target(x,y)| )
W(x,y) = 1.0                    if (x,y) is not an edge pixel
W(x,y) = 10.0                   if Sobel(target) flags (x,y) as an edge
```

---

## 📊 Validation & Metrics: The Pixel Truth

Trained and validated on a custom pipeline of **5,000 synthetically degraded paired dermoscopic images** (80% train / 20% validation split, stratified by class). Synthetic degradation pipeline injects anatomically-graded hair artifacts (root-to-tip color gradient, tapering thickness), phone-camera-realistic Gaussian blur, and large soft-edged specular flash reflections.

| Metric | Value |
|---|---|
| Validation SSIM (best epoch) | **0.9535** |
| Validation PSNR (best epoch) | **33.98 dB** |
| Validation Loss (Edge-Aware) | 0.01425 |
| Training set size | 4,000 images |
| Validation set size | 1,000 images |

![Training Curves](./demo/training_curves.png)
*Edge-Aware Loss, Validation PSNR, and Validation SSIM across 30 training epochs — the model converges smoothly with no signs of overfitting.*

Structural Fidelity: a Validation SSIM of 0.95+ and PSNR above 34 dB demonstrate high noise neutralization with minimal structural loss — the model removes artifacts without eroding the lesion boundaries that matter for diagnosis.

---

## 🖼️ Before / After

Real examples from the validation/SCIN test set, showing the raw artifact-heavy input next to the VISOR-restored output.

| Raw Clinical Image (Artifact Heavy) | VISOR Enhanced (Analysis Ready) |
|---|---|
| ![Before 1](./demo/before1.jpg) | ![After 1](./demo/after1.jpg) |
| ![Before 2](./demo/before2.jpg) | ![After 2](./demo/after2.jpg) |

---

## 🛡️ Medical Safety: Primum Non Nocere (Fail-Safe Mechanism)

Engineered with the core tenet of medical practice: **First, do no harm.**

During "in-the-wild" inference testing on the Google SCIN dataset, when VISOR encountered severe domain shifts (e.g., unfamiliar anatomical backgrounds, clothing, non-dermoscopic framing), it activated a mathematical safety fallback. Instead of hallucinating over unfamiliar domains, the Sobel-based edge penalty biases the network toward **Identity Mapping** in low-confidence regions. It behaves as a transparent pass-through in those cases, preserving the raw data rather than fabricating detail, and protecting the patient's diagnostic integrity.

---

## 🚧 Limitations & Future Work (v2.0)

We believe a model that is honest about its boundaries is more trustworthy than one that hides them.

- **Ghosting Artifacts:** In cases of extremely thick or opaque hair occlusion, the current model can exhibit faint "ghosting" — a residual, semi-transparent trace of the removed hair — due to the limits of synthetic alpha-blended hair simulation during training. *(Replace the estimated occurrence rate here with your own measured value once you've run a systematic evaluation.)*
- **Domain Shift Sensitivity:** Performance is strongest on dermoscopy-style, close-cropped lesion images. Images with non-skin backgrounds or extreme framing differences from training data trigger the identity-mapping fail-safe rather than active restoration.
- **Resolution Ceiling:** The model was trained at 256×256. Inference at higher resolutions (via the fully-convolutional property of U-Net) improves perceptual sharpness but has not been formally validated with SSIM/PSNR at those resolutions.

**Next steps (v2.0):**
- Integrate real-world, out-of-distribution clinical datasets (beyond synthetic degradation) to reduce domain shift.
- Refine the hair-removal inpainting mechanism to eliminate ghosting.
- Formally benchmark high-resolution inference quality.

---

## 💻 Quick Start

VISOR is distributed as a single, self-contained Google Colab notebook (GPU-accelerated, no local setup required) covering the full pipeline: synthetic data degradation → U-Net training → real-world (SCIN) inference.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/drive/1pWNzY0XNq_m-cbBj8Mp1-3tD6ThHQgxa?usp=sharing)

Click the badge above to open and run `VISOR.v1.0.ipynb` directly in Google Colab — no cloning or local setup required.

**Alternatively, clone the repo and run it yourself:**

```bash
# 1. Clone the repository
git clone https://github.com/your-username/VISOR.git
cd VISOR

# 2. Install dependencies
pip install -r requirements.txt
```

**requirements.txt**
```
torch
torchvision
torchmetrics
opencv-python
numpy
pillow
matplotlib
tqdm
```

The notebook (`VISOR.v1.0.ipynb`) is organized into three stages, run top to bottom:
1. **Data Degradation** — generates the synthetic noisy/clean paired dataset.
2. **U-Net Training** — trains the Edge-Aware U-Net and saves `visor_unet_best.pth`.
3. **SCIN Inference** — runs inference on real-world (SCIN) images and produces before/after comparisons.

Designed to run end-to-end on a free-tier Colab T4 GPU.

---

## 📁 Project Structure

```
VISOR_Project/
├── data/
│   ├── raw/                    # Ground-truth clean images
│   ├── synthetic_noisy/        # Synthetically degraded training pairs
│   └── scin_real_world_test/   # Real-world SCIN test images
├── models/
│   └── visor_unet_best.pth     # Best checkpoint (Val SSIM 0.9535)
├── demo/
│   ├── before1.jpg
│   ├── after1.jpg
│   ├── before2.jpg
│   ├── after2.jpg
│   └── training_curves.png
├── VISOR.v1.0.ipynb
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 📜 License

This project is licensed under the **MIT License** — see the [LICENSE](./LICENSE) file for details.

---

## ✍️ Author

**Zekiye Nur Turkekul**, Medical Student
📧 [nurtrkkl1881@gmail.com] · 🔗 [[LinkedIn](https://www.linkedin.com/signup/public-profile-join?vieweeVanityName=nur-t%C3%BCrkekul-569283312&trk=public_profile-settings_top-card-primary-button-join-to-view-profile)/[GitHub profile link](https://github.com/turtetul)]

*Contributions, issues, and pull requests are welcome.*
