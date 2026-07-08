# Predicting Human Annotator Disagreement

> A deep learning project that predicts the full distribution of human annotator responses for CIFAR-10 images, rather than a single hard class label.

---

## Overview

Standard image classifiers output one label per image. This project builds a model that outputs a **10-dimensional probability distribution** representing how a population of ~50 human annotators would vote on the class of a given image. The degree of human disagreement is measured using **Shannon entropy** — low entropy means everyone agreed, high entropy means humans were spread across multiple classes.

The model is trained on **CIFAR-10H**, a dataset of over 511,000 human categorisation decisions across the 10,000 CIFAR-10 test images.

---

## Results

| Loss Function | KL ↓ | JSD ↓ | Cosine ↑ | Pearson r ↑ | Spearman ρ ↑ | P@100 | P@500 |
|--------------|-------|--------|---------|------------|-------------|-------|-------|
| KL Divergence | **0.2337** | 0.0494 | **0.9420** | **0.4186** | **0.4147** | 0.150 | 0.526 |
| JS Divergence | 0.4761 | **0.0486** | 0.9380 | 0.3281 | 0.3777 | 0.170 | 0.518 |
| Custom (KL+H) | 0.2761 | 0.0499 | 0.9342 | 0.4017 | 0.4163 | 0.170 | 0.524 |

**Best model:** KL Divergence (lowest test KL, best Pearson and Spearman correlations)

**Key finding:** Two-stage pretraining reduces test KL by **67%** compared to training on soft labels alone (0.72 → 0.24).

---

## Architecture

- **Backbone:** ResNet-18 adapted for 32×32 inputs
  - First conv changed from 7×7 stride-2 → 3×3 stride-1
  - MaxPool layer removed
- **Prediction head:** Linear (512→10) or MLP (512→256→10) with softmax
- **Output:** 10-dimensional probability distribution summing to 1

---

## Datasets

| Dataset | Images | Labels | Purpose |
|---------|--------|--------|---------|
| CIFAR-10H | 10,000 | Soft (probability vectors) | Main training target |
| CIFAR-10 train | 50,000 | Hard (one-hot) | Backbone pretraining only |

**Data split (seed=42):** 6,000 train / 2,000 val / 2,000 test

Download CIFAR-10H soft labels:
```
https://github.com/jcpeterson/cifar-10h/raw/master/data/cifar10h-probs.npy
https://github.com/jcpeterson/cifar-10h/raw/master/data/cifar10h-counts.npy
```

---

## Training Strategy

**Stage 1 — Hard-label pretraining (50 epochs)**
```
Train ResNet-18 on 50,000 CIFAR-10 images with CrossEntropyLoss
```

**Stage 2 — Soft-label fine-tuning (up to 60 epochs)**
```
Fine-tune on 6,000 CIFAR-10H images with soft-label loss
Backbone LR: 0.0001 | Head LR: 0.001
Early stopping patience: 10 epochs
```

---

## Loss Functions

**Loss 1 — KL Divergence (mandatory)**
```
L = (1/N) Σ Σ p(y) log(p(y) / q(y))
```

**Loss 2 — Jensen-Shannon Divergence**
```
L = (1/N) Σ JSD(p || q)
  where JSD(p,q) = 0.5 * KL(p||m) + 0.5 * KL(q||m), m = 0.5(p+q)
```

**Loss 3 — Custom: KL + Entropy Error Penalty**
```
L = KL(p||q) + α × (H(p) - H(q))²
  where H(x) = -Σ x(y) log₂ x(y), α = 0.5
```
KL alone does not penalise predicting the wrong level of uncertainty. The entropy penalty explicitly forces the model to predict the correct degree of disagreement.

---

## Ablation Studies

| Ablation | Comparison | Result |
|----------|-----------|--------|
| B — Loss function | KL vs JS vs Custom | KL wins (0.234) |
| C — Training strategy | Scratch vs Pretrain→FT | **67% improvement** (0.72 → 0.24) |
| D — Head architecture | Linear vs MLP | MLP slightly better (0.234 vs 0.252) |
| A — Backbone init *(bonus)* | Random vs Standard FT vs Differential LR | Differential LR best (0.252) |

---

## Robustness Checks

| Check | Finding |
|-------|---------|
| B — Corruption test | Predicted entropy increases monotonically with noise (0.42 → 1.19 bits at σ=0.40) |
| C — Per-class KL | Vehicle classes easiest (truck: 0.086), animal classes hardest (cat: 0.442) |
| A — Annotator subsampling *(bonus)* | KL increases only 0.045 from n=50 to n=10 annotators — robust |

---

## How to Run

### Option 1 — Google Colab (recommended)

1. Open [colab.research.google.com](https://colab.research.google.com) and create a new notebook
2. Enable GPU: **Runtime → Change runtime type → T4 GPU**
3. Upload the script and run:

```python
from google.colab import files
files.upload()   # upload cifar10h_complete.py

exec(open("cifar10h_complete.py").read())
```

4. Upload required data files when prompted:
   - `cifar-10-python.tar.gz` (~170MB)
   - `cifar10h-probs.npy` (~1.5MB)
   - `cifar10h-counts.npy` (~800KB)

### Option 2 — Local machine

```bash
pip install torch torchvision numpy matplotlib seaborn scipy scikit-learn grad-cam requests
python cifar10h_complete.py
```

---

## Requirements

```
torch
torchvision
numpy
matplotlib
seaborn
scipy
scikit-learn
pytorch-grad-cam
requests
```

---

## Output

All plots are saved to `plots/` and checkpoints to `checkpoints/`.

| File | Description |
|------|-------------|
| `plots/plot1_entropy_histogram.png` | Shannon entropy distribution across CIFAR-10H |
| `plots/plot2_per_class_entropy.png` | Per-class average annotator disagreement |
| `plots/plot3_confusion_matrix.png` | Annotator distribution confusion matrix |
| `plots/plot4_low_high_entropy_images.png` | Low vs high disagreement image examples |
| `plots/plot5_loss_curves.png` | Training and validation loss curves |
| `plots/plot6_entropy_scatter.png` | Predicted vs true entropy scatter plot |
| `plots/plot7_metric_comparison.png` | Model comparison across all metrics |
| `plots/plot8_qualitative_examples.png` | True vs predicted distributions |
| `plots/plot9_ablation_summary.png` | Ablation study summary |
| `plots/plot10_corruption_response.png` | Entropy vs corruption severity |
| `plots/plot11_per_class_kl.png` | Per-class KL divergence |
| `plots/plot12_gradcam.png` | Grad-CAM attention heatmaps |
| `plots/plot13_failure_cases.png` | Top 6 failure cases |
| `plots/plot14_manual_analysis.png` | Top 20 most confusing images |
| `plots/plot_ablationA_bonus.png` | Backbone initialisation ablation |
| `plots/plot_robustnessA_bonus.png` | Annotator subsampling robustness |
| `checkpoints/pretrained_backbone.pt` | Stage 1 pretrained backbone |
| `checkpoints/model_KL.pt` | Best model (KL loss) |
| `checkpoints/model_JS.pt` | JS divergence model |
| `checkpoints/model_Custom.pt` | Custom loss model |

---

## Training Protocol

| Setting | Value |
|---------|-------|
| Optimizer | AdamW |
| Head learning rate | 0.001 |
| Backbone learning rate | 0.0001 |
| Batch size | 128 |
| Pretrain epochs | 50 |
| Fine-tune max epochs | 60 |
| Early stopping patience | 10 |
| Weight decay | 1e-4 |
| Gradient clipping | max norm 1.0 |
| LR schedule | Cosine annealing |
| Random seed | 42 |

---

## Reference

Peterson, J. C., Battleday, R. M., Griffiths, T. L., and Russakovsky, O. (2019).
**Human Uncertainty Makes Classification More Robust.**
IEEE/CVF International Conference on Computer Vision (ICCV), pages 9617–9626.

He, K., Zhang, X., Ren, S., and Sun, J. (2016).
**Deep Residual Learning for Image Recognition.**
IEEE Conference on Computer Vision and Pattern Recognition (CVPR).

---

## Authors

- Karthik — SE23UCSE104
- Niyati — SE23UCSE128
- Vikas — SE23UCSE114
- Sai Sastha — SE23UCSE141
- Siddharda — SE23UCSE143

*Deep Neural Networks — CSE-2*
