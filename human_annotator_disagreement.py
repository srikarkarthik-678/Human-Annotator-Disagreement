# ══════════════════════════════════════════════════════════════════
# Predicting Human Annotator Disagreement — CIFAR-10H
# Complete code including all ablations and robustness checks
# (including bonus Ablation A and Robustness A)
# Seed: 42 | Device: CUDA
# ══════════════════════════════════════════════════════════════════

import subprocess, sys, os, random, requests

def install(pkg):
    subprocess.check_call([sys.executable, "-m", "pip", "install", pkg, "-q"])

install("grad-cam")

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.models as models
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from scipy.stats import entropy as scipy_entropy, pearsonr, spearmanr
from sklearn.model_selection import train_test_split

os.makedirs("plots", exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)

# ── SECTION 1: Global Settings ─────────────────────────────────────
SEED       = 42
NUM_EPOCHS = 50
FT_EPOCHS  = 60
BATCH_SIZE = 128
LR         = 1e-3
PATIENCE   = 10
EPS        = 1e-8
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")
print(f"Random seed : {SEED}")

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False

set_seed()

CLASS_NAMES = ["airplane","automobile","bird","cat","deer",
               "dog","frog","horse","ship","truck"]

# ── SECTION 2: Download / Load Datasets ────────────────────────────
print("\n=== Loading CIFAR-10 ===")

soft_train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ColorJitter(brightness=0.15, contrast=0.15),
    transforms.ToTensor(),
    transforms.Normalize((0.4914,0.4822,0.4465),(0.2023,0.1994,0.2010)),
])

eval_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914,0.4822,0.4465),(0.2023,0.1994,0.2010)),
])

hard_train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomCrop(32, padding=4),
    transforms.ToTensor(),
    transforms.Normalize((0.4914,0.4822,0.4465),(0.2023,0.1994,0.2010)),
])

cifar10_full = torchvision.datasets.CIFAR10(
    root="./data", train=True, download=True,
    transform=hard_train_transform
)

cifar10_test_raw = torchvision.datasets.CIFAR10(
    root="./data", train=False, download=True, transform=None
)

print(f"CIFAR-10 train size: {len(cifar10_full)}")
print(f"CIFAR-10 test size (= CIFAR-10H images): {len(cifar10_test_raw)}")

# Download CIFAR-10H soft labels
CIFAR10H_URL  = "https://github.com/jcpeterson/cifar-10h/raw/master/data/cifar10h-probs.npy"
CIFAR10H_PATH = "cifar10h-probs.npy"

if not os.path.exists(CIFAR10H_PATH):
    print("Downloading CIFAR-10H soft labels...")
    r = requests.get(CIFAR10H_URL, timeout=60)
    with open(CIFAR10H_PATH, "wb") as f:
        f.write(r.content)
    print("  Done.")

cifar10h_probs  = np.load(CIFAR10H_PATH).astype(np.float32)
cifar10h_counts = np.load("cifar10h-counts.npy") if os.path.exists("cifar10h-counts.npy") else None
print(f"CIFAR-10H shape : {cifar10h_probs.shape}")

# ── SECTION 3: Sanity Checks ───────────────────────────────────────
row_sums = cifar10h_probs.sum(axis=1)
assert np.allclose(row_sums, 1.0, atol=1e-5), "Rows don't sum to 1!"
assert cifar10h_probs.shape == (10000, 10)
assert (cifar10h_probs >= 0).all()
print("All sanity checks passed!")
print(f"Min row sum: {row_sums.min():.6f}, Max row sum: {row_sums.max():.6f}")

# ── SECTION 4: Split ───────────────────────────────────────────────
indices = np.arange(10000)
train_idx, temp_idx = train_test_split(indices, test_size=4000, random_state=SEED)
val_idx,   test_idx = train_test_split(temp_idx, test_size=2000, random_state=SEED)
print(f"Split — train: {len(train_idx)} | val: {len(val_idx)} | test: {len(test_idx)}")

def compute_entropy(probs):
    probs = np.clip(probs, EPS, 1.0)
    return -np.sum(probs * np.log2(probs), axis=-1)

true_entropy_all = compute_entropy(cifar10h_probs)
hard_labels      = np.array([cifar10_test_raw[i][1] for i in range(10000)])

# ── SECTION 5: Data Visualisations ────────────────────────────────
print("\n=== Creating Data Visualisations ===")

# Plot 1: Entropy histogram
fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(true_entropy_all, bins=60, color="#3B82F6", edgecolor="white", alpha=0.85)
ax.axvline(true_entropy_all.mean(), color="red", linestyle="--", linewidth=2,
           label=f"Mean = {true_entropy_all.mean():.2f} bits")
ax.set_xlabel("Shannon Entropy (bits)", fontsize=12)
ax.set_ylabel("Number of Images", fontsize=12)
ax.set_title("Distribution of Human Annotator Disagreement (CIFAR-10H)", fontsize=13)
ax.legend(fontsize=11)
plt.tight_layout()
plt.savefig("plots/plot1_entropy_histogram.png", dpi=150)
plt.show()
print("Plot 1 saved.")

# Plot 2: Per-class entropy
class_avg_entropy = [true_entropy_all[hard_labels == c].mean() for c in range(10)]
sorted_pairs = sorted(zip(class_avg_entropy, CLASS_NAMES))
sorted_entropy, sorted_names = zip(*sorted_pairs)

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.barh(sorted_names, sorted_entropy, color="#6366F1", edgecolor="white")
ax.set_xlabel("Average Entropy (bits)", fontsize=12)
ax.set_title("Per-Class Average Annotator Disagreement", fontsize=13)
for bar, val in zip(bars, sorted_entropy):
    ax.text(val + 0.005, bar.get_y() + bar.get_height()/2,
            f"{val:.2f}", va="center", fontsize=9)
plt.tight_layout()
plt.savefig("plots/plot2_per_class_entropy.png", dpi=150)
plt.show()
print("Plot 2 saved.")

# Plot 3: Confusion matrix
confusion_mat = np.zeros((10, 10))
for c in range(10):
    mask = hard_labels == c
    if mask.sum() > 0:
        confusion_mat[c] = cifar10h_probs[mask].mean(axis=0)

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(confusion_mat, annot=True, fmt=".2f", cmap="Blues",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
            linewidths=0.5, ax=ax)
ax.set_xlabel("Voted Class", fontsize=11)
ax.set_ylabel("True Class", fontsize=11)
ax.set_title("Annotator Distribution Confusion Matrix\n(row=true class, cell=average vote fraction)", fontsize=12)
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
plt.savefig("plots/plot3_confusion_matrix.png", dpi=150)
plt.show()
print("Plot 3 saved.")

# Plot 4: Low vs High entropy images
sorted_by_entropy = np.argsort(true_entropy_all)
low_idxs  = sorted_by_entropy[:8]
high_idxs = sorted_by_entropy[-8:]

fig = plt.figure(figsize=(16, 5))
fig.suptitle("Low Disagreement (top) vs High Disagreement (bottom) Images", fontsize=13)
gs = gridspec.GridSpec(2, 8, figure=fig, hspace=0.4)

for col, idx in enumerate(low_idxs):
    ax = fig.add_subplot(gs[0, col])
    img, _ = cifar10_test_raw[idx]
    ax.imshow(img)
    ax.set_title(f"H={true_entropy_all[idx]:.2f}", fontsize=7)
    ax.axis("off")

for col, idx in enumerate(high_idxs):
    ax = fig.add_subplot(gs[1, col])
    img, _ = cifar10_test_raw[idx]
    ax.imshow(img)
    ax.set_title(f"H={true_entropy_all[idx]:.2f}", fontsize=7)
    ax.axis("off")

plt.savefig("plots/plot4_low_high_entropy_images.png", dpi=150)
plt.show()
print("Plot 4 saved.")

# ── SECTION 6: Dataset Class ───────────────────────────────────────
class CIFAR10H_Dataset(Dataset):
    MEAN = (0.4914, 0.4822, 0.4465)
    STD  = (0.2023, 0.1994, 0.2010)

    def __init__(self, indices, soft_labels, augment=False):
        self.indices     = indices
        self.soft_labels = soft_labels
        if augment:
            self.transform = transforms.Compose([
                transforms.RandomHorizontalFlip(),
                transforms.RandomCrop(32, padding=4),
                transforms.ColorJitter(brightness=0.15, contrast=0.15),
                transforms.ToTensor(),
                transforms.Normalize(self.MEAN, self.STD),
            ])
        else:
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(self.MEAN, self.STD),
            ])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx        = self.indices[i]
        img, _     = cifar10_test_raw[idx]
        img_tensor = self.transform(img)
        label      = torch.tensor(self.soft_labels[idx], dtype=torch.float32)
        return img_tensor, label

train_ds = CIFAR10H_Dataset(train_idx, cifar10h_probs, augment=True)
val_ds   = CIFAR10H_Dataset(val_idx,   cifar10h_probs, augment=False)
test_ds  = CIFAR10H_Dataset(test_idx,  cifar10h_probs, augment=False)

train_loader    = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2, pin_memory=True)
val_loader      = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
test_loader     = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
pretrain_loader = DataLoader(cifar10_full, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)

# ── SECTION 7: Model Architecture ─────────────────────────────────
class ResNet18_CIFAR(nn.Module):
    def __init__(self, head_type="mlp", num_classes=10):
        super().__init__()
        backbone         = models.resnet18(weights=None)
        backbone.conv1   = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        backbone.maxpool = nn.Identity()
        self.features    = nn.Sequential(*list(backbone.children())[:-1])
        if head_type == "linear":
            self.head = nn.Linear(512, num_classes)
        elif head_type == "mlp":
            self.head = nn.Sequential(
                nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, num_classes)
            )

    def forward(self, x):
        f = self.features(x)
        f = f.view(f.size(0), -1)
        return F.softmax(self.head(f), dim=1)

linear_params = sum(p.numel() for p in ResNet18_CIFAR(head_type="linear").parameters())
mlp_params    = sum(p.numel() for p in ResNet18_CIFAR(head_type="mlp").parameters())
print(f"\nParameter counts:")
print(f"  ResNet-18 + Linear head : {linear_params:,}")
print(f"  ResNet-18 + MLP head    : {mlp_params:,}")

# ── SECTION 8: Loss Functions ──────────────────────────────────────
def kl_loss(q, p):
    q = torch.clamp(q, min=EPS)
    p = torch.clamp(p, min=EPS)
    return torch.mean(torch.sum(p * (torch.log(p) - torch.log(q)), dim=1))

def js_loss(q, p):
    q = torch.clamp(q, min=EPS)
    p = torch.clamp(p, min=EPS)
    m = 0.5 * (q + p)
    kl_pm = torch.sum(p * (torch.log(p) - torch.log(m)), dim=1)
    kl_qm = torch.sum(q * (torch.log(q) - torch.log(m)), dim=1)
    return torch.mean(0.5 * (kl_pm + kl_qm))

def custom_loss(q, p, alpha=0.5):
    q_c = torch.clamp(q, min=EPS)
    p_c = torch.clamp(p, min=EPS)
    kl      = torch.sum(p_c * (torch.log(p_c) - torch.log(q_c)), dim=1)
    h_true  = -torch.sum(p_c * torch.log2(p_c), dim=1)
    h_pred  = -torch.sum(q_c * torch.log2(q_c), dim=1)
    ent_err = (h_true - h_pred) ** 2
    return torch.mean(kl + alpha * ent_err)

LOSS_FNS = {"KL": kl_loss, "JS": js_loss, "Custom": custom_loss}

# ── SECTION 9: Training Helpers ────────────────────────────────────
def train_one_epoch(model, loader, optimizer, loss_fn):
    model.train()
    total = 0.0
    for imgs, labels in loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad()
        loss = loss_fn(model(imgs), labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += loss.item()
    return total / len(loader)

def eval_one_epoch(model, loader, loss_fn):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            total += loss_fn(model(imgs), labels).item()
    return total / len(loader)

def get_predictions(model, loader):
    model.eval()
    all_preds, all_trues = [], []
    with torch.no_grad():
        for imgs, labels in loader:
            imgs = imgs.to(DEVICE)
            all_preds.append(model(imgs).cpu().numpy())
            all_trues.append(labels.numpy())
    return np.vstack(all_preds), np.vstack(all_trues)

def compute_metrics(preds, trues, k_list=(100, 200, 500)):
    n = len(preds)
    results = {}
    kl_vals = np.array([scipy_entropy(trues[i]+EPS, preds[i]+EPS) for i in range(n)])
    results["KL_mean"] = float(kl_vals.mean())
    results["KL_std"]  = float(kl_vals.std())

    def jsd_single(p, q):
        m = 0.5*(p+q)
        return 0.5*(scipy_entropy(p+EPS, m+EPS) + scipy_entropy(q+EPS, m+EPS))
    jsd_vals = np.array([jsd_single(trues[i], preds[i]) for i in range(n)])
    results["JSD_mean"] = float(jsd_vals.mean())
    results["JSD_std"]  = float(jsd_vals.std())

    dot    = np.sum(preds * trues, axis=1)
    norm_p = np.linalg.norm(preds, axis=1)
    norm_t = np.linalg.norm(trues, axis=1)
    results["Cosine_mean"] = float((dot / (norm_p * norm_t + EPS)).mean())

    true_ent = compute_entropy(trues)
    pred_ent = compute_entropy(preds)
    pr, _ = pearsonr(true_ent, pred_ent)
    sr, _ = spearmanr(true_ent, pred_ent)
    results["Pearson_r"]  = float(pr)
    results["Spearman_r"] = float(sr)

    true_rank = np.argsort(-true_ent)
    pred_rank = np.argsort(-pred_ent)
    for k in k_list:
        overlap = set(true_rank[:k]) & set(pred_rank[:k])
        results[f"Precision@{k}"] = len(overlap) / k

    return results, true_ent, pred_ent

def compute_kl_np(preds, trues):
    return float(np.mean([scipy_entropy(trues[i]+EPS, preds[i]+EPS) for i in range(len(preds))]))

# ── SECTION 10: Stage 1 — Pretrain on Hard Labels ─────────────────
print("\n=== Stage 1: Pretraining on CIFAR-10 (hard labels) ===")
pretrain_model = ResNet18_CIFAR(head_type="mlp").to(DEVICE)
pretrain_optim = optim.AdamW(pretrain_model.parameters(), lr=LR, weight_decay=1e-4)
pretrain_sched = optim.lr_scheduler.CosineAnnealingLR(pretrain_optim, T_max=NUM_EPOCHS)
ce_loss        = nn.CrossEntropyLoss()

for epoch in range(1, NUM_EPOCHS + 1):
    pretrain_model.train()
    running_loss = 0.0
    for imgs, labels in pretrain_loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        pretrain_optim.zero_grad()
        out    = pretrain_model.features(imgs)
        out    = out.view(out.size(0), -1)
        logits = pretrain_model.head(out)
        loss   = ce_loss(logits, labels)
        loss.backward()
        pretrain_optim.step()
        running_loss += loss.item()
    pretrain_sched.step()
    if epoch % 10 == 0:
        print(f"  Epoch {epoch:3d}/{NUM_EPOCHS} | Loss: {running_loss/len(pretrain_loader):.4f}")

torch.save(pretrain_model.state_dict(), "checkpoints/pretrained_backbone.pt")
print("Pretraining done, backbone saved.")

# ── SECTION 11: Stage 2 — Fine-tune on Soft Labels ────────────────
def finetune_model(loss_name, base_state=None, head_type="mlp",
                   same_lr=False, max_epochs=FT_EPOCHS):
    model = ResNet18_CIFAR(head_type=head_type).to(DEVICE)
    if base_state is not None:
        model.load_state_dict(base_state, strict=False)

    if base_state is not None and not same_lr:
        optimizer = optim.AdamW([
            {"params": model.features.parameters(), "lr": LR * 0.1},
            {"params": model.head.parameters(),     "lr": LR},
        ], weight_decay=1e-4)
    else:
        optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    loss_fn   = LOSS_FNS[loss_name]
    best_val, best_wts, patience = float("inf"), None, 0
    tr_hist, val_hist = [], []

    for epoch in range(1, max_epochs + 1):
        tr  = train_one_epoch(model, train_loader, optimizer, loss_fn)
        val = eval_one_epoch(model, val_loader, loss_fn)
        scheduler.step()
        tr_hist.append(tr)
        val_hist.append(val)
        if val < best_val:
            best_val = val
            best_wts = {k: v.clone() for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
        if epoch % 10 == 0:
            print(f"  [{loss_name}] Epoch {epoch:3d} | Train: {tr:.4f} | Val: {val:.4f} | Best: {best_val:.4f}")
        if patience >= PATIENCE:
            print(f"  [{loss_name}] Early stop at epoch {epoch}")
            break

    model.load_state_dict(best_wts)
    return model, tr_hist, val_hist

pretrained_state = torch.load("checkpoints/pretrained_backbone.pt", map_location=DEVICE)
print("\n=== Stage 2: Fine-tuning on CIFAR-10H soft labels ===")

all_models  = {}
all_history = {}

for loss_name in ["KL", "JS", "Custom"]:
    print(f"\n--- Training with {loss_name} loss ---")
    set_seed()
    model, tr_hist, val_hist = finetune_model(loss_name, base_state=pretrained_state)
    all_models[loss_name]    = model
    all_history[loss_name]   = (tr_hist, val_hist)
    torch.save(model.state_dict(), f"checkpoints/model_{loss_name}.pt")
    print(f"  Saved: checkpoints/model_{loss_name}.pt")

# ── SECTION 12: Plot 5 — Training Curves ──────────────────────────
colors = {"KL": "#3B82F6", "JS": "#10B981", "Custom": "#F59E0B"}
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, loss_name in zip(axes, ["KL", "JS", "Custom"]):
    tr_hist, val_hist = all_history[loss_name]
    epochs = range(1, len(tr_hist)+1)
    ax.plot(epochs, tr_hist,  color=colors[loss_name], label="Train", linewidth=2)
    ax.plot(epochs, val_hist, color=colors[loss_name], label="Val",   linewidth=2, linestyle="--")
    ax.set_title(f"{loss_name} Loss", fontsize=12)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(alpha=0.3)
plt.suptitle("Training and Validation Loss Curves", fontsize=14)
plt.tight_layout()
plt.savefig("plots/plot5_loss_curves.png", dpi=150)
plt.show()
print("Plot 5 saved.")

# ── SECTION 13: Core Evaluation ───────────────────────────────────
print("\n=== Core Evaluation on Test Set ===")
all_metrics   = {}
all_entropies = {}

for loss_name, model in all_models.items():
    preds, trues = get_predictions(model, test_loader)
    metrics, true_ent, pred_ent = compute_metrics(preds, trues)
    all_metrics[loss_name]   = metrics
    all_entropies[loss_name] = (true_ent, pred_ent, preds, trues)
    print(f"\n[{loss_name}]")
    for k, v in metrics.items():
        print(f"  {k:20s}: {v:.4f}")

best_loss_name = min(all_metrics, key=lambda x: all_metrics[x]["KL_mean"])
best_model     = all_models[best_loss_name]
print(f"\nBest model: {best_loss_name} (KL={all_metrics[best_loss_name]['KL_mean']:.4f})")

# Summary table
print("\n" + "="*90)
header = f"{'Loss':<10}" + "".join(f"{k:>15}" for k in list(all_metrics["KL"].keys()))
print(header)
print("-"*90)
for ln in ["KL","JS","Custom"]:
    row = f"{ln:<10}" + "".join(f"{v:>15.4f}" for v in all_metrics[ln].values())
    print(row)
print("="*90)

# Plot 6: Entropy scatter
true_ent_best, pred_ent_best, _, _ = all_entropies[best_loss_name]
fig, ax = plt.subplots(figsize=(7, 7))
ax.scatter(true_ent_best, pred_ent_best, alpha=0.3, s=8, color="#3B82F6")
lims = [0, max(true_ent_best.max(), pred_ent_best.max()) + 0.1]
ax.plot(lims, lims, "r--", linewidth=1.5, label="Perfect prediction")
pr, _ = pearsonr(true_ent_best, pred_ent_best)
sr, _ = spearmanr(true_ent_best, pred_ent_best)
ax.set_xlabel("True Entropy (bits)", fontsize=12)
ax.set_ylabel("Predicted Entropy (bits)", fontsize=12)
ax.set_title(f"Predicted vs True Entropy — {best_loss_name} model\nPearson r={pr:.3f}, Spearman ρ={sr:.3f}", fontsize=12)
ax.legend(fontsize=11)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("plots/plot6_entropy_scatter.png", dpi=150)
plt.show()
print("Plot 6 saved.")

# Plot 7: Metric comparison
metric_keys   = ["KL_mean","JSD_mean","Cosine_mean","Pearson_r","Spearman_r"]
metric_labels = ["KL↓","JSD↓","Cosine↑","Pearson↑","Spearman↑"]
x = np.arange(len(metric_keys))
width = 0.25
fig, ax = plt.subplots(figsize=(12, 6))
for i, (lname, col) in enumerate(zip(["KL","JS","Custom"], colors.values())):
    vals = [all_metrics[lname][k] for k in metric_keys]
    ax.bar(x + i*width, vals, width, label=lname, color=col, alpha=0.85, edgecolor="white")
ax.set_xticks(x + width)
ax.set_xticklabels(metric_labels, fontsize=11)
ax.set_ylabel("Score", fontsize=11)
ax.set_title("Model Comparison Across All Metrics", fontsize=13)
ax.legend(fontsize=11)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("plots/plot7_metric_comparison.png", dpi=150)
plt.show()
print("Plot 7 saved.")

# Plot 8: Qualitative examples
true_ent_test = compute_entropy(all_entropies[best_loss_name][3])
pred_ent_test = compute_entropy(all_entropies[best_loss_name][2])
sorted_test   = np.argsort(true_ent_test)
sample_local  = [sorted_test[i] for i in [0, len(sorted_test)//4, len(sorted_test)//2, -1]]
labels_str    = ["Very Low Disagreement","Low-Medium","High-Medium","Maximum Disagreement"]

fig, axes = plt.subplots(4, 2, figsize=(8, 14))
for row, (local_idx, label) in enumerate(zip(sample_local, labels_str)):
    global_idx = test_idx[local_idx]
    img, _     = cifar10_test_raw[global_idx]
    axes[row,0].imshow(img)
    axes[row,0].set_title(f"{label}\nTrue H={true_ent_test[local_idx]:.2f}, Pred H={pred_ent_test[local_idx]:.2f}", fontsize=9)
    axes[row,0].axis("off")

    true_dist = all_entropies[best_loss_name][3][local_idx]
    pred_dist = all_entropies[best_loss_name][2][local_idx]
    x_pos = np.arange(10)
    axes[row,1].bar(x_pos-0.2, true_dist, 0.4, label="Human",     color="#3B82F6", alpha=0.8)
    axes[row,1].bar(x_pos+0.2, pred_dist, 0.4, label="Predicted", color="#F59E0B", alpha=0.8)
    axes[row,1].set_xticks(x_pos)
    axes[row,1].set_xticklabels([n[:3] for n in CLASS_NAMES], fontsize=7, rotation=45)
    axes[row,1].legend(fontsize=7)
    axes[row,1].set_ylim(0,1)

plt.suptitle("Qualitative Examples: True vs Predicted Distributions", fontsize=12)
plt.tight_layout()
plt.savefig("plots/plot8_qualitative_examples.png", dpi=150)
plt.show()
print("Plot 8 saved.")

# ── SECTION 14: Ablation Studies ──────────────────────────────────
print("\n=== Ablation Studies ===")
ablation_results = {}

# Ablation B: loss comparison (already done)
for ln in ["KL","JS","Custom"]:
    ablation_results[f"B_{ln}"] = all_metrics[ln]["KL_mean"]

# Ablation C: training strategy
print("\n[Ablation C] Training strategy...")
set_seed()
scratch_model, _, _ = finetune_model("KL", base_state=None, head_type="mlp")
scratch_preds, scratch_trues = get_predictions(scratch_model, test_loader)
scratch_kl = compute_kl_np(scratch_preds, scratch_trues)
ablation_results["C_scratch"]  = scratch_kl
ablation_results["C_pretrain"] = all_metrics["KL"]["KL_mean"]
print(f"  Scratch KL:     {scratch_kl:.4f}")
print(f"  Pretrain→FT KL: {all_metrics['KL']['KL_mean']:.4f}")

# Ablation D: head architecture
print("\n[Ablation D] Head architecture...")
set_seed()
linear_model, _, _ = finetune_model("KL", base_state=pretrained_state, head_type="linear")
linear_preds, linear_trues = get_predictions(linear_model, test_loader)
linear_kl = compute_kl_np(linear_preds, linear_trues)
ablation_results["D_linear"] = linear_kl
ablation_results["D_mlp"]    = all_metrics["KL"]["KL_mean"]
print(f"  Linear head KL: {linear_kl:.4f}")
print(f"  MLP head KL:    {all_metrics['KL']['KL_mean']:.4f}")

# Plot 9: Ablation summary (B, C, D)
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
axes[0].bar(["KL","JS","Custom"],
            [ablation_results[f"B_{l}"] for l in ["KL","JS","Custom"]],
            color=["#3B82F6","#10B981","#F59E0B"], edgecolor="white")
axes[0].set_title("Ablation B: Loss Function\n(lower KL = better)", fontsize=11)
axes[0].set_ylabel("KL Divergence (test)")
axes[0].grid(axis="y", alpha=0.3)

axes[1].bar(["Scratch","Pretrain→FT"],
            [ablation_results["C_scratch"], ablation_results["C_pretrain"]],
            color=["#EF4444","#10B981"], edgecolor="white")
axes[1].set_title("Ablation C: Training Strategy\n(lower KL = better)", fontsize=11)
axes[1].set_ylabel("KL Divergence (test)")
axes[1].grid(axis="y", alpha=0.3)

axes[2].bar(["Linear","MLP"],
            [ablation_results["D_linear"], ablation_results["D_mlp"]],
            color=["#EF4444","#10B981"], edgecolor="white")
axes[2].set_title("Ablation D: Prediction Head\n(lower KL = better)", fontsize=11)
axes[2].set_ylabel("KL Divergence (test)")
axes[2].grid(axis="y", alpha=0.3)

plt.suptitle("Ablation Study Summary", fontsize=14)
plt.tight_layout()
plt.savefig("plots/plot9_ablation_summary.png", dpi=150)
plt.show()
print("Plot 9 saved.")

# ── SECTION 15: Ablation A (BONUS) ────────────────────────────────
print("\n=== Ablation A (BONUS): Backbone Initialisation Strategy ===")

# [1] Random init — already computed above as scratch_model
random_kl = scratch_kl
print(f"  Random init KL: {random_kl:.4f}")

# [2] Standard fine-tune (same LR for all parameters)
print("  Training standard fine-tune (same LR)...")
set_seed()
std_model, _, _ = finetune_model("KL", base_state=pretrained_state,
                                  head_type="mlp", same_lr=True)
std_preds, std_trues = get_predictions(std_model, test_loader)
standard_kl = compute_kl_np(std_preds, std_trues)
print(f"  Standard fine-tune KL: {standard_kl:.4f}")

# [3] Differential LR — already done (best KL model)
diff_kl = all_metrics["KL"]["KL_mean"]
print(f"  Differential LR KL:    {diff_kl:.4f}")

# Plot Ablation A
labels_a = ["Random\nInit", "Pretrained +\nStandard FT", "Pretrained +\nDifferential LR"]
values_a  = [random_kl, standard_kl, diff_kl]
colors_a  = ["#EF4444", "#F59E0B", "#10B981"]

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(labels_a, values_a, color=colors_a, edgecolor="white", width=0.5)
ax.set_ylabel("KL Divergence (test) — lower is better", fontsize=11)
ax.set_title("Ablation A (Bonus): Backbone Initialisation Strategy", fontsize=12)
ax.grid(axis="y", alpha=0.3)
for bar, val in zip(bars, values_a):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.01,
            f"{val:.3f}", ha="center", va="bottom", fontsize=11, fontweight="bold")
plt.tight_layout()
plt.savefig("plots/plot_ablationA_bonus.png", dpi=150)
plt.show()
print("Ablation A plot saved.")
print(f"  Improvement over random: {((random_kl - diff_kl)/random_kl)*100:.1f}%")

# ── SECTION 16: Robustness Checks ─────────────────────────────────
print("\n=== Robustness Checks ===")

# Robustness B: Corruption test
print("\n[Robustness B] Gaussian noise corruption...")
def get_corrupted_predictions(model, sigma):
    model.eval()
    all_preds = []
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(DEVICE)
            noise = torch.randn_like(imgs) * sigma
            imgs_noisy = torch.clamp(imgs + noise, -3, 3)
            all_preds.append(model(imgs_noisy).cpu().numpy())
    return np.vstack(all_preds)

sigmas = [0.0, 0.05, 0.10, 0.20, 0.40]
corruption_entropies = []
for sigma in sigmas:
    preds = get_corrupted_predictions(best_model, sigma)
    pred_ent = compute_entropy(preds)
    corruption_entropies.append(pred_ent.mean())
    print(f"  σ={sigma:.2f}  →  mean predicted entropy: {pred_ent.mean():.4f}")

fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(sigmas, corruption_entropies, "o-", color="#3B82F6", linewidth=2.5, markersize=8)
ax.set_xlabel("Noise Level (sigma)", fontsize=12)
ax.set_ylabel("Average Predicted Entropy (bits)", fontsize=12)
ax.set_title("Model Robustness: Predicted Entropy vs Image Corruption\n(entropy should increase with noise)", fontsize=12)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("plots/plot10_corruption_response.png", dpi=150)
plt.show()
print("Plot 10 saved.")

# Robustness C: Per-class KL
print("\n[Robustness C] Per-class KL divergence...")
best_preds, best_trues = get_predictions(best_model, test_loader)
test_hard_labels = hard_labels[test_idx]
class_kl = {}
for c in range(10):
    mask = test_hard_labels == c
    if mask.sum() > 0:
        kl_vals = np.array([scipy_entropy(best_trues[i]+EPS, best_preds[i]+EPS)
                            for i in np.where(mask)[0]])
        class_kl[CLASS_NAMES[c]] = kl_vals.mean()
        print(f"  {CLASS_NAMES[c]:<12}: KL={kl_vals.mean():.4f}  (n={mask.sum()})")

sorted_classes = sorted(class_kl.items(), key=lambda x: x[1])
names_sorted   = [x[0] for x in sorted_classes]
kl_sorted      = [x[1] for x in sorted_classes]
median_kl      = np.median(kl_sorted)

fig, ax = plt.subplots(figsize=(10, 5))
colors_bar = ["#10B981" if v < median_kl else "#EF4444" for v in kl_sorted]
bars = ax.barh(names_sorted, kl_sorted, color=colors_bar, edgecolor="white")
ax.set_xlabel("Average KL Divergence (lower = better)", fontsize=11)
ax.set_title("Per-Class KL Divergence on Test Set", fontsize=13)
for bar, val in zip(bars, kl_sorted):
    ax.text(val + 0.005, bar.get_y() + bar.get_height()/2,
            f"{val:.3f}", va="center", fontsize=9)
ax.grid(axis="x", alpha=0.3)
plt.tight_layout()
plt.savefig("plots/plot11_per_class_kl.png", dpi=150)
plt.show()
print("Plot 11 saved.")

# ── SECTION 17: Robustness A (BONUS) ──────────────────────────────
print("\n=== Robustness A (BONUS): Annotator Subsampling ===")

if cifar10h_counts is not None:
    def subsample_soft_labels(counts_array, n_annotators, indices, seed=42):
        rng    = np.random.RandomState(seed)
        result = np.zeros((len(indices), 10), dtype=np.float32)
        for pos, idx in enumerate(indices):
            row   = counts_array[idx].astype(int)
            total = row.sum()
            pool  = []
            for cls_id, cnt in enumerate(row):
                pool.extend([cls_id] * cnt)
            pool    = np.array(pool)
            sampled = rng.choice(pool, size=min(n_annotators, total), replace=False)
            new_counts = np.bincount(sampled, minlength=10).astype(np.float32)
            result[pos] = new_counts / new_counts.sum()
        return result

    model_preds_test, _ = get_predictions(best_model, test_loader)
    annotator_counts    = [10, 20, 30, 50]
    subsampling_kl      = []

    for n in annotator_counts:
        sub_labels = cifar10h_probs[test_idx] if n == 50 else \
                     subsample_soft_labels(cifar10h_counts, n, test_idx, seed=SEED)
        kl_val = compute_kl_np(model_preds_test, sub_labels)
        subsampling_kl.append(kl_val)
        print(f"  n={n:2d} annotators: KL = {kl_val:.4f}")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(annotator_counts, subsampling_kl, "o-",
            color="#3B82F6", linewidth=2.5, markersize=9)
    for x, y in zip(annotator_counts, subsampling_kl):
        ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                    xytext=(0, 12), ha="center", fontsize=10, fontweight="bold")
    ax.set_xlabel("Number of Annotators Used", fontsize=11)
    ax.set_ylabel("KL Divergence (lower = better)", fontsize=11)
    ax.set_title("Robustness A (Bonus): Annotator Subsampling", fontsize=12)
    ax.set_xticks(annotator_counts)
    ax.set_xticklabels([f"n={n}" for n in annotator_counts])
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("plots/plot_robustnessA_bonus.png", dpi=150)
    plt.show()
    print("Robustness A plot saved.")
    print(f"  KL increase from n=50 to n=10: {subsampling_kl[0]-subsampling_kl[-1]:.4f}")
else:
    print("  Skipped — cifar10h-counts.npy not found.")

# ── SECTION 18: Grad-CAM ──────────────────────────────────────────
print("\n=== Grad-CAM Analysis ===")
try:
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image

    last_block = None
    for block in best_model.features[-2].children():
        last_block = block
    cam = GradCAM(model=best_model, target_layers=[last_block])

    sorted_idx  = np.argsort(pred_ent_test)
    low_idxs    = sorted_idx[:4]
    high_idxs   = sorted_idx[-4:]
    sample_idxs = list(low_idxs) + list(high_idxs)

    fig, axes = plt.subplots(2, 8, figsize=(20, 6))
    fig.suptitle("Grad-CAM: What the Model Focuses On\n(top=low disagreement, bottom=high disagreement)", fontsize=12)

    for col_idx, local_idx in enumerate(sample_idxs):
        row = 0 if col_idx < 4 else 1
        col = col_idx % 4
        global_idx = test_idx[local_idx]
        img_pil, _ = cifar10_test_raw[global_idx]
        img_np     = np.array(img_pil) / 255.0
        img_tensor = eval_transform(img_pil).unsqueeze(0).to(DEVICE)
        grayscale_cam = cam(input_tensor=img_tensor)[0]
        cam_overlay   = show_cam_on_image(img_np.astype(np.float32), grayscale_cam, use_rgb=True)

        axes[row, col*2].imshow(img_np)
        axes[row, col*2].set_title(f"H={pred_ent_test[local_idx]:.2f}", fontsize=8)
        axes[row, col*2].axis("off")
        axes[row, col*2+1].imshow(cam_overlay)
        axes[row, col*2+1].set_title("Grad-CAM", fontsize=8)
        axes[row, col*2+1].axis("off")

    axes[0, 0].set_ylabel("Low Disagreement", fontsize=9)
    axes[1, 0].set_ylabel("High Disagreement", fontsize=9)
    plt.tight_layout()
    plt.savefig("plots/plot12_gradcam.png", dpi=150)
    plt.show()
    print("Plot 12 saved.")

except Exception as e:
    print(f"Grad-CAM error: {e}")

# ── SECTION 19: Failure Cases ──────────────────────────────────────
print("\n=== Failure Case Analysis ===")
pred_ent_arr   = compute_entropy(best_preds)
true_ent_arr   = compute_entropy(best_trues)
entropy_errors = np.abs(pred_ent_arr - true_ent_arr)
worst_local    = np.argsort(-entropy_errors)[:6]

fig, axes = plt.subplots(6, 3, figsize=(10, 22))
fig.suptitle("Top 6 Failure Cases (Largest Entropy Prediction Error)\n(Blue=True, Red=Predicted)", fontsize=12)

for row, local_idx in enumerate(worst_local):
    global_idx = test_idx[local_idx]
    img, _     = cifar10_test_raw[global_idx]
    axes[row,0].imshow(img)
    axes[row,0].set_title(
        f"True H={true_ent_arr[local_idx]:.2f}\nPred H={pred_ent_arr[local_idx]:.2f}\nError={entropy_errors[local_idx]:.2f}",
        fontsize=8)
    axes[row,0].axis("off")

    x_pos = np.arange(10)
    axes[row,1].bar(x_pos, best_trues[local_idx], color="#3B82F6", alpha=0.8)
    axes[row,1].set_title("True Distribution", fontsize=8)
    axes[row,1].set_xticks(x_pos)
    axes[row,1].set_xticklabels([n[:2] for n in CLASS_NAMES], fontsize=6, rotation=45)
    axes[row,1].set_ylim(0,1)

    axes[row,2].bar(x_pos, best_preds[local_idx], color="#F59E0B", alpha=0.8)
    axes[row,2].set_title("Predicted Distribution", fontsize=8)
    axes[row,2].set_xticks(x_pos)
    axes[row,2].set_xticklabels([n[:2] for n in CLASS_NAMES], fontsize=6, rotation=45)
    axes[row,2].set_ylim(0,1)

plt.tight_layout()
plt.savefig("plots/plot13_failure_cases.png", dpi=150)
plt.show()
print("Plot 13 saved.")

# ── SECTION 20: Manual Analysis ────────────────────────────────────
print("\n=== Manual Disagreement Source Analysis ===")
true_ent_test2 = compute_entropy(best_trues)
top20_local    = np.argsort(-true_ent_test2)[:20]

fig, axes = plt.subplots(4, 5, figsize=(18, 16))
axes_flat = axes.flatten()

for i, local_idx in enumerate(top20_local):
    global_idx      = test_idx[local_idx]
    img, hard_label = cifar10_test_raw[global_idx]
    true_dist       = best_trues[local_idx]
    top2            = np.argsort(-true_dist)[:2]

    axes_flat[i].imshow(img)
    axes_flat[i].set_title(
        f"True: {CLASS_NAMES[hard_label]}\n"
        f"Top votes: {CLASS_NAMES[top2[0]]}({true_dist[top2[0]]:.0%}), "
        f"{CLASS_NAMES[top2[1]]}({true_dist[top2[1]]:.0%})\n"
        f"H={true_ent_test2[local_idx]:.2f}",
        fontsize=6.5
    )
    axes_flat[i].axis("off")

plt.suptitle("Top 20 Most Confusing Images — Manual Disagreement Source Analysis", fontsize=13)
plt.tight_layout()
plt.savefig("plots/plot14_manual_analysis.png", dpi=150)
plt.show()
print("Plot 14 saved.")

# ── SECTION 21: Final Summary ──────────────────────────────────────
print("\n" + "="*70)
print("FINAL RESULTS SUMMARY")
print("="*70)
print(f"\nBest model: {best_loss_name}")
m = all_metrics[best_loss_name]
print(f"  KL Divergence  : {m['KL_mean']:.4f} ± {m['KL_std']:.4f}")
print(f"  JSD            : {m['JSD_mean']:.4f}")
print(f"  Cosine Sim     : {m['Cosine_mean']:.4f}")
print(f"  Pearson r      : {m['Pearson_r']:.4f}")
print(f"  Spearman ρ     : {m['Spearman_r']:.4f}")
print(f"  Precision@100  : {m['Precision@100']:.4f}")
print(f"  Precision@200  : {m['Precision@200']:.4f}")
print(f"  Precision@500  : {m['Precision@500']:.4f}")

print(f"\nAblation C — Pretraining effect:")
print(f"  Scratch only : KL = {ablation_results['C_scratch']:.4f}")
print(f"  Pretrain→FT  : KL = {ablation_results['C_pretrain']:.4f}")
improvement = (ablation_results['C_scratch'] - ablation_results['C_pretrain']) / ablation_results['C_scratch'] * 100
print(f"  Improvement  : {improvement:.1f}%")

print(f"\nCorruption robustness:")
for s, e in zip(sigmas, corruption_entropies):
    print(f"  sigma={s:.2f}: {e:.4f}")

print("\nAll plots saved to: plots/")
print("All checkpoints  : checkpoints/")
print("\nDone!")
