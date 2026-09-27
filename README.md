# 🧠 FedHiDiff – Federated Hybrid Diffusion Framework

FedHiDiff is a privacy-preserving AI framework for brain tumor segmentation from MRI scans. It extends the HiDiff segmentation approach by integrating Federated Learning, FedBN, Latent Diffusion Models, LoRA personalization, Clinical Realism Filtering, and Differential Privacy.

## 🚀 Features

- 🧠 Brain tumor segmentation using HiDiff
- 🏥 Federated learning across multiple hospital clients
- 🔒 Privacy-preserving training using Differential Privacy
- 🎨 Synthetic MRI generation using Latent Diffusion Models
- ⚡ Efficient diffusion model personalization using LoRA
- 🔍 Quality filtering of generated MRI images using KID
- 🌐 Handles heterogeneous and Non-IID hospital data using FedBN
- 🎯 Generates WT, TC, and ET tumor segmentation masks

## 🛠️ Technologies Used

- Python
- PyTorch
- HiDiff
- Federated Learning
- FedBN
- Latent Diffusion Models
- LoRA
- Differential Privacy
- DP-SGD
- Opacus
- KID
- BraTS Dataset

## ⚙️ How It Works

### 1. LDM Pretraining

A Latent Diffusion Model is pretrained using a public or de-identified MRI dataset to learn general characteristics of brain MRI images.

### 2. Model Distribution

The pretrained diffusion model is distributed to participating hospital clients along with LoRA adapters.

### 3. LoRA Personalization

Each hospital locally fine-tunes the diffusion model using LoRA. This allows the model to adapt to hospital-specific MRI characteristics while reducing computational and memory requirements.

### 4. Synthetic MRI Generation

The personalized diffusion model generates additional synthetic MRI images to address limited local training data.

### 5. KID / Clinical Realism Filtering

Generated MRI images are evaluated using KID-based quality assessment. Unrealistic samples are filtered out and suitable samples are retained for training.

### 6. HiDiff Segmentation

Real MRI images and accepted synthetic MRI images are used to train the HiDiff segmentation model for brain tumor segmentation.

### 7. Differential Privacy

DP-SGD is applied during local training by clipping gradients and adding noise to protect sensitive patient information.

### 8. Federated Training with FedBN

Each hospital performs training locally and sends model updates instead of patient MRI data. FedBN aggregates shared parameters while keeping Batch Normalization layers local to handle Non-IID hospital data.

### 9. Segmentation Output

The final model generates three clinically relevant tumor segmentation masks:

- WT – Whole Tumor
- TC – Tumor Core
- ET – Enhancing Tumor

## 📦 Installation

### Clone the Repository

```bash
git clone https://github.com/Charanjeeth-Shasta/FedHiDiff.git
