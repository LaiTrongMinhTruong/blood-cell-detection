"""
Module Deep Learning (Module 1):
  - Hỗ trợ 2 kiến trúc: MobileNetV2 và ResNet50 (phân loại 4 dòng Bạch cầu).
  - Hỗ trợ 3 chế độ ảnh đầu vào:
      1. 'raw'            : Ảnh gốc chưa chỉnh sửa.
      2. 'clahe_roi'      : Tiền xử lý Bilateral + CLAHE + cắt ROI theo contour.
      3. 'fixed_scale_roi': Cải tiến Fixed-Scale Centered ROI (160x160) bảo toàn tỉ lệ kích thước
                            giữa bạch cầu và hồng cầu xung quanh (src/image_pipeline.py).
  - Chiến lược huấn luyện 2 giai đoạn an toàn bộ nhớ:
      * Trên GPU CUDA: Fine-tune toàn bộ mạng với AMP.
      * Trên CPU:
          - GĐ1 (Head Warmup): Trích đặc trưng pooled (1280/2048 chiều), train MLP head 20 epochs (~2s).
          - GĐ2 (Tail Fine-tuning): Mở khóa block tích chập cuối (`features[14:]` / `layer4`),
            fine-tune streaming theo batch để không tràn RAM mà vẫn đạt độ chính xác cao.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import json
import os
import time
from pathlib import Path
import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, TensorDataset
import torchvision.models as models
import torchvision.transforms as T
from tqdm import tqdm

from src.adaptive_preprocessing import (
    DEFAULT_LAB_REF_STATS,
    adaptive_standardize_image,
    extract_adaptive_cnn_roi,
    extract_basic_dip_roi,
    extract_physics_dip_cnn_img,
    plasma_white_balance,
    standardize_resolution,
    auto_clean_borders,
)
from src.image_pipeline import (
    apply_clahe_lab,
    denoise_image,
    extract_fixed_scale_roi,
    extract_roi_and_contours,
    segment_wbc_nucleus,
)
from src.improved_pipeline import extract_improved_features


WBC_CLASSES = ["EOSINOPHIL", "LYMPHOCYTE", "MONOCYTE", "NEUTROPHIL"]
LABEL_TO_IDX = {c: i for i, c in enumerate(WBC_CLASSES)}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def load_reinhard_ref_stats(stats_path: Path | None = None) -> dict:
    """Nạp thống kê chuẩn màu Reinhard (CIE-Lab) (ưu tiên file crossdomain, sau đó file multisource)."""
    out_dir = Path(__file__).resolve().parent.parent / "outputs"
    candidates = [stats_path] if stats_path is not None else [
        out_dir / "reinhard_ref_stats_crossdomain.json",
        out_dir / "reinhard_ref_stats.json",
    ]
    for p in candidates:
        if p is not None and p.exists():
            raw = json.loads(p.read_text(encoding="utf-8"))
            return {
                "mean": np.array(raw["mean"], dtype=np.float32),
                "std": np.array(raw["std"], dtype=np.float32),
            }
    return DEFAULT_LAB_REF_STATS


def preprocess_for_dl(
    img_bgr: np.ndarray,
    mode: str = "raw",
    ref_stats: dict | None = None,
    color_strength: float = 0.85,
) -> np.ndarray:
    """Chuẩn bị ảnh BGR theo chế độ: 'raw', 'clahe_roi', 'fixed_scale_roi', 'basic_dip', 'adaptive', 'hybrid_adaptive'."""
    if mode == "raw":
        return img_bgr
    if mode == "clahe_roi":
        denoised = denoise_image(img_bgr, method="bilateral")
        enhanced = apply_clahe_lab(denoised, clip_limit=2.5)
        seg = segment_wbc_nucleus(enhanced)
        roi_info = extract_roi_and_contours(enhanced, seg["mask_clean"], pad_ratio=0.45)
        return roi_info["roi_bgr"]
    if mode == "fixed_scale_roi":
        return extract_fixed_scale_roi(img_bgr, crop_size=224, clip_limit=1.5)
    if mode == "basic_dip":
        return extract_basic_dip_roi(img_bgr, crop_size=224, clip_limit=2.0)
    if mode in ("physics_dip", "hybrid_physics"):
        return extract_physics_dip_cnn_img(img_bgr, out_size=224, wb_strength=color_strength, sharpen_amount=0.35)
    if mode in ("adaptive", "hybrid_adaptive"):
        stats = ref_stats if ref_stats is not None else load_reinhard_ref_stats()
        return extract_adaptive_cnn_roi(
            img_bgr,
            ref_stats=stats,
            crop_size=224,
            light_clahe=True,
            color_strength=color_strength,
        )
    raise ValueError(f"Che do khong hop le: {mode}")


def get_eval_transform():
    return T.Compose([
        T.ToPILImage(),
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_train_transform():
    return T.Compose([
        T.ToPILImage(),
        T.Resize((224, 224)),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.5),
        T.RandomRotation(degrees=30),
        T.ColorJitter(brightness=0.12, contrast=0.12),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def _cache_preprocess_worker(task: tuple[str, str, str]) -> str:
    src_path, dst_path, mode = task
    if not Path(dst_path).exists():
        img = cv2.imread(src_path)
        if img is None:
            raise FileNotFoundError(f"Khong doc duoc anh: {src_path}")
        proc = preprocess_for_dl(img, mode=mode)
        Path(dst_path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(dst_path, proc)
    return dst_path


def prepare_cached_image_paths(df: pd.DataFrame, mode: str, cache_root: Path) -> list[str]:
    """Lưu cache ảnh đã tiền xử lý lên đĩa để không chạy lại OpenCV mỗi epoch."""
    if mode == "raw":
        return df["filepath"].tolist()

    out_dir = cache_root / f"dl_images_{mode}"
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks, out_paths = [], []
    for _, row in df.iterrows():
        src = Path(str(row["filepath"]))
        dst = out_dir / row["label"] / f"{src.parent.parent.name}_{src.name}"
        out_paths.append(str(dst))
        if not dst.exists():
            tasks.append((str(src), str(dst), mode))

    if tasks:
        max_workers = max(1, min(os.cpu_count() or 4, 8))
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            list(tqdm(ex.map(_cache_preprocess_worker, tasks, chunksize=64), total=len(tasks), desc=f"Cache [{mode}]"))
    return out_paths


class CachedPathDataset(Dataset):
    """Dataset đọc trực tiếp từ danh sách đường dẫn đã tiền xử lý."""

    def __init__(self, paths: list[str], targets: list[int], transform=None):
        self.paths = paths
        self.targets = targets
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img_bgr = cv2.imread(self.paths[idx])
        if img_bgr is None:
            raise FileNotFoundError(f"Khong doc duoc anh: {self.paths[idx]}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        if self.transform is not None:
            img_rgb = self.transform(img_rgb)
        return img_rgb, self.targets[idx]


class CBAM(nn.Module):
    """Convolutional Block Attention Module (Channel + Spatial Attention)."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
        )
        self.spatial = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _, _ = x.shape
        avg_p = F.adaptive_avg_pool2d(x, 1).view(b, c)
        max_p = F.adaptive_max_pool2d(x, 1).view(b, c)
        ca = torch.sigmoid(self.mlp(avg_p) + self.mlp(max_p)).view(b, c, 1, 1)
        x = x * ca
        sa = torch.sigmoid(
            self.spatial(torch.cat([x.mean(1, keepdim=True), x.max(1, keepdim=True)[0]], dim=1))
        )
        return x * sa


class ResNet50CBAM(nn.Module):
    """ResNet50 kết hợp CBAM Attention ở cuối backbone (Mục 1.4 Multi-source)."""

    def __init__(self, num_classes: int = 4, pretrained: bool = False):
        super().__init__()
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        base = models.resnet50(weights=weights)
        self.stem = nn.Sequential(
            base.conv1,
            base.bn1,
            base.relu,
            base.maxpool,
            base.layer1,
            base.layer2,
            base.layer3,
            base.layer4,
        )
        self.cbam = CBAM(2048)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(2048, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.cbam(self.stem(x))
        return self.fc(self.pool(feat).flatten(1))


class ResNet50CBAMHema418(nn.Module):
    """
    Bậc 4 (Hợp nhất Đa phương thức — Residual Gated Multimodal End-to-End Fusion):
      - Nhánh 1 (Thị giác sâu): ResNet50 + CBAM Attention -> 2048-d -> base_fc (kế thừa trực tiếp từ Bậc 3b)
      - Nhánh 2 (Xử lý ảnh cổ điển Mục 1.4 của Đức): 418 đặc trưng Huyết học bất biến miền -> 256-d
      - Tầng Hợp nhất Phần dư có Cổng (Residual Gated Fusion):
          logits = base_fc(v_2048) + tanh(fusion_gate) * fusion([v_2048, h_256])
        Giúp kế thừa trọn vẹn độ chính xác của CBAM và dùng 418 đặc trưng của Đức để hiệu chỉnh các ca khó!
    """

    def __init__(self, num_classes: int = 4, hema_dim: int = 418, pretrained: bool = False):
        super().__init__()
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        base = models.resnet50(weights=weights)
        self.stem = nn.Sequential(
            base.conv1,
            base.bn1,
            base.relu,
            base.maxpool,
            base.layer1,
            base.layer2,
            base.layer3,
            base.layer4,
        )
        self.cbam = CBAM(2048)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.base_fc = nn.Linear(2048, num_classes)

        self.hema_net = nn.Sequential(
            nn.LayerNorm(hema_dim),
            nn.Linear(hema_dim, 256),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.GELU(),
        )
        self.hema_aux = nn.Linear(256, num_classes)

        self.fusion = nn.Sequential(
            nn.LayerNorm(2048 + 256),
            nn.Dropout(0.35),
            nn.Linear(2048 + 256, 256),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(256, num_classes),
        )
        self.fusion_gate = nn.Parameter(torch.tensor(0.25))

    def forward(
        self,
        x_img: torch.Tensor,
        x_hema: torch.Tensor,
        return_aux: bool = False,
        visual_drop_prob: float = 0.0,
    ):
        v_feat = self.pool(self.cbam(self.stem(x_img))).flatten(1)
        h_feat = self.hema_net(x_hema)

        if self.training and visual_drop_prob > 0.0:
            keep = (torch.rand(v_feat.size(0), 1, device=v_feat.device) >= visual_drop_prob).float()
            v_feat_eff = v_feat * keep
        else:
            v_feat_eff = v_feat

        base_logits = self.base_fc(v_feat_eff)
        res_logits = self.fusion(torch.cat([v_feat_eff, h_feat], dim=1))
        logits = base_logits + torch.tanh(self.fusion_gate) * res_logits
        if return_aux:
            return logits, self.hema_aux(h_feat)
        return logits


def _normalize_arch_name(arch: str) -> str:
    norm = arch.lower().strip()
    if norm in ("mobilenetv2", "mobilenet_v2"):
        return "mobilenet_v2"
    if norm in ("resnet50", "resnet_50"):
        return "resnet50"
    if norm in ("resnet50_cbam", "resnet50cbam"):
        return "resnet50_cbam"
    if norm in ("resnet50_cbam_hema418", "hybrid_cbam_hema418"):
        return "resnet50_cbam_hema418"
    return norm


def build_dl_model(
    arch: str = "resnet50",
    num_classes: int = 4,
    pretrained: bool = True,
    legacy_head: bool = False,
    head_type: str | None = None,
) -> nn.Module:
    """Khởi tạo MobileNetV2, ResNet50, ResNet50+CBAM hoặc Hybrid ResNet50+CBAM+Hema418."""
    norm_arch = _normalize_arch_name(arch)
    resolved_head = head_type if head_type is not None else ("legacy" if legacy_head else "mlp")

    if norm_arch == "resnet50_cbam_hema418":
        return ResNet50CBAMHema418(num_classes=num_classes, hema_dim=418, pretrained=pretrained)

    if norm_arch == "resnet50_cbam":
        return ResNet50CBAM(num_classes=num_classes, pretrained=pretrained)

    if norm_arch == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.mobilenet_v2(weights=weights)
        if resolved_head == "linear":
            m.classifier[1] = nn.Linear(m.last_channel, num_classes)
        elif resolved_head == "legacy":
            m.classifier[1] = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.last_channel, num_classes))
        else:
            m.classifier[1] = nn.Sequential(
                nn.Dropout(0.35),
                nn.Linear(m.last_channel, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.25),
                nn.Linear(256, num_classes),
            )
        return m

    if norm_arch == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        m = models.resnet50(weights=weights)
        if resolved_head == "linear":
            m.fc = nn.Linear(m.fc.in_features, num_classes)
        elif resolved_head == "legacy":
            m.fc = nn.Sequential(nn.Dropout(0.35), nn.Linear(m.fc.in_features, num_classes))
        else:
            m.fc = nn.Sequential(
                nn.Dropout(0.4),
                nn.Linear(m.fc.in_features, 256),
                nn.ReLU(inplace=True),
                nn.Dropout(0.25),
                nn.Linear(256, num_classes),
            )
        return m

    raise ValueError(f"Kien truc khong ho tro: {arch}")


def _detect_head_type(norm_arch: str, state_dict: dict, ckpt: dict) -> str:
    """Tự động nhận diện kiểu head từ keys của state_dict để nạp tương thích mọi checkpoint."""
    if norm_arch in ("resnet50_cbam", "resnet50_cbam_hema418"):
        return "linear"
    if norm_arch == "mobilenet_v2":
        if "classifier.1.weight" in state_dict:
            return "linear"
        if "classifier.1.4.weight" in state_dict:
            return "mlp"
        if "classifier.1.1.weight" in state_dict:
            return "legacy"
    elif norm_arch == "resnet50":
        if "fc.weight" in state_dict:
            return "linear"
        if "fc.4.weight" in state_dict:
            return "mlp"
        if "fc.1.weight" in state_dict:
            return "legacy"
    return "legacy" if ckpt.get("legacy_head", True) else "mlp"


def load_dl_checkpoint(ckpt_path: Path, device: torch.device | None = None):
    """Nạp checkpoint (.pth) (hỗ trợ single-source, multi-source, basic_dip, CBAM và Hybrid CBAM+Hema418)."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = Path(ckpt_path)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    raw_arch = ckpt["arch"]
    norm_arch = _normalize_arch_name(raw_arch)

    stem_l = ckpt_path.stem.lower()
    if norm_arch == "resnet50_cbam_hema418":
        default_mode = "hybrid_adaptive"
    elif "basic_dip" in stem_l:
        default_mode = "basic_dip"
    elif norm_arch == "resnet50_cbam" or "adaptive" in stem_l:
        default_mode = "adaptive"
    else:
        default_mode = "clahe_roi" if ckpt.get("use_roi_clahe", False) else "raw"

    mode = ckpt.get("mode", default_mode)
    classes = ckpt.get("classes", WBC_CLASSES)
    head_type = _detect_head_type(norm_arch, ckpt["state_dict"], ckpt)
    model = build_dl_model(arch=norm_arch, num_classes=len(classes), pretrained=False, head_type=head_type)
    model.load_state_dict(ckpt["state_dict"])

    # Lưu kèm metadata chuẩn hóa 418 đặc trưng & Reinhard ngay trên model object nếu có
    if "scaler_mean" in ckpt and "scaler_scale" in ckpt:
        model._scaler_mean = np.asarray(ckpt["scaler_mean"], dtype=np.float32)
        model._scaler_scale = np.asarray(ckpt["scaler_scale"], dtype=np.float32)
    if "ref_stats" in ckpt and ckpt["ref_stats"] is not None:
        rs = ckpt["ref_stats"]
        model._ref_stats = {
            "mean": np.asarray(rs["mean"], dtype=np.float32),
            "std": np.asarray(rs["std"], dtype=np.float32),
        }

    model.to(device).eval()
    return model, norm_arch, mode, classes, device


def _extract_scaled_hema418_tensor(
    model: nn.Module,
    img_bgr: np.ndarray,
    device: torch.device,
    ref_stats: dict | None = None,
    color_strength: float = 0.85,
    mode: str = "hybrid_physics",
) -> torch.Tensor:
    """Trích 418 đặc trưng Huyết học Mục 1.4 của Đức trên ảnh đã chuẩn hóa & scale theo bộ scaler của model."""
    if mode == "hybrid_physics":
        resized = standardize_resolution(img_bgr, short_side=240)
        cleaned, bmask = auto_clean_borders(resized)
        std_img = plasma_white_balance(cleaned, strength=color_strength, valid_mask=cv2.bitwise_not(bmask))
    else:
        stats = getattr(model, "_ref_stats", None) or ref_stats or load_reinhard_ref_stats()
        std_img, _ = adaptive_standardize_image(
            img_bgr, ref_stats=stats, short_side=240, color_strength=color_strength
        )
    feats = np.nan_to_num(extract_improved_features(std_img)).astype(np.float32)
    mean = getattr(model, "_scaler_mean", None)
    scale = getattr(model, "_scaler_scale", None)
    if mean is not None and scale is not None:
        feats = np.clip((feats - mean) / np.maximum(scale, 1e-6), -6.0, 6.0)
    return torch.from_numpy(feats).unsqueeze(0).to(device)


@torch.no_grad()
def predict_single_image(
    model: nn.Module,
    img_bgr: np.ndarray,
    mode: str,
    device: torch.device,
    ref_stats: dict | None = None,
    use_tta: bool = False,
    color_strength: float = 0.85,
) -> tuple[str, np.ndarray, np.ndarray]:
    """Dự đoán 1 ảnh BGR (tự động hỗ trợ cả CNN đơn nhánh lẫn Hybrid ResNet50+CBAM+Hema418)."""
    eff_ref = getattr(model, "_ref_stats", None) or ref_stats
    proc_bgr = preprocess_for_dl(img_bgr, mode=mode, ref_stats=eff_ref, color_strength=color_strength)
    img_rgb = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2RGB)
    tensor = get_eval_transform()(img_rgb).unsqueeze(0).to(device)

    is_hybrid = isinstance(model, ResNet50CBAMHema418)
    if is_hybrid:
        hema_t = _extract_scaled_hema418_tensor(model, img_bgr, device, ref_stats=eff_ref, color_strength=color_strength, mode=mode)
        logits = model(tensor, hema_t)
        probs = torch.softmax(logits, dim=1)
        if use_tta:
            probs = (
                probs
                + torch.softmax(model(torch.flip(tensor, dims=[3]), hema_t), dim=1)
                + torch.softmax(model(torch.flip(tensor, dims=[2]), hema_t), dim=1)
            ) / 3.0
    else:
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)
        if use_tta:
            probs = (
                probs
                + torch.softmax(model(torch.flip(tensor, dims=[3])), dim=1)
                + torch.softmax(model(torch.flip(tensor, dims=[2])), dim=1)
            ) / 3.0

    probs_np = probs.squeeze(0).cpu().numpy()
    pred_label = WBC_CLASSES[int(np.argmax(probs_np))]
    return pred_label, probs_np, proc_bgr


def compute_gradcam(
    model: nn.Module,
    arch: str,
    img_bgr: np.ndarray,
    mode: str,
    device: torch.device,
    target_class: int | None = None,
    ref_stats: dict | None = None,
    color_strength: float = 0.85,
) -> tuple[np.ndarray, str, np.ndarray]:
    """Tính bản đồ nhiệt Grad-CAM trên ảnh đầu vào (hỗ trợ MobileNetV2, ResNet50, ResNet50+CBAM & Hybrid CBAM+418)."""
    norm_arch = _normalize_arch_name(arch)
    eff_ref = getattr(model, "_ref_stats", None) or ref_stats
    proc_bgr = preprocess_for_dl(img_bgr, mode=mode, ref_stats=eff_ref, color_strength=color_strength)
    img_rgb = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2RGB)
    x = get_eval_transform()(img_rgb).unsqueeze(0).to(device)
    x.requires_grad_(True)

    if norm_arch == "mobilenet_v2":
        target_layer = model.features[-1]
    elif norm_arch in ("resnet50_cbam", "resnet50_cbam_hema418"):
        target_layer = model.cbam
    else:
        target_layer = model.layer4[-1]

    activations, gradients = [], []

    def fwd_hook(_, __, output):
        activations.append(output.detach())

    def bwd_hook(_, __, grad_output):
        gradients.append(grad_output[0].detach())

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)

    model.zero_grad()
    if isinstance(model, ResNet50CBAMHema418):
        hema_t = _extract_scaled_hema418_tensor(model, img_bgr, device, ref_stats=eff_ref, color_strength=color_strength, mode=mode)
        logits = model(x, hema_t)
    else:
        logits = model(x)
    probs = torch.softmax(logits, dim=1).squeeze(0).detach().cpu().numpy()
    cls_idx = int(np.argmax(probs)) if target_class is None else target_class
    score = logits[0, cls_idx]
    score.backward()

    h1.remove()
    h2.remove()

    act = activations[0][0]
    grad = gradients[0][0]
    weights = grad.mean(dim=(1, 2), keepdim=True)
    cam = torch.relu((weights * act).sum(dim=0)).cpu().numpy()
    if cam.max() > 0:
        cam = cam / cam.max()
    cam_resized = cv2.resize(cam, (proc_bgr.shape[1], proc_bgr.shape[0]))
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(proc_bgr, 0.58, heatmap, 0.42, 0)
    return overlay, WBC_CLASSES[int(np.argmax(probs))], probs


@torch.no_grad()
def _extract_pooled_backbone(model: nn.Module, arch: str, paths: list[str], targets: list[int], transform, batch_size: int = 64, desc: str = "Backbone"):
    """Trích đặc trưng vector 1280/2048 chiều từ backbone đóng băng (chỉ vài chục MB RAM)."""
    if arch == "mobilenet_v2":
        encoder = nn.Sequential(model.features, nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(1))
    else:
        encoder = nn.Sequential(
            model.conv1, model.bn1, model.relu, model.maxpool,
            model.layer1, model.layer2, model.layer3, model.layer4,
            model.avgpool, nn.Flatten(1),
        )
    encoder.eval()
    loader = DataLoader(CachedPathDataset(paths, targets, transform=transform), batch_size=batch_size, shuffle=False, num_workers=0)
    feats, ys = [], []
    for x, y in tqdm(loader, desc=desc):
        feats.append(encoder(x).cpu())
        ys.append(y)
    return torch.cat(feats, dim=0), torch.cat(ys, dim=0)


def train_and_evaluate_dl(
    exp_name: str,
    arch: str,
    mode: str,
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    models_dir: Path,
    cache_root: Path,
    head_epochs: int = 20,
    tail_epochs: int = 3,
    batch_size: int = 64,
    lr: float = 5e-4,
    full_finetune: bool = False,
) -> tuple[dict, dict, np.ndarray, nn.Module, torch.device]:
    """Huấn luyện 1 cấu hình DL (MobileNetV2 / ResNet50) và đánh giá trên tập Test."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n================ [{exp_name}] arch={arch} | mode={mode} | device={device} ================", flush=True)

    tr_paths = prepare_cached_image_paths(df_train, mode, cache_root)
    va_paths = prepare_cached_image_paths(df_val, mode, cache_root)
    te_paths = prepare_cached_image_paths(df_test, mode, cache_root)

    tr_targets = [LABEL_TO_IDX[l] for l in df_train["label"]]
    va_targets = [LABEL_TO_IDX[l] for l in df_val["label"]]
    te_targets = [LABEL_TO_IDX[l] for l in df_test["label"]]

    model = build_dl_model(arch=arch, num_classes=len(WBC_CLASSES), pretrained=True, legacy_head=False).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.08)
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = 0.0
    best_wts = None

    if device.type == "cpu" and not full_finetune:
        # Giai đoạn 1: Head Warmup trên đặc trưng pooled (rất nhanh, tốn ít RAM)
        head = model.classifier if arch == "mobilenet_v2" else model.fc
        tr_x1, tr_y1 = _extract_pooled_backbone(model, arch, tr_paths, tr_targets, get_eval_transform(), batch_size, f"Embed [{exp_name}/tr1]")
        if tail_epochs == 0:
            tr_x2, tr_y2 = _extract_pooled_backbone(model, arch, tr_paths, tr_targets, get_train_transform(), batch_size, f"Embed [{exp_name}/tr2]")
            tr_x = torch.cat([tr_x1, tr_x2], dim=0)
            tr_y = torch.cat([tr_y1, tr_y2], dim=0)
        else:
            tr_x, tr_y = tr_x1, tr_y1
        va_x, va_y = _extract_pooled_backbone(model, arch, va_paths, va_targets, get_eval_transform(), batch_size, f"Embed [{exp_name}/val]")

        tr_emb_loader = DataLoader(TensorDataset(tr_x, tr_y), batch_size=128, shuffle=True)
        va_emb_loader = DataLoader(TensorDataset(va_x, va_y), batch_size=128, shuffle=False)

        opt_head = optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-3)
        sch_head = optim.lr_scheduler.CosineAnnealingLR(opt_head, T_max=head_epochs)
        for ep in range(1, head_epochs + 1):
            head.train()
            tr_loss, tr_ok, tr_tot = 0.0, 0, 0
            for xb, yb in tr_emb_loader:
                opt_head.zero_grad()
                out = head(xb)
                loss = criterion(out, yb)
                loss.backward()
                opt_head.step()
                tr_loss += loss.item() * xb.size(0)
                tr_ok += (out.argmax(1) == yb).sum().item()
                tr_tot += xb.size(0)
            sch_head.step()

            head.eval()
            va_loss, va_ok, va_tot = 0.0, 0, 0
            with torch.no_grad():
                for xb, yb in va_emb_loader:
                    out = head(xb)
                    loss = criterion(out, yb)
                    va_loss += loss.item() * xb.size(0)
                    va_ok += (out.argmax(1) == yb).sum().item()
                    va_tot += xb.size(0)
            va_acc = va_ok / va_tot
            history["train_loss"].append(tr_loss / tr_tot)
            history["val_loss"].append(va_loss / va_tot)
            history["train_acc"].append(tr_ok / tr_tot)
            history["val_acc"].append(va_acc)
            if va_acc >= best_val_acc:
                best_val_acc = va_acc
                best_wts = copy.deepcopy(model.state_dict())
            if ep in {1, 5, 10, 15, head_epochs}:
                print(f"[Head {ep:02d}/{head_epochs}] Train Acc: {tr_ok/tr_tot*100:.2f}% | Val Acc: {va_acc*100:.2f}%", flush=True)

        # Giai đoạn 2: Fine-tune streaming block cuối + head (nếu tail_epochs > 0)
        if tail_epochs > 0:
            model.load_state_dict(best_wts)
            for p in model.parameters():
                p.requires_grad = False
            if arch == "mobilenet_v2":
                for p in model.features[14:].parameters():
                    p.requires_grad = True
                for p in model.classifier.parameters():
                    p.requires_grad = True
            else:
                for p in model.layer4.parameters():
                    p.requires_grad = True
                for p in model.fc.parameters():
                    p.requires_grad = True

            tr_loader = DataLoader(CachedPathDataset(tr_paths, tr_targets, get_train_transform()), batch_size=batch_size, shuffle=True, num_workers=0)
            va_loader = DataLoader(CachedPathDataset(va_paths, va_targets, get_eval_transform()), batch_size=batch_size, shuffle=False, num_workers=0)
            opt_tail = optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=5e-4)
            for ep in range(1, tail_epochs + 1):
                model.train()
                # Giữ BatchNorm ở các layer đầu ở chế độ eval()
                if arch == "mobilenet_v2":
                    model.features[:14].eval()
                else:
                    for mod in (model.bn1, model.layer1, model.layer2, model.layer3):
                        mod.eval()
                tr_loss, tr_ok, tr_tot = 0.0, 0, 0
                for xb, yb in tqdm(tr_loader, desc=f"Tail [{exp_name} ep {ep}/{tail_epochs}]"):
                    opt_tail.zero_grad()
                    out = model(xb)
                    loss = criterion(out, yb)
                    loss.backward()
                    opt_tail.step()
                    tr_loss += loss.item() * xb.size(0)
                    tr_ok += (out.argmax(1) == yb).sum().item()
                    tr_tot += xb.size(0)

                model.eval()
                va_loss, va_ok, va_tot = 0.0, 0, 0
                with torch.no_grad():
                    for xb, yb in va_loader:
                        out = model(xb)
                        loss = criterion(out, yb)
                        va_loss += loss.item() * xb.size(0)
                        va_ok += (out.argmax(1) == yb).sum().item()
                        va_tot += xb.size(0)
                va_acc = va_ok / va_tot
                history["train_loss"].append(tr_loss / tr_tot)
                history["val_loss"].append(va_loss / va_tot)
                history["train_acc"].append(tr_ok / tr_tot)
                history["val_acc"].append(va_acc)
                if va_acc >= best_val_acc:
                    best_val_acc = va_acc
                    best_wts = copy.deepcopy(model.state_dict())
                print(f"[Tail {ep:02d}/{tail_epochs}] Train Acc: {tr_ok/tr_tot*100:.2f}% | Val Acc: {va_acc*100:.2f}%", flush=True)
    else:
        pin = device.type == "cuda"
        total_ep = head_epochs
        tr_loader = DataLoader(CachedPathDataset(tr_paths, tr_targets, get_train_transform()), batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=pin)
        va_loader = DataLoader(CachedPathDataset(va_paths, va_targets, get_eval_transform()), batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin)
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_ep)
        scaler = torch.amp.GradScaler("cuda", enabled=pin)

        for ep in range(1, total_ep + 1):
            model.train()
            tr_loss, tr_ok, tr_tot = 0.0, 0, 0
            for x, y in tr_loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                with torch.amp.autocast("cuda", enabled=pin):
                    out = model(x)
                    loss = criterion(out, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                tr_loss += loss.item() * x.size(0)
                tr_ok += (out.argmax(1) == y).sum().item()
                tr_tot += x.size(0)
            scheduler.step()

            model.eval()
            va_loss, va_ok, va_tot = 0.0, 0, 0
            with torch.no_grad():
                for x, y in va_loader:
                    x, y = x.to(device), y.to(device)
                    out = model(x)
                    loss = criterion(out, y)
                    va_loss += loss.item() * x.size(0)
                    va_ok += (out.argmax(1) == y).sum().item()
                    va_tot += x.size(0)
            va_acc = va_ok / va_tot
            history["train_loss"].append(tr_loss / tr_tot)
            history["val_loss"].append(va_loss / va_tot)
            history["train_acc"].append(tr_ok / tr_tot)
            history["val_acc"].append(va_acc)
            if va_acc >= best_val_acc:
                best_val_acc = va_acc
                best_wts = copy.deepcopy(model.state_dict())
            print(f"[Full {ep:02d}/{total_ep}] Train Acc: {tr_ok/tr_tot*100:.2f}% | Val Acc: {va_acc*100:.2f}%", flush=True)

    model.load_state_dict(best_wts)
    model.eval()
    te_loader = DataLoader(CachedPathDataset(te_paths, te_targets, get_eval_transform()), batch_size=batch_size, shuffle=False, num_workers=0)
    y_true, y_pred = [], []
    t0 = time.perf_counter()
    with torch.no_grad():
        for x, y in tqdm(te_loader, desc=f"Eval Test [{exp_name}]"):
            out = model(x.to(device))
            y_true.extend(y.numpy())
            y_pred.extend(out.argmax(1).cpu().numpy())
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0
    ms_per_img = (elapsed_s / max(1, len(y_true))) * 1000.0
    fps = len(y_true) / max(elapsed_s, 1e-9)

    metrics = {
        "arch": arch,
        "mode": mode,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro")), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro")), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "best_val_acc": round(float(best_val_acc), 4),
        "inference_ms_per_sample": round(ms_per_img, 4),
        "throughput_samples_per_sec": round(fps, 1),
    }
    print(f">>> [{exp_name}] Test Acc: {metrics['accuracy']*100:.2f}% | Macro-F1: {metrics['f1_macro']*100:.2f}% | {ms_per_img:.2f} ms/img", flush=True)
    print(classification_report(y_true, y_pred, target_names=WBC_CLASSES, digits=4), flush=True)

    models_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = models_dir / f"{exp_name}.pth"
    torch.save({
        "arch": arch,
        "mode": mode,
        "legacy_head": False,
        "use_roi_clahe": mode != "raw",
        "classes": WBC_CLASSES,
        "state_dict": best_wts,
    }, ckpt_path)
    print(f"Da luu checkpoint tai: {ckpt_path}", flush=True)

    return metrics, history, confusion_matrix(y_true, y_pred), model, device


def generate_gradcam_gallery(df_test: pd.DataFrame, model: nn.Module, arch: str, mode: str, device: torch.device, out_path: Path):
    """Xuất hình minh họa Grad-CAM trên 4 dòng bạch cầu."""
    fig, axes = plt.subplots(2, 4, figsize=(15, 7.5))
    for col, cls in enumerate(WBC_CLASSES):
        fpath = df_test[df_test["label"] == cls]["filepath"].iloc[0]
        img_bgr = cv2.imread(str(fpath))
        proc_bgr = preprocess_for_dl(img_bgr, mode=mode)
        cam_bgr, pred_lbl, probs = compute_gradcam(model, arch, img_bgr, mode=mode, device=device)
        axes[0, col].imshow(cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2RGB))
        axes[0, col].set_title(f"GT: {cls}", fontweight="bold")
        axes[0, col].axis("off")

        axes[1, col].imshow(cv2.cvtColor(cam_bgr, cv2.COLOR_BGR2RGB))
        axes[1, col].set_title(f"Pred: {pred_lbl} ({probs.max()*100:.1f}%)", fontweight="bold")
        axes[1, col].axis("off")

    plt.suptitle(f"Trực quan hóa Grad-CAM ({arch} | {mode}) trên 4 dòng Bạch cầu", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def evaluate_saved_checkpoint(
    exp_name: str,
    ckpt_path: Path,
    df_test: pd.DataFrame,
    cache_root: Path,
    batch_size: int = 64,
) -> tuple[dict, np.ndarray, nn.Module, str, str, torch.device]:
    """Đánh giá nhanh checkpoint .pth đã lưu trên tập Test."""
    model, arch, mode, _, device = load_dl_checkpoint(ckpt_path)
    te_paths = prepare_cached_image_paths(df_test, mode, cache_root)
    te_targets = [LABEL_TO_IDX[l] for l in df_test["label"]]
    te_loader = DataLoader(CachedPathDataset(te_paths, te_targets, get_eval_transform()), batch_size=batch_size, shuffle=False, num_workers=0)
    y_true, y_pred = [], []
    t0 = time.perf_counter()
    with torch.no_grad():
        for x, y in tqdm(te_loader, desc=f"Eval [{exp_name}]"):
            out = model(x.to(device))
            y_true.extend(y.numpy())
            y_pred.extend(out.argmax(1).cpu().numpy())
    elapsed_s = time.perf_counter() - t0
    ms_per_img = (elapsed_s / max(1, len(y_true))) * 1000.0
    fps = len(y_true) / max(elapsed_s, 1e-9)
    metrics = {
        "arch": arch,
        "mode": mode,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision_macro": round(float(precision_score(y_true, y_pred, average="macro")), 4),
        "recall_macro": round(float(recall_score(y_true, y_pred, average="macro")), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "inference_ms_per_sample": round(ms_per_img, 4),
        "throughput_samples_per_sec": round(fps, 1),
    }
    return metrics, confusion_matrix(y_true, y_pred), model, arch, mode, device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-finetune", action="store_true", help="Ep fine-tune toan bo layer")
    parser.add_argument("--tail-epochs", type=int, default=2, help="So epoch fine-tune block cuoi tren CPU (0 = chi head)")
    parser.add_argument("--skip-existing", action="store_true", help="Bo qua mo hinh da co file .pth")
    parser.add_argument("--eval-existing", action="store_true", help="Chi danh gia lai cac file .pth da co trong models/")
    parser.add_argument("--only", nargs="*", default=[], help="Chi chay cac exp_name duoc liet ke")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        torch.set_num_threads(min(12, os.cpu_count() or 8))

    project_root = Path(__file__).resolve().parent.parent
    processed_dir = project_root / "data" / "processed"
    models_dir = project_root / "models"
    cache_root = project_root / "outputs" / "cache"
    fig_dir = project_root / "outputs" / "figures" / "03_classification"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df_train = pd.read_csv(processed_dir / "train.csv")
    df_val = pd.read_csv(processed_dir / "val.csv")
    df_test = pd.read_csv(processed_dir / "test.csv")

    experiments = [
        ("mobilenetv2_raw", "mobilenet_v2", "raw", 20, args.tail_epochs, 5e-4),
        ("mobilenetv2_fixed_roi", "mobilenet_v2", "fixed_scale_roi", 20, args.tail_epochs, 5e-4),
        ("resnet50_raw", "resnet50", "raw", 25, args.tail_epochs, 5e-4),
        ("resnet50_fixed_roi", "resnet50", "fixed_scale_roi", 25, args.tail_epochs, 5e-4),
    ]

    out_json = project_root / "outputs" / "dl_wbc_metrics.json"
    all_metrics = json.loads(out_json.read_text(encoding="utf-8")) if out_json.exists() else {}
    cms = {}
    last_model, last_arch, last_mode, last_device = None, None, None, None
    for exp_name, arch, mode, h_ep, t_ep, lr in experiments:
        if args.only and exp_name not in args.only:
            continue
        ckpt_file = models_dir / f"{exp_name}.pth"
        if args.eval_existing:
            if ckpt_file.exists():
                m, cm, mdl, a, md, dev = evaluate_saved_checkpoint(exp_name, ckpt_file, df_test, cache_root)
                all_metrics[exp_name] = m
                cms[exp_name] = cm
                out_json.write_text(json.dumps(all_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
                last_model, last_arch, last_mode, last_device = mdl, a, md, dev
            continue
        if args.skip_existing and ckpt_file.exists():
            if exp_name not in all_metrics:
                m, cm, mdl, a, md, dev = evaluate_saved_checkpoint(exp_name, ckpt_file, df_test, cache_root)
                all_metrics[exp_name] = m
                cms[exp_name] = cm
                out_json.write_text(json.dumps(all_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[Skip] Da co {ckpt_file.name}", flush=True)
            continue
        m, _, cm, mdl, dev = train_and_evaluate_dl(
            exp_name, arch, mode, df_train, df_val, df_test,
            models_dir, cache_root, head_epochs=h_ep, tail_epochs=t_ep,
            batch_size=64, lr=lr, full_finetune=args.full_finetune,
        )
        all_metrics[exp_name] = m
        cms[exp_name] = cm
        out_json.write_text(json.dumps(all_metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        last_model, last_arch, last_mode, last_device = mdl, arch, mode, dev

    if cms:
        fig, axes = plt.subplots(1, len(cms), figsize=(5.5 * len(cms), 5))
        if len(cms) == 1:
            axes = [axes]
        for ax, (exp_name, cm) in zip(axes, cms.items()):
            sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=WBC_CLASSES, yticklabels=WBC_CLASSES, ax=ax)
            ax.set_title(f"{exp_name}\n(Acc: {all_metrics[exp_name]['accuracy']*100:.2f}%)", fontweight="bold")
            ax.set_xlabel("Dự đoán")
            ax.set_ylabel("Thực tế")
        plt.tight_layout()
        plt.savefig(fig_dir / "dl_models_confusion_matrices.png", dpi=300)
        plt.close()

    if last_model is not None:
        generate_gradcam_gallery(df_test, last_model, last_arch, last_mode, last_device, fig_dir / f"gradcam_{last_arch}_{last_mode}.png")
    print(f"Da luu ket qua DL tai: {out_json}", flush=True)


if __name__ == "__main__":
    main()
