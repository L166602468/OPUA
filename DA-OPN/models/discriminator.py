"""
Discriminator Network: Determines the authenticity of synthetic scene graphs
Judges by comparing the feature distribution of synthetic images with real images from the Fishyscape dataset
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import torchvision.models as models
from torchvision.models import ResNet50_Weights


class ResNet50Backbone(nn.Module):
    """
    ResNet50 backbone for feature extraction
    Uses pre-trained ResNet50 to extract features
    """
    def __init__(self, output_dim=256):
        super().__init__()
        
        # Use ResNet50 as feature extraction backbone
        resnet = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        # Remove the final average pooling and fully connected layers, keep only feature extraction part
        self.features = nn.Sequential(*list(resnet.children())[:-2])
        self.feature_dim = 2048  # Number of channels in ResNet50's last layer
        
        # Global average pooling + projection layer
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Sequential(
            nn.Linear(self.feature_dim, output_dim),
            nn.ReLU(inplace=True),
            nn.Linear(output_dim, output_dim)
        )
        
    def forward(self, x):
        """
        Args:
            x: [B, 3, H, W] Input images
        Returns:
            feat: [B, output_dim] Feature vectors
        """
        x = self.features(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.proj(x)
        return F.normalize(x, p=2, dim=1)  # L2 normalization


class DistributionDiscriminator(nn.Module):
    """
    Feature distribution discriminator
    Determines authenticity by comparing feature distributions of synthetic and real images
    """
    def __init__(self, feature_dim=256, hidden_dim=128):
        super().__init__()
        self.feature_dim = feature_dim
        
        # Feature statistics extraction (mean, variance, etc.)
        self.stat_net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True)
        )
        
        # Realness score prediction - enhanced version for better discrimination
        self.realness_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),  # Add dropout to prevent overfitting
            nn.Linear(hidden_dim // 2, hidden_dim // 4),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 4, 1),
            nn.Sigmoid()  # Output realness scores between 0-1
        )
        
    def forward(self, features):
        """
        Args:
            features: [B, feature_dim] or [B, N, feature_dim] Feature vectors
        Returns:
            realness_scores: [B] or [B, N] Realness scores
        """
        if features.dim() == 3:
            # If [B, N, feature_dim], compute for each sample
            B, N, D = features.shape
            features = features.view(B * N, D)
            stats = self.stat_net(features)
            scores = self.realness_head(stats).squeeze(-1)
            return scores.view(B, N)
        else:
            # [B, feature_dim]
            stats = self.stat_net(features)
            scores = self.realness_head(stats).squeeze(-1)
            return scores


class RealismDiscriminator(nn.Module):
    """
    Complete realism discriminator
    Combines ResNet50 backbone with distribution discriminator
    """
    def __init__(
        self,
        feature_dim=256,
        hidden_dim=128
    ):
        super().__init__()
        self.backbone = ResNet50Backbone(feature_dim)
        self.discriminator = DistributionDiscriminator(feature_dim, hidden_dim)
        
    def forward(self, images):
        """
        Args:
            images: [B, 3, H, W] Input images (synthetic or real)
        Returns:
            features: [B, feature_dim] Feature vectors
            realness_scores: [B] Realness scores
        """
        features = self.backbone(images)
        realness_scores = self.discriminator(features)
        return features, realness_scores
    
    def extract_features(self, images):
        """Only extract features without computing scores"""
        return self.backbone(images)


class DiscriminatorCriterion(nn.Module):
    """
    Loss function for discriminator
    Combines soft InfoNCE, distribution alignment (mean + covariance) with listwise ranking supervision
    """
    def __init__(
        self,
        temperature: float = 0.07,
        teacher_temperature: float = 0.07,
        rank_temperature: float = 0.05,  # Lower temperature to increase score discrimination
        contrast_weight: float = 2.0,    # Increase contrastive loss weight
        kl_weight: float = 0.1,
        l2_weight: float = 0.01,
        rank_weight: float = 2.0,        # Increase ranking loss weight
        cov_weight: float = 0.05,
        score_sparsity_weight: float = 0.1  # New: Encourage sparsity in score distribution
    ):
        super().__init__()
        self.temperature = temperature
        self.teacher_temperature = teacher_temperature
        self.rank_temperature = rank_temperature
        self.contrast_weight = contrast_weight
        self.kl_weight = kl_weight
        self.l2_weight = l2_weight
        self.rank_weight = rank_weight
        self.cov_weight = cov_weight
        self.score_sparsity_weight = score_sparsity_weight
        
    def forward(
        self,
        synthetic_features: torch.Tensor,  # [N, D]
        real_features: torch.Tensor,       # [M, D]
        synthetic_scores: torch.Tensor,    # [N]
        group_indices: Optional[List[List[int]]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            synthetic_features: Synthetic image features
            real_features: Real image features (memory bank)
            synthetic_scores: Continuous scores of synthetic images from discriminator
            group_indices: List of candidate box indices for each background image
        """
        device = synthetic_features.device
        num_synth = synthetic_features.size(0)
        synthetic_scores = synthetic_scores.view(-1)
        
        if num_synth == 0:
            zero = torch.tensor(0.0, device=device)
            return {
                'loss_contrast': zero,
                'loss_kl': zero,
                'loss_l2': zero,
                'loss_cov': zero,
                'loss_rank': zero,
                'loss_total': zero
            }
        
        real_features = F.normalize(real_features, p=2, dim=1)
        synthetic_features = F.normalize(synthetic_features, p=2, dim=1)
        
        # -------- InfoNCE with soft targets --------
        # Note: When temperature == teacher_temperature (both 0.07 by default) and both branches
        # share the identical similarity matrix with stop-gradient on the teacher, KL(p || p) = 0
        # and this term contributes zero gradient; alignment is driven by loss_kl, loss_l2, loss_cov,
        # loss_rank, and loss_sparse.
        logits_student = torch.mm(synthetic_features, real_features.t()) / self.temperature  # [N, M]
        with torch.no_grad():
            teacher_logits = torch.mm(synthetic_features.detach(), real_features.detach().t()) / self.teacher_temperature
            teacher_prob = F.softmax(teacher_logits, dim=1)
        log_prob_student = F.log_softmax(logits_student, dim=1)
        loss_contrast = F.kl_div(log_prob_student, teacher_prob, reduction='batchmean')
        
        # -------- Distribution alignment (mean + covariance) --------
        synthetic_mean = synthetic_features.mean(dim=0)
        real_mean = real_features.mean(dim=0).detach()
        loss_kl = F.kl_div(
            F.log_softmax(synthetic_mean.unsqueeze(0), dim=1),
            F.softmax(real_mean.unsqueeze(0), dim=1),
            reduction='batchmean'
        )
        loss_l2 = F.mse_loss(synthetic_mean, real_mean)
        
        def _covariance(feat: torch.Tensor) -> torch.Tensor:
            if feat.size(0) <= 1:
                return torch.zeros((feat.size(1), feat.size(1)), device=feat.device, dtype=feat.dtype)
            centered = feat - feat.mean(dim=0, keepdim=True)
            cov = centered.t().mm(centered) / (feat.size(0) - 1)
            return cov
        
        synthetic_cov = _covariance(synthetic_features)
        real_cov = _covariance(real_features).detach()
        loss_cov = F.mse_loss(synthetic_cov, real_cov)
        
        # -------- Listwise ranking supervision --------
        loss_rank = torch.tensor(0.0, device=device)
        if group_indices is not None:
            with torch.no_grad():
                pseudo_quality = torch.clamp(
                    torch.matmul(synthetic_features, real_mean),
                    min=-1.0,
                    max=1.0
                )
            valid_groups = 0
            for indices in group_indices:
                if indices is None or len(indices) < 2:
                    continue
                idx_tensor = torch.as_tensor(indices, device=device, dtype=torch.long)
                group_scores = synthetic_scores[idx_tensor]
                teacher_logits = pseudo_quality[idx_tensor]
                teacher_prob = F.softmax(teacher_logits / self.rank_temperature, dim=0)
                log_prob = F.log_softmax(group_scores / self.rank_temperature, dim=0)
                loss_rank = loss_rank - (teacher_prob * log_prob).sum()
                valid_groups += 1
            if valid_groups > 0:
                loss_rank = loss_rank / valid_groups
            else:
                loss_rank = torch.tensor(0.0, device=device)

        # -------- Score Sparsity Loss --------
        # Encourage more sparse score distribution to increase discrimination
        if group_indices is not None and num_synth > 1:
            sparsity_losses = []
            for indices in group_indices:
                if indices is not None and len(indices) > 1:
                    idx_tensor = torch.as_tensor(indices, device=device, dtype=torch.long)
                    group_scores = synthetic_scores[idx_tensor]
                    # Use variance as sparsity metric: higher variance means more dispersed score distribution
                    score_mean = group_scores.mean()
                    score_var = group_scores.var()
                    # We want to maximize variance, so minimize negative variance
                    sparsity_losses.append(-score_var)

            if len(sparsity_losses) > 0:
                loss_sparsity = torch.stack(sparsity_losses).mean()
            else:
                loss_sparsity = torch.tensor(0.0, device=device)
        else:
            loss_sparsity = torch.tensor(0.0, device=device)

        loss_total = (
            self.contrast_weight * loss_contrast
            + self.kl_weight * loss_kl
            + self.l2_weight * loss_l2
            + self.cov_weight * loss_cov
            + self.rank_weight * loss_rank
            + self.score_sparsity_weight * loss_sparsity
        )
  
        return {
            'loss_contrast': loss_contrast,
            'loss_kl': loss_kl,
            'loss_l2': loss_l2,
            'loss_cov': loss_cov,
            'loss_rank': loss_rank,
            'loss_sparsity': loss_sparsity,
            'loss_total': loss_total
        }


def build_discriminator(args):
    """
    Build discriminator model and loss function
    """
    discriminator = RealismDiscriminator(
        feature_dim=getattr(args, 'discriminator_feature_dim', 256),
        hidden_dim=getattr(args, 'discriminator_hidden_dim', 128)
    )
    
    criterion = DiscriminatorCriterion(
        temperature=getattr(args, 'discriminator_temperature', 0.07),
        teacher_temperature=getattr(args, 'discriminator_teacher_temperature', 0.07),
        rank_temperature=getattr(args, 'discriminator_rank_temperature', 0.1),
        contrast_weight=getattr(args, 'discriminator_contrast_weight', 1.0),
        kl_weight=getattr(args, 'discriminator_kl_weight', 0.1),
        l2_weight=getattr(args, 'discriminator_l2_weight', 0.01),
        rank_weight=getattr(args, 'discriminator_rank_weight', 1.0),
        cov_weight=getattr(args, 'discriminator_cov_weight', 0.05),
    )
    
    return discriminator, criterion