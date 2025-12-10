# OPUA: OoD Object Placement & Uncertainty-Aware Training for Road Anomaly Segmentation
## Project Overview
This project is the complete implementation of the **OPUA (Object Placement with Uncertainty-Aware training)** framework. Its core goal is to solve the anomaly segmentation problem in safety-critical scenarios such as autonomous driving — by generating realistic out-of-distribution (OoD) synthetic data and combining uncertainty-aware training, it enhances the model's detection robustness against unknown road hazards.

The project is divided into two core modules, each encapsulated in a sibling folder. The two modules collaborate to complete the full workflow of "high-quality data generation → accurate model training" and support independent exploration.

## Folder 1: DA-OPN (Distribution-Aligned Object Placement Network)
### Core Role
Acts as the **synthetic data generator** for the OPUA framework. It addresses the flaw of naive copy-paste methods (unrealistic object placement) by generating spatially and semantically coherent OoD synthetic data.
> 📚 For detailed installation steps, usage tutorials, and parameter explanations, please refer to：[DA-OPN](DA-OPN/README.md)

### Key Capabilities
- Constrains anomaly placement to valid drivable road regions, avoiding physically implausible positions (e.g., objects floating in the sky).
- Aligns the feature distribution of synthetic anomalies with real-world anomalies via statistical metrics (mean, variance, covariance), reducing the domain gap.
- Outputs high-quality synthetic images with corresponding binary masks (0 = inlier, 255 = outlier) for subsequent model training.

## Folder 2: Open-set-M2F
### Core Role
Serves as the **anomaly segmentation model trainer** for the OPUA framework. It leverages synthetic data from DA-OPN and integrates uncertainty-aware training to refine the model's ability to distinguish between in-distribution (ID) and OoD regions.
> 📚 For detailed installation steps, usage tutorials, and parameter explanations, please refer to：[Open-set-M2F](Open-set-M2F/README_CUSTOM.md)

### Key Capabilities
- Supports baseline models (UNO and EAM) for open-set semantic segmentation, with an extended version adding uncertainty-based loss.
- Integrates complementary uncertainty metrics (energy and entropy) to guide the model in focusing on ambiguous high-information regions (hard-example mining).
- Provides comprehensive evaluation metrics (FPR95, AP, AUROC, IoU, F1 score, etc.) to assess anomaly detection performance.
- Compatible with synthetic data from DA-OPN, enabling end-to-end training for anomaly segmentation.

## Connection Between the Two Folders
The two folders form a **sequential and collaborative dependency** in the OPUA framework:
1. Data Flow: DA-OPN generates high-quality synthetic OoD images and masks, which are directly used as training data for the model in Uncertainty-Aware-Seg.
2. Complementary Optimization: DA-OPN ensures the realism and feature alignment of synthetic data, while Uncertainty-Aware-Seg compensates for the uncertainty response gap between synthetic and real anomalies via specialized loss functions.
3. End-to-End Workflow: Train DA-OPN first to generate synthetic data, then use that data to train the uncertainty-aware segmentation model — this combination achieves state-of-the-art performance on multiple benchmarks (e.g., 95.80% AP on SMIYC RO-21, 3.00% average FPR95).

Each folder contains a detailed independent README with installation steps, code usage, and parameter explanations. For end-to-end implementation, follow the "Train DA-OPN → Generate synthetic data → Train Uncertainty-Aware-Seg model → Evaluate" workflow.