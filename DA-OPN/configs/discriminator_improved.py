"""
Discriminator improvement configuration
Optimization parameters for increasing score discrimination
"""

def get_discriminator_config():
    """Get improved discriminator configuration"""
    config = {
        # Loss function weights - increase discrimination
        'discriminator_temperature': 0.07,
        'discriminator_teacher_temperature': 0.07,
        'discriminator_rank_temperature': 0.05,    # Lower temperature to increase discrimination
        'discriminator_contrast_weight': 2.0,      # Increase contrastive loss weight
        'discriminator_kl_weight': 0.1,
        'discriminator_l2_weight': 0.01,
        'discriminator_rank_weight': 2.0,          # Increase ranking loss weight
        'discriminator_cov_weight': 0.05,
        'discriminator_score_sparsity_weight': 0.1, # New: score sparsity weight

        # Model structure
        'discriminator_feature_dim': 256,
        'discriminator_hidden_dim': 128,

        # Training parameters
        'discriminator_lr': 1e-4,                  # Lower learning rate for stable training
        'discriminator_weight_decay': 1e-5,
        'discriminator_grad_clip_norm': 1.0,

        # Monitoring frequency
        'discriminator_stats_freq': 50,            # Print stats every 50 batches
        'discriminator_grad_freq': 100,            # Print gradient info every 100 batches
    }
    return config


# Preset tuning schemes
def get_aggressive_config():
    """Aggressive configuration: maximize score discrimination"""
    config = get_discriminator_config()
    config.update({
        'discriminator_rank_temperature': 0.03,    # More aggressive temperature reduction
        'discriminator_contrast_weight': 3.0,
        'discriminator_rank_weight': 3.0,
        'discriminator_score_sparsity_weight': 0.2,
    })
    return config


def get_conservative_config():
    """Conservative configuration: moderate improvements"""
    config = get_discriminator_config()
    config.update({
        'discriminator_rank_temperature': 0.07,
        'discriminator_contrast_weight': 1.5,
        'discriminator_rank_weight': 1.5,
        'discriminator_score_sparsity_weight': 0.05,
    })
    return config