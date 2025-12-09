from .discriminator import build_discriminator


def build_discriminator_model(args):
    """构建判别器模型"""
    return build_discriminator(args)