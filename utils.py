def count_parameters(model):
    """
    Count the number of trainable parameters in the model

    Args:
        model: PyTorch model

    Returns:
        Total number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)