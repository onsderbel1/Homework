import torch
import torch.nn as nn
from torchvision import models

def get_classifier_model(architecture_name, num_classes=2):
    """
    Factory function to initialize pretrained models with custom output heads.
    """
    
    # Define model weights using the modern Torchvision API
    pretrained_weights = "IMAGENET1K_V1"
    
    # Mapping model builders to their specific output layer attribute names
    # and the expected input feature count for that layer.
    model_registry = {
        "alexnet":   {"builder": models.alexnet,   "attr": "classifier", "idx": 6, "in_feats": 4096},
        "vgg19":     {"builder": models.vgg19,     "attr": "classifier", "idx": 6, "in_feats": 4096},
        "googlenet": {"builder": models.googlenet, "attr": "fc",         "idx": None, "in_feats": 1024},
        "resnet101": {"builder": models.resnet101, "attr": "fc",         "idx": None, "in_feats": 2048}
    }

    if architecture_name not in model_registry:
        raise ValueError(f"Architecture '{architecture_name}' not supported.")

    config = model_registry[architecture_name]
    net = config["builder"](weights=pretrained_weights)

    # Replace the final layer based on the specific architecture structure
    new_layer = nn.Linear(config["in_feats"], num_classes)

    if config["idx"] is not None:
        # For AlexNet/VGG where the head is inside a Sequential container
        getattr(net, config["attr"])[config["idx"]] = new_layer
    else:
        # For ResNet/GoogLeNet where the head is a direct attribute
        setattr(net, config["attr"], new_layer)

    return net

# --- Execution ---
arch_type = "vgg19"
cnn_model = get_classifier_model(arch_type)

# Calculate and display total trainable parameters
total_params = sum(p.numel() for p in cnn_model.parameters())
print(f"Total parameters in {arch_type.upper()}: {total_params:,}")