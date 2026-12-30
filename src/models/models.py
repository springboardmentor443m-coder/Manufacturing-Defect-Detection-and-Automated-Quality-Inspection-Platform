
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import segmentation_models_pytorch as smp

from transformers import (
    SegformerConfig,
    SegformerForSemanticSegmentation
)


# =====================================================
# 1. SEGFORMER-B2
# =====================================================

class SegFormerB2(nn.Module):
    def __init__(self):
        super().__init__()

        config = SegformerConfig(
            num_channels=3,
            num_labels=1,
            depths=[3, 4, 6, 3],
            hidden_sizes=[64, 128, 320, 512],
            patch_sizes=[7, 3, 3, 3],
            strides=[4, 2, 2, 2],
            num_attention_heads=[1, 2, 5, 8],
            sr_ratios=[8, 4, 2, 1],
            mlp_ratios=[4, 4, 4, 4],
            decoder_hidden_size=768
        )

        self.model = SegformerForSemanticSegmentation(config)

    def forward(self, x):
        output = self.model(pixel_values=x).logits

        output = F.interpolate(
            output,
            size=x.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        return output


# =====================================================
# 2. PATCHCORE RESNET18
# =====================================================

class PatchCoreResNet18(nn.Module):
    def __init__(self):
        super().__init__()

        backbone = torchvision.models.resnet18(
            weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1
        )

        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool
        )

        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3

        for parameter in self.parameters():
            parameter.requires_grad = False

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)

        feature2 = self.layer2(x)
        feature3 = self.layer3(feature2)

        feature3 = F.interpolate(
            feature3,
            size=feature2.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        features = torch.cat(
            [feature2, feature3],
            dim=1
        )

        return F.normalize(features, dim=1)


# =====================================================
# 3. BUILD SEGMENTATION MODEL
# =====================================================

def build_segmentation_model(model_name):

    if model_name == "unet_resnet34":

        return smp.Unet(
            encoder_name="resnet34",
            encoder_weights="imagenet",
            in_channels=3,
            classes=1,
            activation=None
        )

    elif model_name == "deeplabv3plus_resnet50":

        return smp.DeepLabV3Plus(
            encoder_name="resnet50",
            encoder_weights="imagenet",
            in_channels=3,
            classes=1,
            activation=None
        )

    elif model_name == "deeplabv3plus_resnet101":

        return smp.DeepLabV3Plus(
            encoder_name="resnet101",
            encoder_weights="imagenet",
            in_channels=3,
            classes=1,
            activation=None
        )

    elif model_name == "segformer_b2":

        return SegFormerB2()

    else:

        raise ValueError(
            f"Unknown segmentation model: {model_name}"
        )


# =====================================================
# MODEL NAME LIST
# =====================================================

SEGMENTATION_MODELS = [
    "unet_resnet34",
    "deeplabv3plus_resnet50",
    "deeplabv3plus_resnet101",
    "segformer_b2"
]

ALL_MODELS = SEGMENTATION_MODELS + [
    "patchcore_resnet18"
]
