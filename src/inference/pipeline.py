
from pathlib import Path
import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.transforms import functional as TF
from torchvision.transforms import InterpolationMode
from anomalib.models import Patchcore
from src.models.unet import UNet

class InspectionPipeline:

    def __init__(
        self,
        unet_path="reports/models/bottle_unet_best.pth",
        patchcore_path="reports/models/bottle_patchcore.ckpt",
        image_size=256,
        device="auto"
    ):

        self.device = torch.device(
            "cuda" if device == "auto" and torch.cuda.is_available()
            else "cpu" if device == "auto"
            else device
        )

        self.image_size = image_size

        # Load U-Net
        unet_checkpoint = torch.load(
            unet_path,
            map_location=self.device,
            weights_only=True
        )

        self.unet = UNet().to(self.device)
        self.unet.load_state_dict(
            unet_checkpoint["model_state_dict"],
            strict=True
        )
        self.unet.eval()

        # Load actual Anomalib PatchCore
        self.patchcore = Patchcore(
            backbone="wide_resnet50_2",
            layers=["layer2", "layer3"],
            pre_trained=True,
            coreset_sampling_ratio=0.1,
            num_neighbors=9
        )

        patchcore_checkpoint = torch.load(
            patchcore_path,
            map_location="cpu",
            weights_only=False
        )

        self.patchcore.load_state_dict(
            patchcore_checkpoint["state_dict"],
            strict=True
        )

        self.patchcore = self.patchcore.to(self.device)
        self.patchcore.eval()

        print("U-Net loaded successfully.")
        print("PatchCore loaded successfully.")
        print("Inference device:", self.device)

    # -----------------------------------
    # Image preprocessing
    # -----------------------------------

    def preprocess_image(self, image):

        resized = TF.resize(
            image,
            [self.image_size, self.image_size],
            interpolation=InterpolationMode.BILINEAR
        )

        # U-Net preprocessing
        unet_tensor = TF.to_tensor(resized)
        unet_tensor = TF.normalize(
            unet_tensor,
            mean=[0.5, 0.5, 0.5],
            std=[0.5, 0.5, 0.5]
        ).unsqueeze(0).to(self.device)

        # PatchCore preprocessing
        patchcore_tensor = TF.to_tensor(resized)
        patchcore_tensor = patchcore_tensor.unsqueeze(0).to(self.device)

        return unet_tensor, patchcore_tensor

    # -----------------------------------
    # U-Net prediction
    # -----------------------------------

    def predict_unet(self, tensor, threshold=0.55):

        with torch.inference_mode():
            logits = self.unet(tensor)
            probability = torch.sigmoid(logits)[0, 0]

        probability = probability.cpu().numpy()
        mask = (probability >= threshold).astype(np.uint8)

        return {
            "probability_map": probability,
            "mask": mask,
            "threshold": threshold,
            "defect_area_pixels": int(mask.sum()),
            "defect_area_ratio": float(mask.mean())
        }

    # -----------------------------------
    # PatchCore prediction
    # -----------------------------------

    def predict_patchcore(self, tensor, threshold=0.80):

        with torch.inference_mode():
            output = self.patchcore(tensor)

        anomaly_map = output.anomaly_map[0, 0].detach().cpu().numpy()
        anomaly_score = float(output.pred_score[0].detach().cpu())

        mask = (anomaly_map >= threshold).astype(np.uint8)

        return {
            "anomaly_map": anomaly_map,
            "mask": mask,
            "anomaly_score": anomaly_score,
            "threshold": threshold,
            "defect_area_pixels": int(mask.sum()),
            "defect_area_ratio": float(mask.mean())
        }

    # -----------------------------------
    # Create overlay
    # -----------------------------------

    def create_overlay(self, original, mask):

        original_height, original_width = original.shape[:2]

        mask_resized = cv2.resize(
            mask.astype(np.uint8),
            (original_width, original_height),
            interpolation=cv2.INTER_NEAREST
        )

        overlay = original.copy()
        overlay[mask_resized > 0] = (
            0.6 * overlay[mask_resized > 0]
            + 0.4 * np.array([255, 0, 0])
        ).astype(np.uint8)

        return overlay

    # -----------------------------------
    # Provisional QC decision
    # -----------------------------------

    def make_qc_decision(self, unet_result, patchcore_result):

        unet_area = unet_result["defect_area_ratio"]
        patchcore_area = patchcore_result["defect_area_ratio"]
        anomaly_score = patchcore_result["anomaly_score"]

        reasons = []

        if (
            unet_area < 0.005
            and patchcore_area < 0.005
            and anomaly_score < 0.50
        ):
            decision = "PASS"
            reasons.append(
                "Both models indicate very low defect activity."
            )

        elif (
            unet_area >= 0.08
            and patchcore_area >= 0.08
            and anomaly_score >= 0.95
        ):
            decision = "REJECT"
            reasons.append(
                "Both models indicate extensive anomalous regions."
            )

        elif (
            unet_area >= 0.01
            and patchcore_area >= 0.01
            and anomaly_score >= 0.80
        ):
            decision = "REWORK"
            reasons.append(
                "Both models indicate a substantial defect region."
            )

        else:
            decision = "REVIEW"
            reasons.append(
                "Predictions are uncertain or the two models disagree."
            )

        return {
            "decision": decision,
            "reasons": reasons,
            "unet_defect_area_ratio": float(unet_area),
            "patchcore_defect_area_ratio": float(patchcore_area),
            "patchcore_anomaly_score": float(anomaly_score),
            "rule_version": "provisional_v1"
        }

    # -----------------------------------
    # Complete inspection
    # -----------------------------------

    def inspect(
        self,
        image_path,
        unet_threshold=0.55,
        patchcore_threshold=0.80
    ):

        image = Image.open(image_path).convert("RGB")
        original = np.array(image)

        unet_tensor, patchcore_tensor = self.preprocess_image(image)

        unet_result = self.predict_unet(
            unet_tensor,
            unet_threshold
        )

        patchcore_result = self.predict_patchcore(
            patchcore_tensor,
            patchcore_threshold
        )

        unet_overlay = self.create_overlay(
            original,
            unet_result["mask"]
        )

        patchcore_overlay = self.create_overlay(
            original,
            patchcore_result["mask"]
        )

        qc_result = self.make_qc_decision(
            unet_result,
            patchcore_result
        )

        return {
            "filename": Path(image_path).name,
            "image": original,
            "unet": {
                **unet_result,
                "overlay": unet_overlay
            },
            "patchcore": {
                **patchcore_result,
                "overlay": patchcore_overlay
            },
            "qc": qc_result
        }