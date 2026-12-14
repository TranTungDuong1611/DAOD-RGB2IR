from torchvision import transforms as T
import math
import torch
import random
import torchvision.transforms.functional as TF
from typing import List, Dict, Optional, Tuple

from randommono_clahe_bezier import RandomMonoCLAHEBezier
from saga import SoftSAGA

def default_rgb_transform() -> T.Compose:
    """ToTensor only — FCOS GeneralizedRCNNTransform handles ImageNet normalisation."""
    return T.Compose([T.ToTensor()])


def default_ir_transform() -> T.Compose:
    """IR (thermal JPEG): convert to 3-channel float [0,1]. FCOS expects 3-ch input."""
    return T.Compose([
        T.Grayscale(num_output_channels=3),
        T.ToTensor(),
    ])

class StudentAugmentor:
    """
    Handles standard augmentations for Student and Teacher models.
    Supports Batch Tensors [B, 3, H, W] and Torchvision-style targets.
    """
    def __init__(self, config):
        """
        Args:
            config: The TrainingConfig object containing 'aug' settings.
        """
        self.cfg = config.aug
        self.intermediate_mode = config.intermediate_domain
        self.saga = SoftSAGA()
        self.randommono_clahe_bezier = RandomMonoCLAHEBezier(
            config.randommono_clahe_bezier
        )

    def apply_weak_aug(
        self, 
        images: torch.Tensor, 
        targets: Optional[List[Dict[str, torch.Tensor]]] = None
    ) -> Tuple[torch.Tensor, Optional[List[Dict]], bool]:
        """
        Applies a stochastic horizontal flip to the entire batch.
        
        Returns:
            aug_images: Flipped images.
            aug_targets: Updated bounding boxes (if targets provided).
            did_flip: Boolean flag indicating if the flip was performed.
        """
        W = images.shape[-1]
        did_flip = False
        
        if random.random() < self.cfg.hflip_prob:
            did_flip = True
            images = torch.flip(images, dims=[-1])
            
            if targets is not None:
                new_targets = []
                for t in targets:
                    boxes = t["boxes"] # Expected format: [N, 4] (xyxy)
                    if boxes.numel() > 0:
                        flipped_boxes = boxes.clone()
                        # x1_new = W - x2, x2_new = W - x1
                        flipped_boxes[:, 0] = W - boxes[:, 2]
                        flipped_boxes[:, 2] = W - boxes[:, 0]
                        new_targets.append({**t, "boxes": flipped_boxes})
                    else:
                        new_targets.append(t)
                targets = new_targets
                
        return images, targets, did_flip

    def apply_photometric_aug(self, images: torch.Tensor) -> torch.Tensor:
        """
        Applies blur, brightness, and contrast adjustments independently per image.
        This does NOT affect bounding box coordinates.
        """
        if images.ndim != 4:
            raise ValueError(f"Expected 4D [B, C, H, W] batch tensor, got shape {tuple(images.shape)}")
        if images.shape[0] == 0:
            return images.clone()

        augmented = []
        for image in images:
            img = image
            # 1. Gaussian Blur
            if random.random() < self.cfg.blur_prob:
                sigma = random.uniform(0.1, self.cfg.blur_sigma_max)
                # kernel_size must be odd
                img = TF.gaussian_blur(img, kernel_size=[3, 3], sigma=[sigma, sigma])

            # 2. Brightness
            if random.random() < self.cfg.brightness_prob:
                factor = 1.0 + random.uniform(-self.cfg.brightness_mag, self.cfg.brightness_mag)
                img = torch.clamp(img * factor, 0.0, 1.0)

            # 3. Contrast
            if random.random() < self.cfg.contrast_prob:
                mean = img.mean(dim=[-1, -2], keepdim=True)
                factor = 1.0 + random.uniform(-self.cfg.contrast_mag, self.cfg.contrast_mag)
                img = torch.clamp((img - mean) * factor + mean, 0.0, 1.0)

            augmented.append(img.clone() if img is image else img)

        return torch.stack(augmented, dim=0)

    def apply_mic_mask(self, images: torch.Tensor, *, return_mask: bool = False):
        """
        Applies Small-Patch Masked Image Consistency (MIC) independently per image.
        Masked patches are filled with each image's per-channel mean intensity.
        When ``return_mask=True``, also returns a ``[B, 1, H, W]`` float32 binary
        mask (1.0 where masked, 0.0 elsewhere) without altering RNG order.
        """
        if images.ndim != 4:
            raise ValueError(f"Expected 4D [B, C, H, W] batch tensor, got shape {tuple(images.shape)}")
        batch_size, _, height, width = images.shape
        empty_mask = torch.zeros((batch_size, 1, height, width), device=images.device, dtype=torch.float32)
        if (
            batch_size == 0
            or self.cfg.mic_prob <= 0.0
            or self.cfg.mic_mask_ratio <= 0.0
        ):
            out = images.clone()
            return (out, empty_mask) if return_mask else out

        patch_size = self.cfg.mic_patch_size
        grid_h = math.ceil(height / patch_size)
        grid_w = math.ceil(width / patch_size)
        if grid_h * grid_w <= 1:
            out = images.clone()
            return (out, empty_mask) if return_mask else out

        outputs = []
        masks = []
        for image in images:
            if random.random() >= self.cfg.mic_prob:
                outputs.append(image.clone())
                masks.append(torch.zeros((1, height, width), device=images.device, dtype=torch.float32))
                continue
            patch_mask = (
                torch.rand((grid_h, grid_w), device=images.device)
                < self.cfg.mic_mask_ratio
            )
            if patch_mask.all():
                flat_idx = random.randrange(grid_h * grid_w)
                patch_mask.view(-1)[flat_idx] = False
            pixel_mask = (
                patch_mask
                .repeat_interleave(patch_size, dim=0)
                .repeat_interleave(patch_size, dim=1)[:height, :width]
            )
            fill = image.mean(dim=(-2, -1), keepdim=True)
            outputs.append(torch.where(pixel_mask.unsqueeze(0), fill, image))
            masks.append(pixel_mask.unsqueeze(0).to(dtype=torch.float32))

        stacked = torch.stack(outputs, dim=0)
        if return_mask:
            return stacked, torch.stack(masks, dim=0)
        return stacked
