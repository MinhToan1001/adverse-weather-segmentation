"""Frozen training-only teacher for the S5 feature distillation control."""

import torch
import torch.nn.functional as F


class DINOv2Teacher(torch.nn.Module):
    def __init__(self, settings, device):
        super().__init__()
        from src.foundation.model import FrozenViT, default_config

        config = default_config(settings['backbone'], adapter='none',
                                backbone_revision=settings['revision'], backbone_sha256=settings['sha256'])
        # The standalone teacher must not perturb student or dataloader RNG.
        with torch.random.fork_rng(devices=[]):
            self.backbone = FrozenViT(config).to(device).eval()
        self.image_size = tuple(settings['image_size'])

    @torch.no_grad()
    def forward(self, images):
        resized = F.interpolate(images, size=self.image_size, mode='bilinear',
                                align_corners=False, antialias=True)
        tokens, (height, width) = self.backbone.embed(resized)
        for index in range(len(self.backbone.layers)):
            tokens = self.backbone.layer(index, tokens)
        features = self.backbone.post_norm(tokens)[:, 1:]
        return features.transpose(1, 2).reshape(images.shape[0], -1, height, width)


def spatial_distillation(student, teacher, labels):
    """Match spatial relationships across channel dimensions using valid patches."""
    with torch.autocast(device_type=student.device.type, enabled=False):
        grid = teacher.shape[-2:]
        student = F.adaptive_avg_pool2d(student.float(), grid)
        student = F.normalize(student.flatten(2), dim=1)
        teacher = F.normalize(teacher.detach().float().flatten(2), dim=1)
        student_affinity = student.transpose(1, 2) @ student
        teacher_affinity = teacher.transpose(1, 2) @ teacher
        valid = F.adaptive_avg_pool2d((labels[:, None] != 255).float(), grid).flatten(1) >= .5
        pairs = valid[:, :, None] & valid[:, None, :]
        pairs &= ~torch.eye(valid.shape[1], dtype=torch.bool, device=valid.device)
        squared_error = (student_affinity - teacher_affinity).square()
        return (squared_error * pairs).sum() / pairs.sum().clamp_min(1)
