"""Mix the low-frequency amplitude of paired Cityscapes training images."""

import torch


@torch.no_grad()
def mix_source_amplitude(images, labels, *, alpha, cutoff, mean, std):
    """Keep the source phase and mask, using the next clean sample as donor."""
    if images.shape[0] < 2:
        raise ValueError('Fourier mixing requires two distinct source samples')
    with torch.autocast(device_type=images.device.type, enabled=False):
        mean = images.new_tensor(mean, dtype=torch.float32)[None, :, None, None]
        std = images.new_tensor(std, dtype=torch.float32)[None, :, None, None]
        rgb = (images.float() * std + mean).clamp(0, 1)
        height, width = rgb.shape[-2:]
        spectrum = torch.fft.rfft2(rgb)
        amplitude = spectrum.abs()
        fy = torch.fft.fftfreq(height, device=rgb.device)[:, None]
        fx = torch.fft.rfftfreq(width, device=rgb.device)[None, :]
        radius = (fy.square() + fx.square()).sqrt()
        # Smooth taper keeps a hard spectral edge from producing image ringing.
        weight = alpha * (1 - radius / cutoff).clamp(0, 1)
        mixed = amplitude.lerp(amplitude.roll(-1, dims=0), weight)
        phase = torch.angle(spectrum)
        styled = torch.fft.irfft2(torch.polar(mixed, phase), s=(height, width)).clamp(0, 1)
        normalized = (styled - mean) / std
        return torch.where(labels[:, None] == 255, images, normalized)
