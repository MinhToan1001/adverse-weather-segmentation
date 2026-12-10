import pytest
import torch

from src.training.research_dg_losses import covariance_alignment, semantic_contrast


def test_covariance_ignores_exposure_offsets_and_void_but_detects_channel_changes():
    clean = torch.randn(2, 4, 6, 8, generator=torch.Generator().manual_seed(12))
    labels = torch.zeros(2, 12, 16, dtype=torch.long)
    labels[:, :4] = 255
    affine = clean * torch.tensor([0.5, 1.0, 1.4, 2.0])[None, :, None, None] + 0.4
    affine[:, :, :2] = 100.0
    assert covariance_alignment(clean, affine, labels).item() < 2e-6
    changed = affine.flip(-1).clone()
    changed[:, 0] = affine[:, 1]
    changed.requires_grad_()
    loss = covariance_alignment(clean, changed, labels)
    assert loss.item() > 0.03
    loss.backward()
    assert torch.isfinite(changed.grad).all()
    assert not changed.grad[:, :, :2].any()


def test_semantic_contrast_penalizes_confused_rare_class_and_excludes_void():
    labels = torch.tensor([[[0, 12, 17, 255]]])
    clean = torch.tensor([[[[1.0, 0.0, 0.0, 99.0]],
                           [[0.0, 1.0, 0.0, 99.0]],
                           [[0.0, 0.0, 1.0, 99.0]]]])
    confused = clean.detach().clone()
    confused[0, :, 0, 1] = torch.tensor([0.0, 0.5, 1.0])
    confused.requires_grad_()
    aligned = semantic_contrast(clean, clean, labels)
    wrong = semantic_contrast(clean, confused, labels)
    assert wrong > aligned + 0.5
    wrong.backward()
    assert torch.isfinite(confused.grad).all()
    assert confused.grad[:, :, :, 1].any()
    assert not confused.grad[:, :, :, 3].any()


def test_semantic_contrast_samples_a_bounded_repeatable_number_per_class():
    generator = torch.Generator().manual_seed(30)
    clean = torch.randn(2, 6, 8, 12, generator=generator)
    styled = torch.randn(2, 6, 8, 12, generator=generator, requires_grad=True)
    labels = torch.zeros(2, 8, 12, dtype=torch.long)
    labels[0, 4, 6] = 12
    labels[-1, -1, -1] = 18
    first = semantic_contrast(clean, styled, labels, generator=torch.Generator().manual_seed(5))
    second = semantic_contrast(clean, styled, labels, generator=torch.Generator().manual_seed(5))
    assert torch.equal(first, second)
    first.backward()
    learned_sites = styled.grad.ne(0).any(1)
    assert learned_sites[labels == 0].sum() == 32
    assert learned_sites[labels == 12].all()
    assert learned_sites[labels == 18].all()


@pytest.mark.parametrize('fill', [0, 255])
def test_label_edge_cases_stay_finite_in_reduced_precision(fill):
    clean = torch.ones(1, 2, 1, 1, dtype=torch.bfloat16)
    styled = torch.zeros_like(clean, requires_grad=True)
    labels = torch.full((1, 3, 5), fill, dtype=torch.long)
    with torch.autocast('cpu', dtype=torch.bfloat16):
        loss = covariance_alignment(clean, styled, labels) + semantic_contrast(clean, styled, labels)
    assert loss.dtype == torch.float32
    assert loss.item() == 0.0
    loss.backward()
    assert torch.isfinite(styled.grad).all()
    assert not styled.grad.any()
