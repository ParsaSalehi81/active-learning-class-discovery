"""Offline representation checks with deterministic batches."""

from unittest.mock import Mock

import numpy as np
import pytest
import torch
from PIL import Image
from torch import Tensor, nn
from torchvision.models import ResNet18_Weights, resnet18

from al_discovery import features
from al_discovery.features import (
    Batch,
    build_extractor,
    extract_embeddings,
    get_transform,
    normalize_embeddings,
    select_device,
)

CPU = torch.device("cpu")


class PixelEncoder(nn.Module):
    """Make row order visible in two coordinates of each feature vector."""

    def forward(self, images: Tensor) -> Tensor:
        assert torch.is_inference_mode_enabled()
        assert not torch.is_grad_enabled()
        assert not self.training
        assert images.device == CPU
        output = torch.zeros(len(images), 512)
        output[:, 0] = images[:, 0, 0, 0]
        output[:, 1] = 4
        return output


def batch(*ids: int) -> Batch:
    indices = torch.tensor(ids)
    pixels = (indices.float() + 1).view(-1, 1, 1, 1)
    return pixels.expand(-1, 3, 224, 224), indices + 3, indices


def test_device_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert select_device() == CPU
    with pytest.raises(ValueError, match="unavailable"):
        select_device("cuda")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert select_device().type == "cuda"
    assert select_device("cpu") == CPU
    with pytest.raises(ValueError, match="device"):
        select_device("mps")


def test_official_transform() -> None:
    preset = get_transform()
    image = Image.new("RGB", (32, 32), (0, 128, 255))
    output = preset(image)
    assert output.shape == (3, 224, 224)
    assert output.dtype == torch.float32
    assert preset.resize_size == [256]
    assert preset.interpolation.value == "bilinear"
    assert preset.crop_size == [224]
    expected = ResNet18_Weights.IMAGENET1K_V1.transforms()(image)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    pixel = torch.tensor([0, 128, 255]) / 255 - torch.tensor(preset.mean)
    torch.testing.assert_close(
        output[:, 0, 0], pixel / torch.tensor(preset.std)
    )


def test_real_resnet_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        constructor = Mock(return_value=resnet18(weights=None))
    monkeypatch.setattr(features, "resnet18", constructor)
    model = build_extractor(CPU)
    constructor.assert_called_once_with(weights=ResNet18_Weights.IMAGENET1K_V1)
    assert isinstance(model.fc, nn.Identity)
    assert all(not layer.training for layer in model.modules())
    for parameter in model.parameters():
        assert not parameter.requires_grad
        assert parameter.device == CPU
        assert parameter.dtype == torch.float32
    rows = extract_embeddings(model, [batch(0)], [3], CPU)
    assert rows.features.shape == (1, 512)
    np.testing.assert_allclose(
        np.linalg.norm(rows.features), 1, atol=1e-5, rtol=0
    )


def test_weight_failure_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    constructor = Mock(side_effect=OSError("checkpoint unavailable"))
    monkeypatch.setattr(features, "resnet18", constructor)
    with pytest.raises(OSError, match="checkpoint unavailable"):
        build_extractor(CPU)
    constructor.assert_called_once_with(weights=ResNet18_Weights.IMAGENET1K_V1)


def test_alignment_partial_batch_and_repeatability() -> None:
    model = PixelEncoder()
    batches = [batch(0, 1), batch(2)]
    rows = extract_embeddings(model, batches, [3, 4, 5], CPU)
    assert rows.features.shape == (3, 512)
    assert rows.features.dtype == np.float32
    assert rows.labels.dtype == rows.indices.dtype == np.int64
    np.testing.assert_array_equal(rows.labels, [3, 4, 5])
    np.testing.assert_array_equal(rows.indices, [0, 1, 2])
    expected = np.array([[1, 4], [2, 4], [3, 4]], dtype=float)
    expected /= np.sqrt([[17], [20], [25]])
    np.testing.assert_allclose(
        rows.features[:, :2], expected, atol=1e-6, rtol=0
    )
    assert not rows.features[:, 2:].any()
    again = extract_embeddings(model, batches, [3, 4, 5], CPU)
    np.testing.assert_allclose(
        rows.features, again.features, atol=1e-5, rtol=0
    )


@pytest.mark.parametrize(
    "ids, message",
    [
        ((0, 0), "indices"),
        ((1, 0), "indices"),
        ((0,), "Missing"),
        ((0, 2), "indices"),
        ((0, 1, 2), "extra"),
    ],
)
def test_invalid_coverage(ids: tuple[int, ...], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        extract_embeddings(PixelEncoder(), [batch(*ids)], [3, 4], CPU)


def test_label_mismatch() -> None:
    with pytest.raises(ValueError, match="targets"):
        extract_embeddings(PixelEncoder(), [batch(0, 1)], [4, 3], CPU)


@pytest.mark.parametrize(
    "images",
    [
        torch.zeros(1, 3, 32, 32),
        torch.zeros(1, 1, 224, 224),
        torch.zeros(1, 3, 224, 224, dtype=torch.float64),
        torch.full((1, 3, 224, 224), torch.nan),
    ],
)
def test_invalid_images(images: Tensor) -> None:
    _, labels, indices = batch(0)
    with pytest.raises(ValueError, match="float32 images"):
        extract_embeddings(
            PixelEncoder(), [(images, labels, indices)], [3], CPU
        )


@pytest.mark.parametrize(
    "output, message",
    [
        (torch.ones(1, 511), "output"),
        (torch.ones(2, 512), "output"),
        (torch.ones(1, 512, dtype=torch.float16), "float32"),
        (torch.full((1, 512), torch.nan), "Non-finite"),
        (torch.full((1, 512), torch.inf), "Non-finite"),
        (torch.zeros(1, 512), "norm"),
        (torch.full((1, 512), 1e30), "norm"),
    ],
)
def test_invalid_outputs(output: Tensor, message: str) -> None:
    class InvalidEncoder(nn.Module):
        def forward(self, images: Tensor) -> Tensor:
            return output

    with pytest.raises(ValueError, match=message):
        extract_embeddings(InvalidEncoder(), [batch(0)], [3], CPU)


def test_l2_is_per_sample() -> None:
    matrix = torch.tensor([[3.0, 4.0], [-9.0, 0.0]])
    expected = torch.tensor([[0.6, 0.8], [-1.0, 0.0]])
    torch.testing.assert_close(normalize_embeddings(matrix), expected)


def test_float32_policy_restores_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Exercise backend configuration independently of CUDA hardware.
    backend = Mock()
    backend.conv.fp32_precision = "tf32"
    monkeypatch.setattr(torch.backends, "cudnn", backend)
    with pytest.raises(RuntimeError, match="interrupted"):
        with features._float32_inference(torch.device("cuda")):
            assert backend.conv.fp32_precision == "ieee"
            raise RuntimeError("interrupted")
    assert backend.conv.fp32_precision == "tf32"


def test_unit_norm_absolute_tolerance() -> None:
    rows = extract_embeddings(PixelEncoder(), [batch(0)], [3], CPU)
    rows.features[0] = 0
    rows.features[0, 0] = 1 + 9e-6
    features.validate_embeddings(rows, 1)
    rows.features[0, 0] = 1 + 11e-6
    with pytest.raises(ValueError, match="unit L2"):
        features.validate_embeddings(rows, 1)


@pytest.mark.parametrize("position", [1, 2])
def test_reject_lossy_label_or_index_cast(position: int) -> None:
    images, labels, indices = batch(0)
    if position == 1:
        labels = labels.float()
    else:
        indices = indices.float()
    with pytest.raises(ValueError, match="int64"):
        extract_embeddings(
            PixelEncoder(), [(images, labels, indices)], [3], CPU
        )
