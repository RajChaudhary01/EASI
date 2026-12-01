"""HuggingFaceAdapter on small randomly initialised models (nothing is downloaded)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from easi import EASI, HuggingFaceAdapter
from easi.adapters.huggingface import is_sigmoid_model

transformers = pytest.importorskip("transformers")


@pytest.fixture(scope="module")
def rtdetr():
    torch.manual_seed(0)
    config = transformers.RTDetrConfig(num_labels=5, num_queries=50)
    model = transformers.RTDetrForObjectDetection(config).eval()
    processor = transformers.RTDetrImageProcessor(size={"height": 320, "width": 320})
    return model, processor


@pytest.fixture(scope="module")
def detr():
    torch.manual_seed(0)
    config = transformers.DetrConfig(
        num_labels=5, num_queries=20, use_timm_backbone=False, use_pretrained_backbone=False,
        d_model=64, encoder_layers=1, decoder_layers=1,
        encoder_ffn_dim=128, decoder_ffn_dim=128, encoder_attention_heads=2,
        decoder_attention_heads=2,
    )  # fmt: skip
    model = transformers.DetrForObjectDetection(config).eval()
    processor = transformers.DetrImageProcessor(size={"shortest_edge": 200, "longest_edge": 333})
    return model, processor


def _check(out, batch_size, h, w):
    assert len(out) == batch_size
    for boxes, scores, labels in out:
        assert boxes.shape[1:] == (4,) and scores.shape == labels.shape == boxes.shape[:1]
        assert labels.dtype == torch.int64


@pytest.mark.parametrize("decode", ["processor", "max"])
def test_rtdetr_adapter(rtdetr, decode):
    model, processor = rtdetr
    adapter = HuggingFaceAdapter(model, processor, conf=0.0, decode=decode)
    assert adapter.sigmoid
    out = adapter(torch.rand(2, 3, 160, 240))
    _check(out, 2, 160, 240)
    assert sum(len(b) for b, _, _ in out) > 0


@pytest.mark.parametrize("decode", ["processor", "max"])
def test_detr_adapter(detr, decode):
    model, processor = detr
    adapter = HuggingFaceAdapter(model, processor, conf=0.0, decode=decode)
    assert not adapter.sigmoid
    _check(adapter(torch.rand(2, 3, 128, 128)), 2, 128, 128)


@pytest.mark.parametrize(
    ("class_name", "sigmoid"),
    [("RTDetrForObjectDetection", True), ("RfDetrForObjectDetection", True),
     ("DetrForObjectDetection", False)],
)  # fmt: skip
def test_sigmoid_families(class_name, sigmoid):
    # By class name, so it also runs on transformers versions that lack the family.
    assert is_sigmoid_model(type(class_name, (), {})()) is sigmoid


def test_max_decode_boxes_are_in_tile_pixels(rtdetr):
    model, processor = rtdetr
    adapter = HuggingFaceAdapter(model, processor, conf=0.0, decode="max")
    boxes, _, _ = adapter(torch.rand(1, 3, 160, 240))[0]
    centers = (boxes[:, :2] + boxes[:, 2:]) / 2
    assert (centers[:, 0] >= -1).all() and (centers[:, 0] <= 241).all()
    assert (centers[:, 1] >= -1).all() and (centers[:, 1] <= 161).all()


@pytest.mark.parametrize("which", ["rtdetr", "detr"])
def test_preprocess_matches_processor(request, which):
    model, processor = request.getfixturevalue(which)
    adapter = HuggingFaceAdapter(model, processor)
    image = (np.random.default_rng(0).random((150, 220, 3)) * 255).astype(np.uint8)
    expected = processor(images=image, return_tensors="pt")["pixel_values"]
    ours = adapter.preprocess(torch.from_numpy(image).permute(2, 0, 1)[None].float() / 255)
    assert ours.shape == expected.shape
    # PIL vs torch bilinear resampling: small per-pixel differences, same image.
    assert (ours - expected).abs().mean() < 0.02


def test_end_to_end_with_easi(rtdetr, device):
    model, processor = rtdetr
    adapter = HuggingFaceAdapter(model.to(device), processor, conf=0.0, decode="max")
    det = EASI(slice_size=256, batch_size=4).predict(torch.rand(3, 400, 600, device=device),
                                                         adapter)  # fmt: skip
    assert det.device.type == torch.device(device).type
    model.to("cpu")


def test_invalid_arguments(rtdetr):
    model, processor = rtdetr
    with pytest.raises(ValueError):
        HuggingFaceAdapter(model, None)
    with pytest.raises(ValueError):
        HuggingFaceAdapter(model, processor, decode="bogus")
    assert HuggingFaceAdapter(model, processor).names[0] == model.config.id2label[0]


def test_load_detector_drops_null_config_fields(monkeypatch):
    # Newer transformers reject configs like {"dilation": null}; loading should retry with
    # the null fields dropped (they take their defaults).
    from easi.adapters.huggingface import load_detector

    calls = []

    def fake_from_pretrained(model_id, revision=None, config=None):
        calls.append(config)
        if config is None:
            raise TypeError("Field 'dilation' expected bool, got NoneType")
        return config

    monkeypatch.setattr(transformers.AutoModelForObjectDetection, "from_pretrained",
                        staticmethod(fake_from_pretrained))  # fmt: skip
    monkeypatch.setattr(transformers.PretrainedConfig, "get_config_dict",
                        staticmethod(lambda *a, **k: ({"model_type": "detr", "dilation": None,
                                                       "num_queries": 7}, {})))  # fmt: skip
    config = load_detector("some/detr", revision="no_timm")
    assert len(calls) == 2 and config.num_queries == 7 and config.dilation is False


@pytest.mark.parametrize("decode", ["processor", "max"])
def test_half_runs_under_autocast_and_returns_float32(rtdetr, decode, monkeypatch):
    """FP16 closeness needs trained weights (checked by hand on PekingU/rtdetr_r50vd: scores
    within 0.006, boxes within 0.8 px); this random-weight fixture only checks the plumbing."""
    import easi.adapters.huggingface as hf_mod

    model, processor = rtdetr
    seen = []
    real = hf_mod.half_precision
    monkeypatch.setattr(hf_mod, "half_precision", lambda d, e: seen.append(e) or real(d, e))
    half = HuggingFaceAdapter(model, processor, conf=0.0, decode=decode, half=True)(
        torch.rand(2, 3, 320, 320)
    )
    assert seen == [True]
    _check(half, 2, 320, 320)
    for boxes, scores, _ in half:
        assert boxes.dtype == scores.dtype == torch.float32
