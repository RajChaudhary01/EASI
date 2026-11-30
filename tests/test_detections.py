from __future__ import annotations

import pytest
import torch

from easi import Detections


def _det(device="cpu"):
    return Detections(
        torch.tensor([[0.0, 0, 10, 20], [5, 5, 15, 15]], device=device),
        torch.tensor([0.9, 0.4], device=device),
        torch.tensor([1, 2], device=device),
        (100, 50),
    )


def test_len_index_mask(device):
    d = _det(device)
    assert len(d) == 2
    assert d[0].scores.tolist() == pytest.approx([0.9])
    assert d[-1].labels.tolist() == [2]
    assert len(d[d.scores > 0.5]) == 1
    assert d[d.scores > 0.5].image_size == (100, 50)


def test_to_and_cpu(device):
    d = _det(device).cpu()
    assert d.device.type == "cpu" and d.boxes.device.type == "cpu"


def test_to_coco():
    coco = _det().to_coco(image_id=7, category_ids={1: 11, 2: 22})
    assert coco[0] == {"image_id": 7, "category_id": 11, "bbox": [0, 0, 10, 20],
                       "score": pytest.approx(0.9)}  # fmt: skip
    assert coco[1]["category_id"] == 22 and coco[1]["bbox"] == [5, 5, 10, 10]


def test_to_supervision():
    sv = pytest.importorskip("supervision")
    out = _det().to_supervision(class_names={1: "car", 2: "bus"})
    assert isinstance(out, sv.Detections)
    assert out.xyxy.shape == (2, 4)
    assert out.class_id.tolist() == [1, 2]
    assert out.data["class_name"].tolist() == ["car", "bus"]
    no_names = _det().to_supervision()
    assert "class_name" not in no_names.data


def test_empty_detections_contract(device):
    empty = Detections(
        torch.empty((0, 4), dtype=torch.float32, device=device),
        torch.empty((0,), dtype=torch.float32, device=device),
        torch.empty((0,), dtype=torch.int64, device=device),
        (320, 240),
        names={0: "person"},
    )
    assert len(empty) == 0
    assert len(empty[0:1]) == 0
    assert len(empty[empty.scores > 0.5]) == 0
    assert empty.cpu().device.type == "cpu"
    assert empty.to_coco(image_id=5) == []
    sv = pytest.importorskip("supervision")
    sv_out = empty.to_supervision()
    assert isinstance(sv_out, sv.Detections) and len(sv_out) == 0


def test_indexing_and_coco_defaults(device):
    d = Detections(
        torch.tensor([[0.0, 0, 10, 20], [5, 5, 15, 15]], device=device),
        torch.tensor([0.9, 0.4], device=device),
        torch.tensor([1, 2], device=device),
        (100, 50),
        names={1: "car", 2: "bus"},
    )
    assert d[-2].labels.tolist() == [1]
    assert d[0].names == {1: "car", 2: "bus"}
    assert len(d[99]) == 0
    coco = d.cpu().to_coco()
    assert coco[0]["image_id"] == 0 and coco[0]["category_id"] == 1
    assert d.to("cpu").names == d.names and d.to("cpu").image_size == (100, 50)
