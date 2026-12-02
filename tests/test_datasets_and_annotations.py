"""Tests for dataset taxonomy, validation, CVAT/COCO/YOLO annotations, and leak-free splits."""

from __future__ import annotations

from pathlib import Path
import numpy as np
from PIL import Image

from datasets.annotations import export_to_coco_json, export_to_yolo_labels, parse_coco_json, parse_cvat_xml, parse_voc_xml
from datasets.preprocess import grouped_leakage_free_split, tile_high_res_records
from datasets.taxonomy import normalize_label
from datasets.validator import validate_dataset_directory


def test_taxonomy_does_not_force_unknown_labels():
    assert normalize_label("crack") == "crack"
    assert normalize_label("Leading Edge Erosion") == "leading_edge_erosion"
    assert normalize_label("ambiguous_blob_unknown") is None


def test_validator_catches_corrupt_and_duplicate_images(tmp_path):
    img_dir = tmp_path / "raw" / "src1"
    img_dir.mkdir(parents=True)
    arr = np.full((64, 64, 3), 120, dtype=np.uint8)
    arr[10:50, 30:34] = 20
    Image.fromarray(arr).save(img_dir / "a.png")
    Image.fromarray(arr).save(img_dir / "a_dup.png")
    (img_dir / "broken.jpg").write_bytes(b"not-a-valid-jpeg")

    rep = validate_dataset_directory(tmp_path / "raw")
    assert rep["valid_image_count"] == 2
    assert rep["corrupted_image_count"] == 1
    assert rep["exact_duplicate_groups"] == 1


def test_cvat_to_coco_and_yolo_and_grouped_split(tmp_path):
    cvat_xml = tmp_path / "annotations.xml"
    cvat_xml.write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<annotations>
  <image id="0" name="blade_01.jpg" width="640" height="480">
    <box label="crack" xtl="10" ytl="20" xbr="110" ybr="220" />
    <polygon label="delamination" points="200,100;260,100;260,160;200,160" />
    <box label="unknown_class" xtl="1" ytl="1" xbr="10" ybr="10" />
  </image>
</annotations>""",
        encoding="utf-8",
    )
    parsed = parse_cvat_xml(cvat_xml)
    assert len(parsed["images"]) == 1
    assert len(parsed["images"][0]["annotations"]) == 2
    assert parsed["unmapped_labels"]["unknown_class"] == 1

    coco = export_to_coco_json(parsed["images"], tmp_path / "coco.json")
    assert len(coco["annotations"]) == 2
    n_yolo = export_to_yolo_labels(parsed["images"], tmp_path / "yolo_labels")
    assert n_yolo == 1
    assert (tmp_path / "yolo_labels" / "blade_01.txt").is_file()

    # Leakage-free grouped split check
    records = [
        {"file_name": f"t{g}_f{f}.jpg", "group_id": f"turbine_{g}", "source_type": "real_drone_inspection", "annotations": []}
        for g in range(6)
        for f in range(3)
    ]
    records.append({"file_name": "syn_1.jpg", "group_id": "syn_grp", "source_type": "supplementary_synthetic", "annotations": []})
    split = grouped_leakage_free_split(records, seed=42, exclude_synthetic_from_test=True)
    test_groups = {r["group_id"] for r in split["splits"]["test"]}
    val_groups = {r["group_id"] for r in split["splits"]["val"]}
    train_groups = {r["group_id"] for r in split["splits"]["train"]}
    assert "syn_grp" in train_groups
    assert "syn_grp" not in test_groups
    assert len(train_groups & val_groups) == 0
    assert len(train_groups & test_groups) == 0
    assert len(val_groups & test_groups) == 0


def test_voc_coco_parsers_and_high_res_tiling(tmp_path):
    voc_xml = tmp_path / "sample.xml"
    voc_xml.write_text(
        """<annotation>
  <filename>drone_5k.jpg</filename>
  <size><width>1600</width><height>1200</height></size>
  <object><name>crack</name><bndbox><xmin>100</xmin><ymin>100</ymin><xmax>220</xmax><ymax>260</ymax></bndbox></object>
</annotation>""",
        encoding="utf-8",
    )
    voc_parsed = parse_voc_xml(voc_xml)
    assert len(voc_parsed["images"][0]["annotations"]) == 1

    coco_path = tmp_path / "coco_sample.json"
    export_to_coco_json(voc_parsed["images"], coco_path)
    coco_back = parse_coco_json(coco_path)
    assert len(coco_back["images"][0]["annotations"]) == 1

    hi_img = tmp_path / "drone_5k.jpg"
    Image.fromarray(np.full((1200, 1600, 3), 130, dtype=np.uint8)).save(hi_img)
    rec = {
        "file_name": "drone_5k.jpg",
        "image_path": str(hi_img),
        "width": 1600,
        "height": 1200,
        "group_id": "nordtank_01",
        "source_type": "real_drone_inspection",
        "annotations": voc_parsed["images"][0]["annotations"],
    }
    tiles = tile_high_res_records([rec], tiles_output_dir=tmp_path / "tiles", tile_size=640, overlap=0.15)
    assert len(tiles) >= 1
    assert all(t["group_id"] == "nordtank_01" for t in tiles)
    assert any(len(t["annotations"]) == 1 for t in tiles)
