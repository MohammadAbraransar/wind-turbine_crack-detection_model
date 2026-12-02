"""Verified catalog of real-world wind turbine blade inspection datasets."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List


@dataclass(frozen=True)
class DatasetSourceSpec:
    """Metadata specification for a traceable real-world dataset source."""

    source_id: str
    name: str
    source_url: str
    download_method: str  # github_archive | mendeley_api | zenodo_api | huggingface | kaggle
    download_ref: str
    author_or_publisher: str
    publication_date: str
    license_info: str
    source_type: str  # real_drone_inspection | real_ground_dslr | annotated_derivative | supplementary_synthetic
    defect_categories: List[str]
    expected_annotations: str
    notes: str

    def to_dict(self) -> Dict:
        return asdict(self)


VERIFIED_DATASET_SOURCES: List[DatasetSourceSpec] = [
    DatasetSourceSpec(
        source_id="iliad_wtb_damage",
        name="ILIAD Wind Turbine Damage Dataset",
        source_url="https://github.com/jperrela/iliad-wind-turbine-damage-dataset",
        download_method="github_archive",
        download_ref="jperrela/iliad-wind-turbine-damage-dataset",
        author_or_publisher="jperrela / ILIAD Project",
        publication_date="2023",
        license_info="Check repository LICENSE before commercial redistribution",
        source_type="real_drone_inspection",
        defect_categories=["crack", "leading_edge_erosion", "delamination", "other_visible_damage"],
        expected_annotations="YOLO / COCO bounding boxes",
        notes="Curated wind turbine blade external damage images with pre-configured splits.",
    ),
    DatasetSourceSpec(
        source_id="dtu_nordtank_annotations",
        name="DTU Nordtank Blade Defect Annotations",
        source_url="https://github.com/imadgohar/DTU-annotations",
        download_method="github_archive",
        download_ref="imadgohar/DTU-annotations",
        author_or_publisher="Imad Gohar (annotations for DTU Nordtank dataset)",
        publication_date="2021",
        license_info="Open research / verify repository LICENSE",
        source_type="annotated_derivative",
        defect_categories=["crack", "leading_edge_erosion", "other_visible_damage"],
        expected_annotations="YOLO / VOC / COCO annotations",
        notes="Bounding-box annotations paired with DTU Nordtank 2017/2018 drone inspection imagery.",
    ),
    DatasetSourceSpec(
        source_id="dtu_nordtank_mendeley",
        name="DTU Drone Inspection Images of Wind Turbine (Nordtank)",
        source_url="https://doi.org/10.17632/hd96prn3nc.2",
        download_method="mendeley_api",
        download_ref="hd96prn3nc:2",
        author_or_publisher="ASM Shihavuddin, Xiao Chen (Technical University of Denmark)",
        publication_date="2018",
        license_info="CC BY 4.0",
        source_type="real_drone_inspection",
        defect_categories=["crack", "leading_edge_erosion", "surface_scratches", "other_visible_damage", "healthy_surface"],
        expected_annotations="High-res raw drone JPEG images (multi-GB)",
        notes="Primary multi-GB real-world high-resolution Nordtank wind turbine blade drone imagery.",
    ),
    DatasetSourceSpec(
        source_id="yolo_wtb_surface_mendeley",
        name="YOLO Annotated Wind Turbine Surface Damage Dataset",
        source_url="https://doi.org/10.17632/t6fwpc735s.1",
        download_method="mendeley_api",
        download_ref="t6fwpc735s:1",
        author_or_publisher="Ashley Foster (derived from DTU drone collection)",
        publication_date="2023",
        license_info="CC BY 4.0",
        source_type="annotated_derivative",
        defect_categories=["other_visible_damage", "surface_scratches", "crack"],
        expected_annotations="YOLO bounding box slices",
        notes="Pre-sliced patches derived from DTU drone inspection images with YOLO labels.",
    ),
    DatasetSourceSpec(
        source_id="dtu_risoe_blade_video_2024",
        name="2024 DTU Risø Wind Turbine Blade Inspection Video Dataset",
        source_url="https://doi.org/10.17632/6nzbdvjn87.1",
        download_method="mendeley_api",
        download_ref="6nzbdvjn87:1",
        author_or_publisher="DTU Wind and Energy Systems (Risø Campus)",
        publication_date="2024",
        license_info="CC BY 4.0",
        source_type="real_drone_inspection",
        defect_categories=["crack", "leading_edge_erosion", "surface_scratches", "healthy_surface"],
        expected_annotations="29 DJI Mavic 2 drone inspection videos + extracted frames & blade masks (~9.47 GB)",
        notes="Real-world drone inspection video & segmentation mask dataset from DTU Vestas V52 turbine.",
    ),
    DatasetSourceSpec(
        source_id="wtb_surfaces_highres_mendeley",
        name="Wind Turbine Blade Surfaces High-Resolution Dataset",
        source_url="https://doi.org/10.17632/jrmm82m4mv.2",
        download_method="mendeley_api",
        download_ref="jrmm82m4mv:2",
        author_or_publisher="Ivan Nikolov, Mikkel Nielsen, Jørgen Garnæs, Claus Madsen (AAU / DTU)",
        publication_date="2020",
        license_info="CC BY 4.0",
        source_type="real_ground_dslr",
        defect_categories=["crack", "leading_edge_erosion", "surface_scratches", "other_visible_damage", "healthy_surface"],
        expected_annotations="High-res Canon 5Ds (8688x5792) blade surface patches & microscopic ground truth (~7.02 GB)",
        notes="Ultra-high-resolution real blade surface & structural roughness/damage imagery.",
    ),
    DatasetSourceSpec(
        source_id="cai_swtb_kaggle",
        name="Small Wind Turbine Blade Dataset (CAI-SWTB)",
        source_url="https://www.kaggle.com/datasets",
        download_method="kaggle",
        download_ref="cai-swtb",
        author_or_publisher="Utah Valley University Machine Learning and Drone Lab",
        publication_date="2023",
        license_info="Verify Kaggle dataset license",
        source_type="real_ground_dslr",
        defect_categories=["crack", "leading_edge_erosion", "other_visible_damage", "healthy_surface"],
        expected_annotations="Folder-level classification labels",
        notes="Requires KAGGLE_USERNAME and KAGGLE_KEY environment variables and exact dataset slug.",
    ),
    DatasetSourceSpec(
        source_id="wtb_surface_defect_github",
        name="Wind Turbine Blade Surface Defect Dataset (Supplementary)",
        source_url="https://github.com/zhaowenhai2023/Wind-turbine-blade-surface-defect-dataset",
        download_method="github_archive",
        download_ref="zhaowenhai2023/Wind-turbine-blade-surface-defect-dataset",
        author_or_publisher="zhaowenhai2023",
        publication_date="2023",
        license_info="Verify repository LICENSE",
        source_type="supplementary_synthetic",
        defect_categories=["crack", "surface_scratches", "other_visible_damage"],
        expected_annotations="Images (partially GAN/PBGM augmented — kept separate from pure real test set)",
        notes="Marked explicitly as supplementary_synthetic; NEVER used inside independent real-world test split.",
    ),
]
