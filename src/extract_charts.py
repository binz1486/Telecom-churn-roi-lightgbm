"""Extract the seven proposal charts embedded in the PowerPoint deck."""

from pathlib import Path, PurePosixPath
import posixpath
from xml.etree import ElementTree
from zipfile import ZipFile

REPO_ROOT = Path(__file__).resolve().parents[1]
PRESENTATION = REPO_ROOT / "presentation" / "Binyameen_GCI_Final_Proposal.pptx"
FIGURES_DIR = REPO_ROOT / "reports" / "figures"

SLIDE_TO_FILENAME = {
    5: "eda_1_revenue_at_risk.png",
    6: "eda_2_usage_drop_churn.png",
    7: "eda_3_equipment_age_churn.png",
    9: "model_1_roc_comparison.png",
    10: "model_2_confusion_matrix.png",
    11: "model_3_feature_importance.png",
    12: "proposal_roi_comparison.png",
}

DRAWING_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PACKAGE_REL_NS = "http://schemas.openxmlformats.org/package/2006/relationships"


def image_target(archive: ZipFile, slide_number: int) -> str:
    slide_path = f"ppt/slides/slide{slide_number}.xml"
    rels_path = f"ppt/slides/_rels/slide{slide_number}.xml.rels"
    slide = ElementTree.fromstring(archive.read(slide_path))
    relationships = ElementTree.fromstring(archive.read(rels_path))
    targets = {
        rel.attrib["Id"]: rel.attrib["Target"]
        for rel in relationships.findall(f"{{{PACKAGE_REL_NS}}}Relationship")
    }
    image_ids = [
        picture.attrib[f"{{{REL_NS}}}embed"]
        for picture in slide.iter(f"{{{DRAWING_NS}}}blip")
        if f"{{{REL_NS}}}embed" in picture.attrib
    ]
    if len(image_ids) != 1:
        raise ValueError(
            f"Slide {slide_number}: expected exactly one embedded picture, "
            f"found {len(image_ids)}"
        )
    target = targets.get(image_ids[0])
    if target is None:
        raise ValueError(f"Slide {slide_number}: picture relationship is missing")

    member = posixpath.normpath(
        posixpath.join(PurePosixPath(slide_path).parent.as_posix(), target)
    )
    if member.startswith("../") or not member.startswith("ppt/"):
        raise ValueError(f"Slide {slide_number}: invalid image target {target!r}")
    return member


def main() -> None:
    if not PRESENTATION.is_file():
        raise FileNotFoundError(f"Presentation not found: {PRESENTATION}")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    with ZipFile(PRESENTATION) as archive:
        for slide_number, filename in SLIDE_TO_FILENAME.items():
            member = image_target(archive, slide_number)
            image = archive.read(member)
            output_path = FIGURES_DIR / filename
            output_path.write_bytes(image)
            print(f"Saved {output_path.relative_to(REPO_ROOT)} ({len(image):,} bytes)")


if __name__ == "__main__":
    main()
