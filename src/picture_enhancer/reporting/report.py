"""Markdown report and gallery generator.

``ReportGenerator`` reads ``*_analysis.json`` files from an output directory
produced by the pipeline and renders a Markdown analysis report or a gallery
overview with thumbnails.

No legacy code is re-used here — this is a clean implementation that targets
the ``*_analysis.json`` naming convention produced by ``make_save_json_step``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from PIL import Image

from ..config.defaults import (
    DEFAULT_THUMBNAIL_QUALITY,
    DEFAULT_THUMBNAIL_SIZE,
    DEFAULT_THUMBNAILS_DIR,
)

logger = logging.getLogger(__name__)

_IMAGE_GLOB_EXTS = ("jpg", "jpeg", "png", "gif", "bmp", "tiff", "webp", "heic")


def _find_image(directory: Path, stem: str) -> Path | None:
    """Return the first image file matching *stem* in *directory*."""
    for ext in _IMAGE_GLOB_EXTS:
        for candidate in directory.glob(f"{stem}*.{ext}"):
            if "_thumb" not in candidate.stem:
                return candidate
    return None


class ReportGenerator:
    """Generate Markdown analysis reports and gallery reports from a pipeline output directory.

    Args:
        thumbnail_size:    Width of generated thumbnails in pixels.
        thumbnails_subdir: Name of the sub-directory used for thumbnails.
        thumbnail_quality: JPEG quality for saved thumbnails.
    """

    def __init__(
        self,
        thumbnail_size: int = DEFAULT_THUMBNAIL_SIZE,
        thumbnails_subdir: str = DEFAULT_THUMBNAILS_DIR,
        thumbnail_quality: int = DEFAULT_THUMBNAIL_QUALITY,
    ) -> None:
        self.thumbnail_size = thumbnail_size
        self.thumbnails_subdir = thumbnails_subdir
        self.thumbnail_quality = thumbnail_quality

    # ── Public API ────────────────────────────────────────────────────────────

    def generate_report(
        self,
        output_dir: Path,
        report_path: Path | None = None,
    ) -> str:
        """Generate a detailed Markdown analysis report.

        Scans *output_dir* for ``*_analysis.json`` files produced by the pipeline
        and renders one section per image with metadata, location, enhancement,
        and slide-profile information.

        Args:
            output_dir:  Directory containing ``*_analysis.json`` files.
            report_path: Optional file path to save the report.  Returns the
                         Markdown string when ``None``.

        Returns:
            Markdown text of the report.
        """
        entries = self._collect_entries(output_dir)
        markdown = self._build_report(entries, output_dir)
        if report_path is not None:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(markdown, encoding="utf-8")
            logger.info("Report saved to %s", report_path)
        return markdown

    def generate_gallery(
        self,
        output_dir: Path,
        report_path: Path | None = None,
    ) -> str:
        """Generate a compact Markdown gallery table with thumbnails.

        Args:
            output_dir:  Directory containing pipeline output files.
            report_path: Optional file path to save the gallery.

        Returns:
            Markdown text of the gallery report.
        """
        entries = self._collect_entries(output_dir)
        markdown = self._build_gallery(entries, output_dir, report_path)
        if report_path is not None:
            report_path.parent.mkdir(parents=True, exist_ok=True)
            report_path.write_text(markdown, encoding="utf-8")
            logger.info("Gallery saved to %s", report_path)
        return markdown

    # ── Entry collection ──────────────────────────────────────────────────────

    def _collect_entries(self, output_dir: Path) -> list[dict[str, Any]]:
        """Collect all analysis entries from *output_dir*."""
        entries: list[dict[str, Any]] = []
        for json_file in sorted(output_dir.glob("*_analysis.json")):
            stem = json_file.stem.removesuffix("_analysis")
            try:
                analysis = json.loads(json_file.read_text(encoding="utf-8"))
            except Exception:
                logger.warning("Could not parse %s", json_file)
                continue

            entries.append({
                "name": stem,
                "analysis": analysis,
                "original": _find_image(output_dir, stem),
                "enhanced": next(output_dir.glob(f"{stem}_enhanced.*"), None),
                "restored": sorted(output_dir.glob(f"{stem}_restored*.jpg")),
                "dir": output_dir,
            })
        return entries

    # ── Markdown report ───────────────────────────────────────────────────────

    def _build_report(
        self,
        entries: list[dict[str, Any]],
        output_dir: Path,
    ) -> str:
        lines: list[str] = [
            "# Picture Analysis Report",
            "",
            f"**Images processed:** {len(entries)}",
            "",
        ]

        # Optional folder description
        desc_file = output_dir / "description.txt"
        if desc_file.exists():
            text = desc_file.read_text(encoding="utf-8").strip()
            if text:
                lines += ["## Folder Description", "", f"> {text}", ""]

        for entry in entries:
            lines += self._render_entry(entry)

        return "\n".join(lines)

    def _render_entry(self, entry: dict[str, Any]) -> list[str]:
        name = entry["name"]
        a = entry["analysis"]
        lines: list[str] = [f"## {name}", ""]

        if a.get("title"):
            lines.append(f"**Title:** {a['title']}")
        if a.get("description"):
            lines += ["", a["description"], ""]

        # Location
        loc = a.get("location") or {}
        if loc.get("location_name"):
            coords = loc.get("coordinates") or {}
            coord_str = ""
            if coords.get("latitude") and coords.get("longitude"):
                coord_str = (
                    f" ({coords['latitude']:.4f}°, {coords['longitude']:.4f}°)"
                )
            lines.append(f"**Location:** {loc['location_name']}{coord_str}")

        # Keywords
        kw = a.get("keywords") or []
        if kw:
            lines.append(f"**Keywords:** {', '.join(kw)}")

        # Scene / mood
        for label, key in [("Scene", "scene_type"), ("Mood", "mood")]:
            if a.get(key):
                lines.append(f"**{label}:** {a[key]}")

        # Enhancement
        recs = a.get("enhancement_recommendations") or []
        if recs:
            rec_texts = [
                (r.get("raw_text") or f"{r.get('action')} {r.get('direction')}")
                for r in recs
                if isinstance(r, dict)
            ]
            lines += ["", "**Enhancement recommendations:**"] + [
                f"- {t}" for t in rec_texts
            ]

        # Slide profile
        sp = a.get("slide_profile") or {}
        if sp.get("profile_name"):
            lines.append(
                f"**Slide profile:** {sp['profile_name']} "
                f"(confidence {sp.get('confidence', 0)}%)"
            )

        lines.append("")
        lines.append("---")
        lines.append("")
        return lines

    # ── Gallery report ────────────────────────────────────────────────────────

    def _build_gallery(
        self,
        entries: list[dict[str, Any]],
        output_dir: Path,
        report_path: Path | None,
    ) -> str:
        # Relative path from report to output_dir (for image src attributes)
        if report_path is not None:
            try:
                import os
                rel = Path(os.path.relpath(output_dir, report_path.parent)).as_posix()
                if rel == ".":
                    rel = ""
            except ValueError:
                rel = output_dir.as_posix()
        else:
            rel = output_dir.as_posix()

        thumb_rel = f"{rel}/{self.thumbnails_subdir}" if rel else self.thumbnails_subdir

        lines: list[str] = [
            "# Picture Gallery",
            "",
            f"**Total images:** {len(entries)}",
            "",
            "| # | Name | Original | Enhanced | Restored |",
            "|---|------|----------|----------|----------|",
        ]

        for idx, entry in enumerate(entries, 1):
            original = self._thumb_cell(entry["original"], entry["dir"], thumb_rel)
            enhanced = self._thumb_cell(entry["enhanced"], entry["dir"], thumb_rel)

            restored_cells: list[str] = []
            for rp in entry["restored"][:2]:
                restored_cells.append(self._thumb_cell(rp, entry["dir"], thumb_rel))
            restored = "<br>".join(restored_cells) if restored_cells else ""

            lines.append(
                f"| {idx} | {entry['name']} | {original} | {enhanced} | {restored} |"
            )

        lines.append("")
        return "\n".join(lines)

    def _thumb_cell(
        self,
        image_path: Path | None,
        output_dir: Path,
        thumb_rel: str,
    ) -> str:
        if image_path is None or not image_path.exists():
            return ""
        thumb = self._make_thumbnail(image_path, output_dir)
        if thumb is None:
            return ""
        thumb_name = thumb.name
        src = f"{thumb_rel}/{thumb_name}" if thumb_rel else thumb_name
        return f'<img src="{src}" width="{self.thumbnail_size}" />'

    # ── Thumbnail creation ────────────────────────────────────────────────────

    def _make_thumbnail(self, image_path: Path, output_dir: Path) -> Path | None:
        """Create a thumbnail for *image_path* in *output_dir/thumbnails/*.

        Returns the thumbnail path, or ``None`` on failure.
        """
        if "_thumb" in image_path.stem:
            return image_path

        thumbs_dir = output_dir / self.thumbnails_subdir
        thumbs_dir.mkdir(parents=True, exist_ok=True)
        thumb_path = thumbs_dir / f"{image_path.stem}_thumb.jpg"

        if thumb_path.exists():
            return thumb_path

        try:
            with Image.open(image_path) as img:
                # Maintain aspect ratio
                ratio = self.thumbnail_size / img.width
                new_h = max(1, int(img.height * ratio))
                img = img.resize((self.thumbnail_size, new_h), Image.Resampling.LANCZOS)
                if img.mode in ("RGBA", "LA", "P"):
                    background = Image.new("RGB", img.size, (255, 255, 255))
                    if img.mode == "P":
                        img = img.convert("RGBA")
                    background.paste(img, mask=img.split()[-1] if "A" in img.mode else None)
                    img = background
                img.save(str(thumb_path), "JPEG", quality=self.thumbnail_quality)
            return thumb_path
        except Exception:
            logger.warning("Could not create thumbnail for %s", image_path, exc_info=True)
            return None
