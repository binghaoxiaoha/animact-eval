from __future__ import annotations

import base64
import mimetypes
import shutil
import subprocess
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional

from ..schema import ClipRecord


def encode_image_data_url(path: str | Path) -> str:
    p = Path(path)
    mime = mimetypes.guess_type(p.name)[0] or "image/png"
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def extract_frames(video_path: str | Path, max_frames: int = 16) -> List[Path]:
    """Extract uniformly sampled JPEG frames using ffmpeg (no Python deps required)."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "ffmpeg is required to sample video frames for chat-completions judges. "
            "Install ffmpeg, pass --frames_dir with pre-extracted frames, or use the Gemini judge which accepts video directly."
        )
    video_path = Path(video_path)
    tmp_dir = Path(tempfile.mkdtemp(prefix="animact_frames_"))
    vf = f"fps={max_frames}/10,scale='min(768,iw)':-2"
    subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(video_path),
         "-vf", vf, "-frames:v", str(max_frames), str(tmp_dir / "frame_%03d.jpg")],
        check=True,
    )
    frames = sorted(tmp_dir.glob("frame_*.jpg"))
    if not frames:
        raise RuntimeError(f"ffmpeg extracted 0 frames from {video_path}")
    return frames


def collect_media(clip: ClipRecord, asset_root: Optional[Path] = None, max_frames: int = 16) -> dict:
    """Returns reference image paths plus either the video path or sampled frame paths."""
    root = asset_root or Path(".")
    refs: List[Path] = []
    for entity in (*clip.story.cast, *clip.story.props):
        if entity.reference_image:
            p = Path(entity.reference_image)
            if not p.is_absolute() and not p.exists():
                p = root / p
            if p.exists():
                refs.append(p)

    media: dict = {"reference_images": refs, "video_path": None, "frames": []}
    if clip.frames_dir:
        media["frames"] = sorted(Path(clip.frames_dir).glob("*.jpg")) + sorted(Path(clip.frames_dir).glob("*.png"))
    elif clip.video_path:
        vp = Path(clip.video_path)
        if not vp.is_absolute() and not vp.exists():
            vp = root / vp
        media["video_path"] = vp
    return media


class Judge(ABC):
    name: str = "judge"

    @abstractmethod
    def judge_clip(self, clip: ClipRecord, prompt: str, max_frames: int = 16) -> str:
        """Returns the raw JSON text response from the judge."""
