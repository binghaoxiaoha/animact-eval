from __future__ import annotations

import base64
import json
import os
import urllib.parse
import urllib.request
from typing import Optional

from ..schema import ClipRecord
from .base import Judge, collect_media, extract_frames


class GeminiJudge(Judge):
    """Google Gemini generateContent REST judge (accepts native video or sampled frames)."""

    def __init__(
        self,
        model: str = "gemini-2.5-pro",
        api_key: Optional[str] = None,
        temperature: float = 0.0,
        timeout: int = 600,
        max_inline_video_mb: float = 18.0,
    ):
        self.model = model
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError("Set GEMINI_API_KEY or GOOGLE_API_KEY to use the Gemini judge")
        self.temperature = temperature
        self.timeout = timeout
        self.max_inline_video_bytes = int(max_inline_video_mb * 1024 * 1024)
        self.name = f"gemini:{model}"

    def judge_clip(self, clip: ClipRecord, prompt: str, max_frames: int = 16) -> str:
        media = collect_media(clip)
        parts = [{"text": prompt}]
        for ref in media["reference_images"]:
            parts.append({"inline_data": {"mime_type": "image/png", "data": base64.b64encode(ref.read_bytes()).decode()}})

        vp = media["video_path"]
        if vp and vp.exists() and vp.stat().st_size <= self.max_inline_video_bytes:
            parts.append({"inline_data": {"mime_type": "video/mp4", "data": base64.b64encode(vp.read_bytes()).decode()}})
        else:
            frames = media["frames"] or (extract_frames(vp, max_frames=max_frames) if vp else [])
            for f in frames:
                parts.append({"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(f.read_bytes()).decode()}})

        payload = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"temperature": self.temperature, "responseMimeType": "application/json"},
        }
        model_quoted = urllib.parse.quote(self.model, safe="")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_quoted}:generateContent"
        req = urllib.request.Request(
            url,
            method="POST",
            headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
            data=json.dumps(payload).encode("utf-8"),
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        candidates = body.get("candidates") or []
        if not candidates:
            raise RuntimeError(f"Gemini returned no candidates: {body}")
        return "".join(p.get("text", "") for p in candidates[0]["content"]["parts"])
