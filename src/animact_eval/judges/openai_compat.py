from __future__ import annotations

import json
import os
import urllib.request
from typing import Optional

from ..schema import ClipRecord
from .base import Judge, collect_media, encode_image_data_url, extract_frames


class OpenAICompatibleJudge(Judge):
    """Works with OpenAI, DashScope (Qwen-VL), Moonshot/Kimi, vLLM, and other OpenAI-compatible vision endpoints."""

    def __init__(
        self,
        model: str = "gpt-4o",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.0,
        timeout: int = 300,
    ):
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("DASHSCOPE_API_KEY")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        if not self.api_key:
            raise ValueError("Set OPENAI_API_KEY (or pass --api_key_env) to use the OpenAI-compatible judge")
        self.temperature = temperature
        self.timeout = timeout
        self.name = f"openai:{model}"

    def judge_clip(self, clip: ClipRecord, prompt: str, max_frames: int = 16) -> str:
        media = collect_media(clip)
        frames = media["frames"]
        if not frames and media["video_path"]:
            frames = extract_frames(media["video_path"], max_frames=max_frames)

        content = [{"type": "text", "text": prompt}]
        for ref in media["reference_images"]:
            content.append({"type": "image_url", "image_url": {"url": encode_image_data_url(ref)}})
        if frames:
            content.append({"type": "text", "text": f"Below are {len(frames)} uniformly sampled frames from the generated clip, in chronological order:"})
            for f in frames:
                content.append({"type": "image_url", "image_url": {"url": encode_image_data_url(f)}})

        payload = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [{"role": "user", "content": content}],
        }
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            method="POST",
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            data=json.dumps(payload).encode("utf-8"),
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return body["choices"][0]["message"]["content"]
