"""
title: Media Studio
author: cakgoz
author_url: https://github.com/cakgoz
git_url: https://github.com/cakgoz/openwebui-media-studio
description: Generate speech, video and music from chat. Speech goes to any OpenAI-compatible TTS server (Chatterbox, Kokoro, ...); video and music run as ComfyUI workflows (Wan 2.2, ACE-Step, LTX or your own).
version: 0.1.0
license: MIT
"""

# Media Studio for Open WebUI
#
# A single-file Open WebUI Tool. Paste this file into
# Workspace -> Tools -> "+" and configure the Valves.
#
# Everything talks to services YOU run. Nothing is sent to a third party
# unless you point the URLs at one. Defaults assume everything runs on
# localhost.

import asyncio
import base64
import copy
import html
import json
import mimetypes
import os
import random
import re
import shutil
import tempfile
import time
import uuid
from typing import Any, Awaitable, Callable, Optional

import httpx
from pydantic import BaseModel, Field

try:  # Open WebUI always ships FastAPI; the fallback keeps the module importable elsewhere.
    from fastapi.responses import HTMLResponse
except ImportError:  # pragma: no cover
    HTMLResponse = None  # type: ignore[assignment]

EventEmitter = Optional[Callable[[dict], Awaitable[None]]]

# ---------------------------------------------------------------------------
# Built-in ComfyUI workflows (API format) with {{placeholders}}.
#
# They follow the official ComfyUI templates. Model file names are the ones
# the ComfyUI docs use; change them in the Valves (or export your own
# workflow with "Export (API)") if yours differ.
# ---------------------------------------------------------------------------

WAN22_TI2V_5B_WORKFLOW: dict = {
    "1": {
        "class_type": "UNETLoader",
        "inputs": {"unet_name": "wan2.2_ti2v_5B_fp16.safetensors", "weight_dtype": "default"},
        "_meta": {"title": "Load Diffusion Model"},
    },
    "2": {
        "class_type": "CLIPLoader",
        "inputs": {
            "clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors",
            "type": "wan",
            "device": "default",
        },
        "_meta": {"title": "Load CLIP"},
    },
    "3": {
        "class_type": "VAELoader",
        "inputs": {"vae_name": "wan2.2_vae.safetensors"},
        "_meta": {"title": "Load VAE"},
    },
    "4": {
        "class_type": "ModelSamplingSD3",
        "inputs": {"shift": 8.0, "model": ["1", 0]},
        "_meta": {"title": "ModelSamplingSD3"},
    },
    "5": {
        "class_type": "CLIPTextEncode",
        "inputs": {"text": "{{prompt}}", "clip": ["2", 0]},
        "_meta": {"title": "Positive Prompt"},
    },
    "6": {
        "class_type": "CLIPTextEncode",
        "inputs": {"text": "{{negative_prompt}}", "clip": ["2", 0]},
        "_meta": {"title": "Negative Prompt"},
    },
    "7": {
        "class_type": "Wan22ImageToVideoLatent",
        "inputs": {
            "width": "{{width}}",
            "height": "{{height}}",
            "length": "{{frames}}",
            "batch_size": 1,
            "vae": ["3", 0],
        },
        "_meta": {"title": "Wan22ImageToVideoLatent"},
    },
    "8": {
        "class_type": "KSampler",
        "inputs": {
            "seed": "{{seed}}",
            "steps": 20,
            "cfg": 5.0,
            "sampler_name": "uni_pc",
            "scheduler": "simple",
            "denoise": 1.0,
            "model": ["4", 0],
            "positive": ["5", 0],
            "negative": ["6", 0],
            "latent_image": ["7", 0],
        },
        "_meta": {"title": "KSampler"},
    },
    "9": {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["8", 0], "vae": ["3", 0]},
        "_meta": {"title": "VAE Decode"},
    },
    "10": {
        "class_type": "CreateVideo",
        "inputs": {"fps": "{{fps}}", "images": ["9", 0]},
        "_meta": {"title": "Create Video"},
    },
    "11": {
        "class_type": "SaveVideo",
        "inputs": {
            "filename_prefix": "media-studio/video",
            "format": "auto",
            "codec": "auto",
            "video": ["10", 0],
        },
        "_meta": {"title": "Save Video"},
    },
}

# Node that receives an uploaded start image for image-to-video.
# The tool adds a LoadImage node and wires it here when an image is attached.
WAN22_IMAGE_INPUT = {"node": "7", "input": "start_image"}

ACE_STEP_V1_WORKFLOW: dict = {
    "1": {
        "class_type": "CheckpointLoaderSimple",
        "inputs": {"ckpt_name": "ace_step_v1_3.5b.safetensors"},
        "_meta": {"title": "Load Checkpoint"},
    },
    "2": {
        "class_type": "TextEncodeAceStepAudio",
        "inputs": {
            "tags": "{{tags}}",
            "lyrics": "{{lyrics}}",
            "lyrics_strength": 0.99,
            "clip": ["1", 1],
        },
        "_meta": {"title": "TextEncodeAceStepAudio"},
    },
    "3": {
        "class_type": "ConditioningZeroOut",
        "inputs": {"conditioning": ["2", 0]},
        "_meta": {"title": "ConditioningZeroOut"},
    },
    "4": {
        "class_type": "EmptyAceStepLatentAudio",
        "inputs": {"seconds": "{{seconds}}", "batch_size": 1},
        "_meta": {"title": "EmptyAceStepLatentAudio"},
    },
    "5": {
        "class_type": "ModelSamplingSD3",
        "inputs": {"shift": 5.0, "model": ["1", 0]},
        "_meta": {"title": "ModelSamplingSD3"},
    },
    "6": {
        "class_type": "LatentOperationTonemapReinhard",
        "inputs": {"multiplier": 1.0},
        "_meta": {"title": "LatentOperationTonemapReinhard"},
    },
    "7": {
        "class_type": "LatentApplyOperationCFG",
        "inputs": {"model": ["5", 0], "operation": ["6", 0]},
        "_meta": {"title": "LatentApplyOperationCFG"},
    },
    "8": {
        "class_type": "KSampler",
        "inputs": {
            "seed": "{{seed}}",
            "steps": 50,
            "cfg": 5.0,
            "sampler_name": "euler",
            "scheduler": "simple",
            "denoise": 1.0,
            "model": ["7", 0],
            "positive": ["2", 0],
            "negative": ["3", 0],
            "latent_image": ["4", 0],
        },
        "_meta": {"title": "KSampler"},
    },
    "9": {
        "class_type": "VAEDecodeAudio",
        "inputs": {"samples": ["8", 0], "vae": ["1", 2]},
        "_meta": {"title": "VAE Decode Audio"},
    },
    "10": {
        "class_type": "SaveAudio",
        "inputs": {"filename_prefix": "media-studio/music", "audio": ["9", 0]},
        "_meta": {"title": "Save Audio"},
    },
}

# ---------------------------------------------------------------------------
# Helpers (module level so they can be unit tested without Open WebUI)
# ---------------------------------------------------------------------------

_PLACEHOLDER_FULL = re.compile(r"^\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}$")
_PLACEHOLDER_ANY = re.compile(r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}")

VIDEO_EXT = {".mp4", ".webm", ".mov", ".mkv", ".m4v"}
AUDIO_EXT = {".mp3", ".wav", ".flac", ".ogg", ".opus", ".m4a", ".aac"}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".gif"}


class MediaStudioError(Exception):
    """An error with a message that is safe to show to the user and the model."""


def fill_placeholders(obj: Any, values: dict) -> Any:
    """Return a deep copy of ``obj`` with ``{{name}}`` placeholders replaced.

    A string that is *only* a placeholder is replaced by the typed value
    (so ``"{{seed}}"`` becomes an int). A placeholder inside a longer string
    is replaced by ``str(value)``. Unknown placeholders are left untouched.
    """
    if isinstance(obj, dict):
        return {k: fill_placeholders(v, values) for k, v in obj.items()}
    if isinstance(obj, list):
        return [fill_placeholders(v, values) for v in obj]
    if isinstance(obj, str):
        full = _PLACEHOLDER_FULL.match(obj)
        if full and full.group(1) in values:
            return values[full.group(1)]

        def _sub(m: re.Match) -> str:
            key = m.group(1)
            return str(values[key]) if key in values else m.group(0)

        return _PLACEHOLDER_ANY.sub(_sub, obj)
    return obj


def find_placeholders(obj: Any) -> set:
    """Return the set of placeholder names used anywhere in ``obj``."""
    found: set = set()
    if isinstance(obj, dict):
        for v in obj.values():
            found |= find_placeholders(v)
    elif isinstance(obj, list):
        for v in obj:
            found |= find_placeholders(v)
    elif isinstance(obj, str):
        found.update(_PLACEHOLDER_ANY.findall(obj))
    return found


def load_workflow(source: str, default: dict) -> dict:
    """Load a workflow from a valve value.

    ``source`` may be empty (use ``default``), a JSON object string, or a path
    to a JSON file on the Open WebUI server. Only the API format (a dict of
    node id -> {"class_type", "inputs"}) is accepted.
    """
    source = (source or "").strip()
    if not source:
        return copy.deepcopy(default)
    if source.startswith("{"):
        text = source
    else:
        path = os.path.expanduser(source)
        if not os.path.isfile(path):
            raise MediaStudioError(f"Workflow file not found: {source}")
        with open(path, "r", encoding="utf-8") as fh:
            text = fh.read()
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise MediaStudioError(f"Workflow is not valid JSON: {exc}") from exc
    if not isinstance(data, dict) or "nodes" in data:
        raise MediaStudioError(
            "Workflow must be in ComfyUI API format. In ComfyUI use Workflow -> Export (API), not the regular Save."
        )
    for node_id, node in data.items():
        if not isinstance(node, dict) or "class_type" not in node:
            raise MediaStudioError(f"Node {node_id!r} has no class_type; is this an API-format workflow?")
    return data


def frames_for(seconds: float, fps: int, step: int = 4) -> int:
    """Frame count for video models that need ``step*k + 1`` frames (Wan, LTX use 4/8)."""
    seconds = max(seconds, 0.1)
    raw = int(round(seconds * fps))
    k = max(1, round(raw / step))
    return k * step + 1


def collect_outputs(history_entry: dict) -> list:
    """Return file descriptors from a ComfyUI ``/history`` entry.

    Works for core nodes (``images``, ``audio``), VideoHelperSuite (``gifs``)
    and anything else that lists ``{"filename", "subfolder", "type"}`` dicts.
    Final outputs (type ``output``) win over previews (``temp``).
    """
    files = []
    for node_id, node_output in (history_entry.get("outputs") or {}).items():
        if not isinstance(node_output, dict):
            continue
        for key, items in node_output.items():
            if not isinstance(items, list):
                continue
            for item in items:
                if isinstance(item, dict) and item.get("filename"):
                    files.append(
                        {
                            "node": str(node_id),
                            "key": key,
                            "filename": item["filename"],
                            "subfolder": item.get("subfolder", ""),
                            "type": item.get("type", "output"),
                        }
                    )
    finals = [f for f in files if f["type"] == "output"]
    return finals or files


def media_kind(filename: str) -> str:
    ext = os.path.splitext(filename)[1].lower()
    if ext in VIDEO_EXT:
        return "video"
    if ext in AUDIO_EXT:
        return "audio"
    if ext in IMAGE_EXT:
        return "image"
    return "file"


def guess_mime(filename: str, fallback: str = "application/octet-stream") -> str:
    ext = os.path.splitext(filename)[1].lower()
    known = {
        ".mp4": "video/mp4",
        ".m4v": "video/mp4",
        ".webm": "video/webm",
        ".mov": "video/quicktime",
        ".mkv": "video/x-matroska",
        ".mp3": "audio/mpeg",
        ".wav": "audio/wav",
        ".flac": "audio/flac",
        ".ogg": "audio/ogg",
        ".opus": "audio/ogg",
        ".m4a": "audio/mp4",
        ".aac": "audio/aac",
        ".webp": "image/webp",
    }
    return known.get(ext) or mimetypes.guess_type(filename)[0] or fallback


def comfy_error_message(payload: Any) -> str:
    """Turn a ComfyUI /prompt error response into one readable line."""
    if not isinstance(payload, dict):
        return str(payload)[:500]
    parts = []
    err = payload.get("error")
    if isinstance(err, dict):
        parts.append(err.get("message") or err.get("type") or "")
        if err.get("details"):
            parts.append(str(err["details"]))
    elif err:
        parts.append(str(err))
    for node_id, node_err in (payload.get("node_errors") or {}).items():
        cls = node_err.get("class_type", "?") if isinstance(node_err, dict) else "?"
        for e in (node_err.get("errors") or []) if isinstance(node_err, dict) else []:
            parts.append(f"node {node_id} ({cls}): {e.get('message', '')} {e.get('details', '')}".strip())
    text = " | ".join(p for p in parts if p)
    return text[:800] or "unknown ComfyUI error"


def render_media_html(items: list, title: str = "") -> str:
    """Build a small self-contained HTML page that plays/shows the media.

    ``items`` is a list of dicts with ``kind`` (audio/video/image/file),
    ``src`` (data URI or URL), ``name`` and optional ``caption``.
    """
    blocks = []
    for it in items:
        src = html.escape(it["src"], quote=True)
        name = html.escape(it.get("name") or "media", quote=True)
        caption = html.escape(it.get("caption") or "")
        kind = it.get("kind")
        if kind == "video":
            player = f'<video controls playsinline preload="metadata" src="{src}"></video>'
        elif kind == "audio":
            player = f'<audio controls preload="metadata" src="{src}"></audio>'
        elif kind == "image":
            player = f'<img alt="{name}" src="{src}">'
        else:
            player = ""
        cap = f'<div class="cap">{caption}</div>' if caption else ""
        blocks.append(f'<figure>{player}{cap}<a class="dl" href="{src}" download="{name}">Download {name}</a></figure>')
    head = f"<h3>{html.escape(title)}</h3>" if title else ""
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        "<style>"
        ":root{color-scheme:light dark}"
        "body{font-family:system-ui,sans-serif;margin:0;padding:.5rem}"
        "h3{font-size:.95rem;margin:.25rem 0 .5rem}"
        "figure{margin:0 0 .75rem}"
        "video,img{max-width:100%;border-radius:8px;display:block}"
        "audio{width:100%}"
        ".cap{font-size:.85rem;opacity:.8;margin:.3rem 0}"
        ".dl{font-size:.8rem}"
        "</style></head><body>"
        f"{head}{''.join(blocks)}"
        "<script>"
        "const report=()=>parent.postMessage({type:'iframe:height',"
        "height:document.documentElement.scrollHeight},'*');"
        "window.addEventListener('load',report);"
        "document.querySelectorAll('video,audio,img').forEach(e=>{"
        "e.addEventListener('loadedmetadata',report);e.addEventListener('load',report);});"
        "new ResizeObserver(report).observe(document.body);"
        "</script></body></html>"
    )


def find_attached_image_path(files: Any) -> Optional[str]:
    """Best effort: find a local path for the first image attached to the chat.

    Open WebUI's ``__files__`` structure has changed between versions, so a
    few known shapes are tried. Returns ``None`` when nothing usable is found.
    """
    if not isinstance(files, list):
        return None
    for f in files:
        if not isinstance(f, dict):
            continue
        candidates = [f, f.get("file") or {}]
        meta = {}
        for c in candidates:
            if isinstance(c, dict) and isinstance(c.get("meta"), dict):
                meta = c["meta"]
        ctype = (meta.get("content_type") or f.get("type") or "").lower()
        for c in candidates:
            if not isinstance(c, dict):
                continue
            path = c.get("path")
            if path and os.path.isfile(path):
                name = c.get("filename") or meta.get("name") or path
                if ctype.startswith("image") or media_kind(name) == "image" or media_kind(path) == "image":
                    return path
    return None


async def run_process(*args: str, timeout: float = 600) -> tuple:
    """Run a subprocess without blocking the event loop. Returns (code, stdout, stderr)."""
    proc = await asyncio.create_subprocess_exec(*args, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        raise MediaStudioError(f"{os.path.basename(args[0])} timed out") from None
    return proc.returncode, out.decode("utf-8", "replace"), err.decode("utf-8", "replace")


async def media_duration(ffprobe: str, path: str) -> float:
    code, out, err = await run_process(
        ffprobe,
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        path,
        timeout=60,
    )
    if code != 0:
        raise MediaStudioError(f"ffprobe failed: {err.strip()[:300]}")
    try:
        return float(out.strip())
    except ValueError as exc:
        raise MediaStudioError("ffprobe returned no duration") from exc


async def mux_narration(ffmpeg: str, video_path: str, audio_path: str, out_path: str) -> None:
    """Put a narration track on a video.

    The result lasts as long as the longer of the two: a short video freezes
    on its last frame, a short narration is followed by silence.
    """
    ffprobe = os.path.join(os.path.dirname(ffmpeg), "ffprobe") if os.path.dirname(ffmpeg) else "ffprobe"
    if not shutil.which(ffprobe):
        raise MediaStudioError("ffprobe was not found next to ffmpeg")
    total = max(await media_duration(ffprobe, video_path), await media_duration(ffprobe, audio_path))
    code, _, err = await run_process(
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-i",
        video_path,
        "-i",
        audio_path,
        "-filter_complex",
        "[0:v]tpad=stop_mode=clone:stop=-1[v];[1:a]apad[a]",
        "-map",
        "[v]",
        "-map",
        "[a]",
        "-t",
        f"{total:.3f}",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-preset",
        "veryfast",
        "-c:a",
        "aac",
        "-b:a",
        "160k",
        "-movflags",
        "+faststart",
        out_path,
    )
    if code != 0:
        raise MediaStudioError(f"ffmpeg failed: {err.strip()[:300]}")


# ---------------------------------------------------------------------------
# Service clients
# ---------------------------------------------------------------------------


class ComfyClient:
    def __init__(self, base_url: str, client: httpx.AsyncClient, token: str = ""):
        self.base = base_url.rstrip("/")
        self.client = client
        self.headers = {"Authorization": f"Bearer {token}"} if token else {}

    async def upload_image(self, path: str) -> str:
        name = f"media-studio-{uuid.uuid4().hex[:8]}{os.path.splitext(path)[1] or '.png'}"
        with open(path, "rb") as fh:
            data = fh.read()
        r = await self.client.post(
            f"{self.base}/upload/image",
            files={"image": (name, data, guess_mime(name, "image/png"))},
            data={"overwrite": "true"},
            headers=self.headers,
        )
        if r.status_code != 200:
            raise MediaStudioError(f"ComfyUI image upload failed ({r.status_code})")
        body = r.json()
        sub = body.get("subfolder") or ""
        return f"{sub}/{body['name']}" if sub else body["name"]

    async def queue(self, workflow: dict, client_id: str) -> str:
        r = await self.client.post(
            f"{self.base}/prompt",
            json={"prompt": workflow, "client_id": client_id},
            headers=self.headers,
        )
        try:
            body = r.json()
        except ValueError:
            body = r.text
        if r.status_code != 200 or not isinstance(body, dict) or "prompt_id" not in body:
            raise MediaStudioError(f"ComfyUI rejected the workflow: {comfy_error_message(body)}")
        return body["prompt_id"]

    async def wait(
        self,
        prompt_id: str,
        timeout: float,
        interval: float,
        on_tick: Optional[Callable[[float], Awaitable[None]]] = None,
    ) -> dict:
        start = time.monotonic()
        while True:
            r = await self.client.get(f"{self.base}/history/{prompt_id}", headers=self.headers)
            if r.status_code == 200:
                data = r.json() or {}
                entry = data.get(prompt_id)
                if entry:
                    status = entry.get("status") or {}
                    if status.get("status_str") == "error":
                        raise MediaStudioError(f"ComfyUI run failed: {self._status_error(status)}")
                    if status.get("completed", True) and entry.get("outputs") is not None:
                        return entry
            elapsed = time.monotonic() - start
            if elapsed > timeout:
                raise MediaStudioError(f"ComfyUI did not finish within {int(timeout)} s (prompt {prompt_id})")
            if on_tick:
                await on_tick(elapsed)
            await asyncio.sleep(interval)

    @staticmethod
    def _status_error(status: dict) -> str:
        for msg in status.get("messages") or []:
            if isinstance(msg, list) and len(msg) == 2 and msg[0] == "execution_error":
                d = msg[1] or {}
                return f"{d.get('node_type', '?')}: {d.get('exception_message', '').strip()}"[:500]
        return "unknown error"

    async def download(self, f: dict) -> bytes:
        r = await self.client.get(
            f"{self.base}/view",
            params={"filename": f["filename"], "subfolder": f.get("subfolder", ""), "type": f.get("type", "output")},
            headers=self.headers,
        )
        if r.status_code != 200:
            raise MediaStudioError(f"Could not download {f['filename']} from ComfyUI ({r.status_code})")
        return r.content

    def public_url(self, public_base: str, f: dict) -> str:
        from urllib.parse import urlencode

        q = urlencode({"filename": f["filename"], "subfolder": f.get("subfolder", ""), "type": f.get("type", "output")})
        return f"{public_base.rstrip('/')}/view?{q}"


# ---------------------------------------------------------------------------
# The Tool
# ---------------------------------------------------------------------------


class Tools:
    class Valves(BaseModel):
        # --- ComfyUI (video + music) ---
        comfyui_url: str = Field(
            "http://localhost:8188",
            description="ComfyUI address as seen from the Open WebUI server.",
        )
        comfyui_token: str = Field(
            "",
            description="Optional bearer token if ComfyUI sits behind an authenticating proxy.",
        )
        comfyui_public_url: str = Field(
            "",
            description="Optional ComfyUI address reachable from users' browsers. Used to link results that are too big to embed.",
        )
        video_workflow: str = Field(
            "",
            description="Video workflow in ComfyUI API format: paste the JSON or give a file path on the server. Empty = built-in Wan 2.2 TI2V 5B.",
        )
        video_image_node: str = Field(
            "",
            description="For image-to-video with a custom workflow: 'node_id.input' that receives the uploaded image name, e.g. '12.image'. Leave empty for the built-in workflow.",
        )
        music_workflow: str = Field(
            "",
            description="Music workflow in ComfyUI API format: paste the JSON or give a file path. Empty = built-in ACE-Step v1 3.5B.",
        )
        video_width: int = Field(1280, description="Video width in pixels.")
        video_height: int = Field(704, description="Video height in pixels.")
        video_fps: int = Field(24, description="Frames per second.")
        video_frame_step: int = Field(4, description="Frame count is step*k+1 (4 for Wan, 8 for LTX).")
        video_default_seconds: float = Field(5.0, description="Video length when the model does not ask for one.")
        video_max_seconds: float = Field(10.0, description="Upper limit for video length.")
        negative_prompt: str = Field(
            "blurry, low quality, distorted, watermark, text, static, jpeg artifacts",
            description="Default negative prompt for video.",
        )
        music_default_seconds: float = Field(30.0, description="Music length when the model does not ask for one.")
        music_max_seconds: float = Field(240.0, description="Upper limit for music length.")
        # --- TTS (speech) ---
        tts_url: str = Field(
            "http://localhost:4123/v1",
            description="Base URL of an OpenAI-compatible TTS server (Chatterbox TTS API, Kokoro-FastAPI, openedai-speech, ...). /audio/speech is appended.",
        )
        tts_api_key: str = Field("", description="API key for the TTS server, if it needs one.")
        tts_model: str = Field("tts-1", description="Model name sent to the TTS server.")
        tts_voice: str = Field("alloy", description="Default voice name.")
        tts_format: str = Field("mp3", description="Audio format: mp3, wav, opus, flac, aac.")
        tts_extra_json: str = Field(
            "",
            description='Extra JSON fields sent with every TTS request, e.g. {"exaggeration": 0.5, "cfg_weight": 0.5} for Chatterbox.',
        )
        tts_max_chars: int = Field(3000, description="Refuse longer texts (protects the GPU from runaway requests).")
        # --- General ---
        timeout_seconds: int = Field(1800, description="How long to wait for a ComfyUI job.")
        poll_seconds: float = Field(2.0, description="How often to check ComfyUI for results.")
        max_embed_mb: float = Field(
            20.0,
            description="Results larger than this are linked (needs comfyui_public_url) instead of embedded in the chat.",
        )
        ffmpeg_path: str = Field("ffmpeg", description="ffmpeg binary used to add narration to video.")

    class UserValves(BaseModel):
        voice: str = Field("", description="Your preferred TTS voice (overrides the admin default).")

    def __init__(self):
        self.valves = self.Valves()
        # Tests inject an httpx transport here.
        self._transport: Optional[httpx.AsyncBaseTransport] = None

    # ----------------------------------------------------------------- utils

    def _client(self, timeout: float = 120.0) -> httpx.AsyncClient:
        return httpx.AsyncClient(timeout=timeout, transport=self._transport, follow_redirects=False)

    @staticmethod
    async def _status(emitter: EventEmitter, text: str, done: bool = False) -> None:
        if emitter:
            await emitter({"type": "status", "data": {"description": text, "done": done}})

    def _deliver(self, title: str, entries: list, context: dict):
        """entries: list of (name, bytes|None, kind, url|None, caption)."""
        limit = self.valves.max_embed_mb * 1024 * 1024
        items, linked, skipped = [], [], []
        for name, data, kind, url, caption in entries:
            if data is not None and len(data) <= limit:
                src = f"data:{guess_mime(name)};base64,{base64.b64encode(data).decode()}"
            elif url:
                src = url
                linked.append(name)
            else:
                skipped.append(name)
                continue
            items.append({"kind": kind, "src": src, "name": name, "caption": caption})
        if skipped:
            context["note"] = (
                f"{len(skipped)} file(s) were too large to embed and no comfyui_public_url is set: "
                + ", ".join(skipped)
            )
        if linked:
            context["linked"] = linked
        if not items:
            return json.dumps(context)
        page = render_media_html(items, title)
        if HTMLResponse is None:  # pragma: no cover
            return json.dumps(context)
        return HTMLResponse(content=page, headers={"Content-Disposition": "inline"}), context

    async def _tts_bytes(self, client: httpx.AsyncClient, text: str, voice: str) -> tuple:
        v = self.valves
        text = (text or "").strip()
        if not text:
            raise MediaStudioError("No text to speak.")
        if len(text) > v.tts_max_chars:
            raise MediaStudioError(f"Text is {len(text)} characters; the limit is {v.tts_max_chars}.")
        body: dict = {"model": v.tts_model, "input": text, "voice": voice, "response_format": v.tts_format}
        if v.tts_extra_json.strip():
            try:
                extra = json.loads(v.tts_extra_json)
            except json.JSONDecodeError as exc:
                raise MediaStudioError(f"tts_extra_json is not valid JSON: {exc}") from exc
            if not isinstance(extra, dict):
                raise MediaStudioError("tts_extra_json must be a JSON object.")
            body.update(extra)
        headers = {"Authorization": f"Bearer {v.tts_api_key}"} if v.tts_api_key else {}
        url = v.tts_url.rstrip("/") + "/audio/speech"
        r = await client.post(url, json=body, headers=headers)
        if r.status_code != 200:
            raise MediaStudioError(f"TTS server returned {r.status_code}: {r.text[:300]}")
        ctype = r.headers.get("content-type", "")
        if not ctype.startswith("audio/") and not ctype.startswith("application/octet-stream"):
            raise MediaStudioError(f"TTS server did not return audio (content-type {ctype or 'missing'}).")
        ext = {
            "mpeg": "mp3",
            "mp3": "mp3",
            "wav": "wav",
            "x-wav": "wav",
            "ogg": "opus",
            "opus": "opus",
            "flac": "flac",
            "aac": "aac",
        }.get(ctype.split("/")[-1].split(";")[0].strip(), v.tts_format)
        return r.content, ext

    def _voice(self, voice: str, user: Optional[dict]) -> str:
        if voice:
            return voice
        uv = (user or {}).get("valves")
        user_voice = getattr(uv, "voice", "") if uv is not None else ""
        if not user_voice and isinstance(uv, dict):
            user_voice = uv.get("voice", "")
        return user_voice or self.valves.tts_voice

    async def _run_comfy(
        self,
        client: httpx.AsyncClient,
        workflow: dict,
        values: dict,
        emitter: EventEmitter,
        label: str,
    ) -> tuple:
        v = self.valves
        comfy = ComfyClient(v.comfyui_url, client, v.comfyui_token)
        wf = fill_placeholders(workflow, values)
        await self._status(emitter, f"Queuing {label} in ComfyUI...")
        prompt_id = await comfy.queue(wf, client_id=uuid.uuid4().hex)

        async def tick(elapsed: float) -> None:
            await self._status(emitter, f"Generating {label}... {int(elapsed)} s")

        entry = await comfy.wait(prompt_id, timeout=v.timeout_seconds, interval=v.poll_seconds, on_tick=tick)
        outputs = collect_outputs(entry)
        if not outputs:
            raise MediaStudioError("ComfyUI finished but produced no files. Does the workflow end with a Save node?")
        return comfy, outputs

    # ------------------------------------------------------------ tool calls

    async def generate_speech(
        self,
        text: str,
        voice: str = "",
        __user__: Optional[dict] = None,
        __event_emitter__: EventEmitter = None,
    ):
        """
        Turn text into spoken audio and play it in the chat. Use when the user asks to read something aloud, make a voice-over or narrate text.

        :param text: The exact words to speak, in the language they should be spoken in.
        :param voice: Optional voice name. Leave empty to use the configured voice.
        """
        try:
            use_voice = self._voice(voice, __user__)
            await self._status(__event_emitter__, "Generating speech...")
            async with self._client() as client:
                data, ext = await self._tts_bytes(client, text, use_voice)
            await self._status(__event_emitter__, "Speech ready", done=True)
            ctx = {
                "status": "success",
                "kind": "speech",
                "voice": use_voice,
                "characters": len(text.strip()),
                "description": "The audio player is shown to the user. Do not repeat the text unless asked.",
            }
            return self._deliver("", [(f"speech.{ext}", data, "audio", None, "")], ctx)
        except (MediaStudioError, httpx.HTTPError) as exc:
            await self._status(__event_emitter__, "Speech failed", done=True)
            return json.dumps({"status": "error", "message": _err(exc)})

    async def generate_video(
        self,
        prompt: str,
        seconds: float = 0,
        negative_prompt: str = "",
        use_attached_image: bool = False,
        __files__: Optional[list] = None,
        __event_emitter__: EventEmitter = None,
    ):
        """
        Generate a short video clip from a text description, optionally starting from an image the user attached. Use when the user asks for a video, clip or animation.

        :param prompt: Detailed visual description in English: subject, action, setting, camera movement, lighting, style.
        :param seconds: Length of the clip in seconds. Use 0 for the default.
        :param negative_prompt: Things to avoid. Leave empty for the default.
        :param use_attached_image: True to animate the image the user attached to the chat.
        """
        try:
            v = self.valves
            workflow = load_workflow(v.video_workflow, WAN22_TI2V_5B_WORKFLOW)
            secs = seconds if seconds and seconds > 0 else v.video_default_seconds
            secs = min(secs, v.video_max_seconds)
            values = {
                "prompt": prompt.strip(),
                "negative_prompt": (negative_prompt or v.negative_prompt).strip(),
                "seed": random.randint(0, 2**32 - 1),
                "width": int(v.video_width),
                "height": int(v.video_height),
                "fps": int(v.video_fps),
                "frames": frames_for(secs, int(v.video_fps), max(1, int(v.video_frame_step))),
                "seconds": float(secs),
            }
            if not values["prompt"]:
                raise MediaStudioError("The video prompt is empty.")
            async with self._client() as client:
                if use_attached_image:
                    path = find_attached_image_path(__files__)
                    if not path:
                        raise MediaStudioError("No attached image was found in this chat.")
                    await self._status(__event_emitter__, "Uploading image to ComfyUI...")
                    comfy = ComfyClient(v.comfyui_url, client, v.comfyui_token)
                    image_name = await comfy.upload_image(path)
                    values["image"] = image_name
                    workflow = self._wire_image(workflow, image_name)
                comfy, outputs = await self._run_comfy(client, workflow, values, __event_emitter__, "video")
                entries = await self._fetch(comfy, outputs)
            await self._status(__event_emitter__, "Video ready", done=True)
            ctx = {
                "status": "success",
                "kind": "video",
                "seconds": secs,
                "frames": values["frames"],
                "files": [e[0] for e in entries],
                "description": "The video player is shown to the user.",
            }
            return self._deliver("", entries, ctx)
        except (MediaStudioError, httpx.HTTPError) as exc:
            await self._status(__event_emitter__, "Video failed", done=True)
            return json.dumps({"status": "error", "message": _err(exc)})

    async def generate_music(
        self,
        tags: str,
        lyrics: str = "",
        seconds: float = 0,
        __event_emitter__: EventEmitter = None,
    ):
        """
        Compose a piece of music or a song. Use when the user asks for music, a jingle, a soundtrack or a song.

        :param tags: Comma-separated style tags in English, e.g. "lo-fi, chill, piano, 80 bpm".
        :param lyrics: Song lyrics with section markers like [verse] and [chorus]. Use "[instrumental]" or leave empty for no vocals.
        :param seconds: Length in seconds. Use 0 for the default.
        """
        try:
            v = self.valves
            workflow = load_workflow(v.music_workflow, ACE_STEP_V1_WORKFLOW)
            secs = seconds if seconds and seconds > 0 else v.music_default_seconds
            secs = min(secs, v.music_max_seconds)
            if not tags.strip():
                raise MediaStudioError("Music needs at least one style tag.")
            values = {
                "tags": tags.strip(),
                "lyrics": (lyrics or "").strip() or "[instrumental]",
                "seconds": float(secs),
                "seed": random.randint(0, 2**32 - 1),
                "prompt": tags.strip(),
            }
            async with self._client() as client:
                comfy, outputs = await self._run_comfy(client, workflow, values, __event_emitter__, "music")
                entries = await self._fetch(comfy, outputs)
            await self._status(__event_emitter__, "Music ready", done=True)
            ctx = {
                "status": "success",
                "kind": "music",
                "seconds": secs,
                "files": [e[0] for e in entries],
                "description": "The audio player is shown to the user.",
            }
            return self._deliver("", entries, ctx)
        except (MediaStudioError, httpx.HTTPError) as exc:
            await self._status(__event_emitter__, "Music failed", done=True)
            return json.dumps({"status": "error", "message": _err(exc)})

    async def generate_narrated_video(
        self,
        prompt: str,
        narration: str,
        seconds: float = 0,
        voice: str = "",
        __user__: Optional[dict] = None,
        __event_emitter__: EventEmitter = None,
    ):
        """
        Generate a video clip and add a spoken narration track to it. Use when the user wants a video with a voice-over.

        :param prompt: Detailed visual description in English for the video.
        :param narration: The exact words of the voice-over, in the language they should be spoken in.
        :param seconds: Length of the video in seconds. Use 0 for the default. The result is as long as the longer of video and narration.
        :param voice: Optional voice name. Leave empty to use the configured voice.
        """
        v = self.valves
        try:
            if not shutil.which(v.ffmpeg_path):
                raise MediaStudioError("ffmpeg is not installed on the Open WebUI server; narrated video needs it.")
            workflow = load_workflow(v.video_workflow, WAN22_TI2V_5B_WORKFLOW)
            secs = min(seconds if seconds and seconds > 0 else v.video_default_seconds, v.video_max_seconds)
            values = {
                "prompt": prompt.strip(),
                "negative_prompt": v.negative_prompt,
                "seed": random.randint(0, 2**32 - 1),
                "width": int(v.video_width),
                "height": int(v.video_height),
                "fps": int(v.video_fps),
                "frames": frames_for(secs, int(v.video_fps), max(1, int(v.video_frame_step))),
                "seconds": float(secs),
            }
            use_voice = self._voice(voice, __user__)
            async with self._client() as client:
                await self._status(__event_emitter__, "Generating narration...")
                audio, ext = await self._tts_bytes(client, narration, use_voice)
                comfy, outputs = await self._run_comfy(client, workflow, values, __event_emitter__, "video")
                videos = [f for f in outputs if media_kind(f["filename"]) == "video"]
                if not videos:
                    raise MediaStudioError("The video workflow produced no video file (mp4/webm).")
                video = await comfy.download(videos[0])
            await self._status(__event_emitter__, "Adding narration...")
            with tempfile.TemporaryDirectory(prefix="media-studio-") as tmp:
                vpath = os.path.join(tmp, "in" + os.path.splitext(videos[0]["filename"])[1])
                apath = os.path.join(tmp, f"narration.{ext}")
                opath = os.path.join(tmp, "narrated.mp4")
                with open(vpath, "wb") as fh:
                    fh.write(video)
                with open(apath, "wb") as fh:
                    fh.write(audio)
                await mux_narration(shutil.which(v.ffmpeg_path) or v.ffmpeg_path, vpath, apath, opath)
                with open(opath, "rb") as fh:
                    result = fh.read()
            await self._status(__event_emitter__, "Narrated video ready", done=True)
            ctx = {
                "status": "success",
                "kind": "narrated_video",
                "voice": use_voice,
                "description": "The narrated video is shown to the user.",
            }
            return self._deliver("", [("narrated.mp4", result, "video", None, "")], ctx)
        except (MediaStudioError, httpx.HTTPError) as exc:
            await self._status(__event_emitter__, "Narrated video failed", done=True)
            return json.dumps({"status": "error", "message": _err(exc)})

    # --------------------------------------------------------------- private

    def _wire_image(self, workflow: dict, image_name: str) -> dict:
        """Connect an uploaded image to the workflow.

        Custom workflows either use an ``{{image}}`` placeholder (filled with
        the uploaded file name) or name the target with ``video_image_node``.
        The built-in Wan workflow gets a LoadImage node wired to start_image.
        """
        if "image" in find_placeholders(workflow):
            return workflow
        target = self.valves.video_image_node.strip()
        if target:
            node_id, _, input_name = target.partition(".")
            if node_id not in workflow or not input_name:
                raise MediaStudioError(f"video_image_node {target!r} does not match the workflow.")
            workflow[node_id]["inputs"][input_name] = image_name
            return workflow
        if self.valves.video_workflow.strip():
            raise MediaStudioError(
                "This custom workflow has no {{image}} placeholder and video_image_node is empty, "
                "so the attached image cannot be used."
            )
        load_id = "media_studio_image"
        workflow[load_id] = {
            "class_type": "LoadImage",
            "inputs": {"image": image_name},
            "_meta": {"title": "Load Image"},
        }
        node = WAN22_IMAGE_INPUT
        workflow[node["node"]]["inputs"][node["input"]] = [load_id, 0]
        return workflow

    async def _fetch(self, comfy: ComfyClient, outputs: list) -> list:
        limit = self.valves.max_embed_mb * 1024 * 1024
        public = self.valves.comfyui_public_url.strip()
        entries = []
        # Show the main media first: video, then audio, then images.
        order = {"video": 0, "audio": 1, "image": 2, "file": 3}
        for f in sorted(outputs, key=lambda x: order[media_kind(x["filename"])]):
            kind = media_kind(f["filename"])
            if kind == "file":
                continue
            url = comfy.public_url(public, f) if public else None
            data = await comfy.download(f)
            if len(data) > limit and not url:
                data_or_none = None
            else:
                data_or_none = data
            entries.append((f["filename"], data_or_none, kind, url, ""))
        if not entries:
            raise MediaStudioError("ComfyUI produced files, but none were audio, video or images.")
        return entries


def _err(exc: Exception) -> str:
    if isinstance(exc, httpx.ConnectError):
        return f"Could not connect to the service: {exc}. Check the URL in the tool's Valves."
    if isinstance(exc, httpx.TimeoutException):
        return "The service took too long to answer."
    return str(exc)
