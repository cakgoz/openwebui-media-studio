import base64
import importlib.util
import json
import pathlib
import re
import shutil
import subprocess

import httpx
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("media_studio_tool", ROOT / "media_studio_tool.py")
ms = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ms)


# --------------------------------------------------------------------- helpers


class Recorder:
    def __init__(self):
        self.events = []

    async def __call__(self, event):
        self.events.append(event)

    @property
    def statuses(self):
        return [e["data"]["description"] for e in self.events if e["type"] == "status"]


def make_tool(handler, **valves):
    tool = ms.Tools()
    tool._transport = httpx.MockTransport(handler)
    tool.valves.poll_seconds = 0
    tool.valves.timeout_seconds = 5
    for k, v in valves.items():
        setattr(tool.valves, k, v)
    return tool


def html_of(result):
    assert isinstance(result, tuple), f"expected (HTMLResponse, context), got {result!r}"
    resp, ctx = result
    return resp.body.decode(), ctx


def data_uris(page):
    return re.findall(r'src="data:([^;]+);base64,([^"]+)"', page)


class FakeComfy:
    """Minimal ComfyUI stand-in: /prompt, /history, /view, /upload/image."""

    def __init__(self, files, history_delay=1, status=None, prompt_error=None, blobs=None):
        self.files = files
        self.history_delay = history_delay
        self.status = status or {"status_str": "success", "completed": True, "messages": []}
        self.prompt_error = prompt_error
        self.blobs = blobs or {}
        self.queued = []
        self.uploads = []
        self.history_calls = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/prompt":
            if self.prompt_error:
                return httpx.Response(400, json=self.prompt_error)
            self.queued.append(json.loads(request.content)["prompt"])
            return httpx.Response(200, json={"prompt_id": "p1", "number": 0, "node_errors": {}})
        if path == "/history/p1":
            self.history_calls += 1
            if self.history_calls <= self.history_delay:
                return httpx.Response(200, json={})
            return httpx.Response(200, json={"p1": {"outputs": self.files, "status": self.status}})
        if path == "/view":
            name = request.url.params["filename"]
            return httpx.Response(200, content=self.blobs.get(name, b"FAKE-" + name.encode()))
        if path == "/upload/image":
            self.uploads.append(request.content)
            return httpx.Response(200, json={"name": "uploaded.png", "subfolder": "", "type": "input"})
        return httpx.Response(404)


# ------------------------------------------------------------- pure functions


def test_fill_placeholders_typed_and_embedded():
    wf = {"a": {"inputs": {"seed": "{{seed}}", "text": "a {{prompt}} b", "x": "{{ unknown }}", "n": 3}}}
    out = ms.fill_placeholders(wf, {"seed": 42, "prompt": "cat"})
    assert out["a"]["inputs"]["seed"] == 42
    assert out["a"]["inputs"]["text"] == "a cat b"
    assert out["a"]["inputs"]["x"] == "{{ unknown }}"
    assert out["a"]["inputs"]["n"] == 3
    assert wf["a"]["inputs"]["seed"] == "{{seed}}", "input must not be mutated"


def test_find_placeholders():
    assert ms.find_placeholders(ms.WAN22_TI2V_5B_WORKFLOW) == {
        "prompt",
        "negative_prompt",
        "width",
        "height",
        "frames",
        "seed",
        "fps",
    }
    assert ms.find_placeholders(ms.ACE_STEP_V1_WORKFLOW) == {"tags", "lyrics", "seconds", "seed"}


def test_load_workflow_default_is_copy():
    wf = ms.load_workflow("", ms.ACE_STEP_V1_WORKFLOW)
    wf["1"]["inputs"]["ckpt_name"] = "changed"
    assert ms.ACE_STEP_V1_WORKFLOW["1"]["inputs"]["ckpt_name"] != "changed"


def test_load_workflow_json_and_file(tmp_path):
    text = json.dumps({"1": {"class_type": "X", "inputs": {}}})
    assert ms.load_workflow(text, {})["1"]["class_type"] == "X"
    p = tmp_path / "wf.json"
    p.write_text(text)
    assert ms.load_workflow(str(p), {})["1"]["class_type"] == "X"


@pytest.mark.parametrize(
    "bad, msg",
    [
        ('{"nodes": [], "links": []}', "API format"),
        ("{not json", "not valid JSON"),
        ('{"1": {"inputs": {}}}', "class_type"),
        ("/no/such/file.json", "not found"),
    ],
)
def test_load_workflow_rejects(bad, msg):
    with pytest.raises(ms.MediaStudioError, match=msg):
        ms.load_workflow(bad, {})


def test_frames_for():
    assert ms.frames_for(5, 24) == 121
    assert ms.frames_for(5, 24, 8) == 121
    assert ms.frames_for(0, 24) % 4 == 1
    assert (ms.frames_for(3.3, 16) - 1) % 4 == 0


def test_collect_outputs_prefers_final_and_reads_any_key():
    entry = {
        "outputs": {
            "9": {"images": [{"filename": "preview.png", "subfolder": "", "type": "temp"}]},
            "11": {"images": [{"filename": "clip.mp4", "subfolder": "v", "type": "output"}], "animated": [True]},
            "12": {"gifs": [{"filename": "vhs.mp4", "subfolder": "", "type": "output"}]},
            "13": {"audio": [{"filename": "song.flac", "subfolder": "a", "type": "output"}]},
        }
    }
    names = [f["filename"] for f in ms.collect_outputs(entry)]
    assert names == ["clip.mp4", "vhs.mp4", "song.flac"]


def test_collect_outputs_falls_back_to_temp():
    entry = {"outputs": {"1": {"images": [{"filename": "only.png", "type": "temp"}]}}}
    assert [f["filename"] for f in ms.collect_outputs(entry)] == ["only.png"]


def test_media_kind_and_mime():
    assert ms.media_kind("a.MP4") == "video"
    assert ms.media_kind("a.flac") == "audio"
    assert ms.media_kind("a.webp") == "image"
    assert ms.media_kind("a.txt") == "file"
    assert ms.guess_mime("x.mp3") == "audio/mpeg"
    assert ms.guess_mime("x.webm") == "video/webm"


def test_comfy_error_message():
    payload = {
        "error": {"type": "prompt_outputs_failed_validation", "message": "Prompt outputs failed validation"},
        "node_errors": {
            "1": {
                "class_type": "UNETLoader",
                "errors": [{"message": "Value not in list", "details": "unet_name: 'x' not in []"}],
            }
        },
    }
    msg = ms.comfy_error_message(payload)
    assert "failed validation" in msg and "UNETLoader" in msg and "not in list" in msg


def test_render_media_html_escapes():
    page = ms.render_media_html(
        [
            {
                "kind": "audio",
                "src": "data:audio/mpeg;base64,AAA",
                "name": '<x>"',
                "caption": "<script>alert(1)</script>",
            }
        ],
        title="<b>t</b>",
    )
    assert "<script>alert(1)</script>" not in page
    assert "&lt;b&gt;t&lt;/b&gt;" in page
    assert "<audio controls" in page and "iframe:height" in page


def test_shipped_workflow_files_match_builtins():
    for name, wf in [
        ("wan22_ti2v_5b_api.json", ms.WAN22_TI2V_5B_WORKFLOW),
        ("ace_step_v1_api.json", ms.ACE_STEP_V1_WORKFLOW),
    ]:
        assert json.loads((ROOT / "workflows" / name).read_text()) == wf


@pytest.mark.parametrize("wf", [ms.WAN22_TI2V_5B_WORKFLOW, ms.ACE_STEP_V1_WORKFLOW])
def test_builtin_workflow_links_are_valid(wf):
    for node_id, node in wf.items():
        assert "class_type" in node
        for value in node["inputs"].values():
            if isinstance(value, list):
                assert value[0] in wf, f"node {node_id} links to missing node {value[0]}"


def test_find_attached_image_path(tmp_path):
    img = tmp_path / "pic.png"
    img.write_bytes(b"\x89PNG")
    files = [{"type": "file", "file": {"path": str(img), "filename": "pic.png", "meta": {"content_type": "image/png"}}}]
    assert ms.find_attached_image_path(files) == str(img)
    assert ms.find_attached_image_path([{"file": {"path": "/nope.png"}}]) is None
    assert ms.find_attached_image_path(None) is None


# ------------------------------------------------------------------- speech


async def test_generate_speech_sends_request_and_embeds_audio():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, content=b"ID3audio", headers={"content-type": "audio/mpeg"})

    tool = make_tool(handler, tts_extra_json='{"exaggeration": 0.5, "cfg_weight": 0.3}', tts_api_key="k")
    rec = Recorder()
    page, ctx = html_of(await tool.generate_speech("Merhaba dünya", __event_emitter__=rec))
    assert seen["url"] == "http://localhost:4123/v1/audio/speech"
    assert seen["auth"] == "Bearer k"
    assert seen["body"] == {
        "model": "tts-1",
        "input": "Merhaba dünya",
        "voice": "alloy",
        "response_format": "mp3",
        "exaggeration": 0.5,
        "cfg_weight": 0.3,
    }
    ((mime, b64),) = data_uris(page)
    assert mime == "audio/mpeg" and base64.b64decode(b64) == b"ID3audio"
    assert ctx["status"] == "success" and ctx["voice"] == "alloy"
    assert rec.events[-1]["data"]["done"] is True


async def test_generate_speech_user_voice_and_explicit_voice():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, content=b"x", headers={"content-type": "audio/wav"})

    tool = make_tool(handler)
    user = {"valves": tool.UserValves(voice="narrator")}
    await tool.generate_speech("a", __user__=user)
    await tool.generate_speech("a", voice="other", __user__=user)
    assert [b["voice"] for b in bodies] == ["narrator", "other"]


async def test_generate_speech_rejects_non_audio_and_long_text():
    tool = make_tool(lambda r: httpx.Response(200, json={"detail": "oops"}))
    out = json.loads(await tool.generate_speech("hi"))
    assert out["status"] == "error" and "did not return audio" in out["message"]
    tool.valves.tts_max_chars = 3
    out = json.loads(await tool.generate_speech("too long"))
    assert "limit" in out["message"]


async def test_generate_speech_connection_error_is_friendly():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    out = json.loads(await make_tool(handler).generate_speech("hi"))
    assert out["status"] == "error" and "Valves" in out["message"]


# -------------------------------------------------------------------- music


async def test_generate_music_fills_workflow_and_returns_audio():
    comfy = FakeComfy(
        {"10": {"audio": [{"filename": "music_00001_.flac", "subfolder": "media-studio", "type": "output"}]}},
        history_delay=2,
    )
    tool = make_tool(comfy)
    rec = Recorder()
    page, ctx = html_of(await tool.generate_music("lo-fi, piano", lyrics="", seconds=500, __event_emitter__=rec))
    wf = comfy.queued[0]
    assert wf["2"]["inputs"]["tags"] == "lo-fi, piano"
    assert wf["2"]["inputs"]["lyrics"] == "[instrumental]"
    assert wf["4"]["inputs"]["seconds"] == 240.0, "clamped to music_max_seconds"
    assert isinstance(wf["8"]["inputs"]["seed"], int)
    ((mime, _),) = data_uris(page)
    assert mime == "audio/flac"
    assert any("Generating music" in s for s in rec.statuses)
    assert ctx["files"] == ["music_00001_.flac"]


async def test_custom_music_workflow_from_valve():
    custom = {
        "1": {"class_type": "MySong", "inputs": {"style": "{{tags}} / {{seconds}}s"}},
        "2": {"class_type": "SaveAudio", "inputs": {"audio": ["1", 0]}},
    }
    comfy = FakeComfy({"2": {"audio": [{"filename": "s.mp3", "type": "output"}]}})
    tool = make_tool(comfy, music_workflow=json.dumps(custom))
    html_of(await tool.generate_music("rock", seconds=12))
    assert comfy.queued[0]["1"]["inputs"]["style"] == "rock / 12.0s"


# -------------------------------------------------------------------- video


async def test_generate_video_builtin_workflow():
    comfy = FakeComfy(
        {
            "11": {
                "images": [{"filename": "video_00001_.mp4", "subfolder": "media-studio", "type": "output"}],
                "animated": [True],
            }
        }
    )
    tool = make_tool(comfy, video_width=832, video_height=480)
    page, ctx = html_of(await tool.generate_video("a red fox running in snow", seconds=3))
    wf = comfy.queued[0]
    assert wf["5"]["inputs"]["text"] == "a red fox running in snow"
    assert wf["7"]["inputs"]["width"] == 832 and wf["7"]["inputs"]["height"] == 480
    assert wf["7"]["inputs"]["length"] == ms.frames_for(3, 24)
    assert wf["10"]["inputs"]["fps"] == 24
    assert "<video controls" in page
    assert ctx["kind"] == "video"


async def test_generate_video_reports_validation_error():
    comfy = FakeComfy(
        {},
        prompt_error={
            "error": {"message": "Prompt outputs failed validation"},
            "node_errors": {"1": {"class_type": "UNETLoader", "errors": [{"message": "Value not in list"}]}},
        },
    )
    out = json.loads(await make_tool(comfy).generate_video("x"))
    assert out["status"] == "error" and "UNETLoader" in out["message"]


async def test_generate_video_reports_execution_error():
    status = {
        "status_str": "error",
        "completed": False,
        "messages": [["execution_error", {"node_type": "KSampler", "exception_message": "CUDA out of memory"}]],
    }
    out = json.loads(await make_tool(FakeComfy({}, status=status)).generate_video("x"))
    assert "KSampler" in out["message"] and "out of memory" in out["message"]


async def test_generate_video_timeout():
    comfy = FakeComfy({}, history_delay=10**9)
    tool = make_tool(comfy)
    tool.valves.timeout_seconds = 0
    out = json.loads(await tool.generate_video("x"))
    assert "did not finish" in out["message"]


async def test_large_result_is_linked_or_reported():
    files = {"11": {"images": [{"filename": "big.mp4", "subfolder": "v", "type": "output"}]}}
    big = b"0" * 2048
    comfy = FakeComfy(files, blobs={"big.mp4": big})
    tool = make_tool(comfy, max_embed_mb=0.001, comfyui_public_url="https://comfy.example.test")
    page, ctx = html_of(await tool.generate_video("x"))
    assert 'src="https://comfy.example.test/view?filename=big.mp4&amp;subfolder=v&amp;type=output"' in page
    assert ctx["linked"] == ["big.mp4"]

    tool = make_tool(FakeComfy(files, blobs={"big.mp4": big}), max_embed_mb=0.001)
    out = json.loads(await tool.generate_video("x"))
    assert "too large" in out["note"]


async def test_image_to_video_builtin_wiring(tmp_path):
    img = tmp_path / "start.png"
    img.write_bytes(b"\x89PNGdata")
    comfy = FakeComfy({"11": {"images": [{"filename": "v.mp4", "type": "output"}]}})
    tool = make_tool(comfy)
    files = [{"file": {"path": str(img), "meta": {"content_type": "image/png"}}}]
    html_of(await tool.generate_video("animate it", use_attached_image=True, __files__=files))
    wf = comfy.queued[0]
    assert wf["media_studio_image"] == {
        "class_type": "LoadImage",
        "inputs": {"image": "uploaded.png"},
        "_meta": {"title": "Load Image"},
    }
    assert wf["7"]["inputs"]["start_image"] == ["media_studio_image", 0]
    assert b"PNGdata" in comfy.uploads[0]


async def test_image_to_video_custom_placeholder(tmp_path):
    img = tmp_path / "s.jpg"
    img.write_bytes(b"jpg")
    custom = {
        "1": {"class_type": "LoadImage", "inputs": {"image": "{{image}}"}},
        "2": {"class_type": "SaveVideo", "inputs": {"video": ["1", 0]}},
    }
    comfy = FakeComfy({"2": {"images": [{"filename": "v.mp4", "type": "output"}]}})
    tool = make_tool(comfy, video_workflow=json.dumps(custom))
    html_of(
        await tool.generate_video(
            "x", use_attached_image=True, __files__=[{"file": {"path": str(img), "filename": "s.jpg"}}]
        )
    )
    assert comfy.queued[0]["1"]["inputs"]["image"] == "uploaded.png"


async def test_image_to_video_without_image():
    out = json.loads(await make_tool(FakeComfy({})).generate_video("x", use_attached_image=True, __files__=[]))
    assert "No attached image" in out["message"]


# ---------------------------------------------------------- narrated video


def _ffmpeg(*args):
    subprocess.run(["ffmpeg", "-y", "-v", "error", *args], check=True)


def _duration(path):
    out = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            path,
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return float(out)


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="ffmpeg not installed")
async def test_generate_narrated_video_uses_longer_track(tmp_path):
    video = tmp_path / "v.mp4"
    audio = tmp_path / "a.mp3"
    _ffmpeg("-f", "lavfi", "-i", "testsrc=size=160x120:rate=8", "-t", "1", "-pix_fmt", "yuv420p", str(video))
    _ffmpeg("-f", "lavfi", "-i", "sine=frequency=440", "-t", "2.5", str(audio))

    comfy = FakeComfy(
        {"11": {"images": [{"filename": "v.mp4", "type": "output"}]}}, blobs={"v.mp4": video.read_bytes()}
    )
    mp3 = audio.read_bytes()

    def handler(request):
        if request.url.path.endswith("/audio/speech"):
            return httpx.Response(200, content=mp3, headers={"content-type": "audio/mpeg"})
        return comfy(request)

    tool = make_tool(handler)
    page, ctx = html_of(await tool.generate_narrated_video("x", "Merhaba"))
    ((mime, b64),) = data_uris(page)
    assert mime == "video/mp4"
    out = tmp_path / "out.mp4"
    out.write_bytes(base64.b64decode(b64))
    assert 2.3 < _duration(str(out)) < 2.9
    streams = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(out)],
        capture_output=True,
        text=True,
    ).stdout.split()
    assert sorted(streams) == ["audio", "video"]


async def test_narrated_video_needs_ffmpeg():
    tool = make_tool(lambda r: httpx.Response(500), ffmpeg_path="definitely-not-ffmpeg")
    out = json.loads(await tool.generate_narrated_video("x", "y"))
    assert "ffmpeg" in out["message"]


def test_tool_methods_are_async_and_documented():
    import inspect

    for name in ("generate_speech", "generate_video", "generate_music", "generate_narrated_video"):
        fn = getattr(ms.Tools, name)
        assert inspect.iscoroutinefunction(fn)
        doc = inspect.getdoc(fn)
        params = [p for p in inspect.signature(fn).parameters if p != "self" and not p.startswith("__")]
        for p in params:
            assert f":param {p}:" in doc, f"{name} lacks :param {p}:"
