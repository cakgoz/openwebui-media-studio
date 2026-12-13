# Media Studio for Open WebUI

Generate **speech, video and music** right from an Open WebUI chat, using servers you run yourself.

- **Speech**: any OpenAI-compatible TTS server (`/v1/audio/speech`), e.g. [Chatterbox TTS API](https://github.com/travisvn/chatterbox-tts-api), Kokoro-FastAPI, openedai-speech.
- **Video**: any [ComfyUI](https://github.com/comfyanonymous/ComfyUI) workflow. Ships with Wan 2.2 TI2V 5B; bring your own for LTX, Wan 14B, HunyuanVideo, ...
- **Music**: any ComfyUI workflow. Ships with ACE-Step v1 3.5B.
- **Narrated video**: generates a clip, speaks a voice-over and muxes them with ffmpeg.

It is a single Python file you paste into Open WebUI. No cloud services, no API keys required, nothing leaves your network unless you point it somewhere else.

> Türkçe özet: [README.tr.md](README.tr.md)

## How it works

```
 chat model ──tool call──▶ Media Studio ──▶ TTS server   (/v1/audio/speech)
 (native function calling)        └──────▶ ComfyUI      (/prompt → /history → /view)
                                  ◀── audio / video player embedded in the chat
```

The model decides when to call a tool. Media Studio fills the placeholders in a ComfyUI workflow, queues it, shows progress in the chat status line, downloads the result and embeds a player in the conversation.

## Tools exposed to the model

| Function | What it does |
|---|---|
| `generate_speech(text, voice)` | Reads text aloud. |
| `generate_video(prompt, seconds, negative_prompt, use_attached_image)` | Text-to-video, or image-to-video from an image attached to the chat. |
| `generate_music(tags, lyrics, seconds)` | Song or instrumental from style tags and optional lyrics. |
| `generate_narrated_video(prompt, narration, seconds, voice)` | Video plus voice-over in one step (needs ffmpeg on the Open WebUI server). |

## Install

1. In Open WebUI open **Workspace → Tools → +** and paste the contents of [`media_studio_tool.py`](media_studio_tool.py). Save.
2. Click the gear icon of the tool and set the **Valves** (at least `comfyui_url` and `tts_url`).
3. Enable the tool for a model (**Workspace → Models → edit → Tools**). Use a model that is good at function calling and set **Function Calling** to *Native* in the model's advanced parameters.
4. Ask: *"Make a 5 second video of a paper boat sailing down a rainy street"*.

Requirements on the Open WebUI side: a recent version that renders Rich UI embeds returned by tools (`HTMLResponse`). Nothing else to install. The tool uses `httpx`, `pydantic` and `fastapi`, which Open WebUI already ships. `generate_narrated_video` also needs `ffmpeg` and `ffprobe` on the server. The tool does not work in Open WebUI's *Tool Sandbox* mode, because that mode blocks `httpx`.

## Valves

| Valve | Default | Notes |
|---|---|---|
| `comfyui_url` | `http://localhost:8188` | ComfyUI as seen from the Open WebUI server. In Docker use `http://host.docker.internal:8188`. |
| `comfyui_token` | empty | Bearer token if ComfyUI is behind an auth proxy. |
| `comfyui_public_url` | empty | ComfyUI address reachable from users' browsers; results larger than `max_embed_mb` are linked through it. |
| `video_workflow` | empty | API-format workflow JSON, or a path to a JSON file on the server. Empty = built-in Wan 2.2 TI2V 5B. |
| `video_image_node` | empty | `node_id.input` that receives the uploaded image for a custom image-to-video workflow (alternative to `{{image}}`). |
| `music_workflow` | empty | Same for music. Empty = built-in ACE-Step v1. |
| `video_width` / `video_height` / `video_fps` | 1280 / 704 / 24 | Lower them (e.g. 832×480) for faster clips. |
| `video_frame_step` | 4 | Frame count is `step·k + 1`: 4 for Wan, 8 for LTX. |
| `video_default_seconds` / `video_max_seconds` | 5 / 10 | |
| `negative_prompt` | generic | Default negative prompt. |
| `music_default_seconds` / `music_max_seconds` | 30 / 240 | |
| `tts_url` | `http://localhost:4123/v1` | Base URL; `/audio/speech` is appended. |
| `tts_api_key`, `tts_model`, `tts_voice`, `tts_format` | empty, `tts-1`, `alloy`, `mp3` | Voice names depend on your TTS server. |
| `tts_extra_json` | empty | Extra fields for every request, e.g. `{"exaggeration": 0.5, "cfg_weight": 0.5}` for Chatterbox. |
| `tts_max_chars` | 3000 | Longer texts are refused. |
| `timeout_seconds` / `poll_seconds` | 1800 / 2 | How long to wait for ComfyUI and how often to check. |
| `max_embed_mb` | 20 | Bigger files are linked instead of embedded. |
| `ffmpeg_path` | `ffmpeg` | Used by `generate_narrated_video`. |

Each user can also set their own preferred `voice` in the tool's user settings.

## Using your own ComfyUI workflow

1. Build and test the workflow in ComfyUI.
2. Export it with **Workflow → Export (API)**. The regular "Save" format is not accepted.
3. Replace the values the model should control with placeholders:

| Placeholder | Filled with |
|---|---|
| `{{prompt}}` | video prompt (for music: the tags) |
| `{{negative_prompt}}` | negative prompt |
| `{{seed}}` | random seed (integer) |
| `{{width}}`, `{{height}}`, `{{fps}}` | from the Valves (integers) |
| `{{frames}}` | `step·k + 1` frames for the requested length (integer) |
| `{{seconds}}` | requested length (float) |
| `{{tags}}`, `{{lyrics}}` | music style tags and lyrics |
| `{{image}}` | file name of the image the user attached (uploaded to ComfyUI's input folder) |

A value that is *only* a placeholder (`"{{seed}}"`) is replaced by a typed number; a placeholder inside text (`"a photo of {{prompt}}"`) is replaced as text.

4. Paste the JSON into `video_workflow` / `music_workflow`, or save it on the server and put the path there.

The workflow must end with a node that saves files (`SaveVideo`, `SaveAudio`, `SaveImage`, VideoHelperSuite's `VHS_VideoCombine`, ...). Media Studio picks up every saved audio, video or image file.

**LTX**: export the LTX video workflow from ComfyUI's template browser in API format, put the placeholders into its prompt, seed, size and length fields, and set `video_frame_step` to 8.

## Built-in workflows and models

The built-in workflows follow ComfyUI's official templates. Download the models into your ComfyUI `models` folder:

| Workflow | Files |
|---|---|
| Wan 2.2 TI2V 5B ([`workflows/wan22_ti2v_5b_api.json`](workflows/wan22_ti2v_5b_api.json)) | `diffusion_models/wan2.2_ti2v_5B_fp16.safetensors`, `text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors`, `vae/wan2.2_vae.safetensors` |
| ACE-Step v1 3.5B ([`workflows/ace_step_v1_api.json`](workflows/ace_step_v1_api.json)) | `checkpoints/ace_step_v1_3.5b.safetensors` |

If your file names differ, export your own workflow (see above) or edit the JSON. Sampler settings are the template defaults; tune them for your hardware.

Check the license of every model you use. This project only contains glue code.

## Docker example

[`docker-compose.example.yml`](docker-compose.example.yml) runs Open WebUI and lets it reach ComfyUI and a TTS server on the host via `host.docker.internal`. ComfyUI and the TTS server are left out on purpose: their GPU setup differs per machine, so run them as their own projects describe.

## Security notes

- Only admins can change Valves. A workflow path in a Valve is read from the Open WebUI server's disk.
- The tool talks only to the URLs in the Valves. Keep ComfyUI and the TTS server on a private network; ComfyUI has no authentication of its own.
- Results are embedded as data URIs inside Open WebUI's sandboxed iframe. With `comfyui_public_url` set, large files are linked to ComfyUI's `/view` endpoint, so that address must be reachable (and protected) for your users.
- `tts_max_chars` and the `*_max_seconds` Valves stop a model from queueing huge jobs by mistake.

## Development

```bash
python -m venv .venv && . .venv/bin/activate
pip install httpx pydantic fastapi pytest pytest-asyncio
python -m pytest -q
```

The tests use fake ComfyUI and TTS servers (`httpx.MockTransport`); the narrated-video test also runs ffmpeg if it is installed.

## License

[MIT](LICENSE)
