# Open WebUI için Media Studio (Türkçe özet)

Open WebUI sohbetinden, kendi sunucularınızla **ses, video ve müzik** üretir.

- **Ses**: OpenAI uyumlu herhangi bir TTS sunucusu (`/v1/audio/speech`), örneğin Chatterbox TTS API, Kokoro-FastAPI.
- **Video**: herhangi bir ComfyUI iş akışı. Wan 2.2 TI2V 5B hazır gelir; LTX, Wan 14B gibi modeller için kendi iş akışınızı ekleyebilirsiniz.
- **Müzik**: herhangi bir ComfyUI iş akışı. ACE-Step v1 3.5B hazır gelir.
- **Anlatımlı video**: video üretir, seslendirmeyi okutur ve ffmpeg ile birleştirir.

Tek bir Python dosyasıdır; Open WebUI'ye yapıştırılır. Bulut servisi ya da API anahtarı gerekmez.

## Kurulum

1. Open WebUI'de **Çalışma Alanı → Araçlar → +** açın, [`media_studio_tool.py`](media_studio_tool.py) içeriğini yapıştırıp kaydedin.
2. Aracın dişli simgesinden **Valves** ayarlarını yapın (en az `comfyui_url` ve `tts_url`). Open WebUI Docker'daysa `http://host.docker.internal:8188` gibi adresler kullanın.
3. Aracı bir modelde açın ve modelin gelişmiş ayarlarında **İşlev Çağırma** seçeneğini *Native* (Yerel) yapın.
4. Deneyin: *"Yağmurlu bir sokakta süzülen kâğıt gemi videosu yap, 5 saniye"*.

## Kendi iş akışınız

ComfyUI'de **Workflow → Export (API)** ile dışa aktarın, modelin değiştireceği alanlara `{{prompt}}`, `{{seed}}`, `{{width}}`, `{{height}}`, `{{frames}}`, `{{fps}}`, `{{seconds}}`, `{{tags}}`, `{{lyrics}}`, `{{image}}` yazın ve JSON'u `video_workflow` ya da `music_workflow` ayarına yapıştırın (veya sunucudaki dosya yolunu verin). LTX için `video_frame_step` değerini 8 yapın.

Ayrıntılar, tüm ayarlar ve güvenlik notları için İngilizce [README](README.md) dosyasına bakın.

Lisans: [MIT](LICENSE)
