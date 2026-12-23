#!/usr/bin/env python
"""Audio playback, microphone recording, and DeepSeek ASR for the arm client."""

import io
import json
import os
from pathlib import Path
import threading
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import uuid
import wave

AUDIO_DIR = Path(__file__).resolve().parent / "res" / "audio"
AUDIO_FILES = {
    "unit_ready": "vox_unit_ready.mp3",
    "new_product_options": "vox_new_product_options.mp3",
    "on_hold": "vox_on_hold.mp3",
    "product_received": "vox_products_received.mp3",
    "mission_accomplished": "vox_mission_accomplished.mp3",
}
RECORD_SECONDS = 1.8
RECORD_RATE = 16000
RECORD_CHANNELS = 1
RECORD_WIDTH = 2
ASR_TIMEOUT = 15.0


class VoiceError(RuntimeError):
    """Raised when audio playback, recording, or ASR fails."""


class AsrClient:
    """Calls the DeepSeek ASR endpoint with one complete WAV file."""

    def __init__(self, url, api_key, timeout=ASR_TIMEOUT):
        self.url = url.strip()
        self.api_key = api_key.strip()
        self.timeout = timeout
        if not self.url or not self.api_key:
            raise ValueError("ASR_URL 和 ASR_API_KEY 不能为空")

    def transcribe(self, wav_bytes):
        if not wav_bytes:
            raise VoiceError("录音数据为空")
        boundary = "----arm-asr-" + uuid.uuid4().hex
        body = (
            f"--{boundary}\r\n"
            'Content-Disposition: form-data; name="file"; filename="command.wav"\r\n'
            "Content-Type: audio/wav\r\n\r\n"
        ).encode("ascii")
        body += wav_bytes
        body += f"\r\n--{boundary}--\r\n".encode("ascii")
        request = Request(
            self.url,
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": f"multipart/form-data; boundary={boundary}",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                if response.status != 200:
                    raise VoiceError(f"ASR 返回 HTTP {response.status}")
                payload = json.load(response)
        except HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:200]
            except Exception:
                pass
            suffix = f": {detail}" if detail else ""
            raise VoiceError(f"ASR 请求失败: HTTP {exc.code}{suffix}") from exc
        except URLError as exc:
            raise VoiceError(f"ASR 网络请求失败: {exc.reason}") from exc
        except (TimeoutError, OSError) as exc:
            raise VoiceError(f"ASR 网络请求失败: {exc}") from exc
        except ValueError as exc:
            raise VoiceError(f"ASR 响应不是有效 JSON: {exc}") from exc
        if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
            raise VoiceError("ASR 响应缺少 text 字段")
        return payload["text"].strip()


def record_wav(duration=RECORD_SECONDS, device_index=None, cancel_event=None):
    """Records 16 kHz mono 16-bit PCM audio and returns WAV bytes."""
    try:
        import pyaudio
    except ImportError as exc:
        raise VoiceError("录音需要 pyaudio，请先安装 pyaudio 和 PortAudio") from exc

    audio = None
    stream = None
    frames = []
    try:
        audio = pyaudio.PyAudio()
        options = {
            "rate": RECORD_RATE,
            "format": audio.get_format_from_width(RECORD_WIDTH),
            "channels": RECORD_CHANNELS,
            "input": True,
            "frames_per_buffer": 1024,
        }
        if device_index is not None:
            options["input_device_index"] = device_index
        stream = audio.open(**options)
        remaining = int(RECORD_RATE * duration)
        while remaining > 0:
            if cancel_event is not None and cancel_event.is_set():
                return None
            chunk = min(1024, remaining)
            frames.append(stream.read(chunk, exception_on_overflow=False))
            remaining -= chunk
    except Exception as exc:
        raise VoiceError(f"麦克风录音失败: {exc}") from exc
    finally:
        if stream is not None:
            try:
                stream.stop_stream()
            except Exception:
                pass
            try:
                stream.close()
            except Exception:
                pass
        if audio is not None:
            try:
                audio.terminate()
            except Exception:
                pass

    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(RECORD_CHANNELS)
        wav.setsampwidth(RECORD_WIDTH)
        wav.setframerate(RECORD_RATE)
        wav.writeframes(b"".join(frames))
    return buffer.getvalue()


class AudioPlayer:
    """Plays the bundled mp3 prompts through pygame.mixer."""

    def __init__(self, audio_dir=AUDIO_DIR):
        self.audio_dir = Path(audio_dir)
        self.playing = False
        self._pygame = None

    def _mixer(self):
        try:
            import pygame
        except ImportError as exc:
            raise VoiceError("播放音频需要 pygame，请先安装 pygame") from exc
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init()
        except Exception as exc:
            raise VoiceError(f"音频输出初始化失败: {exc}") from exc
        self._pygame = pygame
        return pygame

    def play(self, name):
        filename = AUDIO_FILES.get(name)
        if filename is None:
            raise VoiceError(f"未知音频名称: {name}")
        path = self.audio_dir / filename
        if not path.exists():
            raise VoiceError(f"找不到音频文件: {path}")
        pygame = self._mixer()
        try:
            pygame.mixer.music.load(str(path))
            pygame.mixer.music.play()
        except Exception as exc:
            raise VoiceError(f"播放音频失败 {filename}: {exc}") from exc
        self.playing = True

    def is_busy(self):
        if not self.playing:
            return False
        pygame = self._pygame
        if pygame is None or not pygame.mixer.get_init():
            self.playing = False
            return False
        try:
            if not pygame.mixer.music.get_busy():
                self.playing = False
        except Exception:
            self.playing = False
        return self.playing

    def stop(self):
        self.playing = False
        pygame = self._pygame
        if pygame is None or not pygame.mixer.get_init():
            return
        try:
            pygame.mixer.music.stop()
        except Exception:
            pass

    def close(self):
        self.stop()
        pygame = self._pygame
        if pygame is not None and pygame.mixer.get_init():
            try:
                pygame.mixer.quit()
            except Exception:
                pass


class VoiceService:
    """Combines prompt playback with background recording and ASR."""

    def __init__(self, asr, player=None, record_duration=RECORD_SECONDS, device_index=1):
        self.asr = asr
        self.player = player or AudioPlayer()
        self.record_duration = record_duration
        self.device_index = device_index
        self.lock = threading.Lock()
        self.result = None
        self.generation = 0
        self.cancel_event = None

    @classmethod
    def from_env(cls):
        url = os.environ.get("ASR_URL", "").strip()
        key = os.environ.get("ASR_API_KEY", "").strip()
        missing = [
            name
            for name, value in (("ASR_URL", url), ("ASR_API_KEY", key))
            if not value
        ]
        if missing:
            raise ValueError(
                "缺少语音识别配置: "
                + ", ".join(missing)
                + "；请在 works/.env 中设置"
            )
        raw_device = os.environ.get("AUDIO_INPUT_DEVICE", "1").strip()
        try:
            device_index = int(raw_device) if raw_device else None
        except ValueError as exc:
            raise ValueError(f"AUDIO_INPUT_DEVICE 必须是整数: {raw_device}") from exc
        return cls(AsrClient(url, key), device_index=device_index)

    def play(self, name):
        self.player.play(name)

    def is_playing(self):
        return self.player.is_busy()

    def start_listening(self, duration=None):
        duration = self.record_duration if duration is None else duration
        with self.lock:
            self.generation += 1
            generation = self.generation
            if self.cancel_event is not None:
                self.cancel_event.set()
            cancel_event = threading.Event()
            self.cancel_event = cancel_event
            self.result = None
        thread = threading.Thread(
            target=self._listen,
            args=(generation, duration, cancel_event),
            daemon=True,
        )
        thread.start()

    def _listen(self, generation, duration, cancel_event):
        try:
            wav = record_wav(duration, self.device_index, cancel_event)
            if wav is None or cancel_event.is_set():
                return
            text = self.asr.transcribe(wav)
            result = {"text": text, "error": None}
        except Exception as exc:
            if cancel_event.is_set():
                return
            result = {"text": "", "error": str(exc)}
        with self.lock:
            if generation == self.generation and not cancel_event.is_set():
                self.result = result

    def take_result(self):
        with self.lock:
            result = self.result
            self.result = None
            return result

    def cancel(self):
        with self.lock:
            self.generation += 1
            if self.cancel_event is not None:
                self.cancel_event.set()
                self.cancel_event = None
            self.result = None
        self.player.stop()

    def close(self):
        self.cancel()
        self.player.close()
