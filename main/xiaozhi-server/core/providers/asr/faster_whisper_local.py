import asyncio
import os
import time
from typing import List, Optional, Tuple

import numpy as np
from faster_whisper import WhisperModel

from config.logger import setup_logging
from core.providers.asr.base import ASRProviderBase
from core.providers.asr.dto.dto import InterfaceType


TAG = __name__
logger = setup_logging()


class ASRProvider(ASRProviderBase):
    """Local multilingual Whisper ASR, fed directly with the device's 16 kHz PCM."""

    def __init__(self, config: dict, delete_audio_file: bool = True):
        super().__init__()
        self.interface_type = InterfaceType.LOCAL
        self.output_dir = config.get("output_dir", "tmp/")
        self.delete_audio_file = delete_audio_file
        self.language = config.get("language", "es")
        self.initial_prompt = config.get("initial_prompt", "")
        self.beam_size = int(config.get("beam_size", 5))
        os.makedirs(self.output_dir, exist_ok=True)

        model_name = config.get("model_name", "small")
        device = config.get("device", "cpu")
        compute_type = config.get(
            "compute_type", "float16" if device == "cuda" else "int8"
        )
        download_root = config.get("model_dir", "models/faster-whisper")
        logger.bind(tag=TAG).info(
            f"Cargando Faster Whisper {model_name} en {device} ({compute_type})"
        )
        self.model = WhisperModel(
            model_name,
            device=device,
            compute_type=compute_type,
            download_root=download_root,
        )

    def _transcribe(self, pcm_bytes: bytes) -> str:
        audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        segments, info = self.model.transcribe(
            audio,
            language=self.language,
            beam_size=self.beam_size,
            vad_filter=False,
            condition_on_previous_text=False,
            initial_prompt=self.initial_prompt or None,
        )
        text = " ".join(segment.text.strip() for segment in segments).strip()
        logger.bind(tag=TAG).debug(
            f"Whisper detectó {info.language} ({info.language_probability:.2f})"
        )
        return text

    async def speech_to_text(
        self,
        opus_data: List[bytes],
        session_id: str,
        artifacts=None,
    ) -> Tuple[Optional[str], Optional[str]]:
        if artifacts is None or not artifacts.pcm_bytes:
            return "", None

        started = time.monotonic()
        try:
            text = await asyncio.to_thread(self._transcribe, artifacts.pcm_bytes)
            logger.bind(tag=TAG).info(
                f"Whisper local: {time.monotonic() - started:.2f}s | {text}"
            )
            return text, artifacts.file_path
        except Exception as exc:
            logger.bind(tag=TAG).error(f"Faster Whisper falló: {exc}")
            return "", None
