"""S2S Pipeline - integrates encoder, LLM, and decoder.

Provides the main inference interface:
1. encode_audio() - Audio -> discrete tokens + continuous embeddings
2. llm_generate_stream() - Generate response with streaming
3. decode_audio() - Audio tokens -> PCM waveform
"""
import asyncio
import json
import logging
import re
import threading
from collections import deque
from pathlib import Path
from typing import AsyncGenerator, Dict, List, Optional, Tuple
from uuid import uuid4

import numpy as np
import torch

from ..config import (
    settings,
    MAX_NEW_TOKENS,
    TEMPERATURE,
    BATCH_DECODE_MIN_MS,
    OUTPUT_CHUNK_MS,
    OUTPUT_CHUNK_SAMPLES,
    OUTPUT_SAMPLE_RATE,
    AUDIO_ONLY_OUTPUT,
    AUDIO_TOKEN_START,
    AUDIO_TOKEN_END,
)

logger = logging.getLogger(__name__)

# Singleton pipeline instance
_pipeline_instance: Optional["S2SPipeline"] = None

_USER_TRANSCRIPT_PATTERN = re.compile(r"<user_transcript>(.*?)</user_transcript>", re.DOTALL)
_ASSISTANT_TRANSCRIPT_PATTERN = re.compile(r"<assistant_transcript>(.*?)</assistant_transcript>", re.DOTALL)
_AUDIO_DECODER_CALL_PATTERN = re.compile(r"\s*<audio_decoder_call>\s*", re.DOTALL)


class _AudioOnlyLogitsProcessor:
    def __init__(self, allowed_token_ids: List[int]):
        self.allowed_token_ids = sorted(set(allowed_token_ids))
        self._mask = None

    def __call__(self, input_ids: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
        if self._mask is None or self._mask.device != scores.device or self._mask.numel() != scores.shape[-1]:
            mask = torch.zeros(scores.shape[-1], dtype=torch.bool, device=scores.device)
            mask[self.allowed_token_ids] = True
            self._mask = mask
        scores[:, ~self._mask] = -float("inf")
        return scores


class _TokenIdStreamer:
    def __init__(self, loop: asyncio.AbstractEventLoop, queue: asyncio.Queue, stop_signal: object):
        self.loop = loop
        self.queue = queue
        self.stop_signal = stop_signal

    def put(self, value) -> None:
        if isinstance(value, torch.Tensor):
            token_ids = value.flatten().tolist()
        else:
            try:
                token_ids = list(value)
            except TypeError:
                token_ids = [int(value)]
        self.loop.call_soon_threadsafe(self.queue.put_nowait, token_ids)

    def end(self) -> None:
        self.loop.call_soon_threadsafe(self.queue.put_nowait, self.stop_signal)

def _extract_transcripts(text: str) -> Tuple[Optional[str], Optional[str]]:
    if not text:
        return None, None
    user_match = _USER_TRANSCRIPT_PATTERN.search(text)
    assistant_match = _ASSISTANT_TRANSCRIPT_PATTERN.search(text)
    user_text = user_match.group(1).strip() if user_match else None
    assistant_text = assistant_match.group(1).strip() if assistant_match else None
    return user_text, assistant_text


def _strip_transcript_tags(text: str) -> str:
    if not text:
        return text
    result = _USER_TRANSCRIPT_PATTERN.sub(r"\1", text)
    result = _ASSISTANT_TRANSCRIPT_PATTERN.sub(r"\1", result)
    result = _AUDIO_DECODER_CALL_PATTERN.sub("", result)
    return result.strip()


def _log_transcripts(gen_text: str, text_part: Optional[str] = None) -> None:
    user_text, assistant_text = _extract_transcripts(gen_text)
    if user_text or assistant_text:
        logger.info("[Pipeline] Transcripts user=%r assistant=%r", user_text, assistant_text)
        return
    if text_part:
        logger.info("[Pipeline] Transcript text=%r", _strip_transcript_tags(text_part))


class S2SPipeline:
    """
    Speech-to-Speech inference pipeline.

    Wraps:
    - Audio encoder (discrete + continuous)
    - LLM (HyperCLOVAX-SEED-Omni-8B)
    - Audio decoder (BigVGAN)
    """

    def __init__(
        self,
        model_dir: Path,
        model_root: Path,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
    ):
        self.model_dir = model_dir
        self.model_root = model_root
        self.device = device
        self.dtype = dtype

        self.encoder = None
        self.llm = None
        self.decoder = None
        self.tokenizer = None
        self.audio_token_ids: Dict[int, int] = {}
        self.audio_unit_0_id: Optional[int] = None

        self._loaded = False

    def load(self):
        """Load all models (call once at startup)."""
        if self._loaded:
            return

        logger.info("[Pipeline] Loading models...")

        # Import here to avoid slow startup
        from transformers import AutoTokenizer, AutoModelForCausalLM

        from .encoder import (
            AudioEncoder,
            prepare_audio_weights,
            prepare_audio_projector_weights,
            prepare_discrete_weights,
            get_llm_hidden_size,
        )
        from .decoder import AudioDecoder
        from .notebook_models import extract_audio_token_map

        # Prepare weight paths
        cache_root = settings.model_cache
        audio_weights = prepare_audio_weights(cache_root)
        projector_weights = prepare_audio_projector_weights(cache_root)
        discrete_weights = prepare_discrete_weights(cache_root)

        # Audio config paths
        audio_config_path = settings.encoder_audio_config
        audio_processor_path = settings.encoder_audio_processor

        # Determine dtype for encoder
        encoder_dtype = (
            torch.bfloat16
            if torch.cuda.is_available() and getattr(torch.cuda, "is_bf16_supported", lambda: False)()
            else torch.float16
        )

        # Load encoder
        logger.info("[Pipeline] Loading audio encoder...")
        self.encoder = AudioEncoder(
            continuous_audio_config_path=str(audio_config_path),
            continuous_audio_weight_path=str(audio_weights),
            discrete_audio_weight_path=str(discrete_weights),
            audio_processor_path=str(audio_processor_path),
            audio_projector_weight_path=str(projector_weights),
            llm_hidden_size=get_llm_hidden_size(self.model_dir),
            device=self.device,
            dtype=encoder_dtype,
        )

        # Load tokenizer
        logger.info("[Pipeline] Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir), trust_remote_code=True)
        self.audio_token_ids, self.audio_unit_0_id = extract_audio_token_map(self.tokenizer)
        logger.info(f"[Pipeline] Found {len(self.audio_token_ids)} audio tokens")

        # Load LLM
        logger.info("[Pipeline] Loading LLM...")
        self.llm = AutoModelForCausalLM.from_pretrained(
            str(self.model_dir),
            torch_dtype=self.dtype,
            device_map="auto",
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        ).eval()

        # Load decoder
        logger.info("[Pipeline] Loading audio decoder...")
        decoder_dir = self.model_dir / "decoder" / "audio"
        if not decoder_dir.exists():
            decoder_dir = self.model_root / "decoder" / "audio"

        mar_files = list(decoder_dir.glob("*.mar")) if decoder_dir.exists() else []
        if not mar_files:
            raise FileNotFoundError(f"No .mar files found in {decoder_dir}")

        # Prefer non-ZS decoder
        mar_path = None
        for m in mar_files:
            if "ZS" not in m.name:
                mar_path = m
                break
        if mar_path is None:
            mar_path = mar_files[0]

        self.decoder = AudioDecoder.from_mar(str(mar_path), device=self.device, dtype=self.dtype)

        self._loaded = True
        logger.info("[Pipeline] All models loaded successfully")

    def encode_audio(self, pcm16_audio: np.ndarray) -> Tuple[List[int], torch.Tensor]:
        """
        Encode audio to discrete tokens and continuous embeddings.

        Args:
            pcm16_audio: PCM16 audio array (16kHz mono)

        Returns:
            Tuple of (discrete_token_ids, continuous_embeddings)
        """
        discrete_tokens, continuous = self.encoder.encode_pcm16(pcm16_audio)

        # Convert discrete tokens to token IDs
        from .notebook_models import units_to_token_ids
        token_ids = units_to_token_ids(discrete_tokens, self.audio_token_ids)

        return token_ids, continuous

    def _build_prompt_with_audio(
        self,
        discrete_token_ids: List[int],
        continuous_embeddings: torch.Tensor,
        instructions: str = "",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Build prompt embeddings with injected audio.

        Args:
            discrete_token_ids: Discrete audio token IDs
            continuous_embeddings: Continuous audio features
            instructions: System instructions

        Returns:
            Tuple of (inputs_embeds, attention_mask)
        """
        # Build messages
        system_msg = instructions or settings.default_instructions
        user_content = (
            "<|discrete_audio_start|><|DISCRETE_AUDIO_PAD|><|discrete_audio_end|>"
            "<|audio_start|><|AUDIO_PAD|><|audio_end|>"
        )

        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_content},
        ]

        # Apply chat template
        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt")
        input_ids = inputs["input_ids"][0].tolist()

        # Get placeholder IDs
        discrete_placeholder_id = self.tokenizer.convert_tokens_to_ids("<|DISCRETE_AUDIO_PAD|>")
        continuous_placeholder_id = self.tokenizer.convert_tokens_to_ids("<|AUDIO_PAD|>")

        # Get embeddings
        embed = self.llm.get_input_embeddings()
        device = embed.weight.device
        prompt_embeds = embed(inputs["input_ids"].to(device))[0]
        current_token_ids = list(input_ids)

        # Inject discrete audio embeddings
        try:
            pos = current_token_ids.index(discrete_placeholder_id)
        except ValueError:
            raise ValueError("No <|DISCRETE_AUDIO_PAD|> placeholder found in prompt")

        discrete_embeds = embed(torch.tensor(discrete_token_ids, dtype=torch.long, device=device))
        prompt_embeds = torch.cat([
            prompt_embeds[:pos],
            discrete_embeds,
            prompt_embeds[pos + 1:]
        ], dim=0)
        current_token_ids = current_token_ids[:pos] + [-1] * len(discrete_token_ids) + current_token_ids[pos + 1:]

        # Inject continuous audio embeddings
        try:
            pos = current_token_ids.index(continuous_placeholder_id)
        except ValueError:
            raise ValueError("No <|AUDIO_PAD|> placeholder found in prompt")

        continuous_embeds = continuous_embeddings.to(device=device, dtype=prompt_embeds.dtype)
        prompt_embeds = torch.cat([
            prompt_embeds[:pos],
            continuous_embeds,
            prompt_embeds[pos + 1:]
        ], dim=0)

        attention_mask = torch.ones((1, prompt_embeds.shape[0]), dtype=torch.long, device=device)
        return prompt_embeds.unsqueeze(0), attention_mask

    async def generate_response(
        self,
        pcm16_audio: np.ndarray,
        instructions: str = "",
        voice: str = "fkms",
        max_tokens: int = MAX_NEW_TOKENS,
        temperature: float = TEMPERATURE,
    ) -> AsyncGenerator[Tuple[str, Optional[bytes], int], None]:
        """
        Generate response from audio input with streaming decode.

        Implements v0.1 streaming strategy:
        - Accumulate LLM output tokens
        - Every 480ms worth of tokens, batch decode
        - Split decoded PCM into 40ms chunks and yield

        Args:
            pcm16_audio: Input audio (PCM16, 16kHz)
            instructions: System instructions
            voice: Voice ID for decoder
            max_tokens: Max new tokens
            temperature: Sampling temperature

        Yields:
            Tuple of (event_type, audio_chunk, offset_ms)
            event_type: "delta" or "done"
            audio_chunk: PCM16 bytes (24kHz) or None
            offset_ms: Cumulative audio offset
        """
        # Encode audio
        discrete_token_ids, continuous_embeddings = self.encode_audio(pcm16_audio)

        # Build prompt
        inputs_embeds, attention_mask = self._build_prompt_with_audio(
            discrete_token_ids, continuous_embeddings, instructions
        )

        # Set up stop tokens
        stop_tok = "<|discrete_audio_end|>"
        stop_id = self.tokenizer.convert_tokens_to_ids(stop_tok)

        base_eos = self.llm.generation_config.eos_token_id
        if base_eos is None:
            base_eos = self.tokenizer.eos_token_id
        if isinstance(base_eos, int):
            eos_ids = [base_eos]
        else:
            eos_ids = list(base_eos)
        if stop_id not in eos_ids:
            eos_ids.append(stop_id)

        logits_processor = None
        if AUDIO_ONLY_OUTPUT:
            try:
                from transformers import LogitsProcessorList
            except Exception:
                LogitsProcessorList = None

            if LogitsProcessorList is not None:
                vocab = self.tokenizer.get_vocab()
                allowed_ids = set(self.audio_token_ids.values())
                for tok in (
                    AUDIO_TOKEN_START,
                    AUDIO_TOKEN_END,
                    "<audio_decoder_call>",
                    "</audio_decoder_call>",
                    "<discrete_audio>",
                    "</discrete_audio>",
                ):
                    tok_id = vocab.get(tok)
                    if tok_id is not None:
                        allowed_ids.add(tok_id)
                if self.tokenizer.eos_token_id is not None:
                    allowed_ids.add(self.tokenizer.eos_token_id)
                if self.tokenizer.pad_token_id is not None:
                    allowed_ids.add(self.tokenizer.pad_token_id)
                logits_processor = LogitsProcessorList([_AudioOnlyLogitsProcessor(list(allowed_ids))])

        def _decode_units(batch_units: List[int]) -> np.ndarray:
            units_tensor = torch.tensor(batch_units, dtype=torch.long, device=self.device)
            with torch.no_grad():
                wav = self.decoder.decode(units_tensor, voice)
            return wav.float().cpu().numpy().flatten()

        # Streaming LLM tokens when possible
        streamer = None
        if not AUDIO_ONLY_OUTPUT:
            try:
                from transformers import TextIteratorStreamer
                streamer = TextIteratorStreamer(self.tokenizer, skip_special_tokens=False)
            except Exception:
                streamer = None

        # Streaming decode: batch decode every ~BATCH_DECODE_MIN_MS, yield 40ms chunks
        unit_hop_samples = getattr(self.decoder, "unit_hop_size", None) or OUTPUT_CHUNK_SAMPLES
        unit_ms = unit_hop_samples * 1000.0 / OUTPUT_SAMPLE_RATE
        units_per_batch = max(1, int(BATCH_DECODE_MIN_MS / unit_ms)) if unit_ms > 0 else 1
        SAMPLES_PER_CHUNK = OUTPUT_SAMPLE_RATE * OUTPUT_CHUNK_MS // 1000
        max_units = 600

        audio_offset_ms = 0
        accumulated_samples = np.array([], dtype=np.float32)
        pending_units = deque()

        if streamer is None and not AUDIO_ONLY_OUTPUT:
            # Fallback to non-streaming generation
            with torch.no_grad():
                outputs = self.llm.generate(
                    inputs_embeds=inputs_embeds,
                    attention_mask=attention_mask,
                    max_new_tokens=max_tokens,
                    temperature=temperature,
                    do_sample=True,
                    eos_token_id=eos_ids,
                    pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                    logits_processor=logits_processor,
                )

            output_ids = outputs[0]
            input_len = inputs_embeds.shape[1]
            gen_ids = output_ids[input_len:] if output_ids.shape[0] > input_len else output_ids
            gen_text = self.tokenizer.decode(gen_ids, skip_special_tokens=False)

            if not AUDIO_ONLY_OUTPUT:
                _log_transcripts(gen_text)

            from .notebook_models import extract_audio_info
            decoder_text = gen_text
            m = re.search(r"<audio_decoder_call>.*?</audio_decoder_call>", decoder_text, re.DOTALL)
            if m:
                decoder_text = m.group(0)
            _, speaker_info, audio_units = extract_audio_info(decoder_text)

            if not audio_units or len(audio_units) <= 3:
                yield ("done", None, 0)
                return

            if len(audio_units) > max_units:
                audio_units = audio_units[:max_units]

            if speaker_info.get("gender") == "m":
                voice = "mhwj"
            elif speaker_info.get("gender") == "f":
                voice = "fkms"

            pending_units = deque(audio_units)
        else:
            gen_kwargs = dict(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=True,
                eos_token_id=eos_ids,
                pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
                streamer=streamer,
                logits_processor=logits_processor,
            )

            loop = asyncio.get_running_loop()
            stop_signal = object()
            if AUDIO_ONLY_OUTPUT:
                token_queue: asyncio.Queue = asyncio.Queue()
                streamer = _TokenIdStreamer(loop, token_queue, stop_signal)
            else:
                text_queue: asyncio.Queue = asyncio.Queue()

                def _drain_streamer():
                    for chunk in streamer:
                        loop.call_soon_threadsafe(text_queue.put_nowait, chunk)
                    loop.call_soon_threadsafe(text_queue.put_nowait, stop_signal)

                drain_thread = threading.Thread(target=_drain_streamer)

            gen_kwargs["streamer"] = streamer
            gen_thread = threading.Thread(target=self.llm.generate, kwargs=gen_kwargs)
            gen_thread.start()
            if not AUDIO_ONLY_OUTPUT:
                drain_thread.start()

            token_pattern = re.compile(r"<\|audio(\d+)\|>")
            start_tag = "<audio_decoder_call>"
            end_tag = "</audio_decoder_call>"
            speaker_start_tag = "<speaker_info>"
            speaker_end_tag = "</speaker_info>"
            audio_end_tag = AUDIO_TOKEN_END

            buffer = ""
            full_text_parts: List[str] = []
            in_decoder_call = False
            decoder_consumed = False
            total_units = 0
            voice_locked = False

            if AUDIO_ONLY_OUTPUT:
                token_id_to_unit = {tok_id: unit for unit, tok_id in self.audio_token_ids.items()}
                audio_end_id = self.tokenizer.convert_tokens_to_ids(audio_end_tag)

                while True:
                    token_ids = await token_queue.get()
                    if token_ids is stop_signal:
                        break

                    for token_id in token_ids:
                        if token_id == audio_end_id:
                            decoder_consumed = True
                            break
                        unit = token_id_to_unit.get(token_id)
                        if unit is None:
                            continue
                        pending_units.append(unit)
                        total_units += 1
                        if total_units >= max_units:
                            decoder_consumed = True
                            break

                    while len(pending_units) >= units_per_batch:
                        batch_units = [pending_units.popleft() for _ in range(units_per_batch)]
                        voice_locked = True
                        wav_np = _decode_units(batch_units)
                        accumulated_samples = np.concatenate([accumulated_samples, wav_np])

                        while len(accumulated_samples) >= SAMPLES_PER_CHUNK:
                            chunk_samples = accumulated_samples[:SAMPLES_PER_CHUNK]
                            accumulated_samples = accumulated_samples[SAMPLES_PER_CHUNK:]
                            chunk_int16 = (np.clip(chunk_samples, -1.0, 1.0) * 32767).astype(np.int16)
                            chunk_bytes = chunk_int16.tobytes()

                            yield ("delta", chunk_bytes, audio_offset_ms)
                            audio_offset_ms += OUTPUT_CHUNK_MS

                        await asyncio.sleep(0)

                    if decoder_consumed:
                        break
            else:
                while True:
                    chunk = await text_queue.get()
                    if chunk is stop_signal:
                        break
                    if not chunk or decoder_consumed:
                        continue
                    full_text_parts.append(chunk)

                    buffer += chunk

                    if not in_decoder_call:
                        start_idx = buffer.find(start_tag)
                        if start_idx == -1:
                            buffer = buffer[-len(start_tag):]
                            continue
                        buffer = buffer[start_idx + len(start_tag):]
                        in_decoder_call = True

                    end_idx = buffer.find(end_tag)
                    segment = buffer
                    if end_idx != -1:
                        segment = buffer[:end_idx]
                        decoder_consumed = True

                    spk_start = segment.find(speaker_start_tag)
                    spk_end = segment.find(speaker_end_tag)
                    if spk_start != -1 and spk_end != -1 and spk_end > spk_start:
                        info_str = segment[spk_start + len(speaker_start_tag):spk_end]
                        try:
                            speaker_info = json.loads(info_str)
                        except Exception:
                            speaker_info = {}
                        if not isinstance(speaker_info, dict):
                            speaker_info = {}
                        segment = segment[:spk_start] + segment[spk_end + len(speaker_end_tag):]
                        if not voice_locked:
                            if speaker_info.get("gender") == "m":
                                voice = "mhwj"
                            elif speaker_info.get("gender") == "f":
                                voice = "fkms"

                    last_end = 0
                    for match in token_pattern.finditer(segment):
                        if total_units >= max_units:
                            break
                        token_value = match.group(1)
                        if not token_value:
                            continue
                        try:
                            pending_units.append(int(token_value))
                        except (TypeError, ValueError):
                            continue
                        total_units += 1
                        last_end = match.end()

                    if last_end:
                        segment = segment[last_end:]
                    if len(segment) > 256:
                        segment = segment[-256:]

                    buffer = segment

                    while len(pending_units) >= units_per_batch:
                        batch_units = [pending_units.popleft() for _ in range(units_per_batch)]
                        voice_locked = True
                        wav_np = _decode_units(batch_units)
                        accumulated_samples = np.concatenate([accumulated_samples, wav_np])

                        while len(accumulated_samples) >= SAMPLES_PER_CHUNK:
                            chunk_samples = accumulated_samples[:SAMPLES_PER_CHUNK]
                            accumulated_samples = accumulated_samples[SAMPLES_PER_CHUNK:]
                            chunk_int16 = (np.clip(chunk_samples, -1.0, 1.0) * 32767).astype(np.int16)
                            chunk_bytes = chunk_int16.tobytes()

                            yield ("delta", chunk_bytes, audio_offset_ms)
                            audio_offset_ms += OUTPUT_CHUNK_MS

                        await asyncio.sleep(0)

            await asyncio.to_thread(gen_thread.join)
            if not AUDIO_ONLY_OUTPUT:
                await asyncio.to_thread(drain_thread.join)

            full_text = "".join(full_text_parts) if full_text_parts else ""
            if full_text and not AUDIO_ONLY_OUTPUT:
                _log_transcripts(full_text)

            if total_units == 0 and full_text:
                from .notebook_models import extract_audio_info
                decoder_text = full_text
                m = re.search(r"<audio_decoder_call>.*?</audio_decoder_call>", decoder_text, re.DOTALL)
                if m:
                    decoder_text = m.group(0)
                _, speaker_info, audio_units = extract_audio_info(decoder_text)
                if audio_units and len(audio_units) > 3:
                    if len(audio_units) > max_units:
                        audio_units = audio_units[:max_units]
                    if isinstance(speaker_info, dict):
                        if speaker_info.get("gender") == "m":
                            voice = "mhwj"
                        elif speaker_info.get("gender") == "f":
                            voice = "fkms"
                    pending_units = deque(audio_units)

            while pending_units:
                batch_units = []
                while pending_units and len(batch_units) < units_per_batch:
                    batch_units.append(pending_units.popleft())

                if not batch_units:
                    break

                wav_np = _decode_units(batch_units)
                accumulated_samples = np.concatenate([accumulated_samples, wav_np])

                while len(accumulated_samples) >= SAMPLES_PER_CHUNK:
                    chunk_samples = accumulated_samples[:SAMPLES_PER_CHUNK]
                    accumulated_samples = accumulated_samples[SAMPLES_PER_CHUNK:]
                    chunk_int16 = (np.clip(chunk_samples, -1.0, 1.0) * 32767).astype(np.int16)
                    chunk_bytes = chunk_int16.tobytes()

                    yield ("delta", chunk_bytes, audio_offset_ms)
                    audio_offset_ms += OUTPUT_CHUNK_MS

                await asyncio.sleep(0)

        if len(accumulated_samples) > 0:
            chunk_int16 = (np.clip(accumulated_samples, -1.0, 1.0) * 32767).astype(np.int16)
            chunk_bytes = chunk_int16.tobytes()
            chunk_ms = len(accumulated_samples) * 1000 // OUTPUT_SAMPLE_RATE
            yield ("delta", chunk_bytes, audio_offset_ms)
            audio_offset_ms += chunk_ms

        yield ("done", None, audio_offset_ms)


def get_pipeline() -> S2SPipeline:
    """Get or create singleton pipeline instance."""
    global _pipeline_instance
    if _pipeline_instance is None:
        model_root = settings.model_root
        model_dir = settings.model_dir
        if not model_dir.exists():
            raise FileNotFoundError(
                f"Model directory not found: {model_dir}. Run scripts/prepare_models.py."
            )

        device = settings.device
        dtype = torch.float16 if settings.dtype == "float16" else torch.bfloat16

        _pipeline_instance = S2SPipeline(
            model_dir=model_dir,
            model_root=model_root,
            device=device,
            dtype=dtype,
        )
        _pipeline_instance.load()

    return _pipeline_instance
