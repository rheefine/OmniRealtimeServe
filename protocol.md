# Realtime S2S WebSocket Protocol (v0.1)

OpenAI Realtime API와 유사한 이벤트 기반 WebSocket 프로토콜입니다.

## 개요

- **WebSocket Endpoint**: `/ws` 또는 `/realtime`
- **오디오 포맷**: PCM16 LE (Little Endian), mono
- **입력**: 16kHz, 20ms 청크 권장 (320 samples, 640 bytes)
- **출력**: 24kHz, 40ms 청크 (960 samples, 1920 bytes)
- **메시지 형식**: JSON 텍스트 프레임 (오디오는 base64 인코딩)

## 이벤트 공통 Envelope

모든 이벤트는 다음 공통 필드를 포함합니다:

```json
{
  "type": "<event_type>",
  "event_id": "<uuid>",
  "session_id": "<uuid>",
  "timestamp_ms": 1234567890123,
  "payload": { ... }
}
```

---

## Client → Server 이벤트

### session.update

연결 직후 세션 설정을 전달합니다.

```json
{
  "type": "session.update",
  "event_id": "abc123",
  "payload": {
    "input_audio_format": {
      "type": "pcm16",
      "sample_rate_hz": 16000,
      "channels": 1
    },
    "output_audio_format": {
      "type": "pcm16",
      "sample_rate_hz": 24000,
      "channels": 1
    },
    "turn_detection": {
      "mode": "server_vad",
      "frame_ms": 20,
      "speech_threshold_dbfs": -38,
      "hysteresis_db": 3,
      "min_speech_ms": 200,
      "min_silence_ms": 600,
      "prefix_padding_ms": 120,
      "max_utterance_ms": 12000
    },
    "instructions": "사용자의 질문에 대한 답을 음성으로 출력해.",
    "voice": "fkms",
    "metadata": {}
  }
}
```

### input_audio_buffer.append

오디오 청크를 지속적으로 전송합니다.

```json
{
  "type": "input_audio_buffer.append",
  "event_id": "abc124",
  "payload": {
    "audio": "<base64_encoded_pcm16le_16khz_mono>",
    "chunk_ms": 20
  }
}
```

### response.cancel

진행 중인 응답을 취소합니다 (barge-in).

```json
{
  "type": "response.cancel",
  "event_id": "abc125",
  "payload": {
    "response_id": "resp_xyz"  // optional, 생략시 현재 응답
  }
}
```

### conversation.item.truncate

클라이언트가 실제 재생한 위치를 서버에 알립니다.

```json
{
  "type": "conversation.item.truncate",
  "event_id": "abc126",
  "payload": {
    "item_id": "item_abc",
    "offset_ms": 1500  // 클라이언트가 실제 재생한 위치
  }
}
```

---

## Server → Client 이벤트

### session.created

세션이 생성되었음을 알립니다.

```json
{
  "type": "session.created",
  "session_id": "sess_12345",
  "payload": {
    "session_id": "sess_12345",
    "config": {
      "input_audio_format": { "type": "pcm16", "sample_rate_hz": 16000, "channels": 1 },
      "output_audio_format": { "type": "pcm16", "sample_rate_hz": 24000, "channels": 1 },
      "turn_detection": { ... },
      "instructions": "",
      "voice": "fkms",
      "metadata": {}
    }
  }
}
```

### session.updated

세션 설정이 업데이트되었음을 알립니다.

```json
{
  "type": "session.updated",
  "payload": {
    "config": { ... }
  }
}
```

### input_audio_buffer.speech_started

VAD가 발화 시작을 감지했습니다.

```json
{
  "type": "input_audio_buffer.speech_started",
  "payload": {
    "audio_start_ms": 1200
  }
}
```

### input_audio_buffer.speech_stopped

VAD가 발화 종료를 감지했습니다.

```json
{
  "type": "input_audio_buffer.speech_stopped",
  "payload": {
    "audio_end_ms": 3500
  }
}
```

### input_audio_buffer.committed

발화가 커밋되어 처리를 시작합니다.

```json
{
  "type": "input_audio_buffer.committed",
  "payload": {
    "item_id": "item_user_001",
    "audio_start_ms": 1200,
    "audio_end_ms": 3500
  }
}
```

### conversation.item.created

새로운 대화 아이템이 생성되었습니다.

```json
{
  "type": "conversation.item.created",
  "payload": {
    "item_id": "item_user_001",
    "role": "user",  // or "assistant"
    "content_type": "audio"
  }
}
```

### response.created

응답 생성이 시작되었습니다.

```json
{
  "type": "response.created",
  "payload": {
    "response_id": "resp_001",
    "item_id": "item_asst_001"
  }
}
```

### response.output_audio.delta

오디오 청크를 스트리밍합니다.

```json
{
  "type": "response.output_audio.delta",
  "payload": {
    "response_id": "resp_001",
    "item_id": "item_asst_001",
    "audio": "<base64_encoded_pcm16le_24khz_mono>",
    "chunk_ms": 40,
    "audio_offset_ms": 480  // 해당 response에서 누적 재생 기준 offset
  }
}
```

### response.output_audio.done

오디오 스트리밍이 완료되었습니다.

```json
{
  "type": "response.output_audio.done",
  "payload": {
    "response_id": "resp_001",
    "item_id": "item_asst_001",
    "total_duration_ms": 5200
  }
}
```

### response.done

응답 생성이 완료되었습니다.

```json
{
  "type": "response.done",
  "payload": {
    "response_id": "resp_001",
    "item_id": "item_asst_001",
    "status": "completed",  // "completed" | "cancelled" | "failed"
    "reason": null
  }
}
```

### error

오류가 발생했습니다.

```json
{
  "type": "error",
  "payload": {
    "code": "audio_decode_error",
    "message": "Invalid base64 audio data",
    "details": null
  }
}
```

---

## 오디오 포맷 사양

### 입력 오디오 (Client → Server)
- **포맷**: PCM16 LE (Little Endian, signed 16-bit integer)
- **샘플레이트**: 16,000 Hz
- **채널**: 1 (모노)
- **권장 청크 크기**: 20ms = 320 samples = 640 bytes

### 출력 오디오 (Server → Client)
- **포맷**: PCM16 LE (Little Endian, signed 16-bit integer)
- **샘플레이트**: 24,000 Hz
- **채널**: 1 (모노)
- **청크 크기**: 40ms = 960 samples = 1,920 bytes

### Base64 인코딩
오디오 데이터는 JSON 이벤트의 `audio` 필드에 base64로 인코딩되어 전송됩니다.

```python
import base64
# 인코딩
audio_b64 = base64.b64encode(pcm16_bytes).decode("ascii")
# 디코딩
pcm16_bytes = base64.b64decode(audio_b64)
```

---

## VAD 상태 머신

서버 측 VAD는 다음 상태 머신을 따릅니다:

```
                    energy >= -38 dBFS
        ┌──────────────────────────────────────┐
        │                                      ▼
    ┌───────┐                          ┌──────────────────┐
    │ IDLE  │                          │ SPEECH_PENDING   │
    └───────┘                          └──────────────────┘
        ▲                                      │
        │   energy drops                       │ min_speech_ms (200ms) met
        │   before min_speech                  ▼
        │                              ┌──────────────────┐
        │                              │     SPEECH       │──┐
        │                              └──────────────────┘  │
        │                                      │             │ speech continues
        │                                      │             │
        │   min_silence_ms (600ms) met         │ energy < -41 dBFS
        │                                      ▼             │
        │                              ┌──────────────────┐  │
        └──────────────────────────────│ SILENCE_PENDING  │──┘
           (emit: speech_stopped,      └──────────────────┘
            committed)                         │ energy >= -41 dBFS
                                               │ (back to SPEECH)
                                               ▼
```

### 주요 파라미터
| 파라미터 | 값 | 설명 |
|---------|-----|------|
| speech_threshold_dbfs | -38 dB | 발화 시작 임계값 |
| hysteresis_db | 3 dB | 발화 종료 임계값 (start - hysteresis = -41 dB) |
| min_speech_ms | 200 ms | 발화로 인정되는 최소 지속 시간 |
| min_silence_ms | 600 ms | 턴 종료로 인정되는 최소 무음 시간 |
| prefix_padding_ms | 120 ms | speech_started 이전 오디오 포함 |
| max_utterance_ms | 12,000 ms | 강제 커밋 최대 발화 길이 |

---

## Barge-in 시나리오

사용자가 응답 중간에 끼어들 때의 이벤트 시퀀스:

```
Client                                  Server
  │                                       │
  │   input_audio_buffer.append (speech)  │
  │──────────────────────────────────────▶│
  │                                       │
  │   input_audio_buffer.speech_started   │
  │◀──────────────────────────────────────│
  │                                       │
  │   response.cancel                     │
  │──────────────────────────────────────▶│  ← 응답 취소 요청
  │                                       │
  │   response.output_audio.done          │
  │◀──────────────────────────────────────│  ← 오디오 스트림 종료
  │                                       │
  │   response.done (status: cancelled)   │
  │◀──────────────────────────────────────│  ← 응답 종료 (취소됨)
  │                                       │
  │   conversation.item.truncate          │
  │──────────────────────────────────────▶│  ← 실제 재생 위치 보고
  │                                       │
  │   input_audio_buffer.committed        │
  │◀──────────────────────────────────────│  ← 새 발화 커밋
  │                                       │
  │   response.created (new response)     │
  │◀──────────────────────────────────────│  ← 새 응답 시작
```

### audio_offset_ms vs offset_ms

| 필드 | 위치 | 책임 | 설명 |
|------|------|------|------|
| audio_offset_ms | response.output_audio.delta | 서버 | 해당 response에서의 누적 재생 기준 offset |
| offset_ms | conversation.item.truncate | 클라이언트 | 클라이언트가 실제 재생한 위치 |

---

## 정상 시나리오 시퀀스

```
Client                                  Server
  │                                       │
  │◀── WebSocket Connect ─────────────────│
  │                                       │
  │      session.created                  │
  │◀──────────────────────────────────────│
  │                                       │
  │      session.update                   │
  │──────────────────────────────────────▶│
  │                                       │
  │      session.updated                  │
  │◀──────────────────────────────────────│
  │                                       │
  │      input_audio_buffer.append (×N)   │
  │──────────────────────────────────────▶│
  │                                       │
  │      input_audio_buffer.speech_started│
  │◀──────────────────────────────────────│
  │                                       │
  │      input_audio_buffer.append (×M)   │
  │──────────────────────────────────────▶│
  │                                       │
  │      input_audio_buffer.speech_stopped│
  │◀──────────────────────────────────────│
  │                                       │
  │      input_audio_buffer.committed     │
  │◀──────────────────────────────────────│
  │                                       │
  │      conversation.item.created (user) │
  │◀──────────────────────────────────────│
  │                                       │
  │      response.created                 │
  │◀──────────────────────────────────────│
  │                                       │
  │      conversation.item.created (asst) │
  │◀──────────────────────────────────────│
  │                                       │
  │      response.output_audio.delta (×K) │
  │◀──────────────────────────────────────│
  │                                       │
  │      response.output_audio.done       │
  │◀──────────────────────────────────────│
  │                                       │
  │      response.done (completed)        │
  │◀──────────────────────────────────────│
```

---

## 에러 코드

| 코드 | 설명 |
|------|------|
| `invalid_event` | 잘못된 이벤트 형식 |
| `audio_decode_error` | Base64 오디오 디코딩 실패 |
| `vad_error` | VAD 처리 중 오류 |
| `inference_error` | 모델 추론 중 오류 |
| `item_not_found` | truncate 대상 item을 찾을 수 없음 |
| `pipeline_not_loaded` | 모델 파이프라인이 로드되지 않음 |

---

## 구현 노트

### v0.1 스트리밍 전략
- LLM 출력 오디오 토큰을 120ms 단위로 누적
- 최소 480ms (4×120ms) 분량이 쌓일 때마다 batch decode 수행
- batch decode로 나온 PCM을 40ms 단위로 분할하여 delta 이벤트로 스트리밍

### 향후 개선 포인트
- True incremental decode 지원
- Binary WebSocket frame 지원 (성능 개선)
- 멀티세션 최적화 (GPU 메모리 관리)
- 스트리밍 LLM 생성 (토큰 단위 스트리밍)
