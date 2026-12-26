# Adding a real backend

Phase 4 replaces the calibrated mocks (`MockSTT`, `MockLLM`, `MockTTS`,
`EnergyVAD`) with real streaming models (`faster-whisper`, `Qwen2.5`, Piper
ONNX, `silero-vad`) **without changing `Session`**. Every component sits behind
an abstract base class designed around cancellation, non-blocking audio ticks,
and character-span plumbing.

## The four interfaces

### 1. `StreamingSTT` (`src/fdx/stt/base.py`)

```python
class StreamingSTT(ABC):
    name: str = "abstract"
    is_mock: bool = True   # set False for real backends

    async def warmup(self) -> None: ...
    def feed(self, frame: Frame) -> None: ...          # synchronous, non-blocking
    @property
    def due_for_partial(self) -> bool: ...
    async def partial(self) -> Hypothesis | None: ...  # run in thread executor
    async def final(self) -> Hypothesis: ...
    def reset(self) -> None: ...
```

- `feed()` runs on the audio subscriber and must never block.
- `partial()` and `final()` run off the audio path inside `SttWorker`, which
  holds an `asyncio.Lock` so a partial decode and a final decode never race.
- Set `Hypothesis.stable_chars` accurately so arms with
  `llm_start="stable_partial"` know which prefix will not change.

### 2. `StreamingLLM` (`src/fdx/llm/base.py`)

```python
class StreamingLLM(ABC):
    name: str = "abstract"
    is_mock: bool = True   # set False for real backends

    async def warmup(self) -> None: ...
    def stream(
        self, messages: list[Message], stats: GenerationStats
    ) -> AsyncIterator[str]: ...
```

- Must record every piece into `stats.record(piece)` **before** `yield`, so a
  mid-sentence `asyncio.CancelledError` still leaves an exact token/character
  count for waste accounting.
- Never time yourself — `Session` stamps `Ev.LLM_FIRST_TOKEN` when the first
  piece comes out of the iterator.

### 3. `StreamingTTS` (`src/fdx/tts/base.py`)

```python
class StreamingTTS(ABC):
    name: str = "abstract"
    is_mock: bool = True   # set False for real backends

    async def warmup(self) -> None: ...
    def synthesize(
        self, text: str, char_offset: int, stats: SynthesisStats
    ) -> AsyncIterator[Frame]: ...
```

- Every yielded `Frame` must be 16 kHz mono int16 (320 samples / 20 ms) and
  must carry `(char_start, char_end)` offset by `char_offset` so
  `PlaybackSink.flush()` can compute `FlushPoint.spoken_char_end` (Contract #1).
- Update `stats.frames` and `stats.chars` as frames are yielded.

### 4. `VAD` (`src/fdx/vad/base.py`)

```python
class VAD(ABC):
    name: str = "abstract"

    def push(self, frame: Frame) -> VadState: ...  # synchronous, allocation-light
    def reset(self) -> None: ...
```

- Reuse `_RunTracker(onset_frames, hangover_frames)` so onset and hangover
  semantics stay identical across energy and neural VADs.

## Wiring into `build_session`

All tests, CLI commands, and future experiments construct sessions through
`fdx.runner.build_session()`. Pass your real backends there (keeping
`is_mock = False`), run under `RealClock`, and `SessionMetrics.reportable` will
automatically become `True`.
