"""Usage reported while an STT stream closes must not be dropped.

Deepgram Flux (STTv2) only flushed its 5s usage window on ``end_input()``.
Closing the stream (caller hangup) cancelled the read loop and left the last
partial window unreported. Separately, ``AgentActivity._close_session``
unsubscribed from ``metrics_collected`` before audio recognition closed, so a
plugin that emits usage from its stream close never reached ``session.usage``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import time
from types import SimpleNamespace
from typing import Any, cast

import aiohttp
import pytest

from livekit import rtc
from livekit.agents import (
    DEFAULT_API_CONNECT_OPTIONS,
    Agent,
    AgentSession,
    APIConnectOptions,
    stt,
)
from livekit.agents.metrics import STTMetrics
from livekit.agents.metrics.base import Metadata
from livekit.agents.stt import SpeechEventType
from livekit.agents.voice.events import MetricsCollectedEvent

from .fake_llm import FakeLLM
from .fake_stt import FakeSTT
from .fake_vad import FakeVAD

pytestmark = pytest.mark.unit

_SAMPLE_RATE = 16000
_PARTIAL_AUDIO_MS = 200


def _frame(ms: int, sample_rate: int = _SAMPLE_RATE) -> rtc.AudioFrame:
    samples = sample_rate * ms // 1000
    return rtc.AudioFrame(
        data=b"\x00\x00" * samples,
        sample_rate=sample_rate,
        num_channels=1,
        samples_per_channel=samples,
    )


class _Socket:
    """WebSocket stand-in. ``receive`` stays parked until ``close``."""

    def __init__(self) -> None:
        self.audio_bytes = 0
        self.closed = False
        self._response = SimpleNamespace(headers={})
        self._closed = asyncio.Event()

    async def send_str(self, data: str) -> None:
        del data

    async def send_bytes(self, data: bytes) -> None:
        self.audio_bytes += len(data)

    async def receive(self) -> SimpleNamespace:
        await self._closed.wait()
        return SimpleNamespace(type=aiohttp.WSMsgType.CLOSED, data=None)

    async def close(self) -> None:
        self.closed = True
        self._closed.set()


class _Session:
    def __init__(self) -> None:
        self.closed = False
        self.sockets: list[_Socket] = []

    async def ws_connect(self, url: str, **kwargs: object) -> _Socket:
        del url, kwargs
        socket = _Socket()
        self.sockets.append(socket)
        return socket


def _metrics_listener_count(model: stt.STT) -> int:
    return len(model._events.get("metrics_collected", set()))


async def _wait_until(predicate, *, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "timed out waiting for the STT stream"
        await asyncio.sleep(0.01)


async def test_flux_aclose_flushes_the_partial_usage_window() -> None:
    """Less than one collector window, closed without ``end_input()``, must be reported."""
    from livekit.plugins.deepgram import STTv2

    session = _Session()
    provider = STTv2(
        api_key="test-key",
        sample_rate=_SAMPLE_RATE,
        http_session=cast(Any, session),
    )
    stream = provider.stream(
        conn_options=dataclasses.replace(DEFAULT_API_CONNECT_OPTIONS, max_retry=0)
    )
    events: list[stt.SpeechEvent] = []
    metrics: list[STTMetrics] = []
    provider.on("metrics_collected", metrics.append)

    async def _collect() -> None:
        async for event in stream:
            events.append(event)

    collector = asyncio.create_task(_collect())
    try:
        await _wait_until(lambda: stream._ws is not None)
        stream.push_frame(_frame(_PARTIAL_AUDIO_MS))
        expected_bytes = _SAMPLE_RATE * _PARTIAL_AUDIO_MS // 1000 * 2
        await _wait_until(lambda: session.sockets[-1].audio_bytes == expected_bytes)

        # Hangup closes the stream. It must not call end_input(), which is the
        # only path that used to flush the collector.
        await stream.aclose()
        await asyncio.wait_for(collector, timeout=5.0)
    finally:
        if not collector.done():
            collector.cancel()
        if not stream._task.done():
            await stream.aclose()
        await provider.aclose()

    usage = [
        event
        for event in events
        if event.type == SpeechEventType.RECOGNITION_USAGE and event.recognition_usage is not None
    ]
    assert usage, "closing the stream did not emit the unflushed audio duration"
    reported = sum(event.recognition_usage.audio_duration for event in usage)  # type: ignore[union-attr]
    sent_seconds = session.sockets[-1].audio_bytes / 2 / _SAMPLE_RATE
    # Match bytes actually sent. A connection-lifetime remainder (v1) would be larger.
    assert reported == pytest.approx(sent_seconds)
    assert reported == pytest.approx(_PARTIAL_AUDIO_MS / 1000)
    assert metrics
    assert sum(metric.audio_duration for metric in metrics) == pytest.approx(sent_seconds)


async def test_flux_aclose_without_audio_does_not_invent_usage() -> None:
    """Flux bills audio sent, not WebSocket lifetime, so an idle close reports nothing."""
    from livekit.plugins.deepgram import STTv2

    session = _Session()
    provider = STTv2(api_key="test-key", http_session=cast(Any, session))
    stream = provider.stream(
        conn_options=dataclasses.replace(DEFAULT_API_CONNECT_OPTIONS, max_retry=0)
    )
    metrics: list[STTMetrics] = []
    provider.on("metrics_collected", metrics.append)
    try:
        await _wait_until(lambda: stream._ws is not None)
        await stream.aclose()
    finally:
        if not stream._task.done():
            await stream.aclose()
        await provider.aclose()

    assert session.sockets[-1].audio_bytes == 0
    assert [metric.audio_duration for metric in metrics if metric.audio_duration] == []


class _UsageOnCloseStream(stt.RecognizeStream):
    def __init__(self, stt_impl: _UsageOnCloseSTT, conn_options: APIConnectOptions) -> None:
        super().__init__(stt=stt_impl, conn_options=conn_options)
        self._owner = stt_impl

    async def _run(self) -> None:
        async for _ in self._input_ch:
            pass

    async def aclose(self) -> None:
        # Plugins emit the final partial window from the stream close path.
        self._owner.emit_close_usage()
        await super().aclose()


class _UsageOnCloseSTT(FakeSTT):
    def __init__(self, *, audio_duration: float) -> None:
        super().__init__()
        self._close_audio_duration = audio_duration
        self.opened = asyncio.Event()
        self.emit_count = 0

    def stream(
        self,
        *,
        language: str | None = None,
        conn_options: APIConnectOptions = DEFAULT_API_CONNECT_OPTIONS,
    ) -> _UsageOnCloseStream:
        del language
        stream = _UsageOnCloseStream(self, conn_options)
        self.opened.set()
        return stream

    def emit_close_usage(self) -> None:
        self.emit_count += 1
        self.emit(
            "metrics_collected",
            STTMetrics(
                label=self.label,
                request_id="close",
                timestamp=time.time(),
                duration=0.0,
                audio_duration=self._close_audio_duration,
                streamed=True,
                metadata=Metadata(model_name="fake-stt", model_provider="fake"),
            ),
        )


@pytest.mark.virtual_time
@pytest.mark.no_concurrent
async def test_session_counts_stt_usage_emitted_during_close() -> None:
    close_usage = 1.25
    stt_impl = _UsageOnCloseSTT(audio_duration=close_usage)
    baseline = _metrics_listener_count(stt_impl)
    agent = Agent(instructions="test", llm=FakeLLM(), stt=stt_impl, vad=FakeVAD())
    session = AgentSession(
        vad=None,
        turn_handling={"turn_detection": None},
        session_close_transcript_timeout=0.0,
    )
    metrics_events: list[MetricsCollectedEvent] = []
    session.on("metrics_collected", metrics_events.append)

    await session.start(agent)
    try:
        await asyncio.wait_for(stt_impl.opened.wait(), timeout=5)
    finally:
        await session.aclose()

    assert stt_impl.emit_count == 1
    stt_usage = [usage for usage in session.usage.model_usage if usage.type == "stt_usage"]
    assert len(stt_usage) == 1
    assert stt_usage[0].audio_duration == pytest.approx(close_usage)
    assert stt_usage[0].provider == "fake"
    assert stt_usage[0].model == "fake-stt"
    close_metrics = [
        event.metrics
        for event in metrics_events
        if event.metrics.type == "stt_metrics"
        and event.metrics.audio_duration == pytest.approx(close_usage)
    ]
    assert len(close_metrics) == 1
    # The listener is removed after the close, not left attached.
    assert _metrics_listener_count(stt_impl) == baseline
