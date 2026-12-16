import pytest

from tests.audio_eval import run_audio_eval


@pytest.mark.asyncio
async def test_audio_utterances_end_to_end():
    report = await run_audio_eval(live_stt=False, live_llm=False)
    assert report["total_audio_utterances"] >= 10
    assert report["failed"] == 0, f"Audio eval failures: {report['failures']}"
    assert report["order_accuracy"] == 1.0
