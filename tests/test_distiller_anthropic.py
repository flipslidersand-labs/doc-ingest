"""Tests that execute the body of doc_ingest.core.distiller._anthropic().

The ``anthropic.Anthropic`` class is replaced by a MagicMock, so the SDK never
creates an HTTP client and no network access to the Anthropic API can happen.
The API key is a dummy value.
"""

from types import SimpleNamespace

import pytest

from doc_ingest.core import distiller
from tests.conftest import override_settings

DUMMY_KEY = "sk-ant-dummy-key-for-tests"


def _msg(*texts):
    return SimpleNamespace(content=[SimpleNamespace(type="text", text=t) for t in texts])


@pytest.fixture(autouse=True)
def _dummy_config(mocker):
    override_settings(anthropic_api_key=DUMMY_KEY)
    override_settings(anthropic_model="claude-test-model")


@pytest.fixture
def sdk(mocker):
    """Patch anthropic.Anthropic; returns (class_mock, messages.create mock)."""
    cls = mocker.patch("anthropic.Anthropic")
    return cls, cls.return_value.messages.create


class TestAnthropic:
    def test_extracts_and_strips_text(self, sdk):
        sdk[1].return_value = _msg("  要点  \n")
        assert distiller._anthropic("hello") == "要点"

    def test_client_built_with_api_key(self, sdk):
        sdk[1].return_value = _msg("x")
        distiller._anthropic("p")
        sdk[0].assert_called_once_with(api_key=DUMMY_KEY)

    def test_request_shape(self, sdk):
        sdk[1].return_value = _msg("x")
        distiller._anthropic("my prompt")
        sdk[1].assert_called_once_with(
            model="claude-test-model",
            max_tokens=300,
            messages=[{"role": "user", "content": "my prompt"}],
        )

    def test_text_blocks_are_joined(self, sdk):
        sdk[1].return_value = _msg("first", "second")
        assert distiller._anthropic("p") == "firstsecond"

    def test_empty_content_raises_value_error(self, sdk):
        sdk[1].return_value = _msg()
        with pytest.raises(ValueError, match="no text block"):
            distiller._anthropic("p")

    def test_api_error_propagates(self, sdk):
        sdk[1].side_effect = RuntimeError("api down")
        with pytest.raises(RuntimeError, match="api down"):
            distiller._anthropic("p")


class TestGenerateFallsBackFromAnthropic:
    @pytest.fixture(autouse=True)
    def _local_down(self, mocker):
        mocker.patch("urllib.request.urlopen", side_effect=OSError("refused"))

    def test_generate_uses_anthropic_text(self, sdk):
        sdk[1].return_value = _msg("distilled")
        assert distiller._generate("p") == "distilled"

    def test_empty_content_raises_distill_error(self, sdk):
        sdk[1].return_value = _msg()
        with pytest.raises(distiller.DistillError):
            distiller._generate("p")

    def test_api_error_raises_distill_error(self, sdk):
        sdk[1].side_effect = RuntimeError("api down")
        with pytest.raises(distiller.DistillError):
            distiller._generate("p")


class TestEmptySummary:
    @pytest.mark.parametrize("text", ["", "  \n\t "])
    def test_empty_summary_raises(self, sdk, text):
        sdk[1].return_value = _msg(text)
        with pytest.raises(ValueError, match="empty"):
            distiller._anthropic("hello")

    def test_empty_summary_becomes_distill_error(self, sdk, mocker):
        mocker.patch.object(distiller, "_local", side_effect=RuntimeError("down"))
        sdk[1].return_value = _msg("   ")
        with pytest.raises(distiller.DistillError):
            distiller._generate("p")


def _typed_msg(blocks, stop_reason="end_turn"):
    return SimpleNamespace(content=blocks, stop_reason=stop_reason)


def _block(type_, text=None):
    b = SimpleNamespace(type=type_)
    if text is not None:
        b.text = text
    return b


class TestAnthropicMalformedContent:
    """#448: content 空・text 以外の先頭ブロックでも原因が分かるエラーにする。"""

    def test_empty_content_reports_stop_reason(self, sdk):
        sdk[1].return_value = _typed_msg([], stop_reason="refusal")
        with pytest.raises(ValueError, match="stop_reason=refusal"):
            distiller._anthropic("p")

    def test_thinking_first_then_text(self, sdk):
        sdk[1].return_value = _typed_msg([_block("thinking"), _block("text", " 要点 ")])
        assert distiller._anthropic("p") == "要点"

    def test_multiple_text_blocks_joined(self, sdk):
        sdk[1].return_value = _typed_msg([_block("text", "a"), _block("text", "b")])
        assert distiller._anthropic("p") == "ab"

    def test_no_text_block_reports_types_and_stop_reason(self, sdk):
        sdk[1].return_value = _typed_msg([_block("thinking")], stop_reason="max_tokens")
        with pytest.raises(ValueError, match="stop_reason=max_tokens") as ei:
            distiller._anthropic("p")
        assert "thinking" in str(ei.value)

    def test_distill_error_message_has_cause(self, sdk, mocker):
        mocker.patch.object(distiller, "_local", side_effect=RuntimeError("down"))
        sdk[1].return_value = _typed_msg([], stop_reason="refusal")
        with pytest.raises(distiller.DistillError, match="stop_reason=refusal"):
            distiller._generate("p")
