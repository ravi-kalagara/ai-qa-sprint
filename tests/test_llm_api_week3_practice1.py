"""Week 3, Day 1 - First LLM API calls from Python.

Same Member/Claims/Provider world as Diagram #1, now with an LLM in it.
The plan item: prompt in, response out; temperature / max tokens;
cost per call; save the reusable ask(prompt) -> str helper.

Runs fully offline: FakeTransport stands in for the HTTP call to
OpenAI / Azure OpenAI, so no API key and no spend. The real client
(OpenAIChatClient, at the bottom) is the code you swap in when you
have a key - it is NOT exercised by these tests.

Run: pytest tests/test_llm_api_week3_practice1.py -q  (expect 8 passed)
"""

import os

import pytest


class LLMError(Exception):
    """What the caller sees when the API call fails. Clean, catchable,
    and carrying the provider's message - not a raw traceback."""


class FakeTransport:
    """Stands in for the real HTTP call. Records every call's parameters
    (so tests can prove temperature / max_tokens were actually sent),
    returns a canned reply, and can be told to fail once."""

    CANNED = (
        "Claim C123 for member Asha is approved. "
        "The provider is City Clinic and the payment was released."
    )

    def __init__(self):
        self.calls = []
        self.fail_next_with = None

    def complete(self, messages, model, temperature, max_tokens):
        self.calls.append(
            {
                "messages": messages,
                "model": model,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        if self.fail_next_with is not None:
            message = self.fail_next_with
            self.fail_next_with = None
            raise RuntimeError(message)
        # Stand-in for token truncation: cap the reply at max_tokens words.
        # Real tokenizers count tokens, not words - tiktoken is the follow-up.
        words = self.CANNED.split()
        text = " ".join(words[:max_tokens])
        prompt_tokens = sum(len(m["content"].split()) for m in messages)
        return {
            "text": text,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": len(text.split()),
                "total_tokens": prompt_tokens + len(text.split()),
            },
        }


def estimate_cost(prompt_tokens, completion_tokens,
                  input_per_1m, output_per_1m):
    """Cost of one call in dollars. Rates are arguments, not constants:
    pass in the provider's CURRENT per-1M-token prices from its pricing
    page - never hard-code a price you read weeks ago."""
    return (
        prompt_tokens * input_per_1m / 1_000_000
        + completion_tokens * output_per_1m / 1_000_000
    )


class LLMClient:
    """Thin wrapper: prompt in, text + usage out. The transport is
    swappable - FakeTransport here, OpenAIChatClient for real calls.
    Week 5's harness swaps its StubLLM for this client."""

    def __init__(self, transport, model="gpt-4o-mini",
                 default_temperature=0.0, default_max_tokens=256):
        self.transport = transport
        self.model = model
        self.default_temperature = default_temperature
        self.default_max_tokens = default_max_tokens
        self.last_usage = None

    def complete(self, prompt, temperature=None, max_tokens=None):
        if not prompt or not prompt.strip():
            raise ValueError("prompt must not be empty")
        temperature = (
            self.default_temperature if temperature is None else temperature
        )
        max_tokens = (
            self.default_max_tokens if max_tokens is None else max_tokens
        )
        if not 0.0 <= temperature <= 2.0:
            raise ValueError("temperature must be between 0.0 and 2.0")
        if max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        try:
            result = self.transport.complete(
                messages=[{"role": "user", "content": prompt}],
                model=self.model,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        except RuntimeError as exc:
            raise LLMError(f"LLM API call failed: {exc}") from exc
        self.last_usage = result["usage"]
        return result

    def ask(self, prompt) -> str:
        """The reusable helper the plan asks you to save. One prompt in,
        one string out, temperature pinned to 0 for repeatable tests."""
        return self.complete(prompt, temperature=0.0)["text"]


@pytest.fixture
def client():
    return LLMClient(FakeTransport())


def test_ask_returns_text_for_a_claim_status_prompt(client):
    text = client.ask("What is the status of claim C123?")
    assert "C123" in text
    assert "approved" in text


def test_temperature_is_sent_to_the_api(client):
    client.ask("What is the status of claim C123?")
    assert client.transport.calls[-1]["temperature"] == 0.0
    client.complete("Summarise claim C123 creatively.", temperature=0.7)
    assert client.transport.calls[-1]["temperature"] == 0.7


def test_max_tokens_caps_the_reply(client):
    result = client.complete("Summarise claim C123.", max_tokens=5)
    assert len(result["text"].split()) <= 5
    # Same prompt, bigger cap: more of the reply comes back.
    longer = client.complete("Summarise claim C123.", max_tokens=50)
    assert len(longer["text"].split()) > len(result["text"].split())


def test_empty_prompt_is_rejected_before_any_call(client):
    with pytest.raises(ValueError):
        client.ask("   ")
    assert client.transport.calls == []


def test_api_error_is_reported_cleanly(client):
    client.transport.fail_next_with = "429 rate limit exceeded"
    with pytest.raises(LLMError) as excinfo:
        client.ask("What is the status of claim C123?")
    assert "429" in str(excinfo.value)


def test_usage_is_recorded_after_each_call(client):
    client.ask("What is the status of claim C123?")
    usage = client.last_usage
    assert usage["total_tokens"] == (
        usage["prompt_tokens"] + usage["completion_tokens"]
    )
    assert usage["prompt_tokens"] > 0
    assert usage["completion_tokens"] > 0


def test_cost_estimate_math_uses_explicit_example_rates():
    # Example rates only - check the provider's pricing page for real ones.
    cost = estimate_cost(
        prompt_tokens=1000, completion_tokens=500,
        input_per_1m=0.15, output_per_1m=0.60,
    )
    assert cost == pytest.approx(0.00015 + 0.00030)
    # The lesson: a short classification call costs a fraction of a cent,
    # so the "cost per call" question is about volume, not one call.


def test_temperature_zero_repeats_identically(client):
    first = client.ask("What is the status of claim C123?")
    second = client.ask("What is the status of claim C123?")
    assert first == second
    # Honest limit: temperature 0 is the MOST deterministic setting, not
    # a guarantee - real APIs can still vary. Tests must assert on
    # properties (Week 5), never on exact wording.


# --- The real client: swap this in when you have a key -------------------
# Not exercised by the tests above (no key, no spend). One real call is
# Ravi's step, with his key:  pip install openai, then set OPENAI_API_KEY.
class OpenAIChatClient:
    """Real transport for LLMClient. Same complete() shape as the fake,
    so ask() and the Week 5 harness work unchanged once this is plugged in."""

    def __init__(self, model="gpt-4o-mini"):
        import openai  # lazy: the test file must run without this installed

        api_key = os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("set OPENAI_API_KEY before making real calls")
        self._client = openai.OpenAI(api_key=api_key)
        self.model = model

    def complete(self, messages, model, temperature, max_tokens):
        response = self._client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        choice = response.choices[0]
        usage = response.usage
        return {
            "text": choice.message.content,
            "usage": {
                "prompt_tokens": usage.prompt_tokens,
                "completion_tokens": usage.completion_tokens,
                "total_tokens": usage.total_tokens,
            },
        }
