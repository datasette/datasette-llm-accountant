"""
Accounting for prompts that do not simply complete: unpriced models, calls
that fail or are cancelled part-way, and chains that end early, such as an
agent turn that pauses to ask the user a question.

The rule these tests pin down: once a model call may have been made, the
reservation is always settled, never left held and never released for
free. A cost that cannot be worked out is charged at the full reservation.
"""

import asyncio
import json
from typing import Optional

import llm
import pytest
from datasette import hookimpl
from datasette.app import Datasette

from datasette_llm_accountant import (
    Accountant,
    ModelPricingNotFoundError,
    Nanocents,
    PricingProvider,
    Tx,
)

# The default reservations, in nanocents.
AUTO_RESERVATION = 10_000_000_000  # $0.10 for an ungrouped prompt or chain
GROUP_RESERVATION = 50_000_000_000  # $0.50 for a group

INPUT_PRICE = 1_000  # nanocents per input token
OUTPUT_PRICE = 2_000  # nanocents per output token


def cost(input_tokens, output_tokens):
    return input_tokens * INPUT_PRICE + output_tokens * OUTPUT_PRICE


# ------------------------------------------------------------------ fakes

# Each call to the "scripted" model takes the next step from this list.
SCRIPT = []
# Set by a step with "hang" once its chunks have been streamed.
STREAMING = asyncio.Event()


class StepFailed(Exception):
    pass


class ScriptedAsync(llm.AsyncModel):
    """A model that does exactly what the next step in SCRIPT says.

    A step is a dict with any of:
      chunks: text to yield, in order
      usage: (input, output) to record, or None to record nothing
      usage_first: record usage before yielding (as some providers do)
      fail_after: raise StepFailed after this many chunks
      tool_calls: tool calls to request
      hang: wait for ever after the chunks (to be cancelled)
    """

    model_id = "scripted"
    can_stream = True
    supports_tools = True

    async def execute(self, prompt, stream, response, conversation=None):
        step = SCRIPT.pop(0)
        usage = step.get("usage")
        if usage and step.get("usage_first"):
            response.set_usage(input=usage[0], output=usage[1])
        for tool_call in step.get("tool_calls", []):
            response.add_tool_call(
                llm.ToolCall(name=tool_call, arguments={"value": "x"})
            )
        for index, chunk in enumerate(step.get("chunks", [])):
            if step.get("fail_after") == index:
                raise StepFailed("provider failed part-way")
            yield chunk
        if step.get("fail_after") == len(step.get("chunks", [])):
            raise StepFailed("provider failed")
        if step.get("hang"):
            STREAMING.set()
            await asyncio.Event().wait()
        if usage and not step.get("usage_first"):
            response.set_usage(input=usage[0], output=usage[1])


class Scripted(llm.Model):
    model_id = "scripted"

    def execute(self, prompt, stream, response, conversation=None):
        raise NotImplementedError("only the async model is used")


class ScriptedModelPlugin:
    __name__ = "scripted_model_plugin"

    @llm.hookimpl
    def register_models(self, register):
        register(Scripted(), ScriptedAsync())


class RecordingAccountant(Accountant):
    def __init__(self):
        self.reservations = []
        self.settlements = []
        self.rollbacks = []

    async def reserve(self, nanocents, model_id=None, purpose=None, actor_id=None):
        tx = Tx(f"tx-{len(self.reservations)}")
        self.reservations.append((tx, int(nanocents)))
        return tx

    async def settle(self, tx, nanocents, model_id=None, purpose=None, actor_id=None):
        self.settlements.append((tx, int(nanocents)))

    async def rollback(self, tx):
        self.rollbacks.append(tx)

    def closed(self):
        """Every transaction that was settled or rolled back, in order."""
        return [tx for tx, _ in self.settlements] + list(self.rollbacks)


class Pricing(PricingProvider):
    def __init__(self, supported=None, fail=False):
        self.supported = supported
        self.fail = fail

    async def supported_models(self):
        return self.supported

    async def calculate_cost_from_response(self, model_id, usage, response):
        if self.fail:
            raise ModelPricingNotFoundError(f"No pricing for {model_id}")
        return Nanocents(cost(usage.input or 0, usage.output or 0))


@pytest.fixture(autouse=True)
def scripted_model():
    SCRIPT.clear()
    STREAMING.clear()
    llm.pm.register(ScriptedModelPlugin(), name="scripted-model")
    yield
    llm.pm.unregister(name="scripted-model")
    SCRIPT.clear()


def make_datasette(accountant, pricing):
    class Plugin:
        __name__ = "failures_test_plugin"

        @hookimpl
        def register_llm_accountants(self, datasette):
            return [accountant]

        @hookimpl
        def register_llm_accountant_pricing(self, datasette):
            return pricing

    datasette = Datasette(memory=True)
    datasette.pm.register(Plugin(), name="failures-test")
    return datasette


@pytest.fixture
def setup():
    accountant = RecordingAccountant()
    pricing = Pricing(supported={"scripted", "echo"})
    datasette = make_datasette(accountant, pricing)
    yield datasette, accountant, pricing
    datasette.pm.unregister(name="failures-test")


async def let_abandoned_generators_close():
    for _ in range(5):
        await asyncio.sleep(0)


async def get_model(datasette, model_id="scripted"):
    from datasette_llm import LLM

    return await LLM(datasette).model(model_id, purpose="test")


# ---------------------------------------------------------- the baseline


@pytest.mark.asyncio
async def test_completed_prompt_settles_its_cost(setup):
    datasette, accountant, _ = setup
    SCRIPT.append({"chunks": ["hello"], "usage": (10, 5)})
    model = await get_model(datasette)
    assert await (await model.prompt("hi")).text() == "hello"
    assert accountant.settlements == [("tx-0", cost(10, 5))]
    assert accountant.rollbacks == []


# ------------------------------------------------------- unpriced models


@pytest.mark.asyncio
async def test_a_model_the_provider_cannot_price_is_charged_the_reservation():
    # A provider that claims to price everything (supported_models() is
    # None, the base class default) but cannot price this model. Before the
    # fix the settlement was 0: the unpriced model was free.
    accountant = RecordingAccountant()
    datasette = make_datasette(accountant, Pricing(supported=None, fail=True))
    try:
        SCRIPT.append({"chunks": ["hello"], "usage": (10, 5)})
        model = await get_model(datasette)
        assert await (await model.prompt("hi")).text() == "hello"
        assert accountant.settlements == [("tx-0", AUTO_RESERVATION)]
    finally:
        datasette.pm.unregister(name="failures-test")


@pytest.mark.asyncio
async def test_a_response_that_reports_no_usage_is_charged_the_reservation(setup):
    datasette, accountant, _ = setup
    SCRIPT.append({"chunks": ["hello"], "usage": None})
    model = await get_model(datasette)
    await (await model.prompt("hi")).text()
    assert accountant.settlements == [("tx-0", AUTO_RESERVATION)]


@pytest.mark.asyncio
async def test_a_model_without_a_price_is_refused_before_reserving(setup):
    # datasette-llm hides unpriced models, but a wrapped model can be built
    # directly. Nothing may be reserved and no call made for it.
    from datasette_llm import WrappedAsyncModel

    datasette, accountant, pricing = setup
    pricing.supported = {"echo"}
    model = WrappedAsyncModel(llm.get_async_model("scripted"), datasette)
    with pytest.raises(ModelPricingNotFoundError):
        await model.prompt("hi")
    assert accountant.reservations == []


@pytest.mark.asyncio
async def test_unpriced_chain_is_settled_exactly_once():
    # Before the fix a pricing error in a chain settled the reservation and
    # then rolled it back as well: two closes of one transaction.
    accountant = RecordingAccountant()
    datasette = make_datasette(accountant, Pricing(supported=None, fail=True))
    try:
        SCRIPT.append({"chunks": ["one"], "usage": (1, 1)})
        model = await get_model(datasette)
        async for response in model.chain("hi").responses():
            await response.text()
        assert accountant.closed() == ["tx-0"]
        assert accountant.settlements == [("tx-0", AUTO_RESERVATION)]
    finally:
        datasette.pm.unregister(name="failures-test")


# --------------------------------------------------------- failed calls


@pytest.mark.asyncio
async def test_a_call_that_fails_before_any_output_is_released(setup):
    # Before the fix nothing was settled or rolled back: the reservation
    # was held for ever.
    datasette, accountant, _ = setup
    SCRIPT.append({"chunks": ["never"], "fail_after": 0})
    model = await get_model(datasette)
    # datasette-llm runs the whole call inside `await model.prompt()`.
    with pytest.raises(StepFailed):
        await model.prompt("hi")
    assert accountant.closed() == ["tx-0"]
    assert accountant.settlements in ([], [("tx-0", 0)])


@pytest.mark.asyncio
async def test_a_call_that_fails_after_output_with_no_usage_is_charged_the_reservation(
    setup,
):
    datasette, accountant, _ = setup
    SCRIPT.append({"chunks": ["one", "two", "three"], "fail_after": 2})
    model = await get_model(datasette)
    with pytest.raises(StepFailed):
        await model.prompt("hi")
    assert accountant.settlements == [("tx-0", AUTO_RESERVATION)]
    assert accountant.rollbacks == []


@pytest.mark.asyncio
async def test_a_call_that_fails_after_reporting_usage_is_charged_that_usage(setup):
    datasette, accountant, _ = setup
    SCRIPT.append(
        {"chunks": ["one", "two"], "fail_after": 1, "usage": (7, 3), "usage_first": 1}
    )
    model = await get_model(datasette)
    with pytest.raises(StepFailed):
        await model.prompt("hi")
    assert accountant.settlements == [("tx-0", cost(7, 3))]


@pytest.mark.asyncio
async def test_a_cancelled_call_is_settled(setup):
    datasette, accountant, _ = setup
    SCRIPT.append({"chunks": ["one"], "hang": True})
    model = await get_model(datasette)
    task = asyncio.create_task(model.prompt("hi"))
    await STREAMING.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # Output had started and no usage was reported: charge the reservation.
    assert accountant.settlements == [("tx-0", AUTO_RESERVATION)]


@pytest.mark.asyncio
async def test_a_chain_that_fails_part_way_settles_the_completed_responses(setup):
    # Before the fix the whole chain was rolled back: the first, completed,
    # response was free.
    def lookup(value: str) -> str:
        return "found"

    datasette, accountant, _ = setup
    SCRIPT.append({"chunks": ["calling"], "usage": (10, 5), "tool_calls": ["lookup"]})
    SCRIPT.append({"chunks": ["never"], "fail_after": 0})
    model = await get_model(datasette)
    with pytest.raises(StepFailed):
        async for response in model.chain("hi", tools=[lookup]).responses():
            await response.text()
    # The error was raised in this loop, not in the chain, so the chain is
    # closed (and settles) when asyncio finalizes its abandoned iterator, as
    # it would for datasette-agent.
    await let_abandoned_generators_close()
    assert accountant.settlements == [("tx-0", cost(10, 5))]
    assert accountant.rollbacks == []


@pytest.mark.asyncio
async def test_a_chain_abandoned_mid_stream_is_settled(setup):
    # The agent stops a turn by leaving the loop while a response streams.
    # Before the fix nothing was settled.
    def lookup(value: str) -> str:
        return "found"

    datasette, accountant, _ = setup
    SCRIPT.append({"chunks": ["calling"], "usage": (10, 5), "tool_calls": ["lookup"]})
    SCRIPT.append({"chunks": ["a", "b", "c"]})
    model = await get_model(datasette)
    chain = model.chain("hi", tools=[lookup])
    responses = chain.responses()
    count = 0
    async for response in responses:
        count += 1
        if count == 2:
            async for _ in response:
                break
            break
        await response.text()
    await responses.aclose()
    assert accountant.closed() == ["tx-0"]
    # The second response streamed output but never reported usage, so it
    # is charged whatever was left of the reservation: the total is the
    # reservation.
    assert accountant.settlements == [("tx-0", AUTO_RESERVATION)]


@pytest.mark.asyncio
async def test_a_failed_call_in_a_group_is_charged_and_the_group_settles_once(setup):
    from datasette_llm import LLM

    datasette, accountant, _ = setup
    SCRIPT.append({"chunks": ["ok"], "usage": (10, 5)})
    SCRIPT.append(
        {"chunks": ["one", "two"], "fail_after": 1, "usage": (4, 4), "usage_first": 1}
    )
    async with LLM(datasette).group("scripted", purpose="test") as model:
        await (await model.prompt("first")).text()
        with pytest.raises(StepFailed):
            await model.prompt("second")
    assert accountant.settlements == [("tx-0", cost(10, 5) + cost(4, 4))]
    assert accountant.rollbacks == []


# ------------------------------------------------- question-ending turns


@pytest.mark.asyncio
async def test_a_chain_that_pauses_to_ask_a_question_is_settled(setup):
    # datasette-agent ends a turn that asks the user a question by raising a
    # PauseChain subclass from a tool. Before the fix this rolled the whole
    # reservation back, so a question-ending turn was free.
    class QuestionPending(llm.PauseChain):
        pass

    def ask_user(value: str) -> str:
        raise QuestionPending("Which table?")

    datasette, accountant, _ = setup
    SCRIPT.append(
        {"chunks": ["let me ask"], "usage": (20, 8), "tool_calls": ["ask_user"]}
    )
    model = await get_model(datasette)
    with pytest.raises(QuestionPending):
        async for response in model.chain("hi", tools=[ask_user]).responses():
            await response.text()
    assert accountant.settlements == [("tx-0", cost(20, 8))]
    assert accountant.rollbacks == []


@pytest.mark.asyncio
async def test_a_chain_that_pauses_before_any_model_call_is_released(setup):
    # Resuming a conversation whose pending tool call asks again: llm runs
    # the tool before calling the model, so no model call was made.
    class QuestionPending(llm.PauseChain):
        pass

    def ask_user(value: str) -> str:
        raise QuestionPending("Which table?")

    datasette, accountant, _ = setup
    model = await get_model(datasette)
    messages = [
        llm.user("hi"),
        llm.Message(
            role="assistant",
            parts=[
                llm.parts.ToolCallPart(
                    name="ask_user", arguments={"value": "x"}, tool_call_id="c1"
                )
            ],
        ),
    ]
    with pytest.raises(QuestionPending):
        async for response in model.chain(
            messages=messages, tools=[ask_user]
        ).responses():
            await response.text()
    assert SCRIPT == []
    assert accountant.closed() == ["tx-0"]
    assert accountant.settlements in ([], [("tx-0", 0)])
