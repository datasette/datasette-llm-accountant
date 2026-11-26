"""
Hook implementations for datasette-llm integration.

Implements the hooks from datasette-llm to provide:
- Auto-reservation for ungrouped prompts
- Group reservation and settlement
- Usage tracking and cost calculation
"""

import logging
from contextlib import asynccontextmanager
from typing import Optional, List, Dict
from datasette.plugins import pm
from llm.models import AsyncResponse, Usage

from .accountant import Accountant, Tx, InsufficientBalanceError
from .pricing import (
    Nanocents,
    DefaultPricingProvider,
    ModelPricingNotFoundError,
    PricingProvider,
)

logger = logging.getLogger(__name__)


class ReservationExceededError(Exception):
    """Raised when actual LLM cost exceeds the reserved amount."""

    pass


class GroupReservation:
    """
    Tracks a reservation for a group of prompts.

    Manages the reserve/settle lifecycle across multiple accountants.
    """

    def __init__(
        self,
        nanocents: Nanocents,
        accountants: List[Accountant],
        model_id: Optional[str] = None,
        purpose: Optional[str] = None,
        actor_id: Optional[str] = None,
    ):
        self.nanocents = nanocents
        self.accountants = accountants
        self.model_id = model_id
        self.purpose = purpose
        self.actor_id = actor_id
        self.transactions: List[tuple[Accountant, Tx]] = []
        self.spent_nanocents = Nanocents(0)
        self._settled = False
        # Responses already counted, so none is charged twice.
        self._accounted: set[int] = set()

    async def reserve_all(self):
        """Reserve from all accountants, rolling back on failure."""
        for accountant in self.accountants:
            try:
                tx = await accountant.reserve(
                    self.nanocents,
                    model_id=self.model_id,
                    purpose=self.purpose,
                    actor_id=self.actor_id,
                )
                self.transactions.append((accountant, tx))
            except InsufficientBalanceError:
                await self._rollback()
                raise
            except Exception as e:
                await self._rollback()
                raise Exception(f"Error reserving from accountant: {e}") from e

    async def settle_all(self):
        """Settle all accountants for the actual amount spent.

        A reservation is closed once: later calls to settle_all() or
        _rollback() do nothing.
        """
        if self._settled:
            return
        self._settled = True

        for accountant, tx in self.transactions:
            await accountant.settle(
                tx,
                self.spent_nanocents,
                model_id=self.model_id,
                purpose=self.purpose,
                actor_id=self.actor_id,
            )

    async def _rollback(self):
        """Rollback all successful reservations.

        Only for a reservation no model call has been made against. Does
        nothing if the reservation has already been settled.
        """
        if self._settled:
            return
        self._settled = True
        for accountant, tx in self.transactions:
            try:
                await accountant.rollback(tx)
            except Exception:
                pass  # Log but continue rolling back others

    def add_usage(self, nanocents: Nanocents):
        """Add usage to this reservation."""
        self.spent_nanocents = Nanocents(self.spent_nanocents + nanocents)

    async def account_response(
        self, provider: PricingProvider, model_id, response, failed=False
    ) -> bool:
        """Add the cost of one response, once. Returns False if it had
        already been counted."""
        key = id(response)
        if key in self._accounted:
            return False
        self._accounted.add(key)
        cost = await _response_cost(provider, model_id, response, failed)
        if cost is UNKNOWN_COST:
            # Charge whatever is left of the reservation, so the total
            # charged is at least the amount reserved.
            cost = Nanocents(max(self.nanocents - self.spent_nanocents, 0))
        self.add_usage(cost)
        return True

    def exceeded(self) -> bool:
        """Check if the reservation has been exceeded."""
        return self.spent_nanocents > self.nanocents


# Track active group reservations by group object id
_active_reservations: Dict[int, GroupReservation] = {}


def _get_accountants(datasette) -> List[Accountant]:
    """Get all registered accountants via the plugin hook."""
    accountants = []
    for plugin_accountants in pm.hook.register_llm_accountants(datasette=datasette):
        if plugin_accountants:
            if isinstance(plugin_accountants, list):
                accountants.extend(plugin_accountants)
            else:
                accountants.append(plugin_accountants)
    return accountants


def _get_pricing_provider(datasette) -> PricingProvider:
    """Get the pricing provider via the plugin hook, or default."""
    result = pm.hook.register_llm_accountant_pricing(datasette=datasette)
    if result is not None:
        return result
    return DefaultPricingProvider()


def _get_config(datasette) -> dict:
    """Get plugin configuration."""
    return datasette.plugin_config("datasette-llm-accountant") or {}


def _calculate_reservation_nanocents(datasette, model_id, purpose) -> Nanocents:
    """Calculate reservation amount from configuration."""
    config = _get_config(datasette)

    # Check purpose-specific config first
    purposes = config.get("purposes", {})
    if purpose and purpose in purposes:
        purpose_config = purposes[purpose]
        if "reservation_nanocents" in purpose_config:
            return Nanocents(purpose_config["reservation_nanocents"])
        elif "reservation_usd" in purpose_config:
            return Nanocents.from_usd(purpose_config["reservation_usd"])

    # Fall back to model-specific config
    models = config.get("models", {})
    if model_id in models:
        model_config = models[model_id]
        if "reservation_nanocents" in model_config:
            return Nanocents(model_config["reservation_nanocents"])
        elif "reservation_usd" in model_config:
            return Nanocents.from_usd(model_config["reservation_usd"])

    # Fall back to global default
    if "default_reservation_nanocents" in config:
        return Nanocents(config["default_reservation_nanocents"])
    elif "default_reservation_usd" in config:
        return Nanocents.from_usd(config["default_reservation_usd"])

    # Default: $0.50
    return Nanocents.from_usd(0.50)


def _is_done(response) -> bool:
    return bool(getattr(response, "_done", True))


def _output_started(response) -> bool:
    """Whether the provider had started sending anything back."""
    return bool(
        getattr(response, "_chunks", None)
        or getattr(response, "_stream_events", None)
        or getattr(response, "_tool_calls", None)
    )


# Returned by _response_cost when a response's cost cannot be known.
UNKNOWN_COST = object()


async def _response_cost(provider, model_id, response, failed: bool = False):
    """The cost to charge for one response, or UNKNOWN_COST.

    - A response with recorded token usage is charged for that usage,
      whether it completed or failed part-way.
    - A failed or cancelled response with no recorded usage costs nothing
      if the provider had sent nothing back (the request was refused), and
      is UNKNOWN_COST if it had (the provider bills for the work done, and
      we cannot tell how much).
    - A completed response that reports no usage at all, or that the
      pricing provider cannot price, is UNKNOWN_COST. It is never free.

    The reservation charges UNKNOWN_COST as whatever is left of the amount
    reserved.
    """
    if _is_done(response):
        usage = await response.usage()
    else:
        usage = Usage(
            input=getattr(response, "input_tokens", None),
            output=getattr(response, "output_tokens", None),
            details=getattr(response, "token_details", None),
        )
    if usage.input is None and usage.output is None:
        if failed and not _output_started(response):
            return Nanocents(0)
        logger.warning(
            "No token usage was reported for a %s response from %r: "
            "charging the rest of the reservation",
            "failed" if failed else "completed",
            model_id,
        )
        return UNKNOWN_COST
    try:
        cost = await provider.calculate_cost_from_response(model_id, usage, response)
    except Exception as error:  # noqa: BLE001 - any pricing failure
        logger.error(
            "Could not price a response from %r (%s): charging the rest of "
            "the reservation",
            model_id,
            error,
        )
        return UNKNOWN_COST
    if cost is None:
        return UNKNOWN_COST
    return Nanocents(cost)


def _response_from_traceback(error: BaseException) -> Optional[AsyncResponse]:
    """The llm response a model call failed inside, if there was one.

    datasette-llm runs the whole call inside ``await model.prompt()`` and
    only hands the response over once it has completed, so when a call
    fails or is cancelled part-way the response object (and the usage it
    recorded) is only reachable from the frames the error passed through.
    """
    tb = error.__traceback__
    found = None
    while tb is not None:
        candidate = tb.tb_frame.f_locals.get("self")
        if isinstance(candidate, AsyncResponse):
            found = candidate
        tb = tb.tb_next
    return found


async def _check_priced(provider: PricingProvider, model_id: str) -> None:
    """Refuse, before anything is reserved, a model the provider says it
    cannot price."""
    supported = await provider.supported_models()
    if supported is not None and model_id not in supported:
        raise ModelPricingNotFoundError(
            f"Model {model_id!r} has no price, so it cannot be used while "
            "LLM spending is being accounted for"
        )


def llm_prompt_context(datasette, model_id, prompt, purpose, actor):
    """
    Wrap prompt execution with accounting.

    For grouped prompts: creates reservation on first prompt, tracks usage.
    For ungrouped prompts: auto-reserves, executes, settles.
    """
    accountants = _get_accountants(datasette)

    if not accountants:
        # No accountants registered, just pass through
        return None

    provider = _get_pricing_provider(datasette)

    @asynccontextmanager
    async def accounting_wrapper(result):
        group = result.group
        actor_id = actor.get("id") if actor else None

        await _check_priced(provider, model_id)

        if group is not None:
            # Part of a group - use/create group's reservation
            group_id = id(group)

            # Create reservation on first prompt in group
            if group_id not in _active_reservations:
                nanocents = _calculate_reservation_nanocents(
                    datasette, model_id, purpose
                )
                reservation = GroupReservation(
                    nanocents,
                    accountants,
                    model_id=model_id,
                    purpose=purpose,
                    actor_id=actor_id,
                )
                await reservation.reserve_all()
                _active_reservations[group_id] = reservation

            reservation = _active_reservations.get(group_id)

            try:
                yield
            except BaseException as error:
                # The call failed or was cancelled. Count what it cost; the
                # group settles everything when it exits.
                failed = _response_from_traceback(error)
                if reservation and failed is not None:
                    await reservation.account_response(
                        provider, model_id, failed, failed=True
                    )
                raise

            # Track usage via on_done callback. result.on_response_done()
            # handles both direct prompts and every response in a chain.
            if reservation:

                async def track_group_usage(response):
                    await reservation.account_response(provider, model_id, response)

                    if reservation.exceeded():
                        raise ReservationExceededError(
                            f"Cost {reservation.spent_nanocents} nanocents "
                            f"exceeds reservation of {reservation.nanocents} nanocents"
                        )

                await result.on_response_done(track_group_usage)

        else:
            # Not part of a group - auto-reserve for this single prompt
            config = _get_config(datasette)

            # Get auto-reservation amount (smaller default for single prompts)
            raw = config.get("auto_reservation_nanocents")
            if raw is not None:
                auto_nanocents = Nanocents(raw)
            else:
                auto_usd = config.get("auto_reservation_usd", 0.10)  # Default: $0.10
                auto_nanocents = Nanocents.from_usd(auto_usd)

            # Create a single-prompt reservation
            reservation = GroupReservation(
                auto_nanocents,
                accountants,
                model_id=model_id,
                purpose=purpose,
                actor_id=actor_id,
            )
            await reservation.reserve_all()

            if result.is_chain:
                # datasette-llm keeps this context open until the chain
                # iterator finishes, however it finishes: completed, failed,
                # paused by a tool (an agent asking the user a question),
                # or closed early (an agent turn being stopped). Every way
                # out settles once for every response the chain produced.
                try:
                    yield
                finally:
                    try:
                        for response in result.responses:
                            await reservation.account_response(
                                provider,
                                model_id,
                                response,
                                failed=not _is_done(response),
                            )
                    finally:
                        if result.responses:
                            await reservation.settle_all()
                        else:
                            # No model call was made, e.g. a resumed chain
                            # whose pending tool paused again.
                            await reservation._rollback()
                return

            try:
                yield
            except BaseException as error:
                # datasette-llm runs a direct prompt to completion inside
                # this context, so a provider error or a cancellation lands
                # here. Settle what the call cost; release the reservation
                # only if no call was made.
                failed = _response_from_traceback(error)
                try:
                    if failed is not None:
                        await reservation.account_response(
                            provider, model_id, failed, failed=True
                        )
                finally:
                    if reservation.spent_nanocents > 0:
                        await reservation.settle_all()
                    else:
                        await reservation._rollback()
                raise

            # Settle via on_done so returning a streaming response is not
            # blocked by accounting.
            if result.response:

                async def track_and_settle(response):
                    try:
                        await reservation.account_response(provider, model_id, response)
                    finally:
                        await reservation.settle_all()

                await result.response.on_done(track_and_settle)
            else:
                await reservation._rollback()

    return accounting_wrapper


def llm_group_exit(datasette, group):
    """
    Settle the reservation when a group exits.

    Called by datasette-llm after all responses in the group have been
    forced to complete. Returns a coroutine that datasette-llm will await.
    """
    group_id = id(group)
    reservation = _active_reservations.pop(group_id, None)
    if reservation:
        # Return coroutine for datasette-llm to await
        return reservation.settle_all()
    return None


async def llm_filter_models(datasette, models, actor, purpose):
    """
    Filter out models that don't have pricing data.

    When accountants are registered, models without pricing can't be
    accounted for, so they shouldn't be available.
    """
    accountants = _get_accountants(datasette)
    if not accountants:
        return None

    provider = _get_pricing_provider(datasette)
    supported = await provider.supported_models()
    if supported is None:
        return models
    return [model for model in models if model.model_id in supported]
