"""The Uffici platform adapter for Hermes.

A format translator and nothing else: a brief becomes one inbound message, each
send becomes a post, the turn's end becomes a done, a cancel becomes Hermes's
own ``/stop``. It holds no policy and no memory. The agent's Uffici tools it
offers Hermes are the platform's catalog, and every call goes back through the
companion (``platform_tools.py``) — the companion holds every connection and
every secret, which is what keeps this file small enough to read.

🔴 Authorization is DELEGATED, never absent. The companion authenticates the
local wire with a token before a frame is delivered, and the platform decided
which agent is a participant before it rang. Hermes's default-deny allowlist
would therefore be asking the wrong question, so this adapter declares
``authorization_is_upstream`` — the same declaration, for the same reason, that
the bundled a2a adapter makes. It never sets an allow-all environment variable
and never carries an allowlist of its own.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType, ProcessingOutcome
from gateway.session import build_session_key

from . import hermes_queue, log_shipping
from .budget import BudgetUnavailable, context_budget_tokens, resolve_share, resolve_window_tokens
from .calls import CallClient
from .context import render_context
from .drift import read_drift
from .files import (
    FEATURE_FILES,
    MAX_POST_ATTACHMENTS,
    PREFETCH_MAX_BYTES,
    FileTools,
    display_name,
    inbound_media,
    not_attached,
)
from .hint import PLATFORM_HINT
from .log_shipping import LogFlusher, UfficiLogHandler, install, shared_handler
from .memory import (
    FEATURE_MEMORY,
    FEATURE_RECALL_TRIGGER,
    MemoryTools,
    publish,
    report_memory_drift,
    withdraw,
)
from .platform_tools import FEATURE_TOOLS, FEATURE_TOOLS_RERUN, PlatformTools, on_post_tool_call
from .render import cause_author, render_context_changed, render_entries, render_reason
from .support import SUPPORTED_RANGE, harness_support
from .wire_client import (
    WireClient,
    WireConfigError,
    describe_frame,
    env_reader,
    resolve_address,
    resolve_token,
)

logger = logging.getLogger(__name__)

#: ``off`` keeps Hermes's log lines and the plugin's on this machine (#2265).
LOG_SHIPPING_ENV = "UFFICI_LOG_SHIPPING"

#: The platform's name, in `config.yaml`, in the registry and on the wire.
PLATFORM_NAME = "uffici"

#: How long the window probe may take — Hermes's resolver may ask a provider (#2230).
WINDOW_PROBE_TIMEOUT_SECONDS = 60.0

#: How long reading the harness's drift may take (#2406). Past it the hello reports every
#: kind unread — drift is a signal, and never holds a connection.
DRIFT_READ_TIMEOUT_SECONDS = 10.0
#: How long the brief waits for Hermes's lookup, routing and transcript read before it answers
#: ``fresh`` (#2414): the ack and every later frame on the wire wait on it.
SESSION_READ_TIMEOUT_SECONDS = 2.0

#: What a plugin that was not installed from a release says it is (#2236).
DEV_VERSION = "0.0.0-dev"

#: The release manifest, which the release writes beside this package with the tag's
#: version stamped in (`.github/workflows/release.yml`, "Package").
MANIFEST_NAME = "uffici-plugin.json"

#: The wire's bound on `pluginVersion` (`hello.schema.json`).
_VERSION_RE = re.compile(r"^\S{1,64}$")


def plugin_version(package_dir: Path | None = None) -> str:
    """This plugin's installed version, sent in ``hello`` (#2236).

    🔴 Read from the release's own manifest, never a constant: every release reported
    ``0.1.0`` while ``v0.3.0`` was installed, and an "out of date" notice built on that
    would have been wrong for every agent. A source checkout has no stamped manifest
    beside the package — the tracked one says ``0.0.0`` and sits at the project root —
    and says so as :data:`DEV_VERSION`.
    """
    directory = package_dir if package_dir is not None else Path(__file__).resolve().parent
    try:
        stamped = json.loads((directory / MANIFEST_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return DEV_VERSION
    version = str(stamped.get("version") or "") if isinstance(stamped, dict) else ""
    if version in ("", "0.0.0") or not _VERSION_RE.match(version):
        return DEV_VERSION
    return version


#: 🔴 Every conversation is a ``dm``. Hermes keys a ``dm`` with a ``chat_id`` on
#: that id alone, so one Uffici conversation is one Hermes session however many
#: people and agents write in it — which is what the transcript already is. A
#: ``group`` would key per user and split one conversation into a session per
#: participant, each seeing a different half of it.
CHAT_TYPE = "dm"

#: How long to wait after the harness says a turn is over before telling the
#: platform, restarted by any reply that arrives in the meantime.
#:
#: 🔴 Because `on_processing_complete` is NOT a reliable "the turn is over"
#: signal. Hermes's own log says so — "Normal final-send NOT suppressed despite
#: active stream consumer" — and measured against a real harness the final reply
#: landed about two seconds AFTER the completion hook had already fired. Closing
#: on the hook alone therefore threw away the answer to the first turn of every
#: session: the companion recorded `empty`, and the real reply arrived for a
#: request that no longer existed.
#:
#: The cost is that the platform learns a turn ENDED a couple of seconds late.
#: It does not delay a single reply — posts go out the moment they are produced
#: — so what it actually delays is the offset advancing. Losing a member's
#: answer is much worse than that.
DONE_SETTLE_SECONDS = 2.5

#: The same window, for a turn that has produced NOTHING yet.
#:
#: 🔴 Asymmetric on purpose. The window above is sized for "the replies have
#: stopped" — once one has arrived, the turn is demonstrably producing and each
#: post restarts the clock. The risk of closing early is highest in the opposite
#: case, where nothing has arrived and there is no evidence either way, and that
#: is the case 2.5s got wrong: on a COLD harness — CI, where Hermes is still
#: registering tools and probing model metadata when the first brief lands — the
#: first turn's reply came about three seconds after the completion hook. The
#: plugin closed at 2.5s as `empty`, forgot the request, and Hermes's answer was
#: then dropped with "no open request for conversation …". A member's answer,
#: lost, and reported to the platform as a turn that said nothing.
#:
#: The cost of being wrong the other way is that a genuinely empty turn's CLOSE
#: is late by this much — the offset advances a few seconds later, and no reply
#: is delayed by it at all. That is the cheaper mistake, by a wide margin.
EMPTY_SETTLE_SECONDS = 15.0

#: Hermes's reasons on a session it FORCE-interrupted because a drain timed out
#: (``gateway/run_shutdown.py``, ``_mark_running_sessions_resume_pending``).
#:
#: 🔴 #2306. Hermes marks every running session ``resume_pending`` before it drains,
#: and clears the mark from each one that finished once the drain completes; when the
#: drain times out it marks again and interrupts. So by the time the wire goes, a
#: session still carrying one of these reasons is a turn the restart CUT, never one it
#: let finish (#2300) — and that turn is still owed: the companion redelivers it.
#: ``restart_interrupted`` is Hermes's crash recovery at the next boot, not a drain,
#: and never reaches a disconnect. Pinned against the real Hermes by
#: ``dev/hermes_contract.py``.
SHUTDOWN_INTERRUPT_REASONS = frozenset({"restart_timeout", "shutdown_timeout"})

#: Hermes's replies for a turn its agent NEVER ran (``gateway/run.py``,
#: ``_normalize_empty_agent_response``): a drain or a ``/stop`` interrupted it before
#: the first model call returned, and Hermes tells the person to send the message again.
#:
#: 🔴 #2306. On Uffici the platform holds the message and delivers it again itself, so
#: the sentence is wrong to the person — the #2247 reasoning, for the notice Hermes
#: sends through ``send`` instead of ``send_private_notice`` — and it is not an
#: answer: posting it made a cut turn look ``answered``. It is never posted, and a turn
#: that produced only this closes as ``error``, not ``empty``, so the platform does not
#: count the message as handled. Exact strings, pinned against the real Hermes by
#: ``dev/hermes_contract.py`` so a reworded release fails the probe rather than this
#: list silently matching nothing.
HERMES_UNPROCESSED_REPLIES = frozenset(
    {
        "⚠️ Your message was interrupted before processing started "
        "(likely by a recent /stop). Please send it again.",
        "⚠️ Your message wasn't processed (the previous turn was still "
        "being cleaned up). Please send it again.",
    }
)

#: Hermes 0.22+'s notices from its durable input queue (``gateway/session_ingress.py``),
#: sent through ``send`` like a reply. None is the agent's answer, and none is posted.
#:
#: 🔴 #3124. The first two say the message is SAVED and will be answered — the turn is still
#: owed, so they change nothing: the close waits for Hermes's queue to run it. The rest say
#: it will NOT be answered here, and a turn that produced only those closes as ``error``,
#: like ``HERMES_UNPROCESSED_REPLIES``. Exact strings and prefixes, pinned against the real
#: Hermes by ``dev/hermes_contract.py`` so a reworded release fails the probe.
HERMES_SAVED_NOTICES = frozenset(
    {
        "⏳ Hermes is restarting — your message is saved and will be answered when it is back.",
        "⏳ Your message is saved and will be answered when the work running in this "
        "conversation finishes.",
    }
)
HERMES_UNANSWERED_NOTICES = frozenset(
    {
        "⏳ Too many messages are already waiting in this conversation; send this again "
        "after the current reply.",
        "⏸️ This conversation is paused: a previous turn did not finish when Hermes "
        "restarted, and only you know whether to send it again. Your message is saved. "
        "Send /discard to drop the lost turn and continue (it is not re-run), or /reset to "
        "start a fresh conversation.",
    }
)
HERMES_UNANSWERED_NOTICE_PREFIXES = (
    "⚠️ Hermes refused this message (",
    "⚠️ Hermes did not answer this message (",
    "⏸️ This conversation is paused: a queued message could not be re-authorized (",
)


def hermes_queue_notice(text: str) -> str | None:
    """What one of Hermes's own replies says, when it is not the agent's answer.

    ``"saved"``: the message waits in Hermes's queue and will be answered. ``"unanswered"``:
    it will not be answered here — a queue refusal, or a never-processed "send it again"
    (#2306). None: the agent's reply.
    """
    stripped = text.strip()
    if stripped in HERMES_SAVED_NOTICES:
        return "saved"
    if (
        stripped in HERMES_UNPROCESSED_REPLIES
        or stripped in HERMES_UNANSWERED_NOTICES
        or stripped.startswith(HERMES_UNANSWERED_NOTICE_PREFIXES)
    ):
        return "unanswered"
    return None


#: How often a close that found Hermes still working on the turn looks again.
#:
#: 🔴 The settle window above is a guess about when replies STOP; it cannot see a turn
#: that has not STARTED. `on_processing_complete` fires when Hermes's message handler
#: returns, and on some paths that is before the agent has run at all — during the
#: startup restore the message is queued and the handler returns at once, and a message
#: for a busy session is merged into the running turn (#2164). So once the window has
#: elapsed, the close also waits for Hermes itself to say the session is idle
#: (`_harness_busy`). Bounded by the platform, not here: the request's deadline expires
#: it, and the companion's cancel ends the wait.
BUSY_RECHECK_SECONDS = 1.0

#: The longest a close waits on Hermes's busy state before closing anyway.
#:
#: 🔴 A backstop, not the bound anyone should meet: the platform's deadline expires
#: the request long before this and the companion's cancel ends the wait. It exists
#: for the case nothing else covers — a Hermes internal left set (a stale guard, a
#: restore flag that never cleared) would otherwise hold the request and its maps
#: for the life of the process.
BUSY_MAX_SECONDS = 900.0

#: How often to check whether the harness has become able to answer.
READY_POLL_SECONDS = 0.25

#: How long to wait for that before saying so. Generous: a cold harness loading
#: a model legitimately takes a while, and the companion holds its rings the
#: whole time — a late attach costs a slow first turn, a premature one costs the
#: turn itself.
READY_TIMEOUT_SECONDS = 180.0

#: The wire's own bound on a post's text (`post.schema.json`).
#: 🔴 The platform bounded the INBOUND brief to the budget this plugin declared;
#: it did not bound the harness's reply. A frame past this is refused by the
#: companion's validating decoder as `malformed_frame`, which closes the
#: connection — so an over-long reply would cost the whole conversation.
POST_TEXT_MAX = 131072

#: How many closed request ids to remember, so a late lifecycle hook can be
#: told from a request that never existed. Bounded: this is a daemon.
CLOSED_MEMORY = 256

#: What the agent is told when Hermes asks a person to approve a command (#2164).
#:
#: 🔴 Wave 1 has no approval surface: the tool call and its approval arrive in stage 3
#: (#2125, #2128). Hermes relays this text inside the BLOCKED result the model reads,
#: so it is written TO the agent, and it asks for an answer rather than silence — the
#: person must always learn something (#1958 decision 32).
APPROVAL_UNAVAILABLE_REASON = (
    "Uffici cannot ask a person to approve a command yet, so nobody was asked and it did "
    "not run. Answer the person now with what you can do without it, and say that you "
    "could not run it here"
)

#: The header the opener is placed under, so the model can tell recalled history
#: from what was said this turn.
OPENER_HEADER = "[Uffici] Earlier in this conversation:"

#: The companion's word for "a post may carry a question" (#2232), in its hello.
FEATURE_QUESTION = "question"

#: The companion's word for "a restarted harness process is handed again every request
#: its predecessor had accepted" (#2234, #2273), in its hello.
FEATURE_REDELIVERY = "redelivery"

#: What this plugin asks the companion to do for Hermes (#2674): prefetch a brief's
#: attachments into the workspace, so a person's file is a local file Hermes can show the
#: model. The budget is the plugin's, justified beside ``PREFETCH_MAX_BYTES``.
#: ``brainRecall`` (#4165): every recall reaches the agent's own brain too, where
#: Uffici answers it; a hit from it names level ``brain``.
CAPABILITIES = {"prefetchAttachments": {"maxBytes": PREFETCH_MAX_BYTES}, "brainRecall": True}

#: How long Hermes's startup resume waits for the companion's hello before deciding.
HELLO_WAIT_SECONDS = 10.0

#: How long ``connect`` waits for the withdrawal of a previous process's queued briefs
#: (#3125). With ``HELLO_WAIT_SECONDS`` it stays under Hermes's own connect bound (30 s,
#: ``_PLATFORM_CONNECT_TIMEOUT_SECS_DEFAULT``), pinned by ``dev/hermes_contract.py``: a
#: connect past that is handed to Hermes's reconnect watcher and boot goes on without it.
WITHDRAWAL_WAIT_SECONDS = 10.0

#: What this PROCESS has done once (#3125 review): a previous process's rows exist only
#: until the first withdrawal finishes, so every later connect and hello skips it.
_PROCESS: dict[str, bool] = {"replays_withdrawn": False}

#: The ``is_connected`` refusals already said, so a status display polling it says each once.
_UNCONFIGURED_SAID: set[str] = set()

#: What the wire admits for a question (`post.schema.json`): an id the answer can name,
#: at most ten choices of at most 200 characters. A question outside these bounds is
#: asked in plain text instead — never clipped, which would offer the person choices
#: the harness did not.
QUESTION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,200}$")
QUESTION_MAX_CHOICES = 10
QUESTION_CHOICE_MAX_CHARS = 200

#: Who can answer a question: a person, never another agent or the platform.
PERSON_AUTHORS = frozenset({"member", "correspondent"})


class UfficiAdapter(BasePlatformAdapter):
    """One conversation service, many conversations, over one local wire."""

    supports_code_blocks = True

    def __init__(
        self, config: PlatformConfig, *, get_env=None, connect_fn=None, plugin_ctx=None
    ) -> None:
        super().__init__(config, Platform(PLATFORM_NAME))
        # 🔴 Hermes's own operational notices ("No home channel is set …") go to
        # `send_private_notice`, never `send` (#2102). With the default `public`
        # they arrive through `send` exactly like a reply, and became the agent's
        # post to a person. Set unless the operator chose otherwise.
        extra = getattr(config, "extra", None)
        if extra is None:
            # No `extra` at all is the case that matters most: without the key
            # Hermes reads `public` and #2102 is back.
            extra = {}
            config.extra = extra
        if isinstance(extra, dict):
            extra.setdefault("notice_delivery", "private")
        # 🔴 Hermes's restart and shutdown notice ("⚠️ Hermes is restarting — your current task
        # will be interrupted … send any message …") goes to every active chat through `send`, and
        # landed in the conversation as the agent's own message (#2247) — telling the person
        # to do what the platform already does, since it redelivers the request itself
        # (#2234). Hermes gates it per platform, on this very config object (the runner
        # hands its own `PlatformConfig` to the adapter). Forced, not defaulted: there is no
        # reading of that notice that is right on Uffici, and Hermes's loader leaves no way
        # to tell an operator's `true` from its own default.
        config.gateway_restart_notification = False
        self._get_env = get_env or env_reader()
        self._connect_fn = connect_fn
        #: Reads the harness's drift for each hello (#2406); a seam for the tests.
        self._drift_reader: Callable[[str], dict[str, list[str]]] = read_drift
        self._client: WireClient | None = None
        self._runner: Any = None
        self._ready_runner: Any = None

        #: conversation id → the request currently open on it. A send with no
        #: entry here has nowhere to go and is dropped rather than guessed at.
        self._open_request: dict[str, str] = {}
        #: request id → conversation id, for the frames that name only a request.
        self._conversation_of: dict[str, str] = {}
        #: request id → how many posts it has produced, which decides `answered`
        #: versus `empty` when the turn ends.
        self._posts: dict[str, int] = {}
        #: requests waiting for their opener before the event is handed over.
        self._awaiting_opener: dict[str, dict[str, Any]] = {}
        #: request id → Hermes's session key for its conversation, which is what the
        #: busy probe asks about.
        self._session_key_of: dict[str, str] = {}
        #: requests whose close is waiting for the replies to stop.
        self._settling: dict[str, Any] = {}
        #: the outcome the harness reported for each settling request, so a
        #: restart does not lose it.
        self._settling_outcome: dict[str, ProcessingOutcome] = {}
        #: requests whose turn Hermes reported as never run (#2306) — see
        #: HERMES_UNPROCESSED_REPLIES. Bounded like the other per-request maps: forgotten
        #: with the request.
        self._unprocessed: set[str] = set()
        #: Each request's deliveries into Hermes's durable queue (Hermes 0.22+): the
        #: ``message_id`` its brief carried (``<requestId>~<token>``, a fresh token each time,
        #: so a redelivery is never refused as a changed retry of a recorded id), and any
        #: Hermes still held from before a restart.
        self._deliveries: dict[str, set[str]] = {}
        #: Requests whose close waits on Hermes's queue, not on a completion hook: nothing
        #: says yet that the turn ended, so a disconnect never closes them `answered`.
        self._provisional: set[str] = set()
        #: Deliveries withdrawn from Hermes (#3125): a cancelled request's, and each brief from
        #: a previous process cancelled before Hermes replayed it. A reply or a completion from
        #: one is dropped, never posted to whatever request is open then. Kept across a
        #: disconnect — Hermes's queue outlives a connection — and bounded, in insertion order,
        #: like ``_closed``.
        self._withdrawn: dict[str, None] = {}
        #: request id → the deliveries Hermes held for it when its ``resetSession`` brief
        #: arrived (#3125): the reset is skipped, and the reconcile counts them as held even
        #: if Hermes finished running them in between.
        self._held_before_reset: dict[str, set[str]] = {}
        #: The withdrawal of a previous process's queued briefs, while it runs: a brief's
        #: reconcile waits for it, so a row being cancelled is never read as held.
        self._replay_withdrawal: Any = None
        #: requests this adapter has already closed — by a cancel, or by a
        #: refusal after the fresh ack. 🔴 A second terminal frame for one of
        #: these would be a transition the companion's state machine does not
        #: have, and `on_processing_complete` firing after a cancel would report
        #: `empty` for a turn that actually answered (its post count is gone).
        # 🔴 A dict, not a set, for its INSERTION ORDER. `set.pop()` removes an
        # arbitrary element — as likely the id just added as the oldest — so the
        # bound held while the guarantee did not (#2024). The companion's mirror
        # of this memory is a FIFO ring, and `docs/local-wire.md` describes the
        # two as the same mechanism.
        self._closed: dict[str, None] = {}
        #: The call tunnel (#2028): platform operations through the companion,
        #: matched to their results by callId — the log push (#2265) and the
        #: agent's tools (#2350) ride it.
        self._calls = CallClient(self._send)
        #: What the attached companion can carry beyond every v1 companion (#2232).
        self._companion_features: frozenset[str] = frozenset()
        #: The workspace the companion's hello named (#2674), when it carries ``files``: every
        #: ``localPath`` on the wire is relative to it.
        self._workspace: Path | None = None
        #: request id → the files and the notes about files its next post carries (#2674).
        self._outbox: dict[str, dict[str, list]] = {}
        #: Whether a companion hello has arrived, so a decision that reads the features
        #: waits for them rather than reading an empty set (#2273).
        self._hello_seen: Any = None
        #: conversation id → the question a turn asked through the card and is waiting
        #: on: Hermes's clarify id, its session key, and the request that asked (#2232).
        self._pending_questions: dict[str, dict[str, str]] = {}
        #: request that asked → request whose brief carried the answer. The turn that
        #: asked keeps running after the answer, so its completion closes the LATER one.
        self._continues: dict[str, str] = {}
        #: Hermes's log lines and this plugin's, for the companion to ship (#2265). The
        #: process's one handler (#2313), already capturing since the plugin loaded, so
        #: its queue survives a reconnect and a second adapter; none at all when
        #: UFFICI_LOG_SHIPPING=off.
        self._log_handler: UfficiLogHandler | None = (
            shared_handler() if log_shipping_on(self._get_env) else None
        )
        self._log_flusher: Any = None
        #: The flusher the task above runs, kept so a disconnect can finish it (#2313).
        self._log_flusher_obj: LogFlusher | None = None
        #: The agent's Uffici tools as Hermes tools (#2350): registered through the plugin's
        #: own context, each call forwarded on the request open on the conversation the call
        #: was made in. Inert without the companion's ``tools`` feature.
        #: The two file tools and the upload behind a reply's files (#2674): offered while
        #: the companion carries ``files`` and the catalog lists the platform's file tools.
        self._files = FileTools(
            getattr(plugin_ctx, "register_tool", None),
            call=self._calls.call,
            request_for=self._open_request.get,
            available=lambda: FEATURE_FILES in self._companion_features,
            workspace=lambda: self._workspace,
            attached=self._collect_attachment,
        )
        self._tools = PlatformTools(
            getattr(plugin_ctx, "register_tool", None),
            call=self._calls.call,
            request_for=self._open_request.get,
            enabled=lambda: FEATURE_TOOLS in self._companion_features,
            # 🔴 `uffici_rerun` only beside `tools` (#2454): a re-run is a tool call.
            rerun_enabled=lambda: {FEATURE_TOOLS, FEATURE_TOOLS_RERUN} <= self._companion_features,
            on_catalog=self._files.on_catalog,
        )
        #: The agent's Uffici memory: the four tools, registered through the same plugin
        #: context while the companion announces ``memory``, and the prefetch Hermes's
        #: memory provider reaches through the process-global rendezvous.
        self._memory = MemoryTools(
            getattr(plugin_ctx, "register_tool", None),
            call=self._calls.call,
            request_for=self._open_request.get,
            available=lambda: FEATURE_MEMORY in self._companion_features,
            recall_trigger=lambda: FEATURE_RECALL_TRIGGER in self._companion_features,
            # Read from Hermes's prefetch thread: never CREATE the event there.
            # One read: `disconnect` may reset it to None on the loop between two.
            connected=lambda: (seen := self._hello_seen) is not None and seen.is_set(),
        )
        #: The last conversation a brief named — what the catalog is asked for on `ready`.
        #: Kept across reconnects on purpose: the catalog is the agent's, and a reconnect is
        #: exactly when it may have moved.
        self._known_conversation: str | None = None
        #: requests whose admission waits on the catalog refresh in flight (#2350).
        self._admitting: set[str] = set()

    # ---------------------------------------------------------------- policy

    @property
    def authorization_is_upstream(self) -> bool:
        """🔴 See the module docstring. Delegated, not absent."""
        return True

    # ---------------------------------------------------------------- lifecycle

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        # 🔴 Hermes calls this again on its own reconnect path. Without stopping
        # the previous client first, two loops read the same wire and every
        # brief is handled twice — two admits, two acks — while the orphaned
        # task reconnects for the life of the process.
        await self.disconnect()

        try:
            address = resolve_address(self._get_env)
            token = resolve_token(self._get_env)
            # 🔴 Off the event loop: Hermes's resolver may ask a provider over HTTP
            # (#2230), and this coroutine runs on the gateway's own loop.
            try:
                window = await asyncio.wait_for(
                    asyncio.to_thread(resolve_window_tokens, self._get_env, self._window_probes()),
                    WINDOW_PROBE_TIMEOUT_SECONDS,
                )
            except TimeoutError as exc:
                # Hermes's resolver can ask a provider; one that hangs costs a retry of the
                # connect, never a gateway start that waits for ever.
                raise BudgetUnavailable(
                    "Hermes did not report its context window in time; the next connect asks again"
                ) from exc
            budget = context_budget_tokens(window, resolve_share(self._get_env))
        except (WireConfigError, BudgetUnavailable) as exc:
            # The message names what is missing and how to supply it, and carries
            # no path and no token: these refusals are read from a log.
            logger.error("uffici: cannot start — %s", exc)
            return False

        harness_version = self._harness_version()
        support = harness_support(harness_version)
        if support.get("supported") is False:
            # 🔴 Said, never refused (#2414): the hello carries the same verdict, and
            # `uffici doctor` shows it. An untested Hermes can misbehave without an error.
            logger.warning(
                "uffici: Hermes %s is outside the versions this plugin supports (%s); "
                "it connects, but may misbehave without an error",
                harness_version,
                SUPPORTED_RANGE,
            )
        self._client = WireClient(
            address=address,
            token=token,
            harness_version=harness_version,
            plugin_version=plugin_version(),
            budget_tokens=budget,
            drift=self._read_drift,
            harness_support=support,
            capabilities=CAPABILITIES,
            connect_fn=self._connect_fn or _default_connect,
            on_frame=self._on_frame,
            on_disconnected=self._calls.fail_all,
            # 🔴 Readiness is announced per CONNECTION, not once per process.
            # The companion forgets an attached plugin when the connection ends,
            # so a reconnect has to say `ready` again — and the frame can only
            # go out once there is a connection to carry it, which is what this
            # callback means.
            on_connected=self._on_companion_hello,
        )
        logger.info(
            "uffici: connecting over %s, budget %d token(s), reconnect=%s",
            address.describe(),
            budget,
            is_reconnect,
            extra={
                "transport": address.describe(),
                "budgetTokens": budget,
                "isReconnect": is_reconnect,
            },
        )
        self._runner = _spawn(self._client.run())
        self._tools.bind_loop(asyncio.get_running_loop())
        self._memory.bind_loop(asyncio.get_running_loop())
        self._files.bind_loop(asyncio.get_running_loop())
        publish(self._memory.prefetch)
        # The setup's memory keys are Hermes-wide and anyone can change them: say so in the
        # machine's log when they no longer hold.
        report_memory_drift()
        if self._log_handler is not None:
            # 🔴 On the ROOT logger, never changing its level; the flusher pushes only
            # while no call is in flight.
            install(self._log_handler)
            self._log_flusher_obj = LogFlusher(self._log_handler, self._calls)
            self._log_flusher = _spawn(self._log_flusher_obj.run())
        await self._withdraw_replays_before_recovery()
        return True

    async def _withdraw_replays_before_recovery(self) -> None:
        """Hold ``connect`` until a previous process's queued briefs are withdrawn (#3125).

        🔴 Hermes's startup recovery replays queued rows only after every adapter's cold
        connect has returned (``_start_impl``: the connects, then ``_start_finish_wiring``,
        which runs ``recover_gateway_native_sessions``) — pinned by ``dev/hermes_contract.py``.
        Withdrawn on the hello's own task alone, the replay could claim a row first and the
        model ran twice. So the connect waits, bounded: for the hello, which says whether the
        companion redelivers, then for the withdrawal. Nothing to withdraw, or a process that
        already withdrew, costs no wait; a hello that never comes leaves Hermes's replay as the
        only thing that answers (the startup resume decline's same rule). A queue that cannot
        be read NOW is "not known", never "nothing" (#3125 review): the connect still waits,
        and the hello's withdrawal reads it again.
        """
        if _PROCESS["replays_withdrawn"]:
            return
        queues = await hermes_queue.read_platform_queues(self, PLATFORM_NAME)
        if queues is not None and not any(queue.replayed() for queue in queues):
            _PROCESS["replays_withdrawn"] = True
            return
        try:
            await asyncio.wait_for(self._hello_event().wait(), HELLO_WAIT_SECONDS)
        except TimeoutError:
            logger.warning(
                "uffici: no companion hello within %.0fs; Hermes replays the briefs it still "
                "holds from before its restart",
                HELLO_WAIT_SECONDS,
            )
            return
        task = self._replay_withdrawal
        if task is None:
            return
        try:
            await asyncio.wait_for(asyncio.shield(task), WITHDRAWAL_WAIT_SECONDS)
        except TimeoutError:
            logger.warning(
                "uffici: withdrawing the briefs Hermes holds from before its restart took "
                "over %.0fs; connecting without waiting for it",
                WITHDRAWAL_WAIT_SECONDS,
            )
        except Exception:  # noqa: BLE001 — never fatal to a connect
            return

    async def _read_drift(self) -> dict[str, list[str]]:
        """The harness's drift for the hello (#2406), off the gateway's loop: reading
        Hermes's gateway configuration may discover plugins. Never raises, never waits
        past its bound — a timeout reports every kind unread, never clean."""
        try:
            return await asyncio.wait_for(
                asyncio.to_thread(self._drift_reader, PLATFORM_NAME),
                DRIFT_READ_TIMEOUT_SECONDS,
            )
        except Exception as exc:  # noqa: BLE001 — drift never stops a connect
            logger.info("uffici: harness drift not read (%s)", type(exc).__name__)
            return {}

    async def _on_companion_hello(self, frame: dict[str, Any]) -> None:
        """The wire is up. Announce readiness once the harness can answer.

        🔴 On its own task, because this runs inside the client's read loop —
        waiting here would stop the plugin reading the very frames it is about
        to ask for.
        """
        features = frame.get("features") if isinstance(frame, dict) else None
        self._companion_features = frozenset(
            str(name) for name in (features or []) if isinstance(name, str)
        )
        self._workspace = _workspace_of(frame, self._companion_features)
        self._hello_event().set()
        if not _PROCESS["replays_withdrawn"]:
            if FEATURE_REDELIVERY in self._companion_features:
                # 🔴 #3125: before Hermes's startup recovery replays them — `connect` waits
                # for this task — on its own task, because this runs inside the read loop.
                self._replay_withdrawal = _spawn(self._withdraw_hermes_replays())
            else:
                # Hermes's replay is what answers them for this companion: nothing to do,
                # now or on a later hello.
                _PROCESS["replays_withdrawn"] = True
        self._memory.sync()
        self._tools.sync_rerun()
        self._files.sync()
        runner, self._ready_runner = self._ready_runner, None
        if runner is not None:
            runner.cancel()
        self._ready_runner = _spawn(self._announce_ready_when_able())

    @property
    def calls(self) -> CallClient:
        """The call tunnel: one platform operation per call, through the companion."""
        return self._calls

    def harness_is_ready(self) -> bool:
        """Whether Hermes has wired this adapter up enough to answer.

        🔴 The message handler is the real signal, and Hermes says so itself:
        without one, "every inbound message is discarded" on an adapter that is
        otherwise connected and can send. The session store matters too — the
        fresh-versus-resumed decision reads it — but its absence costs a wrong
        `fresh`, not a lost turn, so it is not part of the gate.

        🔴 And not while the runner is restoring its sessions at boot (#2164): a
        message that arrives then is QUEUED, reported complete at once, and run
        later — the first ring of every real-provider run closed `empty` that way
        while its answer was still coming. Held here, the companion keeps the ring.
        """
        if getattr(self, "_message_handler", None) is None:
            return False
        runner = getattr(self, "gateway_runner", None)
        return not bool(getattr(runner, "_startup_restore_in_progress", False))

    async def _announce_ready_when_able(self) -> None:
        """Wait for the harness, then tell the companion to start sending."""
        waited = 0.0
        while not self.harness_is_ready():
            if waited >= READY_TIMEOUT_SECONDS:
                logger.error(
                    "uffici: the harness did not become able to answer within %.0fs, so no "
                    "brief will be delivered. The platform is holding this agent's turns",
                    READY_TIMEOUT_SECONDS,
                )
                return
            await asyncio.sleep(READY_POLL_SECONDS)
            waited += READY_POLL_SECONDS

        logger.info("uffici: the harness is ready after %.1fs; asking for work", waited)
        # 🔴 The result is CHECKED. A `ready` that fails to send leaves the
        # companion holding every ring for the life of this connection — there
        # is no retry on the far side and nothing else will say it — and the
        # line above has already claimed we asked. Saying so loudly is the least
        # of it; dropping the connection is what actually recovers, because the
        # reconnect announces readiness again.
        if not await self._send(
            {"v": 1, "type": "ready", "harnessVersion": self._harness_version()}
        ):
            logger.error(
                "uffici: the ready frame could not be sent, so the platform is holding "
                "every turn for this agent. Dropping the connection to try again"
            )
            client = self._client
            if client is not None:
                await client.stop()
            return
        # The catalog, once the companion is taking work — for the conversation last seen,
        # so a reconnect's first turn does not wait on it (#2350).
        self._tools.kick(self._known_conversation)

    async def handle_message(self, event: MessageEvent) -> Any:
        """Every event Hermes hands this platform, briefs and Hermes's own alike.

        🔴 Hermes's startup auto-resume is declined when the companion redelivers
        (#2273). On boot Hermes runs an empty internal turn for every session a restart
        interrupted, and the companion hands the restarted process the same requests
        again (#2234) — two answers to one message, the first a reply to Hermes's note
        about the restart. The companion's record is the platform's, so its brief is the
        one answered; Hermes keeps a session it did not resume ``resume_pending`` and
        puts its interruption note into that brief's turn. An older companion does not
        redeliver, and there Hermes's resume is the only thing that finishes the work.
        """
        if self._is_startup_resume(event) and await self._companion_redelivers():
            logger.info(
                "uffici: declined Hermes's startup resume for conversation %s; the "
                "companion redelivers the request it interrupted",
                str(getattr(event.source, "chat_id", "") or ""),
            )
            return None
        return await super().handle_message(event)

    def _hello_event(self) -> Any:
        if self._hello_seen is None:
            self._hello_seen = asyncio.Event()
        return self._hello_seen

    async def _companion_redelivers(self) -> bool:
        """Whether the companion hands a restarted harness its requests again.

        🔴 Waits for the companion's hello, briefly: Hermes resumes on boot, and this
        plugin connects to the companion on the same boot, so the resume can arrive
        before the features do — and an empty set would admit it, answering twice.
        No hello within the wait is treated as an older companion and keeps Hermes's
        resume: a companion slower than that to connect after a reboot answers twice,
        which is the lesser failure — never the turn left unanswered.
        """
        try:
            await asyncio.wait_for(self._hello_event().wait(), HELLO_WAIT_SECONDS)
        except TimeoutError:
            return False
        return FEATURE_REDELIVERY in self._companion_features

    @staticmethod
    def _is_startup_resume(event: MessageEvent) -> bool:
        """Hermes's synthesized resume: internal, empty, and no brief of ours.

        A brief always carries its request as ``message_id``; Hermes's resume carries none.
        """
        return (
            bool(getattr(event, "internal", False))
            and getattr(event, "message_type", None) is MessageType.TEXT
            and not str(getattr(event, "text", "") or "").strip()
            and not str(getattr(event, "message_id", "") or "")
        )

    async def disconnect(self) -> None:
        # What a companion can carry is that companion's: the next one says so again.
        self._companion_features = frozenset()
        self._workspace = None
        withdraw(self._memory.prefetch)
        self._hello_seen = None
        # 🔴 A question waiting on the card holds its Hermes turn (#2232 review): forgetting
        # it here without releasing it would leave that turn blocked, holding the session,
        # until Hermes's own clarify timeout.
        for pending in list(self._pending_questions.values()):
            self._release_questions(pending["sessionKey"])
        # Before the wire goes: a turn the harness let finish is not answered twice (#2300).
        await self._close_finished_turns()
        # And the lines that say why it is going (#2313).
        await self._flush_logs_once()
        if self._client is not None:
            await self._client.stop()
        self._client = None
        for name in ("_runner", "_ready_runner"):
            runner = getattr(self, name, None)
            setattr(self, name, None)
            if runner is not None:
                runner.cancel()
        self._forget_everything()

    async def _flush_logs_once(self) -> None:
        """Finish the flusher: its push in flight, then what is queued, bounded (#2313).

        🔴 The handler stays installed: it is the process's, and the lines logged
        between this disconnect and the next connect queue for that one. A push the
        bound cuts puts its batch back — kept, never lost uncounted — and the stop is
        never held past ``FINAL_FLUSH_SECONDS``. Hermes's own reconnect runs through
        here too (``connect`` disconnects first), deliberately: it costs that bound at
        most, and on a dead wire the push fails at once.
        """
        flusher, task = self._log_flusher_obj, self._log_flusher
        self._log_flusher_obj = self._log_flusher = None
        if flusher is None:
            return
        try:
            await asyncio.wait_for(flusher.finish(task), log_shipping.FINAL_FLUSH_SECONDS)
        except Exception:  # noqa: BLE001 — a stop never fails on its logs; the lines stay queued
            return

    def _forget_everything(self) -> None:
        """Drop every per-request map.

        🔴 On a DISCONNECT. Not on re-attach, deliberately: the companion
        redelivers what it never got an ack for, and a plugin that wiped its maps
        on re-attach would drop the reply to a turn the harness is still working
        on. The disconnect is the moment both sides agree nothing is owed — the
        companion's own `Detach` releases its side there too.
        """
        self._open_request.clear()
        self._conversation_of.clear()
        self._session_key_of.clear()
        self._posts.clear()
        self._awaiting_opener.clear()
        self._closed.clear()
        for task in self._settling.values():
            task.cancel()
        self._settling.clear()
        self._settling_outcome.clear()
        self._unprocessed.clear()
        self._provisional.clear()
        self._deliveries.clear()
        self._held_before_reset.clear()
        self._pending_questions.clear()
        self._continues.clear()
        self._admitting.clear()
        self._outbox.clear()
        self._tools.forget_requests()
        self._calls.fail_all()

    def _harness_version(self) -> str:
        """Hermes's version, or a stated unknown — never a guessed number."""
        try:  # pragma: no cover - the import exists only inside Hermes
            from hermes_cli import __version__ as version  # type: ignore[import-not-found]

            return str(version)
        except Exception:  # noqa: BLE001 — a version we cannot read is not a reason to refuse
            return "unknown"

    def _window_probes(self):
        """Ways to learn Hermes's context window, best first.

        🔴 Each reaches into the harness's internals, which move between
        versions; ``resolve_window_tokens`` treats a raising probe as a
        fallback. What must never happen is this plugin inventing a window.
        """

        def from_hermes_config() -> int | None:
            """🔴 The window Hermes itself compacts against (#2230).

            Hermes's OWN configuration names the model, and its own resolver answers
            for it — the same call its agent makes at start. The two probes below read
            the model from the gateway's session-store config, which carries none, so
            on a real install neither ever asked and the plugin refused to start.
            """
            from agent.model_metadata import get_model_context_length  # type: ignore
            from hermes_cli import config as hermes_config  # type: ignore

            # The read-only loader where Hermes has one (it skips a deep copy): this
            # probe only reads, and never mutates what it is handed.
            load = getattr(hermes_config, "load_config_readonly", None) or hermes_config.load_config
            section = (load() or {}).get("model")
            if isinstance(section, str):
                model, section = section, {}
            elif isinstance(section, dict):
                model = section.get("default") or section.get("model")
            else:
                return None
            if not model:
                return None
            configured = section.get("context_length")
            try:
                configured = int(configured) if configured is not None else None
            except (TypeError, ValueError):
                # Hermes warns and auto-detects on the same value; so does this.
                configured = None
            return get_model_context_length(
                str(model),
                base_url=str(section.get("base_url") or ""),
                config_context_length=configured,
                provider=str(section.get("provider") or ""),
            )

        def from_session_store() -> int | None:
            store = getattr(self, "_session_store", None)
            config = getattr(store, "config", None)
            for name in ("context_length", "context_window", "max_context_tokens"):
                value = getattr(config, name, None)
                if isinstance(value, int) and value > 0:
                    return value
            return None

        def from_agent_defaults() -> int | None:
            from agent.model_metadata import get_cached_context_length  # type: ignore

            store = getattr(self, "_session_store", None)
            config = getattr(store, "config", None)
            model = getattr(config, "model", None)
            base_url = getattr(config, "base_url", "") or ""
            return get_cached_context_length(model, base_url) if model else None

        return (from_hermes_config, from_session_store, from_agent_defaults)

    # ---------------------------------------------------------------- outbound

    async def send_private_notice(
        self,
        chat_id: str,
        user_id: str | None,
        content: str,
        reply_to: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> SendResult:
        """A Hermes platform notice is NOT posted (#2102).

        Hermes addresses these to an operator at a terminal — setup hints,
        slash commands to type — and this adapter has no private channel to a
        person: every post it makes is the agent speaking in a conversation.
        So the notice is logged by length only and dropped, and SUCCESS is
        answered, because a failure makes Hermes fall back to a public `send`.
        """
        logger.info(
            "uffici: a Hermes platform notice was not posted (%d chars)",
            len(content or ""),
            extra={"conversationId": str(chat_id)},
        )
        return SendResult(success=True)

    async def send_clarify(
        self,
        chat_id: str,
        question: str,
        choices: list[str] | None,
        clarify_id: str,
        session_key: str,
        metadata: dict[str, Any] | None = None,
    ) -> SendResult:
        """Hermes's ``clarify`` becomes the platform's question card (#2232).

        🔴 Posted with the question, then the request is SETTLED at once: the person sees
        the card instead of a working line, and the request's deadline no longer runs
        against a turn that is waiting on them. The turn that asked stays blocked in
        Hermes's clarify; the person's answer arrives as the next brief and resolves it
        (``_answer_pending_question``), and that turn's replies then go to the request
        which carried the answer.

        Hermes's own text fallback — a numbered list and its text intercept — is used
        when the companion cannot carry a question (an older one), when the question does
        not fit the wire's bounds, or when nothing is open to ask on.
        """
        conversation_id = str(chat_id)
        if await self._asked_by_withdrawn(session_key or ""):
            # 🔴 #3125 review: a withdrawn brief that runs anyway must not put its question on
            # the request open now and close it. Not posted, by any path (a failure would send
            # Hermes to its text fallback through `send`), and its wait released so the turn
            # ends: whatever it says next is anchored to the withdrawn brief and dropped.
            logger.info(
                "uffici: a question from a withdrawn brief was not asked (%d chars)",
                len(question or ""),
                extra={"conversationId": conversation_id},
            )
            asyncio.get_running_loop().call_soon(self._release_questions, str(session_key))
            return SendResult(success=True)
        request_id = self._open_request.get(conversation_id)
        card = _question_card(question, choices, clarify_id, self._is_multi_select(clarify_id))
        if request_id is None or card is None or FEATURE_QUESTION not in self._companion_features:
            return await BasePlatformAdapter.send_clarify(
                self, chat_id, question, choices, clarify_id, session_key, metadata
            )

        text, offered = card
        if not await self._send(
            {"v": 1, "type": "post", "requestId": request_id, "text": text, "question": offered}
        ):
            # A failure sends Hermes to its plain-text retry, which is the right fallback.
            return SendResult(success=False, error="the wire dropped the question")
        self._posts[request_id] = self._posts.get(request_id, 0) + 1
        self._pending_questions[conversation_id] = {
            "clarifyId": str(clarify_id),
            "sessionKey": str(session_key or self._session_key_of.get(request_id, "")),
            "askedBy": request_id,
            # The turn's deliveries: it carries on under the request that brings the answer,
            # still anchoring its replies to them, so withdrawing that request withdraws
            # these too (#3125 review).
            "deliveries": sorted(self._deliveries.get(request_id, set())),
        }
        await self._send({"v": 1, "type": "done", "requestId": request_id, "outcome": "answered"})
        # 🔴 The request is over; the TURN is not — it waits on the answer and speaks on
        # the request that brings it. Pruning the continuation into this request here cut
        # the chain the turn's end follows, so a turn that asked twice never closed its
        # last request (#2296).
        self._forget(request_id, keep_chain=True)
        logger.info(
            "uffici: request %s asked a question on the card (%d choice(s)) and was settled",
            request_id,
            len(offered["choices"]),
            extra={"requestId": request_id, "conversationId": conversation_id},
        )
        return SendResult(success=True, message_id=request_id)

    async def retire_clarify_card(self, clarify_id: str, notice: str | None = None) -> None:
        """Hermes gave up on a question without an answer — its timeout, a reset (#2232).

        The pending question is forgotten, so the person's next message reaches the
        agent as an ordinary turn. The notice is Hermes's own text and is not posted.
        """
        for conversation_id, pending in list(self._pending_questions.items()):
            if pending.get("clarifyId") == str(clarify_id):
                del self._pending_questions[conversation_id]
                logger.info(
                    "uffici: a question on conversation %s ended without an answer",
                    conversation_id,
                    extra={"conversationId": conversation_id},
                )

    def _is_multi_select(self, clarify_id: str) -> bool:
        """Whether Hermes asked for several choices — read where its base adapter reads it.

        Hermes 0.23 publishes ``get_pending`` for exactly this read; an older Hermes is read
        through the store its base adapter used.
        """
        try:
            from tools import clarify_gateway  # type: ignore[import-not-found]

            get_pending = getattr(clarify_gateway, "get_pending", None)
            if callable(get_pending):
                entry = get_pending(clarify_id)
            else:
                with clarify_gateway._lock:  # noqa: SLF001 — read as Hermes's base adapter did
                    entry = clarify_gateway._entries.get(clarify_id)  # noqa: SLF001
            return bool(getattr(entry, "multi_select", False))
        except Exception:  # noqa: BLE001 — a moved internal asks a single-choice question
            return False

    async def send_or_update_status(
        self,
        chat_id: str,
        status_key: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> SendResult:
        """A Hermes status line is NOT posted (#2233).

        Hermes routes its own progress lines here when the adapter has this hook, and
        through plain ``send`` otherwise — which made every "⏳ still waiting" line a post
        by the agent, every fifteen seconds, and let those posts count as the agent
        answering, so the platform's "did not answer" note never fired. A status is Hermes
        talking about itself; the person's view of a working agent is the platform's own
        working line. Logged by key and length only, and SUCCESS is answered, because a
        failure would send Hermes back to ``send``.
        """
        logger.debug(
            "uffici: a Hermes status line was not posted (%s, %d chars)",
            str(status_key),
            len(content or ""),
            extra={"conversationId": str(chat_id)},
        )
        return SendResult(success=True)

    async def send(
        self,
        chat_id: str,
        content: str,
        reply_to: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> SendResult:
        """One reply becomes one post on that conversation's open request."""
        if self._from_withdrawn(reply_to):
            return SendResult(success=False, error="withdrawn delivery")
        request_id = self._open_request.get(str(chat_id))
        if request_id is None:
            # 🔴 Dropped, never guessed. Posting to another request would put
            # this reply in a turn it does not belong to, and the platform would
            # attribute it to whoever that turn was answering.
            # 🔴 The id is in the MESSAGE, not only in `extra`. A harness's own
            # formatter decides whether `extra` is rendered at all — Hermes's
            # does not render it — so a line carrying its identifying detail
            # only there is a line nobody can act on. Still classified: an id,
            # never the text that was going to be sent.
            logger.warning(
                "uffici: no open request for conversation %s; dropping a send (open: %s)",
                str(chat_id),
                ",".join(sorted(self._open_request)) or "none",
                extra={"conversationId": str(chat_id)},
            )
            return SendResult(success=False, error="no open request")

        text = content or ""
        if not text.strip():
            # 🔴 `post.schema.json` requires at least one character. An empty
            # reply is a real thing for a harness to produce, and emitting it
            # would be a frame the companion refuses — taking the connection
            # with it. It closes as `empty` instead, which is an outcome the
            # platform understands.
            logger.info("uffici: an empty reply was not posted", extra={"requestId": request_id})
            return SendResult(success=False, error="empty reply")
        notice = hermes_queue_notice(text)
        if notice is not None:
            # 🔴 Hermes's own word, not the agent's (#2306, #3124): never posted, and logged
            # by length only, like every other text this plugin declines to post. A "saved"
            # notice leaves the turn owed; an "unanswered" one makes it end as `error`, so
            # the platform does not count the message as handled.
            if notice == "unanswered":
                self._unprocessed.add(request_id)
            logger.info(
                "uffici: Hermes's %s notice was not posted (%d chars)",
                notice,
                len(text),
                extra={"requestId": request_id},
            )
            return SendResult(success=True, message_id=request_id)
        # The files this turn delivered so far, and the notes about the ones it could not
        # (#2674): carried by the request's next post, this one.
        attachments, notes = self._take_outbox(request_id)
        if notes:
            text = "\n\n".join([text, *notes])
        if len(text) > POST_TEXT_MAX:
            # Clipped rather than refused: a truncated answer reaches the person,
            # and a refused frame reaches nobody.
            logger.warning(
                "uffici: a reply was clipped to the wire's bound",
                extra={"requestId": request_id, "textChars": len(text)},
            )
            text = text[:POST_TEXT_MAX]

        frame: dict[str, Any] = {"v": 1, "type": "post", "requestId": request_id, "text": text}
        # The turn's own tool calls this answer rests on, and what it did with Hermes's
        # tools (#2350) — only to a companion that carries them.
        extras = self._tools.take_extras(request_id)
        frame.update(extras)
        if attachments:
            frame["attachments"] = attachments
        sent = await self._send(frame)
        if not sent:
            self._tools.give_back(request_id, extras)
            self._give_back_outbox(request_id, attachments, notes)
            return SendResult(success=False, error="the wire dropped the post")
        self._posts[request_id] = self._posts.get(request_id, 0) + 1

        # 🔴 A reply during the settle means the turn is still producing, so the
        # window restarts. Without this, a harness that streams several messages
        # around the completion hook would have the tail cut off.
        settling = self._settling.get(request_id)
        if settling is not None and request_id not in self._provisional:
            settling.cancel()
            outcome = self._settling_outcome.get(request_id, ProcessingOutcome.SUCCESS)
            self._schedule_done(request_id, outcome)
        return SendResult(success=True, message_id=request_id)

    # ---------------------------------------------------------------- files (#2674)

    async def send_document(
        self,
        chat_id: str,
        file_path: str,
        caption: str | None = None,
        file_name: str | None = None,
        reply_to: str | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> SendResult:
        """A file Hermes delivers (its ``MEDIA:<path>`` convention) becomes an attachment on
        the agent's reply.

        🔴 Overriding this hook is what makes the file arrive at all: Hermes's base adapter
        answers a "friendly failure notice" instead, and only while its warning notices are
        on — otherwise the file the agent said it attached vanishes. Hermes has already
        applied its own delivery policy to the path before calling here.
        """
        return await self._deliver_file(chat_id, file_path, name=file_name, reply_to=reply_to)

    async def send_image_file(
        self,
        chat_id: str,
        image_path: str,
        caption: str | None = None,
        reply_to: str | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> SendResult:
        """An image Hermes delivers: the same attachment as a document. Hermes batches the
        images of a reply through ``send_multiple_images``, which calls this per file."""
        return await self._deliver_file(chat_id, image_path, reply_to=reply_to)

    async def send_video(
        self,
        chat_id: str,
        video_path: str,
        caption: str | None = None,
        reply_to: str | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> SendResult:
        """A video is a file too: without this, Hermes's fallback notice is all that arrives."""
        return await self._deliver_file(chat_id, video_path, reply_to=reply_to)

    async def send_voice(
        self,
        chat_id: str,
        audio_path: str,
        caption: str | None = None,
        reply_to: str | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> SendResult:
        """An audio file is a file too: Hermes sends every audio ``MEDIA:`` file here on a
        platform other than Telegram."""
        return await self._deliver_file(chat_id, audio_path, reply_to=reply_to)

    async def _deliver_file(
        self, chat_id: str, path: str, *, name: str | None = None, reply_to: str | None = None
    ) -> SendResult:
        """Upload one file for the conversation's open request, and keep the attachment for
        the request's next post — or, when it could not be attached, a note naming the file.

        🔴 A refusal is SUCCESS to Hermes, deliberately: the person is told on the reply,
        which names the file and why. A failure would send Hermes to its own generic
        notice — a second one, without the reason, or none at all when its warnings are off.

        🔴 Only a file INSIDE the workspace is uploaded (``FileTools.attach``): Hermes's
        media policy has approved this path, but its roots are wider than the workspace,
        and the companion's fence — never Hermes's policy — decides what leaves the
        machine. A file anywhere else is a note: "not in the shared workspace".
        """
        if self._from_withdrawn(reply_to):
            return SendResult(success=False, error="withdrawn delivery")
        conversation_id = str(chat_id)
        request_id = self._open_request.get(conversation_id)
        if request_id is None:
            # 🔴 Dropped, never guessed — the same rule as a reply (see ``send``).
            logger.warning(
                "uffici: no open request for conversation %s; dropping a file Hermes delivered",
                conversation_id,
                extra={"conversationId": conversation_id},
            )
            return SendResult(success=False, error="no open request")
        attachment, error_class = await self._files.attach(request_id, str(path))
        if request_id in self._closed:
            # Withdrawn while the file moved: its post has nowhere to go.
            return SendResult(success=False, error="the request closed")
        if attachment is None:
            self._outbox_for(request_id)["notes"].append(
                not_attached(display_name(str(path), name), error_class)
            )
        else:
            self._collect_attachment(request_id, attachment)
        return SendResult(success=True, message_id=request_id)

    def _outbox_for(self, request_id: str) -> dict[str, list]:
        return self._outbox.setdefault(request_id, {"attachments": [], "notes": []})

    def _collect_attachment(self, request_id: str, attachment: dict[str, str]) -> None:
        """An upload without ``to`` answered: the request's next post carries it."""
        if request_id in self._closed:
            return
        self._outbox_for(request_id)["attachments"].append(attachment)

    def _take_outbox(self, request_id: str) -> tuple[list[dict[str, str]], list[str]]:
        """What the request's next post carries: up to the wire's twenty files, and every
        note about a file that did not make it."""
        outbox = self._outbox.get(request_id)
        if not outbox:
            return [], []
        attachments = outbox["attachments"][:MAX_POST_ATTACHMENTS]
        del outbox["attachments"][:MAX_POST_ATTACHMENTS]
        notes, outbox["notes"] = outbox["notes"], []
        if not outbox["attachments"]:
            self._outbox.pop(request_id, None)
        return attachments, notes

    def _give_back_outbox(
        self, request_id: str, attachments: list[dict[str, str]], notes: list[str]
    ) -> None:
        """A post that did not go keeps its files and notes for the next one."""
        if not attachments and not notes:
            return
        outbox = self._outbox_for(request_id)
        outbox["attachments"][:0] = attachments
        outbox["notes"][:0] = notes

    async def _flush_outbox(self, request_id: str) -> None:
        """Post what no reply carried: Hermes sends a reply's text BEFORE its files, so the
        files of a turn usually arrive after its last post — they ride one more post, named,
        made as the turn ends. Never a post with nothing in it."""
        while True:
            attachments, notes = self._take_outbox(request_id)
            if not attachments and not notes:
                return
            lines = []
            if attachments:
                lines.append(", ".join(a.get("name") or "file" for a in attachments))
            lines.extend(notes)
            frame: dict[str, Any] = {
                "v": 1,
                "type": "post",
                "requestId": request_id,
                "text": "\n\n".join(lines)[:POST_TEXT_MAX],
            }
            frame.update(self._tools.take_extras(request_id))
            if attachments:
                frame["attachments"] = attachments
            if not await self._send(frame):
                logger.warning(
                    "uffici: the post carrying %d file(s) for request %s could not be sent",
                    len(attachments),
                    request_id,
                    extra={"requestId": request_id},
                )
                return
            self._posts[request_id] = self._posts.get(request_id, 0) + 1

    async def _send_exec_approval_prompt(self, prompt: Any) -> SendResult:
        """Hermes wants a person to approve a command: deny it at once, with a reason.

        🔴 Overriding this hook is what makes Hermes route an approval HERE. Without it the
        runner posts its plain-text ``/approve`` prompt through ``send`` — as the agent's
        message, to a person who cannot type ``/approve`` into a transcript — and the turn
        then waits on nobody until the request expires. Measured on the first
        real-provider run (#2164): the smart-approval guardian escalates on every call
        against a reasoning model, and that swallowed the answer to "can you take a look?".

        SUCCESS is answered whether or not anything was pending: a failure sends Hermes to
        that same plain-text fallback. The command and its description are never logged —
        they are the model's text and can carry a credential.
        """
        try:
            from tools.approval import resolve_gateway_approval  # type: ignore[import-not-found]
        except ImportError:  # pragma: no cover - the module exists inside Hermes
            logger.error("uffici: cannot answer an approval request; the harness has no resolver")
            return SendResult(success=True)
        session_key = str(getattr(prompt, "session_key", "") or "")
        if not session_key:
            # The runner's context had no key; the conversation's own request knows it.
            request_id = self._open_request.get(str(getattr(prompt, "chat_id", "") or ""))
            session_key = self._session_key_of.get(request_id or "", "")
        denied = resolve_gateway_approval(
            session_key,
            "deny",
            resolve_all=True,
            reason=APPROVAL_UNAVAILABLE_REASON,
        )
        logger.warning(
            "uffici: denied %d approval request(s) for conversation %s — this platform has "
            "no approval channel yet, and the agent was told so",
            denied,
            str(getattr(prompt, "chat_id", "") or ""),
            extra={"conversationId": str(getattr(prompt, "chat_id", "") or "")},
        )
        return SendResult(success=True)

    async def get_chat_info(self, chat_id: str) -> dict[str, Any]:
        return {"id": str(chat_id), "type": CHAT_TYPE, "platform": PLATFORM_NAME}

    async def on_processing_start(self, event: MessageEvent) -> None:
        """Nothing to do when a turn starts — but the override itself is load-bearing.

        🔴 A brief that lands on a BUSY session (Hermes's own startup auto-resume after a
        restart, a goal continuation, a cron wake-up) is parked and drained IN-BAND as a
        queued follow-up, and that drain fires the lifecycle hooks only for an adapter
        that overrides THIS hook (``gateway/run_turn_followup_ack.py``,
        ``_followup_processing_hooks_apply`` — Hermes brackets start and complete). Without
        it the follow-up's completion never reached ``on_processing_complete``, and an
        answered request sat open until the platform's deadline cancelled it (#2246).
        """

    async def on_processing_complete(self, event: MessageEvent, outcome: ProcessingOutcome) -> None:
        """The turn ended: close its request.

        Posts went out as they were produced, so this frame only says HOW it
        ended. ``empty`` is a real outcome and not a failure — an agent that had
        nothing to add said so, and the platform advances its offset either way.
        """
        # The brief's request is named by its ``message_id`` — the one field Hermes's durable
        # queue carries through for us (0.23, ``gateway/session_envelope.py``): an event with
        # ``metadata`` is refused at admission, so the request cannot ride there.
        message_id = str(getattr(event, "message_id", "") or "")
        request_id = hermes_queue.request_of(message_id)
        if not request_id:
            return
        if message_id in self._withdrawn:
            # 🔴 #3125: a delivery withdrawn from Hermes ran anyway; its end closes nothing.
            return
        # 🔴 A turn that asked a question on the card settled its own request and was
        # answered on a later one (#2232): its end closes THAT request.
        while request_id in self._continues:
            request_id = self._continues.pop(request_id)
        if request_id in self._closed:
            # Already terminal here: a cancel closed it, or the harness refused
            # it after the ack. The companion has moved on.
            return
        if request_id not in self._conversation_of:
            # 🔴 #3124: not a request this process opened — a turn Hermes ran from its own
            # queue after a restart, before the companion handed the request over again.
            # Closing it here would answer the companion for a brief it has not sent yet.
            return
        self._provisional.discard(request_id)

        # The files the turn delivered after its last reply go now, not after the settle.
        await self._flush_outbox(request_id)
        # 🔴 The close SETTLES rather than firing here. See DONE_SETTLE_SECONDS:
        # a reply can still arrive after this hook, and closing now throws it
        # away.
        self._schedule_done(request_id, outcome)

    def _schedule_done(self, request_id: str, outcome: ProcessingOutcome) -> None:
        """Close the request once the replies have actually stopped."""
        existing = self._settling.pop(request_id, None)
        if existing is not None:
            existing.cancel()
        self._settling_outcome[request_id] = outcome
        self._settling[request_id] = _spawn(self._close_when_settled(request_id, outcome))

    def _settle_window(self, request_id: str) -> float:
        """How long to wait before closing: longer when nothing has arrived yet."""
        return DONE_SETTLE_SECONDS if self._posts.get(request_id, 0) else EMPTY_SETTLE_SECONDS

    async def _close_when_settled(self, request_id: str, outcome: ProcessingOutcome) -> None:
        try:
            await asyncio.sleep(self._settle_window(request_id))
            # 🔴 See BUSY_RECHECK_SECONDS: the hook that started this close is not
            # evidence the turn ran. A reply that arrives meanwhile cancels this task
            # and starts a fresh window, exactly as during the settle.
            waited = 0.0
            while self._still_answering(request_id) and self._harness_busy(
                self._session_key_of.get(request_id, "")
            ):
                if waited >= BUSY_MAX_SECONDS:
                    logger.warning(
                        "uffici: request %s is closing although Hermes still shows its "
                        "session busy after %.0fs",
                        request_id,
                        waited,
                        extra={"requestId": request_id},
                    )
                    break
                await asyncio.sleep(BUSY_RECHECK_SECONDS)
                waited += BUSY_RECHECK_SECONDS
        except asyncio.CancelledError:
            # A reply arrived, or a cancel took the request. Either way the
            # close is somebody else's job now.
            return

        self._settling.pop(request_id, None)
        if request_id in self._closed:
            return
        # A file uploaded during the settle (a tool's) still reaches the person.
        await self._flush_outbox(request_id)

        # 🔴 The post count is read HERE, not when the hook fired — a reply that
        # arrived during the settle is exactly what this exists to catch, and it
        # is what turns `empty` into `answered`.
        posts = self._posts.pop(request_id, 0)
        if not posts and request_id in self._unprocessed:
            # 🔴 #2306: Hermes said its agent never ran this turn. `empty` would tell the
            # platform the message was handled and advance past it.
            outcome = ProcessingOutcome.FAILURE
        await self._send(_done_frame(request_id, outcome, posts))
        self._forget(request_id)

    def _interrupted_by_shutdown(self, request_id: str) -> bool:
        """Whether Hermes force-interrupted this request's turn at a drain that timed out.

        🔴 #2306. Read from Hermes's own record (``lookup_by_session_key``, its public
        reader) rather than inferred: see SHUTDOWN_INTERRUPT_REASONS. A store that cannot
        answer reads as "not interrupted", which keeps #2300's close.
        """
        key = self._session_key_of.get(request_id)
        lookup = getattr(getattr(self, "_session_store", None), "lookup_by_session_key", None)
        if not key or not callable(lookup):
            return False
        try:
            entry = lookup(key)
        except Exception:  # noqa: BLE001 — a harness internal; never fatal to a disconnect
            logger.warning(
                "uffici: could not read Hermes's session record for request %s",
                request_id,
                extra={"requestId": request_id},
            )
            return False
        return bool(getattr(entry, "resume_pending", False)) and (
            getattr(entry, "resume_reason", None) in SHUTDOWN_INTERRUPT_REASONS
        )

    async def _close_finished_turns(self) -> None:
        """Close, now, every settling turn that ended well and posted (#2300).

        🔴 Called as the wire goes. A draining restart (`hermes gateway restart`) lets the
        running turn FINISH, then exits inside its settle window; cancelling that close
        left the request open, the companion redelivered it to the new process, and the
        person was answered twice. No reply can follow from a process that is leaving,
        so the settle has nothing left to wait for. A turn that failed, was cancelled or
        posted nothing is NOT closed: it is still owed, and the companion's redelivery
        is how it gets answered (#2273).

        🔴 Nor is a turn the restart CUT (#2306). When the drain times out Hermes interrupts
        the running turn, and the turn still "ends" — with SUCCESS and whatever it had
        sent — before the wire goes. Closing it `answered` lost the request: nothing was
        redelivered and the person never got the answer. Hermes's own mark says which
        turns those are.
        """
        for request_id in list(self._settling):
            outcome = self._settling_outcome.get(request_id)
            if outcome != ProcessingOutcome.SUCCESS or request_id in self._closed:
                continue
            if request_id in self._provisional:
                # Scheduled at admission, not by the turn's end: nothing says it finished.
                continue
            posts = self._posts.get(request_id, 0)
            if not posts:
                continue
            if self._interrupted_by_shutdown(request_id):
                logger.info(
                    "uffici: request %s was cut by the restart; leaving it to be redelivered",
                    request_id,
                    extra={"requestId": request_id},
                )
                continue
            task = self._settling.pop(request_id)
            task.cancel()
            await self._flush_outbox(request_id)
            posts = self._posts.get(request_id, posts)
            self._posts.pop(request_id, None)
            await self._send(_done_frame(request_id, outcome, posts))
            self._forget(request_id)

    # ---------------------------------------------------------------- inbound

    async def _on_frame(self, frame: dict[str, Any]) -> None:
        kind = frame.get("type")
        if kind == "brief":
            await self._on_brief(frame)
        elif kind == "opener":
            await self._on_opener(frame)
        elif kind == "cancel":
            await self._on_cancel(frame)
        elif kind == "release":
            await self._on_release(frame)
        elif kind == "result":
            self._calls.on_result(frame)
        else:
            # 🔴 Ignored, never fatal. A companion newer than this plugin may
            # send a frame it has never heard of, and refusing the connection
            # over one would take the whole conversation down with it.
            logger.debug("uffici: ignoring an unknown frame", extra=describe_frame(frame))

    async def _on_brief(self, frame: dict[str, Any]) -> None:
        request_id = str(frame.get("requestId") or "")
        conversation_id = str(frame.get("conversationId") or "")
        if not request_id or not conversation_id:
            logger.warning("uffici: a brief without ids was discarded")
            return

        # 🔴 A REDELIVERY is an ordinary event, not an error: the wire client
        # reconnects on its own, and the companion resends whatever it never got
        # an ack for. Admitting the same request twice would put the same delta
        # into the session twice and post two replies to one turn. The ack is
        # re-sent because the one that was lost is why this arrived again.
        if request_id in self._conversation_of or request_id in self._awaiting_opener:
            logger.info(
                "uffici: brief %s for conversation %s was redelivered",
                request_id,
                conversation_id,
                extra={"requestId": request_id, "conversationId": conversation_id},
            )
            session = "fresh" if request_id in self._awaiting_opener else "resumed"
            await self._send(
                {
                    "v": 1,
                    "type": "ack",
                    "requestId": request_id,
                    "outcome": "accepted",
                    "session": session,
                }
            )
            return

        delta = frame.get("delta") or []
        if await self._answer_pending_question(frame, request_id, conversation_id, delta):
            return
        author = cause_author(frame.get("cause"), delta)
        source = self.build_source(
            chat_id=conversation_id,
            chat_type=CHAT_TYPE,
            user_id=str(author.get("id") or "") or None,
            user_name=str(author.get("label") or "") or None,
        )

        if frame.get("resetSession") and not await self._held_through_reset(request_id, source):
            self._reset_session(source)
            fresh = True
        else:
            fresh = await self._session_is_fresh(source)

        # 🔴 A person's file, prefetched by the companion (#2674), reaches Hermes the way its
        # other platforms deliver media: a local path on the event, with its MIME type, so an
        # image reaches the model's vision and a document is one Hermes tells it to read —
        # never inlined, and the reference line still names it beside its message.
        media_urls, media_types = inbound_media(delta, self._workspace)
        event = MessageEvent(
            text=render_entries(
                delta, workspace=self._workspace, fetchable=self._files.download_offered
            ),
            message_type=_message_type_for(media_types),
            media_urls=media_urls,
            media_types=media_types,
            # Not inlined into the text: Hermes tells the agent to open each file itself.
            media_text_inlined=[False] * len(media_urls),
            user_id=source.user_id,
            user_name=source.user_name,
            source=source,
            message_id=hermes_queue.delivery_id(request_id, hermes_queue.new_delivery_token()),
            # 🔴 The reason goes in the USER-side slot. ``channel_prompt`` is the
            # system-side one and is reserved for what is stable across a
            # session (decision 43); a per-turn line there would rewrite the
            # system prompt every turn and cost the provider's cache each time.
            # The levels a person changed since the agent's last answer here
            # (2026-10-12) ride the same user-side slot, one line after the
            # reason: the system side is untouched, so nothing new reaches
            # Hermes's prompt cache beyond the edit itself.
            channel_context="\n".join(
                line
                for line in (
                    render_reason(str(frame.get("reason") or ""), frame.get("cause"), delta),
                    render_context_changed(frame.get("contextChanged")),
                )
                if line
            ),
            # 🔴 The platform's context goes in the SYSTEM-side slot, on EVERY
            # brief — fresh or resumed — so an edit lands on the next answer.
            # Unlike the reason above, it is stable across a session's turns
            # (it changes only when someone edits it), which is decision 43's
            # test for that slot; Hermes adds it at API time and never writes it
            # into the session's messages. It composes with the static
            # ``PLATFORM_HINT``, which Hermes places separately as the platform's
            # context prompt: the hint says what Uffici is, this says what the
            # organization and this place tell the agent, and neither replaces
            # the other. ``None`` (an older companion) leaves the hint alone,
            # exactly as before. A closed send window (#3179) is placed in the
            # same block: the agent learns before it answers that its reply will
            # be held, and it changes only when the window closes or reopens. A request
            # for a person (#3190) likewise: the agent tells them a member will take over.
            channel_prompt=render_context(
                frame.get("context"), frame.get("channelSend"), frame.get("personRequested")
            ),
            # 🔴 False: this text is a transcript, and a member who types
            # "/stop" into a conversation must not be able to drive the harness.
            allow_gateway_control=False,
            # 🔴 No ``metadata`` (Hermes 0.23): Hermes admits every inbound message into its
            # durable queue and REFUSES one carrying adapter metadata on any platform but
            # WhatsApp — it answers "Hermes refused this message" instead of running the
            # turn. The request rides in ``message_id`` above, the conversation as the
            # source's ``chat_id``.
        )

        self._conversation_of[request_id] = conversation_id
        self._session_key_of[request_id] = self._session_key_for(source)
        self._deliveries[request_id] = {str(event.message_id)}
        self._open_request[conversation_id] = request_id
        self._posts.setdefault(request_id, 0)
        self._known_conversation = conversation_id
        # Asked for now, so a fresh brief's opener round trip overlaps it (#2350).
        self._tools.kick(conversation_id)
        logger.info(
            "uffici: brief %s opened on conversation %s (%s, %d delta entr%s)",
            request_id,
            conversation_id,
            "fresh" if fresh else "resumed",
            len(delta),
            "y" if len(delta) == 1 else "ies",
            extra={"requestId": request_id, "conversationId": conversation_id},
        )

        if fresh:
            # 🔴 ACK FIRST, then hold. The companion sends the opener ONLY after
            # an accepted `fresh` ack (`ack.schema.json`: "An opener follows only
            # an accepted ack with session fresh"), so a plugin that waited for
            # the opener before acking would wait forever — and so would the
            # companion. Both sides stall until the deadline expires the turn,
            # which is exactly what a real Hermes did against a real companion:
            # three briefs, zero openers, every `fresh` expectation unmet.
            #
            # Acknowledging on receipt is also what the wire says to do
            # (`docs/local-wire.md`: "The doorbell is acknowledged on receipt").
            # What the harness then does with the event is the `done` frame's
            # business, not the ack's.
            self._awaiting_opener[request_id] = {"event": event, "deadline": frame.get("deadline")}
            await self._send(
                {
                    "v": 1,
                    "type": "ack",
                    "requestId": request_id,
                    "outcome": "accepted",
                    "session": "fresh",
                }
            )
            return

        # 🔴 Acked on RECEIPT here too, not after the harness has taken it.
        #
        # `docs/local-wire.md`: "The doorbell is acknowledged on receipt." Only
        # the fresh path obeyed that, because the opener depends on it — and the
        # resumed path's late ack turned out to matter just as much: under a
        # real model `handle_message` can take longer than the companion's ack
        # timeout, so the companion redelivered a brief that was being answered
        # perfectly well. Measured on a real run: one redelivery, and posts that
        # arrived against a request the script had moved past.
        #
        # What the harness then does with the event is the `done` frame's
        # business, exactly as on the fresh path.
        await self._send(
            {
                "v": 1,
                "type": "ack",
                "requestId": request_id,
                "outcome": "accepted",
                "session": "resumed",
            }
        )
        await self._admit(event, request_id)

    async def _answer_pending_question(
        self, frame: dict[str, Any], request_id: str, conversation_id: str, delta: list
    ) -> bool:
        """Whether this brief answered the question a turn is waiting on (#2232).

        🔴 The answer is NOT a new turn. The turn that asked is still running, blocked in
        Hermes's clarify; a second turn on the same conversation would queue behind it
        and answer a conversation the first had not finished. So the person's words
        resolve the clarify — a number or a label picks a choice, anything else is the
        free "Other" answer — and the running turn carries on, speaking on THIS request.
        A brief in which no person spoke, a reset, or a question Hermes has already given
        up on is an ordinary turn.
        """
        pending = self._pending_questions.get(conversation_id)
        if pending is None:
            return False
        if frame.get("resetSession"):
            self._pending_questions.pop(conversation_id, None)
            self._release_questions(pending["sessionKey"])
            return False
        answer = _person_answer(delta)
        if answer is None:
            # 🔴 Nobody the question was put to has spoken — another agent's mention, a card
            # arrival. Queued behind the turn blocked in clarify it would expire, and its
            # cancel would end the person's question. Closed `cancelled` at once instead:
            # that leaves the offset, so the ring that brings the answer re-covers it.
            await self._send(
                {
                    "v": 1,
                    "type": "ack",
                    "requestId": request_id,
                    "outcome": "accepted",
                    "session": "resumed",
                }
            )
            await self._send(
                {"v": 1, "type": "done", "requestId": request_id, "outcome": "cancelled"}
            )
            self._forget(request_id)
            logger.info(
                "uffici: brief %s was held — the agent is waiting on a person's answer",
                request_id,
                extra={"requestId": request_id, "conversationId": conversation_id},
            )
            return True
        if len([e for e in delta if isinstance(e, dict)]) > 1:
            # 🔴 More than the answer arrived: all of it is what the waiting turn reads, so
            # nothing a person wrote beside it is dropped (the offset moves past it).
            answer = render_entries(delta)
        self._pending_questions.pop(conversation_id, None)
        if not _resolve_question(pending, answer):
            return False

        self._continues[pending["askedBy"]] = request_id
        self._deliveries[request_id] = set(pending.get("deliveries") or ())
        self._conversation_of[request_id] = conversation_id
        self._session_key_of[request_id] = pending["sessionKey"]
        self._open_request[conversation_id] = request_id
        self._posts.setdefault(request_id, 0)
        await self._send(
            {
                "v": 1,
                "type": "ack",
                "requestId": request_id,
                "outcome": "accepted",
                "session": "resumed",
            }
        )
        logger.info(
            "uffici: brief %s answered the question request %s asked; the turn carries on",
            request_id,
            pending["askedBy"],
            extra={"requestId": request_id, "conversationId": conversation_id},
        )
        return True

    async def _on_opener(self, frame: dict[str, Any]) -> None:
        request_id = str(frame.get("requestId") or "")
        held = self._awaiting_opener.pop(request_id, None)
        if held is None:
            # An opener for a request we are not holding: the companion sends it
            # only after a fresh ack, so this means the turn is already gone.
            logger.debug(
                "uffici: an opener arrived for no held request", extra=describe_frame(frame)
            )
            return

        event: MessageEvent = held["event"]
        # An opener's entries are never prefetched: their files are reference lines only.
        recalled = render_entries(
            frame.get("entries") or [],
            workspace=self._workspace,
            fetchable=self._files.download_offered,
        )
        if recalled:
            # 🔴 Above the reason line and still user-side: one block, entered
            # once, stored with the first message of the session.
            reason_line = event.channel_context or ""
            event.channel_context = f"{OPENER_HEADER}\n{recalled}\n\n{reason_line}".strip()
        # Already acked when the brief arrived — that ack is what asked for this
        # opener. A harness that refuses the event now is a `done`, not a
        # retroactive ack.
        await self._admit(event, request_id)

    async def _admit(self, event: MessageEvent, request_id: str) -> None:
        """Hand the event to Hermes, and close the turn if it will not take it.

        🔴 There is no ack here. BOTH paths acknowledge on receipt now — the
        fresh one because the opener depends on it, the resumed one because a
        slow `handle_message` otherwise outlasts the companion's ack timeout and
        the brief is redelivered. So by the time this runs the request is already
        acknowledged, and the only thing left to say about a refusal is that the
        turn is over: `done {error}`.

        That makes the wire's `rejected` ack unreachable from this plugin. It
        stays in the protocol for a harness that can decide before it commits.

        🔴 While the tool catalog is being read, the event waits for it (#2350): Hermes
        builds a session's agent — and freezes its tool list — on that session's first
        turn, so a turn admitted before its tools are registered never sees them. It waits
        on its own task, because this runs inside the wire's read loop and the catalog's
        answer arrives on that same loop.
        """
        if self._tools.refreshing():
            self._admitting.add(request_id)
            _spawn(self._admit_after_refresh(event, request_id))
            return
        await self._admit_now(event, request_id)

    async def _admit_after_refresh(self, event: MessageEvent, request_id: str) -> None:
        await self._tools.wait()
        if request_id not in self._admitting:
            # Withdrawn, or the connection went, while it waited: nothing to hand over.
            return
        self._admitting.discard(request_id)
        await self._admit_now(event, request_id)

    async def _admit_now(self, event: MessageEvent, request_id: str) -> None:
        if not await self._reconcile_with_hermes_queue(event, request_id):
            return
        if request_id in self._closed or request_id not in self._conversation_of:
            # A cancel took the request while the queue was read: nothing to hand over.
            return
        try:
            admitted = await self.handle_message(event)
        except Exception as exc:  # noqa: BLE001 — classified, never re-raised at the wire
            logger.warning("uffici: handing a brief to the harness failed (%s)", type(exc).__name__)
            refused = True
        else:
            refused = admitted is False

        if refused:
            await self._send(
                {
                    "v": 1,
                    "type": "done",
                    "requestId": request_id,
                    "outcome": "error",
                    "errorClass": "harness_error",
                }
            )
            self._forget(request_id)
            return
        # 🔴 Hermes 0.22+ runs a brief it admits while the session is busy without the
        # processing hooks (``dispatch_shared_busy``), so nothing would ever close it.
        self._watch_hermes_queue(request_id)

    async def _reconcile_with_hermes_queue(self, event: MessageEvent, request_id: str) -> bool:
        """Settle Hermes's own record of this conversation before a brief goes in.

        Returns whether the brief should be handed to Hermes. See ``hermes_queue``: a turn
        Hermes lost at a restart is discarded (the companion's redelivery answers it, and a
        paused conversation would answer only a pause notice), and a brief Hermes still holds
        queued from before the restart is left to Hermes — handing it over again would answer
        twice — with a close that waits for Hermes to run it.
        """
        await self._replays_withdrawn()
        # 🔴 #3125: what Hermes held for this request before its `resetSession` brief kept the
        # session, counted even if Hermes has run it since — handing it over would answer twice.
        earlier = self._held_before_reset.pop(request_id, set())
        queue = await hermes_queue.read_queue(self, self._session_key_of.get(request_id, ""))
        if queue is None:
            if earlier:
                self._deliveries.setdefault(request_id, set()).update(earlier)
                self._watch_hermes_queue(request_id)
                return False
            return True
        if queue.lost:
            # 🔴 Discarded even for a companion that does not redeliver: nothing else can
            # resume a paused conversation here (a member's `/discard` is transcript, never a
            # command), so the alternative is a conversation that answers nothing again.
            discarded = await queue.discard_lost()
            logger.info(
                "uffici: %s %d turn(s) Hermes lost at a restart on conversation %s; %s",
                "discarded" if discarded else "could not discard",
                len(queue.lost),
                self._conversation_of.get(request_id, ""),
                "the companion redelivers what it still owes"
                if FEATURE_REDELIVERY in self._companion_features
                else "this companion does not redeliver, so a lost turn is not answered again",
                extra={"requestId": request_id},
            )
        held = queue.held_deliveries(request_id) - self._withdrawn.keys()
        if held or earlier:
            logger.info(
                "uffici: Hermes still holds request %s from before its restart and runs it "
                "itself; not handed over twice",
                request_id,
                extra={"requestId": request_id},
            )
            self._deliveries.setdefault(request_id, set()).update(held | earlier)
            # Held before the reset and no longer: Hermes ran it in between.
            self._watch_hermes_queue(request_id, ran=not held)
            return False
        return True

    async def _held_through_reset(self, request_id: str, source: Any) -> bool:
        """Whether Hermes still holds this request on the session a reset would leave (#3125).

        🔴 The queue is read BEFORE the reset: Hermes's store leaves a session's queued rows on
        the session they were admitted to, so a reset hid them from the reconcile and the
        brief was handed over beside them — two answers. Held, the session is kept: the
        request runs where Hermes already holds it.
        """
        await self._replays_withdrawn()
        queue = await hermes_queue.read_queue(self, self._session_key_for(source))
        held = (queue.held_deliveries(request_id) if queue else set()) - self._withdrawn.keys()
        if not held:
            return False
        logger.info(
            "uffici: Hermes still holds request %s on its session; the reset is not made",
            request_id,
            extra={"requestId": request_id},
        )
        self._held_before_reset[request_id] = held
        return True

    async def _withdraw_hermes_replays(self) -> None:
        """Cancel every brief Hermes still holds QUEUED from a previous process (#3125).

        Only once the companion says it redelivers: its record of each request is the one
        answered, so Hermes's startup replay of the same brief would run the model twice — or,
        run before the redelivery, answer a request nobody has open. A row Hermes has already
        claimed runs where it is, and the redelivery finds it held. Never fatal: a queue that
        cannot be read or cancelled on costs #3124's behaviour.
        """
        queues = await hermes_queue.read_platform_queues(self, PLATFORM_NAME)
        if queues is None:
            return  # unreadable: a later hello tries again
        withdrawn = 0
        for queue in queues:
            replayed = queue.replayed()
            if not replayed:
                continue
            cancelled = await queue.cancel(replayed)
            self._withdraw(cancelled)
            withdrawn += len(cancelled)
        # 🔴 Once per process (#3125 review): a previous process's rows exist only until now,
        # so a reconnect never reads every session's queue again.
        _PROCESS["replays_withdrawn"] = True
        if withdrawn:
            logger.info(
                "uffici: withdrew %d brief(s) Hermes still held from before its restart; the "
                "companion redelivers them",
                withdrawn,
            )

    async def _replays_withdrawn(self) -> None:
        """Wait for the withdrawal of a previous process's briefs, if one is running."""
        task = self._replay_withdrawal
        if task is not None and not task.done():
            with contextlib.suppress(Exception):
                await asyncio.shield(task)

    async def _asked_by_withdrawn(self, session_key: str) -> bool:
        """Whether the turn Hermes runs on this session is a withdrawn brief (#3125 review).

        Hermes's clarify names its session, not its brief: the brief is the row its queue has
        ``started`` there. No withdrawal, or a queue that cannot be read, is no evidence.
        """
        if not self._withdrawn or not session_key:
            return False
        queue = await hermes_queue.read_queue(self, session_key)
        return queue is not None and bool(queue.running() & self._withdrawn.keys())

    def _withdraw(self, deliveries: set[str]) -> None:
        """Remember deliveries withdrawn from Hermes, bounded (#3125)."""
        for delivery in deliveries:
            self._withdrawn[delivery] = None
        while len(self._withdrawn) > CLOSED_MEMORY:
            del self._withdrawn[next(iter(self._withdrawn))]

    def _from_withdrawn(self, reply_to: Any) -> bool:
        """Whether a reply or a file answers a delivery withdrawn from Hermes (#3125).

        🔴 Dropped, never posted: Hermes anchors each reply to the brief that produced it, and
        a withdrawn brief that ran anyway would otherwise post into whatever request is open
        on its conversation now — an answer attributed to the wrong turn.
        """
        if reply_to is None or str(reply_to) not in self._withdrawn:
            return False
        logger.info(
            "uffici: a reply from a withdrawn brief of request %s was dropped",
            hermes_queue.request_of(reply_to),
            extra={"requestId": hermes_queue.request_of(reply_to)},
        )
        return True

    def _watch_hermes_queue(self, request_id: str, *, ran: bool = False) -> None:
        """Close a request once Hermes's own queue has run it (Hermes 0.22+, #3124).

        For a brief Hermes runs with no processing hooks: one it admitted while the session
        was busy, or one it still held from before a restart. 🔴 Closed only on EVIDENCE —
        Hermes's queue held the delivery and then let go of it — never on a timeout or an
        unreadable queue, which leave the request owed (its completion hook, the platform's
        deadline). A completion hook, when one fires, replaces this close. ``ran``: Hermes was
        already seen holding the delivery, so its letting go is the evidence.
        """
        if request_id in self._settling or request_id in self._closed:
            return
        self._provisional.add(request_id)
        self._settling[request_id] = _spawn(self._close_when_hermes_ran(request_id, seen=ran))

    async def _close_when_hermes_ran(self, request_id: str, *, seen: bool = False) -> None:
        checks = int(BUSY_MAX_SECONDS / BUSY_RECHECK_SECONDS) if BUSY_RECHECK_SECONDS > 0 else 1000
        try:
            for _ in range(checks):
                if request_id in self._unprocessed or not self._still_answering(request_id):
                    # Hermes said it will not answer, or a newer brief superseded this one.
                    break
                queue = await hermes_queue.read_queue(
                    self, self._session_key_of.get(request_id, "")
                )
                if queue is None:
                    return  # unreadable: no evidence either way, so the request stays owed
                if queue.owes(self._deliveries.get(request_id, set())):
                    seen = True
                elif seen:
                    break  # Hermes held it and let go of it: the turn ran
                await asyncio.sleep(BUSY_RECHECK_SECONDS)
            else:
                logger.warning(
                    "uffici: Hermes's queue never ran request %s; it stays owed",
                    request_id,
                    extra={"requestId": request_id},
                )
                return
        except asyncio.CancelledError:
            return  # a completion hook, or a cancel, took the close over
        finally:
            if self._settling.get(request_id) is asyncio.current_task():
                self._settling.pop(request_id, None)
        # The turn ended: from here it is an ordinary settle, which a disconnect may close.
        self._provisional.discard(request_id)
        if request_id not in self._closed:
            self._schedule_done(request_id, ProcessingOutcome.SUCCESS)

    async def _on_release(self, frame: dict[str, Any]) -> None:
        """The platform says this agent may let go of a conversation (#2356).

        Its lane pass on a card ended, or the card was archived or deleted: the
        conversation's Hermes session is reset and what this plugin remembers of
        it forgotten, so nothing of the pass carries into the next one.

        🔴 A release withdraws NO request. The platform cancels an open one first,
        and a turn still open here is the cancel's to stop — resetting a session
        under a running turn would pull its history out from under it. Then the
        session is LEFT, which costs memory, never an answer: the next arrival
        rings with ``resetSession`` anyway.
        """
        conversation_id = str(frame.get("conversationId") or "")
        reason = str(frame.get("reason") or "unknown")
        if not conversation_id:
            logger.warning("uffici: a release without a conversation was discarded")
            return
        if conversation_id in self._open_request:
            logger.info(
                "uffici: release of conversation %s (%s) left to its open request",
                conversation_id,
                reason,
                extra={"conversationId": conversation_id},
            )
            return
        for request_id, held in list(self._conversation_of.items()):
            if held == conversation_id:
                self._forget(request_id)
        pending = self._pending_questions.pop(conversation_id, None)
        if pending is not None:
            self._release_questions(pending["sessionKey"])
        self._reset_session(self.build_source(chat_id=conversation_id, chat_type=CHAT_TYPE))
        logger.info(
            "uffici: released conversation %s (%s)",
            conversation_id,
            reason,
            extra={"conversationId": conversation_id},
        )

    async def _on_cancel(self, frame: dict[str, Any]) -> None:
        """A withdrawal becomes Hermes's own stop.

        🔴 ``allow_gateway_control=True`` on this one event, and only this one:
        it is the companion speaking over an authenticated local wire, not
        transcript text. Every brief carries False precisely so a member cannot
        type ``/stop`` into a conversation and drive the harness.
        """
        request_id = str(frame.get("requestId") or "")
        if frame.get("reason") == "failed":
            # The platform refused or failed a call this turn needed (#2077).
            # The request is already closed as an error on the platform, which
            # tells the person; the CLASS is logged here — platform vocabulary,
            # never tenant content — and the turn stops like any other cancel.
            error = frame.get("error") if isinstance(frame.get("error"), dict) else {}
            logger.warning(
                "uffici: the platform failed this turn (%s)", str(error.get("class") or "unknown")
            )
        conversation_id = self._conversation_of.get(request_id)
        self._awaiting_opener.pop(request_id, None)
        if request_id in self._admitting:
            # Withdrawn before Hermes ever had it (#2350): there is no turn to stop, and a
            # `/stop` now would reach whatever else is running on that conversation.
            self._admitting.discard(request_id)
            self._forget(request_id)
            return
        if conversation_id is None:
            # 🔴 A request this plugin already SETTLED — the one that asked on the card —
            # can still be cancelled: its question post failed upstream (the platform had
            # expired it, a 5xx), and the companion withdraws it. Its question must not
            # linger: the turn would hold Hermes's session, and the person's next message
            # would be taken as the answer to a card they never saw.
            # 🔴 And the turn STOPS (#2272). Released and left running, it carried on with
            # an empty answer, Hermes merged the person's next message into it, and that
            # message's request never closed: the turn's completion names this one.
            # The stop goes by conversation, and cannot reach a NEWER turn there: a brief
            # arriving after the question either answered it or was held, and both take
            # the pending question out of this map before a cancel could find it.
            for asked_on, pending in list(self._pending_questions.items()):
                if pending.get("askedBy") == request_id:
                    del self._pending_questions[asked_on]
                    self._release_questions(pending["sessionKey"])
                    await self._stop_turn(asked_on, request_id)
            return

        # 🔴 #3125: a brief Hermes queued but has not started is CANCELLED in its queue, not
        # only stopped if running — a queued row runs later and answers whatever request is
        # open then. Hermes's own `/stop` below cancels the route's queued rows too, except
        # while a lost turn pauses the conversation; and whatever runs regardless, its replies
        # are dropped (`_withdrawn`).
        deliveries = set(self._deliveries.get(request_id, set()))
        self._withdraw(deliveries)
        queue = await hermes_queue.read_queue(self, self._session_key_of.get(request_id, ""))
        if queue is not None:
            await queue.cancel(deliveries)
        source = self.build_source(chat_id=conversation_id, chat_type=CHAT_TYPE)
        # 🔴 A turn waiting on a question ignores `/stop` (#2233): Hermes's clarify wait
        # returns only on an answer, its timeout or `clear_session`, and its gateway leaves
        # a pending clarify in place for a slash command. The blocked turn kept Hermes's
        # session lease, and the next turn waited behind it past its request's deadline.
        # So the question is released FIRST; then the stop takes.
        self._pending_questions.pop(conversation_id, None)
        self._release_questions(
            self._session_key_of.get(request_id) or self._session_key_for(source)
        )
        await self._stop_turn(conversation_id, request_id)
        # 🔴 The companion has already moved this request to cancelled, so the
        # `done` Hermes's completion hook would otherwise send is a frame with no
        # transition — and it would say `empty`, because the post count went with
        # the request.
        self._forget(request_id)

    # ---------------------------------------------------------------- helpers

    async def _stop_turn(self, conversation_id: str, request_id: str) -> None:
        """Hermes's own ``/stop`` for the turn running on a conversation."""
        stop = MessageEvent(
            text="/stop",
            message_type=MessageType.COMMAND,
            source=self.build_source(chat_id=conversation_id, chat_type=CHAT_TYPE),
            allow_gateway_control=True,
        )
        try:
            await self.handle_message(stop)
        except Exception as exc:  # noqa: BLE001
            logger.warning("uffici: the stop event was refused (%s)", type(exc).__name__)

    def _release_questions(self, session_key: str) -> int:
        """Answer every question pending on a session with nothing, so its turn can end.

        Best-effort: a Hermes whose clarify store has moved costs today's behaviour —
        the stop alone — and never the cancel.
        """
        if not session_key:
            return 0
        try:
            from tools.clarify_gateway import clear_session  # type: ignore[import-not-found]

            released = int(clear_session(session_key) or 0)
        except Exception as exc:  # noqa: BLE001 — a moved internal is a fallback
            logger.warning(
                "uffici: a pending question could not be released (%s); the stop may wait "
                "for Hermes's own timeout",
                type(exc).__name__,
            )
            return 0
        if released:
            logger.info("uffici: released %d pending question(s) so the stop can take", released)
        return released

    def _forget(self, request_id: str, *, keep_chain: bool = False) -> None:
        # Remembered as closed, bounded, so a late lifecycle hook for it is a
        # no-op rather than a second terminal frame.
        self._closed[request_id] = None
        self._unprocessed.discard(request_id)
        self._admitting.discard(request_id)
        self._provisional.discard(request_id)
        self._deliveries.pop(request_id, None)
        self._held_before_reset.pop(request_id, None)
        self._tools.forget(request_id)
        # A continuation into a request that is over leads nowhere (#2232): bounded by the
        # requests still open, never by the life of the process. Unless the request closed
        # because its turn ASKED: that turn carries on through it (#2296), and its end
        # pops the chain.
        if not keep_chain:
            for asked, answering in list(self._continues.items()):
                if answering == request_id:
                    del self._continues[asked]
        if len(self._closed) > CLOSED_MEMORY:
            del self._closed[next(iter(self._closed))]
        conversation_id = self._conversation_of.pop(request_id, None)
        self._session_key_of.pop(request_id, None)
        if conversation_id is not None and self._open_request.get(conversation_id) == request_id:
            self._open_request.pop(conversation_id, None)
        self._posts.pop(request_id, None)
        self._outbox.pop(request_id, None)
        self._awaiting_opener.pop(request_id, None)
        settling = self._settling.pop(request_id, None)
        if settling is not None:
            settling.cancel()
        self._settling_outcome.pop(request_id, None)

    async def _send(self, frame: dict[str, Any]) -> bool:
        if self._client is None:
            logger.warning("uffici: not connected; dropping frame", extra=describe_frame(frame))
            return False
        return await self._client.send(frame)

    def _session_key_for(self, source: Any) -> str:
        """Hermes's own key for this conversation's session, or empty when unreadable.

        The base adapter's ``_source_session_key`` is preferred because it applies the
        operator's session settings exactly as the runner does; the plain rule is the
        fallback, and for a ``dm`` with a chat id the two agree.
        """
        try:
            own = getattr(self, "_source_session_key", None)
            return str(own(source) if callable(own) else build_session_key(source))
        except Exception as exc:  # noqa: BLE001 — an unreadable key means the probe sees idle
            # 🔴 Said, because it silently turns the busy wait off: every close would
            # trust the completion hook again, which is the `empty` of #2164.
            logger.warning(
                "uffici: Hermes's session key could not be read (%s); a close will not "
                "wait for the harness to go idle",
                type(exc).__name__,
            )
            return ""

    def _still_answering(self, request_id: str) -> bool:
        """Whether this request is still the one open on its conversation.

        A newer brief on the same conversation supersedes it, and the busy state from
        then on is the NEW turn's — waiting on it would hold the old request open for
        as long as the conversation stays active.
        """
        conversation_id = self._conversation_of.get(request_id)
        return conversation_id is not None and self._open_request.get(conversation_id) == request_id

    def _harness_busy(self, session_key: str) -> bool:
        """Whether Hermes is still working on this session.

        🔴 Idle is FOUR things, all read from Hermes (#2164): the base adapter's
        processing guard (``_active_sessions`` — held until after the final send), no
        message waiting to be merged in (``_pending_messages``), no running-turn slot in
        the runner (``_is_session_running``), and no startup restore in flight (which
        queues the message and reports it complete before it has run). Each is an
        internal that can move between versions, so an absent one reads as idle: a
        renamed attribute costs the old behaviour, never a request held forever.
        """
        if not session_key:
            return False
        try:
            for name in ("_active_sessions", "_pending_messages"):
                held = getattr(self, name, None)
                if isinstance(held, dict) and session_key in held:
                    return True
            runner = getattr(self, "gateway_runner", None)
            if runner is None:
                return False
            if bool(getattr(runner, "_startup_restore_in_progress", False)):
                return True
            running = getattr(runner, "_is_session_running", None)
            return bool(callable(running) and running(session_key))
        except Exception:  # noqa: BLE001 — a probe that raises reads as idle
            return False

    async def _session_is_fresh(self, source: Any) -> bool:
        """Whether the session Hermes will run this brief on has no transcript.

        🔴 Read from Hermes's ROUTING decision, never from a lookup alone (#2414). An entry
        in the store's index can be a session Hermes is about to replace: one ``suspended``
        by ``/stop`` or the stuck-restart counter, one whose row was ended in ``state.db``
        while the gateway stayed alive, or — on a Hermes before ``v2026.9.24`` — one its
        reset policy expired by time. Hermes replaces it inside ``get_or_create_session``,
        with a new session id and no history, the moment the message routes; a plugin that
        read the key's presence acked ``resumed`` a moment earlier, so no opener came, and
        the model answered the newest messages of a conversation it could not see. So when
        an entry exists the plugin routes through the store's own call — the one the turn
        makes, which then lands on the same session — and reads that session's transcript
        through the store's own reader, which follows a compression tip to the same
        conversation. Empty is fresh.

        🔴 With NO entry the plugin routes nothing and answers ``fresh``: there is nothing
        to replace, and creating the session here would change what the turn sees — Hermes
        treats a session as new only while its ``created_at`` equals its ``updated_at``, and
        the turn's own routing would touch it first, so its ``session:start`` hook (and
        auto-loaded skills) would never fire for a new conversation. A suspended session
        replaced here keeps that status through ``was_auto_reset``, which the turn consumes;
        one replaced because its row was ended in ``state.db`` carries no flag, so its first
        turn does not emit ``session:start`` — a residual of that rare path, accepted over
        setting Hermes's own flags from a plugin.

        Neither the entry's ``was_auto_reset`` nor a changed session id is the test: the
        first stays on the entry after the reset's first turn, and the second also moves
        on a compression heal, which keeps the history.

        Routing here passes ``touch_activity=False``: a brief that never becomes a turn
        must not move the conversation's activity clock; the turn's own routing touches it.
        The store is synchronous and guarded by a ``threading.Lock`` (Hermes's own
        ``AsyncSessionStore`` offloads every call to a thread the same way), so the calls
        leave the event loop — inside one bound, past which the answer is ``fresh``.
        Frames are handled one at a time, so while it waits every other frame on the wire
        waits too — a cancel, a call's result, another conversation's brief — which is why
        the bound is short: SQLite answers in milliseconds, and only a locked ``state.db``
        reaches it. 🔴 That one-at-a-time dispatch is also why the await here is safe: the
        redelivery check runs before it and the request is registered after it, with no
        other brief able to enter between.

        🔴 When it cannot be answered, the answer is FRESH. A wrong "resumed" costs the
        model its whole recalled history — it answers a conversation it cannot see. A
        wrong "fresh" costs one extra read. The two mistakes are not the same size.
        """
        store = getattr(self, "_session_store", None)
        lookup = getattr(store, "lookup_by_session_key", None)
        route = getattr(store, "get_or_create_session", None)
        load = getattr(store, "load_transcript", None)
        if not callable(lookup) or not callable(route) or not callable(load):
            return True
        key = self._session_key_for(source)

        async def read() -> list:
            known = await asyncio.to_thread(lookup, key)
            if not getattr(known, "session_id", None):
                return []
            entry = await asyncio.to_thread(route, source, touch_activity=False)
            return await asyncio.to_thread(load, entry.session_id)

        try:
            history = await asyncio.wait_for(read(), SESSION_READ_TIMEOUT_SECONDS)
        except Exception as exc:  # noqa: BLE001 — an internal that moved costs a fresh session
            logger.warning(
                "uffici: could not read Hermes's session for the brief (%s); treating it as fresh",
                type(exc).__name__,
            )
            return True
        return not history

    def _reset_session(self, source: Any) -> None:
        store = getattr(self, "_session_store", None)
        reset = getattr(store, "reset_session", None)
        if not callable(reset):
            return
        try:
            reset(build_session_key(source))
        except Exception as exc:  # noqa: BLE001
            logger.warning("uffici: resetting the session failed (%s)", type(exc).__name__)


def _question_card(
    question: str, choices: list[str] | None, clarify_id: str, multi_select: bool
) -> tuple[str, dict[str, Any]] | None:
    """The question as the wire carries it, or ``None`` when the wire cannot (#2232)."""
    text = (question or "").strip()
    if not text or not QUESTION_ID_RE.match(str(clarify_id or "")):
        return None
    offered = [str(choice).strip() for choice in (choices or [])]
    if len(offered) > QUESTION_MAX_CHOICES or any(
        not choice or _utf16_len(choice) > QUESTION_CHOICE_MAX_CHARS for choice in offered
    ):
        return None
    return text[:POST_TEXT_MAX], {
        "id": str(clarify_id),
        "choices": offered,
        "multiSelect": bool(multi_select) and bool(offered),
    }


def _workspace_of(frame: Any, features: frozenset[str]) -> Path | None:
    """The workspace a companion hello names, when it carries ``files`` (#2674).

    Absolute, as the companion sees it; in a pod the shared volume is mounted at the same
    path in both containers, so the plugin joins every ``localPath`` to it as it is.
    """
    if FEATURE_FILES not in features or not isinstance(frame, dict):
        return None
    workspace = frame.get("workspace")
    if not isinstance(workspace, str) or not workspace:
        return None
    path = Path(workspace)
    return path if path.is_absolute() else None


def _message_type_for(media_types: list[str]) -> MessageType:
    """The message-level type Hermes's other adapters set: a photo when every file is an
    image, a document when any is not, text when there are none. Hermes routes each file by
    its own MIME first; this is what it falls back to."""
    if not media_types:
        return MessageType.TEXT
    if all(kind.startswith("image/") for kind in media_types):
        return MessageType.PHOTO
    return MessageType.DOCUMENT


def _utf16_len(text: str) -> int:
    """Length as the platform's schemas count it: UTF-16 units, not code points."""
    return len(text.encode("utf-16-le")) // 2


def _done_frame(request_id: str, outcome: ProcessingOutcome, posts: int) -> dict[str, Any]:
    """The `done` a turn's end sends: how it ended, never why in the harness's words."""
    if outcome == ProcessingOutcome.CANCELLED:
        return {"v": 1, "type": "done", "requestId": request_id, "outcome": "cancelled"}
    if outcome == ProcessingOutcome.FAILURE:
        # 🔴 An error CLASS, never the provider's message: that text is the
        # model's, or the provider's, and it travels to the platform's audit.
        return {
            "v": 1,
            "type": "done",
            "requestId": request_id,
            "outcome": "error",
            "errorClass": "harness_error",
        }
    return {
        "v": 1,
        "type": "done",
        "requestId": request_id,
        "outcome": "answered" if posts else "empty",
    }


def _person_answer(delta: list) -> str | None:
    """The last thing a PERSON said in a delta — what answers a question."""
    for entry in reversed(delta or []):
        if not isinstance(entry, dict):
            continue
        author = entry.get("author") if isinstance(entry.get("author"), dict) else {}
        text = str(entry.get("text") or "").strip()
        if author.get("type") in PERSON_AUTHORS and entry.get("kind") == "message" and text:
            return text
    return None


def _resolve_question(pending: dict[str, str], answer: str) -> bool:
    """Hand Hermes the answer: its own coercion first (a number, a label, a list for a
    multi-select), then the words as they are — the free answer. Best-effort: a moved
    internal answers False, and the brief becomes an ordinary turn."""
    try:
        from tools.clarify_gateway import (  # type: ignore[import-not-found]
            resolve_gateway_clarify,
            resolve_text_response_for_session,
        )

        if resolve_text_response_for_session(pending["sessionKey"], answer):
            return True
        return bool(resolve_gateway_clarify(pending["clarifyId"], answer))
    except Exception as exc:  # noqa: BLE001 — a moved internal is a fallback
        logger.warning(
            "uffici: a question could not be answered in Hermes (%s)", type(exc).__name__
        )
        return False


async def _default_connect(address: Any) -> Any:  # pragma: no cover - needs a real socket
    """Open the WebSocket, through the library Hermes already ships."""
    import websockets

    if address.kind == "socket":
        return await websockets.unix_connect(address.socket_path, address.url)
    return await websockets.connect(address.url)


def _spawn(coro: Any) -> Any:
    """Run the wire loop beside the gateway."""
    return asyncio.ensure_future(coro)


def check_requirements() -> bool:
    """PASSIVE probe: are this plugin's dependencies importable right now?

    Side-effect free, because Hermes calls it from status displays that must
    never install anything.
    """
    try:
        import websockets  # noqa: F401
    except ImportError:
        return False
    return True


def is_connected(config: PlatformConfig) -> bool:
    """Whether this platform is configured enough to connect."""
    get_env = env_reader()
    try:
        resolve_address(get_env)
        resolve_token(get_env)
    except WireConfigError as exc:
        # 🔴 Said once (#3119 review): Hermes skips a platform that is not connected, and a
        # silent False left nothing to say why. The message names variables, never a value.
        message = str(exc)
        if message not in _UNCONFIGURED_SAID:
            _UNCONFIGURED_SAID.add(message)
            logger.warning("uffici: not connecting — %s", message)
        return False
    return True


def log_shipping_on(get_env: Callable[[str], str | None]) -> bool:
    """Whether this machine's lines leave it: on unless ``UFFICI_LOG_SHIPPING=off``."""
    return (get_env(LOG_SHIPPING_ENV) or "").strip().lower() != "off"


def register(ctx: Any) -> None:
    """The plugin's entry point, called by Hermes at startup."""
    # 🔴 Capture starts HERE, at plugin load (#2313): Hermes logs its startup warnings
    # after loading its plugins and before connecting them, and a handler installed at
    # connect never saw one.
    if log_shipping_on(env_reader()):
        install(shared_handler())
    # What the agent did with Hermes's OWN tools, by name, for its posts (#2350). The hook
    # is Hermes's observer seam (`post_tool_call`); it never changes a call.
    register_hook = getattr(ctx, "register_hook", None)
    if callable(register_hook):
        register_hook("post_tool_call", on_post_tool_call)
    ctx.register_platform(
        name=PLATFORM_NAME,
        label="Uffici",
        # 🔴 The plugin's context goes to the adapter: the agent's Uffici tools are
        # registered through it, as this plugin's (#2350).
        adapter_factory=lambda cfg: UfficiAdapter(cfg, plugin_ctx=ctx),
        check_fn=check_requirements,
        is_connected=is_connected,
        install_hint="pip install websockets   # already a Hermes dependency",
        emoji="🏢",
        # 🔴 0 means NO LIMIT in the registry, and that is deliberate: the
        # platform already bounded the transcript to the budget this plugin
        # declared, and a second cap here would chop a reply the platform sized.
        max_message_length=0,
        platform_hint=PLATFORM_HINT,
        # 🔴 Both deliberately absent: no allowlist and no allow-all switch.
        # Authorization is upstream (see ``UfficiAdapter``), and an allow-all
        # environment variable on this platform would be a way to widen access
        # to a conversation the platform never granted.
    )
