"""LangChain BaseChatModel transport for live external-agent execution and deterministic replay.

This module provides a minimal, honest LangChain chat-model interface with two explicit modes:

1. ``live`` mode (``execution_mode="live_external_agent"``):
   Each model turn serializes the incoming messages and bound tool schemas to a local
   file-exchange directory (``req_NNN.json``), waits for a matching response file
   (``resp_NNN.json``) produced by the connected external agent, converts that response into a
   genuine LangChain ``AIMessage`` (including structured ``tool_calls``), and records the turn
   into an auditable trace file.

2. ``replay`` mode (``execution_mode="recorded_replay"``):
   Loads a previously recorded live trace file, verifies at each turn that the normalized
   incoming messages and bound tool names match the recorded request fingerprint (SHA-256),
   and returns the recorded ``AIMessage`` so the official framework agent graph and all of its
   Python/EDA/sandbox tools execute deterministically on the real dataset without claiming
   fresh live inference.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Sequence, Union

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import Field, PrivateAttr


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def serialize_message(msg: Any) -> Dict[str, Any]:
    """Convert a LangChain BaseMessage (or tuple/dict message) into a stable JSON dict."""
    if isinstance(msg, tuple) and len(msg) == 2:
        role, content = msg
        return {"type": str(role), "content": content if isinstance(content, (str, list, dict)) else str(content)}
    if isinstance(msg, dict):
        return {
            "type": str(msg.get("type") or msg.get("role") or "unknown"),
            "content": msg.get("content", ""),
        }
    payload: Dict[str, Any] = {
        "type": getattr(msg, "type", msg.__class__.__name__.lower()),
        "content": msg.content if isinstance(msg.content, (str, list, dict)) else str(msg.content),
    }
    name = getattr(msg, "name", None)
    if name:
        payload["name"] = name
    if isinstance(msg, AIMessage) and msg.tool_calls:
        payload["tool_calls"] = [
            {
                "id": tc.get("id", ""),
                "name": tc.get("name", ""),
                "args": tc.get("args", {}),
            }
            for tc in msg.tool_calls
        ]
    if isinstance(msg, ToolMessage):
        payload["tool_call_id"] = msg.tool_call_id
        # Do not inline giant binary/base64 artifacts in model-facing prompt serialization;
        # LangGraph tools pass `content` to the model and keep `artifact` separately in state.
        if getattr(msg, "artifact", None) is not None:
            art = msg.artifact
            if isinstance(art, dict):
                payload["artifact_keys"] = list(art.keys())
            else:
                payload["artifact_type"] = type(art).__name__
    return payload


def serialize_tools(tools: Sequence[Union[Dict[str, Any], type, Callable, BaseTool]]) -> List[Dict[str, Any]]:
    """Serialize bound LangChain tools into standard JSON tool schemas."""
    schemas: List[Dict[str, Any]] = []
    for tool_obj in tools:
        try:
            schema = convert_to_openai_tool(tool_obj)
        except Exception:
            schema = {
                "type": "function",
                "function": {
                    "name": getattr(tool_obj, "name", getattr(tool_obj, "__name__", str(tool_obj))),
                    "description": getattr(tool_obj, "description", ""),
                    "parameters": {},
                },
            }
        schemas.append(schema)
    return schemas


def _canonicalize_prompt_text(text: Any) -> Any:
    """Normalize known process-hash-dependent set ordering in upstream prompt strings.

    ai-data-science-team's DataVisualizationAgent builds ``COLUMN ALIASES (user -> dataset):``
    by iterating over a Python ``set``, whose order varies with PYTHONHASHSEED across runs.
    Sorting only that comma-separated alias list preserves strict verification of all prompt
    instructions, schema, sample rows, and tool observations across processes.
    """
    if not isinstance(text, str) or "COLUMN ALIASES (user -> dataset):\n" not in text:
        return text
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.strip() == "COLUMN ALIASES (user -> dataset):" and i + 1 < len(lines):
            items = [part.strip() for part in lines[i + 1].split(",") if part.strip()]
            lines[i + 1] = ", ".join(sorted(items))
    return "\n".join(lines)


def compute_request_fingerprint(
    serialized_messages: List[Dict[str, Any]],
    tool_schemas: List[Dict[str, Any]],
) -> str:
    """Compute a deterministic SHA-256 fingerprint over messages and tool names.

    Excludes ephemeral runtime IDs while strictly binding message roles, contents,
    tool call names/arguments, and available tool names so replay verifies prompt
    and observation fidelity.
    """
    canonical_messages = []
    for m in serialized_messages:
        entry: Dict[str, Any] = {
            "type": m.get("type"),
            "name": m.get("name"),
            "content": _canonicalize_prompt_text(m.get("content")),
        }
        if "tool_calls" in m:
            entry["tool_calls"] = [
                {"name": tc.get("name"), "args": tc.get("args", {})}
                for tc in m["tool_calls"]
            ]
        canonical_messages.append(entry)

    tool_names = [
        t.get("function", {}).get("name", t.get("name", ""))
        for t in tool_schemas
    ]
    blob = json.dumps(
        {"messages": canonical_messages, "tool_names": tool_names},
        sort_keys=True,
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


class _SharedSessionState:
    """Mutable turn counter and trace recorder shared across bind_tools clones."""

    def __init__(self, replay_turns: Optional[List[Dict[str, Any]]] = None) -> None:
        self.turn_index: int = 0
        self.recorded_turns: List[Dict[str, Any]] = []
        self.replay_turns: List[Dict[str, Any]] = replay_turns or []
        self.fingerprint_checks: List[Dict[str, Any]] = []


class ExternalAgentChatModel(BaseChatModel):
    """LangChain BaseChatModel bridging live external-agent decisions and verified replay."""

    mode: Literal["live", "replay"] = "replay"
    run_name: str = "agent_run"
    exchange_dir: Optional[str] = None
    trace_path: Optional[str] = None
    poll_interval_seconds: float = 0.25
    timeout_seconds: float = 600.0
    strict_replay_fingerprint: bool = True
    bound_tools_schemas: List[Dict[str, Any]] = Field(default_factory=list)

    _session: _SharedSessionState = PrivateAttr()

    def model_post_init(self, __context: Any) -> None:
        replay_turns: Optional[List[Dict[str, Any]]] = None
        if self.mode == "replay":
            if not self.trace_path:
                raise ValueError("trace_path is required when mode='replay'.")
            trace_file = Path(self.trace_path)
            if not trace_file.exists():
                raise FileNotFoundError(f"Recorded trace file not found: {trace_file}")
            trace_data = json.loads(trace_file.read_text(encoding="utf-8"))
            replay_turns = trace_data.get("turns", [])
            if not replay_turns:
                raise ValueError(f"Recorded trace file has no turns: {trace_file}")
        elif self.mode == "live":
            if not self.exchange_dir:
                raise ValueError("exchange_dir is required when mode='live'.")
            exchange = Path(self.exchange_dir)
            exchange.mkdir(parents=True, exist_ok=True)
            if any(exchange.glob("resp_*.json")):
                raise FileExistsError(
                    "A fresh live run requires an exchange folder without old response files. "
                    "Archive or clear local_exchange responses before starting a new live session."
                )
        self._session = _SharedSessionState(replay_turns=replay_turns)

    @property
    def _llm_type(self) -> str:
        return "external_agent_bridge"

    @property
    def execution_mode_label(self) -> str:
        return "live_external_agent" if self.mode == "live" else "recorded_replay"

    @property
    def recorded_turns(self) -> List[Dict[str, Any]]:
        return self._session.recorded_turns

    @property
    def fingerprint_checks(self) -> List[Dict[str, Any]]:
        return self._session.fingerprint_checks

    def bind_tools(
        self,
        tools: Sequence[Union[Dict[str, Any], type, Callable, BaseTool]],
        *,
        tool_choice: Optional[Union[str, bool]] = None,
        **kwargs: Any,
    ) -> Runnable:
        """Bind tool schemas while preserving the shared turn/trace session state."""
        schemas = serialize_tools(tools)
        clone = self.model_copy(update={"bound_tools_schemas": schemas})
        clone._session = self._session
        return clone

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        self._session.turn_index += 1
        turn_no = self._session.turn_index

        serialized_messages = [serialize_message(m) for m in messages]
        active_tools = list(self.bound_tools_schemas)
        if not active_tools and "tools" in kwargs and kwargs["tools"]:
            active_tools = serialize_tools(kwargs["tools"])

        req_fingerprint = compute_request_fingerprint(serialized_messages, active_tools)

        if self.mode == "live":
            response_payload = self._exchange_live_turn(
                turn_no=turn_no,
                serialized_messages=serialized_messages,
                tool_schemas=active_tools,
                request_fingerprint=req_fingerprint,
            )
        else:
            response_payload = self._replay_turn(
                turn_no=turn_no,
                request_fingerprint=req_fingerprint,
            )

        content = response_payload.get("content", "") or ""
        raw_tool_calls = response_payload.get("tool_calls", []) or []
        tool_calls = []
        for idx, tc in enumerate(raw_tool_calls):
            tc_args = dict(tc.get("args", {}) or {})
            if "data_raw" in tc_args:
                raise ValueError(
                    "Model tool call must NOT include 'data_raw'; it is injected by LangGraph state."
                )
            tool_calls.append(
                {
                    "id": tc.get("id") or f"call_{self.run_name}_{turn_no:03d}_{idx + 1}",
                    "name": tc["name"],
                    "args": tc_args,
                    "type": "tool_call",
                }
            )

        ai_msg = AIMessage(
            content=content,
            tool_calls=tool_calls,
            response_metadata={
                "bridge_execution_mode": self.execution_mode_label,
                "bridge_run_name": self.run_name,
                "bridge_turn": turn_no,
                "request_fingerprint_sha256": req_fingerprint,
            },
        )

        if self.mode == "live":
            turn_record = {
                "turn": turn_no,
                "timestamp_utc": _utc_now_iso(),
                "request_fingerprint_sha256": req_fingerprint,
                "bound_tool_names": [
                    t.get("function", {}).get("name", t.get("name", ""))
                    for t in active_tools
                ],
                "request_messages": serialized_messages,
                "response": {
                    "content": content,
                    "tool_calls": [
                        {"id": tc["id"], "name": tc["name"], "args": tc["args"]}
                        for tc in tool_calls
                    ],
                },
            }
            self._session.recorded_turns.append(turn_record)
            if self.trace_path:
                self.save_trace(Path(self.trace_path))

        return ChatResult(
            generations=[ChatGeneration(message=ai_msg)],
            llm_output={
                "bridge_execution_mode": self.execution_mode_label,
                "bridge_turn": turn_no,
            },
        )

    def _exchange_live_turn(
        self,
        turn_no: int,
        serialized_messages: List[Dict[str, Any]],
        tool_schemas: List[Dict[str, Any]],
        request_fingerprint: str,
    ) -> Dict[str, Any]:
        assert self.exchange_dir is not None
        exch = Path(self.exchange_dir)
        exch.mkdir(parents=True, exist_ok=True)
        req_file = exch / f"req_{turn_no:03d}.json"
        resp_file = exch / f"resp_{turn_no:03d}.json"

        request_doc = {
            "run_name": self.run_name,
            "turn": turn_no,
            "timestamp_utc": _utc_now_iso(),
            "request_fingerprint_sha256": request_fingerprint,
            "tools": tool_schemas,
            "messages": serialized_messages,
        }
        tmp_req = exch / f".req_{turn_no:03d}.json.tmp"
        tmp_req.write_text(json.dumps(request_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp_req.replace(req_file)
        print(
            f"[ExternalAgentBridge:{self.run_name}] Wrote {req_file.name} "
            f"(turn={turn_no}, messages={len(serialized_messages)}, tools={len(tool_schemas)}). "
            f"Waiting for {resp_file.name}...",
            flush=True,
        )

        deadline = time.monotonic() + self.timeout_seconds
        while time.monotonic() < deadline:
            if resp_file.exists():
                raw = resp_file.read_text(encoding="utf-8").strip()
                if raw:
                    try:
                        parsed = json.loads(raw)
                        print(
                            f"[ExternalAgentBridge:{self.run_name}] Received {resp_file.name} "
                            f"(tool_calls={len(parsed.get('tool_calls', []) or [])}, "
                            f"content_chars={len(parsed.get('content', '') or '')}).",
                            flush=True,
                        )
                        return parsed
                    except json.JSONDecodeError:
                        # Writer may still be flushing if not atomic; retry briefly.
                        pass
            time.sleep(self.poll_interval_seconds)

        raise TimeoutError(
            f"Timed out after {self.timeout_seconds}s waiting for external agent response at {resp_file}"
        )

    def _replay_turn(self, turn_no: int, request_fingerprint: str) -> Dict[str, Any]:
        if turn_no > len(self._session.replay_turns):
            raise RuntimeError(
                f"Replay exhausted for {self.run_name}: requested turn {turn_no}, "
                f"but recorded trace only contains {len(self._session.replay_turns)} turns."
            )
        recorded = self._session.replay_turns[turn_no - 1]
        expected_fp = recorded.get("request_fingerprint_sha256", "")
        matched = expected_fp == request_fingerprint
        self._session.fingerprint_checks.append(
            {
                "turn": turn_no,
                "expected_fingerprint": expected_fp,
                "actual_fingerprint": request_fingerprint,
                "fingerprint_matched": matched,
            }
        )
        if not matched and self.strict_replay_fingerprint:
            raise ValueError(
                f"Replay request fingerprint mismatch on {self.run_name} turn {turn_no}: "
                f"expected {expected_fp}, got {request_fingerprint}. "
                "Prompts, tool schemas, or dataset observations differ from the recorded live run."
            )
        return recorded["response"]

    def save_trace(self, path: Path, extra_metadata: Optional[Dict[str, Any]] = None) -> None:
        """Write the recorded live trace JSON cleanly to disk."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "run_name": self.run_name,
            "recorded_execution_mode": "live_external_agent",
            "saved_at_utc": _utc_now_iso(),
            "turn_count": len(self._session.recorded_turns),
            "turns": self._session.recorded_turns,
        }
        if extra_metadata:
            payload["metadata"] = extra_metadata
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(path)
