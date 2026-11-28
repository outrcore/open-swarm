#!/usr/bin/env python3
"""Open Swarm v0.1 — Parallel worktree coding orchestrator with OutrCore prefix-cache & spend-cap metering.

Can run against any OpenAI-compatible `--backend-url` (e.g. A5000 Pod, inference.outrcore.com,
AntSeed local proxy http://127.0.0.1:8377/v1, or local Spark), fanning out N independent
git-worktree coding agents that share a deterministic repo-tree system prefix (for 90%+
k5cuda prefix cache reuse), running per-worktree acceptance tests, collecting unified diffs
for human approval, and emitting a JSON receipt with exact token/cache/cost telemetry.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import ipaddress
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import time
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request

SWARM_DIR = Path(__file__).resolve().parent
if str(SWARM_DIR) not in sys.path:
    sys.path.insert(0, str(SWARM_DIR))

from continuity_store import compute_file_hashes  # noqa: E402
from metering import PricingSchedule, RunMeter, SpendCapExceeded  # noqa: E402


def build_shared_repo_prefix(
    repo: Path,
    max_files: int = 60,
    max_total_chars: int = 6000,
    context_brief: str = "",
    max_file_bytes: int = 3072,
) -> str:
    """Deterministic repository context shared byte-for-byte across all parallel workers for prefix caching."""
    from agent_tools import index_repo_symbols

    files: list[str] = []
    for p in sorted(repo.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(repo).as_posix()
        if rel.startswith(".git/") or "__pycache__" in rel or rel.endswith(".pyc"):
            continue
        files.append(rel)
        if len(files) >= max_files:
            break
    prioritized = sorted(files, key=lambda r: (0 if Path(r).name.lower() == "readme.md" else 1, r))
    snippets: list[str] = []
    total_chars = 0
    for rel in prioritized:
        fp = repo / rel
        if fp.stat().st_size > max_file_bytes:
            continue
        txt = fp.read_text(encoding="utf-8", errors="replace")
        block = f"### FILE: {rel}\n```\n{txt}\n```"
        if snippets and total_chars + len(block) > max_total_chars:
            continue
        snippets.append(block[:max_total_chars] if not snippets and len(block) > max_total_chars else block)
        total_chars += len(snippets[-1])
        if total_chars >= max_total_chars:
            break
    tree_txt = "\n".join(f"- {f}" for f in files)
    symbols_txt = index_repo_symbols(repo, max_chars=1800)
    parts = [
        "You are an expert Python engineer operating inside an OutrCore Open Swarm git worktree.\n"
        "Output ONLY clean, complete file updates using explicit fenced file blocks:\n"
        "```file:relative/path.py\n<full file content>\n```\n"
        "Keep internal reasoning brief (<250 words) so plenty of tokens remain for complete ```file:relative/path.py``` blocks.\n"
        "Keep edits minimal, preserve existing behavior/tests, and write thorough unittest cases.\n\n"
        f"## Repository Tree ({repo.name})\n{tree_txt}"
    ]
    if symbols_txt:
        parts.append(f"## Symbol Index\n{symbols_txt}")
    if context_brief.strip():
        parts.append(f"## Prior Continuity & Notes\n{context_brief.strip()}")
    parts.append("## Existing Files\n" + "\n\n".join(snippets))
    return "\n\n".join(parts)


FILE_BLOCK_RE = re.compile(r"^[ \t]*```file:([^\n`]+)\r?\n(.*?)^[ \t]*```[ \t]*$", re.DOTALL | re.MULTILINE)
_FILE_HEADER_RE = re.compile(r"^[ \t]*```file:([^\n`]+)\r?\n", re.MULTILINE)
_CLOSE_FENCE_RE = re.compile(r"^[ \t]*```[ \t]*$", re.MULTILINE)


def _write_confined_block(root: Path, rel_raw: str, body: str) -> str | None:
    rel = rel_raw.strip().lstrip("/")
    if not rel or ".." in Path(rel).parts or rel.startswith(".git"):
        return None
    target = (root / rel).resolve()
    if not (target == root or str(target).startswith(str(root) + os.sep)):
        return None
    target.parent.mkdir(parents=True, exist_ok=True)
    if body and not body.endswith("\n"):
        body += "\n"
    target.write_text(body, encoding="utf-8")
    return rel


def apply_file_blocks(worktree: Path, content: str) -> list[str]:
    """Safely write ```file:rel/path``` blocks strictly inside `worktree`."""
    written: list[str] = []
    root = worktree.resolve()
    txt = content or ""
    headers = list(_FILE_HEADER_RE.finditer(txt))
    for i, hdr in enumerate(headers):
        end = headers[i + 1].start() if i + 1 < len(headers) else len(txt)
        segment = txt[hdr.end() : end]
        close = _CLOSE_FENCE_RE.search(segment)
        body = segment[: close.start()] if close else segment
        rel = _write_confined_block(root, hdr.group(1), body)
        if rel:
            written.append(rel)
    return written


def _parse_sse_chunk(
    chunk: dict[str, Any],
    content_chunks: list[str],
    reasoning_chunks: list[str],
    state: dict[str, Any],
    now: float,
    on_delta: Callable[[str, str], None] | None = None,
) -> None:
    if isinstance(chunk.get("usage"), dict):
        state["usage"] = chunk["usage"]
    if isinstance(chunk.get("timings"), dict):
        state["timings"] = chunk["timings"]
    choice = (chunk.get("choices") or [{}])[0]
    if choice.get("finish_reason") is not None:
        state["finish_reason"] = choice.get("finish_reason")
    delta = choice.get("delta") or choice.get("message") or {}
    r_piece = delta.get("reasoning_content") or ""
    c_piece = delta.get("content") or ""
    if (r_piece or c_piece) and state["t_first_tok"] is None:
        state["t_first_tok"] = now
    if r_piece:
        reasoning_chunks.append(r_piece)
        if on_delta is not None:
            on_delta("reasoning", r_piece)
    if c_piece:
        content_chunks.append(c_piece)
        if on_delta is not None:
            on_delta("content", c_piece)


def build_reasoning_payload_fields(
    base_url: str,
    reasoning_effort: str | None,
    reasoning_budget: int | None = None,
) -> dict[str, Any]:
    """Build provider-appropriate reasoning / thinking payload fields (`{}` for `'auto'` or `None`)."""
    if reasoning_effort is None:
        return {}
    from orchestrator import REASONING_BUDGET_TOKENS, normalize_reasoning_effort

    effort = normalize_reasoning_effort(reasoning_effort, default="auto")
    if effort == "auto":
        return {}
    budget = (
        max(0, int(reasoning_budget))
        if reasoning_budget is not None
        else int(REASONING_BUDGET_TOKENS.get(effort, 0))
    )
    host = ""
    try:
        host = (urllib.parse.urlsplit(str(base_url or "")).hostname or "").strip().lower()
    except Exception:
        host = ""

    if "openrouter.ai" in host:
        if effort == "off":
            return {"reasoning": {"enabled": False}}
        return {"reasoning": {"effort": effort}}

    is_local = False
    if host in ("", "localhost", "127.0.0.1", "::1") or host.endswith(".local"):
        is_local = True
    else:
        try:
            ip_obj = ipaddress.ip_address(host)
            is_local = (
                ip_obj.is_loopback
                or ip_obj.is_private
                or (isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in ipaddress.ip_network("100.64.0.0/10"))
            )
        except ValueError:
            is_local = False

    if is_local:
        return {
            "chat_template_kwargs": {"enable_thinking": effort != "off"},
            "reasoning_effort": effort,
            "reasoning_budget": budget if effort != "off" else 0,
        }
    return {"reasoning_effort": ("none" if effort == "off" else effort)}


def openai_chat(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int | None = None,
    temperature: float = 0.0,
    timeout_s: int = 600,
    stream: bool = False,
    reasoning_effort: str | None = None,
    reasoning_budget: int | None = None,
    max_thinking_chars: int | None = None,
    allow_thinking_cutoff_retry: bool = True,
    on_delta: Callable[[str, str], None] | None = None,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    if not url.endswith("/v1/chat/completions") and "/v1/" not in url:
        url = base_url.rstrip("/") + "/v1/chat/completions"
    eff_max_think_chars = 0
    if max_thinking_chars is not None:
        eff_max_think_chars = max(0, int(max_thinking_chars))
    elif stream and reasoning_budget is not None and int(reasoning_budget) > 0:
        eff_max_think_chars = max(int(reasoning_budget) * 5, 2400)

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "stream": stream,
    }
    if max_tokens is not None and int(max_tokens) > 0:
        payload["max_tokens"] = int(max_tokens)
    payload.update(build_reasoning_payload_fields(base_url, reasoning_effort, reasoning_budget))
    if stream:
        payload["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream, application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "OutrCore-OpenSwarm/0.1",
        },
        method="POST",
    )
    t0 = time.monotonic()
    content_chunks: list[str] = []
    reasoning_chunks: list[str] = []
    state: dict[str, Any] = {"usage": {}, "timings": {}, "t_first_tok": None, "finish_reason": None}
    thinking_cutoff_triggered = False
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if "text/event-stream" in ctype:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":"):
                    continue
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                _parse_sse_chunk(chunk, content_chunks, reasoning_chunks, state, time.monotonic(), on_delta=on_delta)
                if eff_max_think_chars > 0 and not content_chunks:
                    cur_r_chars = sum(len(x) for x in reasoning_chunks)
                    if cur_r_chars >= eff_max_think_chars:
                        thinking_cutoff_triggered = True
                        break
        else:
            raw_text = resp.read().decode("utf-8", errors="replace").strip()
            if raw_text.startswith("data:"):
                for line in raw_text.splitlines():
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    _parse_sse_chunk(chunk, content_chunks, reasoning_chunks, state, time.monotonic(), on_delta=on_delta)
            else:
                data = json.loads(raw_text)
                choice = (data.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                if msg.get("reasoning_content"):
                    reasoning_chunks.append(msg["reasoning_content"])
                if msg.get("content"):
                    content_chunks.append(msg["content"])
                state["usage"] = data.get("usage") or {}
                state["timings"] = data.get("timings") or {}
                if choice.get("finish_reason") is not None:
                    state["finish_reason"] = choice.get("finish_reason")
    t_end = time.monotonic()
    elapsed_s = max(0.001, t_end - t0)
    reasoning_content = "".join(reasoning_chunks)
    if thinking_cutoff_triggered and allow_thinking_cutoff_retry and not content_chunks:
        usage_p1 = state["usage"]
        p1_prompt = int(usage_p1.get("prompt_tokens") or 0)
        p1_cached = int((usage_p1.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        p1_comp = int(usage_p1.get("completion_tokens") or (len(reasoning_content) // 4))
        digest = reasoning_content[-1200:]
        bridge_msgs = list(messages) + [
            {
                "role": "assistant",
                "content": f"[Thinking budget reached ({len(reasoning_content)} chars). Prior analysis tail:]\n{digest}",
            },
            {
                "role": "user",
                "content": "Thinking budget reached. Now emit your complete, verified implementation / answer directly without further thinking.",
            },
        ]
        retry_resp = openai_chat(
            base_url=base_url,
            api_key=api_key,
            model=model,
            messages=bridge_msgs,
            max_tokens=max_tokens,
            temperature=temperature,
            timeout_s=timeout_s,
            stream=stream,
            reasoning_effort="off",
            reasoning_budget=0,
            max_thinking_chars=0,
            allow_thinking_cutoff_retry=False,
            on_delta=on_delta,
        )
        tot_prompt = p1_prompt + int(retry_resp.get("prompt_tokens") or 0)
        tot_cached = p1_cached + int(retry_resp.get("cached_tokens") or 0)
        tot_comp = p1_comp + int(retry_resp.get("completion_tokens") or 0)
        tot_gen_s = max(0.001, elapsed_s + float(retry_resp.get("gen_s") or 0.0))
        return {
            "content": str(retry_resp.get("content") or ""),
            "reasoning_content": reasoning_content,
            "prompt_tokens": tot_prompt,
            "cached_tokens": tot_cached,
            "completion_tokens": tot_comp,
            "finish_reason": retry_resp.get("finish_reason"),
            "thinking_cutoff": True,
            "gen_s": tot_gen_s,
            "tok_s": round(tot_comp / tot_gen_s, 2),
            "ttft_ms": retry_resp.get("ttft_ms"),
            "wall_s": elapsed_s + float(retry_resp.get("wall_s") or 0.0),
        }

    content = "".join(content_chunks) or reasoning_content or ""
    usage = state["usage"]
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    timings = state["timings"]
    t_first_tok = state["t_first_tok"]
    if timings.get("gen_ms"):
        gen_s = float(timings["gen_ms"]) / 1000.0
    elif t_first_tok is not None:
        gen_s = max(0.001, t_end - t_first_tok)
    else:
        gen_s = elapsed_s
    if timings.get("prompt_ms") is not None:
        ttft_ms: float | None = float(timings["prompt_ms"])
    elif t_first_tok is not None:
        ttft_ms = round((t_first_tok - t0) * 1000.0, 2)
    else:
        ttft_ms = None
    tok_s = round(completion_tokens / max(gen_s, 0.001), 2)
    return {
        "content": content,
        "reasoning_content": reasoning_content,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": completion_tokens,
        "finish_reason": state.get("finish_reason"),
        "gen_s": gen_s,
        "tok_s": tok_s,
        "ttft_ms": ttft_ms,
        "wall_s": elapsed_s,
    }


def _git(cwd: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=check,
    )


def _prepare_shell_cmd_and_env(cmd: str) -> tuple[str, dict[str, str]]:
    """Ensure macOS Finder apps find python3 cleanly by rewriting leading python/python3 and enriching PATH."""
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    extra_bins = f"{Path(sys.executable).parent}:/usr/local/bin:/opt/homebrew/bin"
    cur_path = env.get("PATH") or ""
    env["PATH"] = f"{extra_bins}:{cur_path}" if cur_path else extra_bins
    stripped = str(cmd or "").strip()
    rewritten = re.sub(r"^\s*python3?(?=\s|$)", shlex.quote(sys.executable), stripped)
    return rewritten, env


def run_swarm(
    *,
    repo: Path,
    tasks: list[dict[str, str]],
    base_url: str,
    model: str,
    api_key: str = "outrcore-swarm",
    pricing: PricingSchedule | None = None,
    spend_cap_usd: float | None = 1.0,
    max_tokens: int | None = None,
    keep_worktrees: bool = False,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    max_repair_turns: int = 2,
    auto_review: bool = False,
    continuity_store: Any = None,
    runs_dir: Path | None = None,
    use_tool_loop: bool = True,
    max_tool_turns: int = 8,
    readonly_paths: list[str] | None = None,
    device_registry: Any = None,
    route_to_mesh: bool = True,
    board_store: Any = None,
    board_callback: Callable[..., Any] | None = None,
    run_id: str | None = None,
    sandbox_mode: str = "auto",
    cancel_event: Any = None,
    llm_proxy_url: str = "",
    llm_proxy_token: str = "",
    reasoning_effort: str = "auto",
    auto_escalate_reasoning: bool = True,
    roster_profiles: list[dict[str, Any]] | None = None,
    max_delegation_depth: int = 2,
    max_subagents_per_agent: int = 3,
    user_question_handler: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    goal: str = "",
    thinking_style: str = "auto",
    thought_review: bool = True,
    counter_path_mode: str = "race_and_share",
    trajectory_reviewer_fn: Callable[..., dict[str, Any]] | None = None,
    synthesizer_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Execute `tasks` in parallel isolated git worktrees and return metered diffs + test verdicts."""
    from agent_tools import build_agent_context_brief, detect_file_collisions
    from orchestrator import (
        REASONING_BUDGET_TOKENS,
        build_thinking_style_directive,
        escalate_reasoning_effort,
        plan_task_dag,
        resolve_reasoning_effort,
        resolve_thinking_style,
        review_agent_diff,
        review_agent_trajectory,
        synthesize_parallel_solutions,
    )

    repo = repo.resolve()
    effective_board_store = board_store if board_store is not None else continuity_store
    meter = RunMeter(pricing=pricing, spend_cap_usd=spend_cap_usd)
    context_brief = (
        build_agent_context_brief(repo, continuity=continuity_store, runs_dir=runs_dir)
        if continuity_store is not None
        else ""
    )
    shared_sys = build_shared_repo_prefix(repo, context_brief=context_brief)

    default_specialist_profiles: list[dict[str, Any]] = [
        {"kind": "profile", "role": "reviewer", "model": model, "base_url": base_url, "reasoning_effort": "high", "description": "Independent fresh-context code & test quality reviewer"},
        {"kind": "profile", "role": "debugger", "model": model, "base_url": base_url, "reasoning_effort": "high", "description": "Deep root-cause debugger for tricky failures"},
        {"kind": "profile", "role": "ui-specialist", "model": model, "base_url": base_url, "reasoning_effort": "low", "description": "Interactive frontend / HTML5 canvas UI builder"},
        {"kind": "profile", "role": "security-auditor", "model": model, "base_url": base_url, "reasoning_effort": "high", "description": "Security & confinement boundary auditor"},
        {"kind": "profile", "role": "architect", "model": model, "base_url": base_url, "reasoning_effort": "medium", "description": "API contract and module interface advisor"},
        {"kind": "profile", "role": "thought-reviewer", "model": model, "base_url": base_url, "reasoning_effort": "high", "thinking_style": "first_principles", "description": "Fresh-context trajectory critic that detects tunnel vision and steers or forks counter-paths"},
        {"kind": "profile", "role": "first-principles-solver", "model": model, "base_url": base_url, "reasoning_effort": "high", "thinking_style": "first_principles", "description": "First-principles problem solver working backwards from invariants"},
    ]
    base_team_roster: list[dict[str, Any]] = []
    for idx, t in enumerate(tasks):
        aid = str(t.get("agent_id") or f"coder-{chr(ord('a') + idx)}")
        base_team_roster.append(
            {
                "kind": "peer",
                "agent_id": aid,
                "ticket": str(t.get("id") or f"T-{idx+1:03d}"),
                "title": str(t.get("title") or aid),
                "lane": str(t.get("lane") or "coder"),
                "model": str(t.get("model") or t.get("preferred_model") or model),
            }
        )
    base_team_roster.extend(default_specialist_profiles)
    for prof in roster_profiles or []:
        if isinstance(prof, dict):
            entry = dict(prof)
            entry.setdefault("kind", "profile")
            base_team_roster.append(entry)

    routing_assignments: list[dict[str, Any]] = []
    if route_to_mesh and device_registry is not None:
        try:
            from device_mesh import route_tasks_to_devices

            mesh_devices = device_registry.list_devices(probe=True)
            routing_assignments = route_tasks_to_devices(tasks, mesh_devices, mode="swarm")
        except Exception:
            routing_assignments = []

    def _emit_progress(payload: dict[str, Any]) -> None:
        if on_progress is None:
            return
        try:
            on_progress(payload)
        except Exception:
            pass

    if len(tasks) > 1:
        # Best-effort 1-shot KV prefix pre-warm before parallel fan-out so workers hit cache instead of cold prefill.
        _emit_progress({"kind": "prewarm_start"})
        t_pw0 = time.monotonic()
        pw_ok = False
        try:
            openai_chat(
                base_url=base_url,
                api_key=api_key,
                model=model,
                messages=[
                    {"role": "system", "content": shared_sys},
                    {"role": "user", "content": "Ready."},
                ],
                max_tokens=1,
                temperature=0.0,
                timeout_s=45,
            )
            pw_ok = True
        except Exception:
            pass
        _emit_progress({"kind": "prewarm_done", "ok": pw_ok, "wall_s": round(time.monotonic() - t_pw0, 2)})
    run_id = str(run_id or "").strip() or time.strftime("swarm-%Y%m%d-%H%M%S")
    wt_base = repo.parent / f".open_swarm_{run_id}"
    wt_base.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()
    passing_diffs_by_id: dict[str, str] = {}

    def worker(idx: int, item: dict[str, Any]) -> dict[str, Any]:
        agent_id = str(item.get("agent_id") or f"coder-{chr(ord('a') + idx)}")
        ticket_id = str(item.get("id") or f"T-{idx+1:03d}")
        title = str(item.get("title") or ticket_id)
        item_model = str(item.get("model") or item.get("preferred_model") or model)
        item_base_url = str(item.get("base_url") or base_url)
        item_lane = str(item.get("lane") or "coder")
        item_requested_effort = item.get("reasoning_effort") if item.get("reasoning_effort") is not None else reasoning_effort
        init_effort, init_budget = resolve_reasoning_effort(
            item_requested_effort,
            lane=item_lane,
            repair_attempt=0,
            auto_escalate=auto_escalate_reasoning,
        )
        item_requested_style = item.get("thinking_style") if item.get("thinking_style") is not None else thinking_style
        init_style = resolve_thinking_style(item_requested_style, lane=item_lane)
        fp_directive = build_thinking_style_directive(init_style)
        raw_item_mt = item.get("max_tokens")
        if raw_item_mt not in (None, "", 0, "0"):
            item_max_tokens: int | None = int(raw_item_mt)
        elif max_tokens is not None and int(max_tokens) > 0:
            item_max_tokens = int(max_tokens)
        else:
            item_max_tokens = None
        item_temp = float(item.get("temperature") if item.get("temperature") is not None else 0.0)
        assign = routing_assignments[idx] if idx < len(routing_assignments) else {}
        assigned_device_id = str(assign.get("device_id") or "local")
        assigned_device_name = str(assign.get("device_name") or ("This Mac" if sys.platform == "darwin" else "Local"))
        assigned_is_local = bool(assign.get("is_local", True))
        branch = f"swarm/{run_id}/{agent_id}"
        wt = wt_base / agent_id
        t_ag0 = time.monotonic()
        _git(repo, "worktree", "add", "-B", branch, str(wt), "HEAD")

        applied_deps: list[str] = []
        raw_deps = item.get("depends_on")
        if isinstance(raw_deps, list) and raw_deps:
            for dep_id in raw_deps:
                dep_key = str(dep_id)
                dep_diff = passing_diffs_by_id.get(dep_key, "")
                if not dep_diff.strip():
                    continue
                ap_proc = subprocess.run(
                    ["git", "apply", "--whitespace=nowarn", "-"],
                    input=dep_diff,
                    cwd=str(wt),
                    text=True,
                    capture_output=True,
                    check=False,
                )
                if ap_proc.returncode == 0:
                    _git(wt, "add", "-A")
                    _git(
                        wt,
                        "-c", "user.name=OpenSwarm",
                        "-c", "user.email=swarm@local",
                        "commit",
                        "-m", f"chore: inherit wave dependency {dep_key}",
                        "--no-verify",
                        check=False,
                    )
                    applied_deps.append(dep_key)

        res_info: dict[str, Any] = {
            "agent_id": agent_id,
            "ticket": ticket_id,
            "title": title,
            "model": item_model,
            "lane": item_lane,
            "reasoning_effort": init_effort,
            "reasoning_history": [init_effort],
            "thinking_style": init_style,
            "thought_reviews": [],
            "counter_path": None,
            "adopted_from": "primary",
            "device_id": assigned_device_id,
            "device_name": assigned_device_name,
            "branch": branch,
            "worktree": str(wt),
            "inherited_deps": applied_deps,
            "stage": "worktree",
            "written_files": [],
            "base_file_hashes": {},
            "tests_ok": False,
            "test_output": "",
            "diff": "",
            "repair_attempts": 0,
            "review": None,
            "subagents": [],
            "collaborations": [],
            "questions_asked": [],
            "reasoning_preview": "",
            "output_preview": "",
            "completion_tokens": 0,
            "prompt_tokens": 0,
            "cached_tokens": 0,
            "tok_s": None,
            "ttft_ms": None,
            "error": None,
        }
        prog_state: dict[str, Any] = {
            "stage": "worktree",
            "reasoning_chars": 0,
            "content_chars": 0,
            "turn_chars": 0,
            "snippet": "",
            "last_emit": 0.0,
        }

        def _emit_agent(stage: str, *, force: bool = False) -> None:
            now = time.monotonic()
            changed = stage != prog_state["stage"]
            prog_state["stage"] = stage
            if not force and not changed and (now - prog_state["last_emit"]) < 0.4:
                return
            prog_state["last_emit"] = now
            live_comp = int(res_info["completion_tokens"]) + (int(prog_state["turn_chars"]) // 4)
            live_prompt = int(res_info["prompt_tokens"])
            _emit_progress(
                {
                    "kind": "agent_stage",
                    "agent_id": agent_id,
                    "ticket": ticket_id,
                    "title": title,
                    "device_id": assigned_device_id,
                    "device_name": assigned_device_name,
                    "stage": stage,
                    "reasoning_effort": res_info["reasoning_effort"],
                    "reasoning_chars": prog_state["reasoning_chars"],
                    "content_chars": prog_state["content_chars"],
                    "prompt_tokens": live_prompt,
                    "cached_tokens": int(res_info["cached_tokens"]),
                    "completion_tokens": live_comp,
                    "total_tokens": live_prompt + live_comp,
                    "tok_s": res_info["tok_s"],
                    "snippet": prog_state["snippet"],
                }
            )

        def _on_delta(kind: str, piece: str) -> None:
            prog_state["turn_chars"] += len(piece)
            if kind == "reasoning":
                prog_state["reasoning_chars"] += len(piece)
                next_stage = "thinking" if prog_state["stage"] in ("worktree", "thinking") else prog_state["stage"]
            else:
                prog_state["content_chars"] += len(piece)
                next_stage = "coding"
            prog_state["snippet"] = (prog_state["snippet"] + piece)[-140:]
            _emit_agent(next_stage)

        _emit_agent("worktree", force=True)
        if not assigned_is_local and device_registry is not None:
            try:
                from device_mesh import execute_task_on_remote_device

                creds = device_registry.get_device_credentials(assigned_device_id)
                if creds is not None:
                    _emit_agent("coding", force=True)
                    remote_item = dict(item)
                    remote_item.setdefault("agent_id", agent_id)
                    remote_item.setdefault("id", ticket_id)
                    _creds_host = str(creds.get("host") or "").strip().lower()
                    _proxy_is_loopback = any(
                        p in str(llm_proxy_url or "").lower()
                        for p in ("//127.0.0.1", "//localhost", "//[::1]")
                    )
                    _use_proxy = bool(llm_proxy_url and llm_proxy_token) and (
                        _creds_host in ("127.0.0.1", "localhost", "::1") or not _proxy_is_loopback
                    )
                    remote_res = execute_task_on_remote_device(
                        repo=repo,
                        device_creds=creds,
                        task=remote_item,
                        base_url=item_base_url,
                        model=item_model,
                        api_key=api_key,
                        spend_cap_usd=float(spend_cap_usd or 0.5),
                        max_repair_turns=int(max_repair_turns),
                        auto_review=bool(auto_review),
                        llm_proxy_url=llm_proxy_url if _use_proxy else "",
                        llm_proxy_token=llm_proxy_token if _use_proxy else "",
                    )
                    remote_res["agent_id"] = agent_id
                    remote_res["ticket"] = ticket_id
                    remote_res["title"] = title
                    remote_res["worktree"] = str(wt)
                    remote_res["branch"] = branch
                    remote_res["device_id"] = assigned_device_id
                    remote_res["device_name"] = assigned_device_name
                    remote_res["executed_on"] = assigned_device_name
                    p_t = int(remote_res.get("prompt_tokens") or 0)
                    c_t = int(remote_res.get("cached_tokens") or 0)
                    o_t = int(remote_res.get("completion_tokens") or 0)
                    if p_t or o_t:
                        try:
                            meter.record_usage(
                                agent_id,
                                prompt_tokens=p_t,
                                cached_tokens=c_t,
                                completion_tokens=o_t,
                                gen_s=max(0.1, time.monotonic() - t_ag0),
                                ttft_ms=remote_res.get("ttft_ms"),
                            )
                        except Exception:
                            pass
                    meter.set_agent_wall(agent_id, time.monotonic() - t_ag0)
                    final_st = "passed" if remote_res.get("tests_ok") else "failed"
                    remote_res["stage"] = final_st
                    _emit_agent(final_st, force=True)
                    return remote_res
            except Exception as remote_exc:
                # Fall back seamlessly to local worktree if remote node dropped mid-dispatch
                assigned_device_id = "local"
                assigned_device_name = f"Local (fallback: {type(remote_exc).__name__})"
                res_info["device_id"] = assigned_device_id
                res_info["device_name"] = assigned_device_name
        try:
            meter.check_cap()
            item_readonly = list(item.get("readonly_paths") or readonly_paths or [])
            item_use_tools = bool(item.get("use_tool_loop") if item.get("use_tool_loop") is not None else use_tool_loop)
            user_prompt = (
                f"## Ticket {res_info['ticket']}: {title}\n"
                f"{item['spec']}\n\n"
                + (f"{fp_directive}\n\n" if fp_directive else "")
                + f"Acceptance command that will run in this worktree: `{item['acceptance_cmd']}`\n"
                "Keep internal reasoning brief (<250 words) so plenty of tokens remain for complete ```file:...``` blocks.\n"
                "Respond ONLY with ```file:...``` blocks for the files you create or update."
            )
            convo: list[dict[str, str]] = [
                {"role": "system", "content": shared_sys},
                {"role": "user", "content": user_prompt},
            ]
            written: list[str] = []

            def _run_turn(
                temp_override: float | None = None,
                turn_effort: str = init_effort,
                turn_budget: int = init_budget,
            ) -> dict[str, Any]:
                resp_turn = openai_chat(
                    base_url=item_base_url,
                    api_key=api_key,
                    model=item_model,
                    messages=convo,
                    max_tokens=item_max_tokens,
                    temperature=(item_temp if temp_override is None else float(temp_override)),
                    stream=True,
                    reasoning_effort=turn_effort,
                    reasoning_budget=turn_budget,
                    on_delta=_on_delta,
                )
                meter.record_usage(
                    agent_id,
                    prompt_tokens=resp_turn["prompt_tokens"],
                    cached_tokens=resp_turn["cached_tokens"],
                    completion_tokens=resp_turn["completion_tokens"],
                    gen_s=resp_turn["gen_s"],
                    ttft_ms=resp_turn["ttft_ms"],
                )
                prog_state["turn_chars"] = 0
                res_info["reasoning_preview"] = (resp_turn.get("reasoning_content") or "")[-1200:]
                res_info["output_preview"] = (resp_turn.get("content") or "")[-1200:]
                res_info["completion_tokens"] += int(resp_turn["completion_tokens"])
                res_info["prompt_tokens"] += int(resp_turn["prompt_tokens"])
                res_info["cached_tokens"] += int(resp_turn["cached_tokens"])
                res_info["tok_s"] = resp_turn["tok_s"]
                res_info["ttft_ms"] = resp_turn["ttft_ms"]
                res_info["finish_reason"] = resp_turn.get("finish_reason")
                _emit_agent(prog_state["stage"], force=True)
                return resp_turn

            def _run_turn_with_continuations(
                max_cont: int = 3,
                temp_override: float | None = None,
                turn_effort: str = init_effort,
                turn_budget: int = init_budget,
            ) -> dict[str, Any]:
                turn_resp = _run_turn(temp_override=temp_override, turn_effort=turn_effort, turn_budget=turn_budget)
                combined = turn_resp.get("content") or ""
                for _cont_idx in range(max_cont):
                    if turn_resp.get("finish_reason") != "length":
                        break
                    meter.check_cap()
                    convo.append({"role": "assistant", "content": turn_resp.get("content") or ""})
                    convo.append(
                        {
                            "role": "user",
                            "content": "Continue directly from where your previous message stopped and complete any unfinished ```file:...``` blocks.",
                        }
                    )
                    _emit_agent("coding", force=True)
                    turn_resp = _run_turn(temp_override=temp_override, turn_effort=turn_effort, turn_budget=turn_budget)
                    combined += turn_resp.get("content") or ""
                merged_resp = dict(turn_resp)
                merged_resp["content"] = combined
                return merged_resp

            def _run_accept() -> None:
                from agent_loop import scrub_secrets
                from agent_tools import check_python_syntax, check_web_ui_non_blank

                _emit_agent("testing", force=True)
                syn_ok, syn_err = check_python_syntax(wt, written)
                if not syn_ok:
                    res_info["tests_ok"] = False
                    res_info["test_output"] = scrub_secrets(syn_err)[-2000:]
                    return
                require_ui = bool(item.get("verify_web_ui"))
                has_html = any(str(w).lower().endswith((".html", ".htm")) for w in written)
                if require_ui or has_html:
                    ui_ok, ui_err = check_web_ui_non_blank(
                        wt, None if require_ui else written, require_if_canvas=require_ui
                    )
                    if not ui_ok:
                        res_info["tests_ok"] = False
                        res_info["test_output"] = scrub_secrets(ui_err)[-2000:]
                        return

                for pc_dir in wt.rglob("__pycache__"):
                    if pc_dir.is_dir():
                        shutil.rmtree(pc_dir, ignore_errors=True)
                accept_cmd, accept_env = _prepare_shell_cmd_and_env(item["acceptance_cmd"])
                tproc = subprocess.run(
                    accept_cmd,
                    cwd=str(wt),
                    shell=True,
                    env=accept_env,
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                res_info["tests_ok"] = tproc.returncode == 0
                res_info["test_output"] = scrub_secrets((tproc.stdout + "\n" + tproc.stderr).strip())[-2000:]

            can_delegate = bool(item.get("can_delegate", True))

            def _make_question_handler(
                *,
                asker_id: str,
                parent_id: str = "",
                ctx_desc: str = "",
                fallback_model: str = item_model,
                fallback_url: str = item_base_url,
            ) -> Callable[[dict[str, Any]], dict[str, Any]]:
                from orchestrator import answer_agent_question

                def _handle_q(payload: dict[str, Any]) -> dict[str, Any]:
                    q_id = f"q-{int(time.time()*1000)%1000000}-{len(res_info['questions_asked']) + 1}"
                    q_target = str(payload.get("target") or "auto").strip().lower()
                    _emit_progress(
                        {
                            "kind": "question_asked",
                            "question_id": q_id,
                            "from_agent": asker_id,
                            "parent_agent": parent_id,
                            "target": q_target,
                            "ticket": ticket_id,
                            "question": payload.get("question", ""),
                            "options": payload.get("options") or [],
                            "recommended": payload.get("recommended") or "",
                            "context": payload.get("context") or "",
                            "is_multi_select": bool(payload.get("is_multi_select", False)),
                            "allow_custom": bool(payload.get("allow_custom", True)),
                        }
                    )
                    board_ctx = ""
                    if effective_board_store is not None and run_id:
                        try:
                            b_msgs = effective_board_store.read_board_messages(run_id)
                            board_ctx = "\n".join(
                                f"[{m.get('from_agent')}] {m.get('kind')}: {m.get('body')}"
                                for m in (b_msgs or [])[-8:]
                            )
                        except Exception:
                            board_ctx = ""

                    ans_out: dict[str, Any]
                    if q_target == "user":
                        if user_question_handler is not None:
                            u_payload = dict(payload)
                            u_payload["question_id"] = q_id
                            u_payload["ticket"] = ticket_id
                            ans_out = dict(user_question_handler(u_payload) or {})
                        else:
                            ans_out = answer_agent_question(
                                question=str(payload.get("question") or ""),
                                options=list(payload.get("options") or []),
                                context=str(payload.get("context") or ""),
                                from_agent=asker_id,
                                target="orchestrator",
                                goal=goal or ctx_desc,
                                board_context=board_ctx,
                                recommended=str(payload.get("recommended") or ""),
                                allow_custom=bool(payload.get("allow_custom", True)),
                                is_multi_select=bool(payload.get("is_multi_select", False)),
                                base_url=fallback_url,
                                api_key=api_key,
                                model=fallback_model,
                                reasoning_effort="low",
                            )
                    else:
                        eff_target = "parent" if (q_target == "parent" and parent_id) else "orchestrator"
                        ans_out = answer_agent_question(
                            question=str(payload.get("question") or ""),
                            options=list(payload.get("options") or []),
                            context=str(payload.get("context") or ""),
                            from_agent=asker_id,
                            target=eff_target,
                            goal=ctx_desc if eff_target == "parent" else (goal or ctx_desc),
                            board_context=board_ctx,
                            recommended=str(payload.get("recommended") or ""),
                            allow_custom=bool(payload.get("allow_custom", True)),
                            is_multi_select=bool(payload.get("is_multi_select", False)),
                            base_url=fallback_url,
                            api_key=api_key,
                            model=fallback_model,
                            reasoning_effort="low",
                        )
                        p_t = int(ans_out.get("prompt_tokens") or 0)
                        c_t = int(ans_out.get("cached_tokens") or 0)
                        o_t = int(ans_out.get("completion_tokens") or 0)
                        if p_t or o_t:
                            try:
                                meter.record_usage(
                                    agent_id,
                                    prompt_tokens=p_t,
                                    cached_tokens=c_t,
                                    completion_tokens=o_t,
                                    gen_s=0.1,
                                )
                            except Exception:
                                pass
                            res_info["prompt_tokens"] += p_t
                            res_info["cached_tokens"] += c_t
                            res_info["completion_tokens"] += o_t
                        if ans_out.get("escalate_to_user") and user_question_handler is not None:
                            u_payload = dict(payload)
                            u_payload["question_id"] = q_id
                            u_payload["ticket"] = ticket_id
                            u_payload["target"] = "user"
                            u_payload["escalated_from"] = eff_target
                            ans_out = dict(user_question_handler(u_payload) or ans_out)

                    _emit_progress(
                        {
                            "kind": "question_answered",
                            "question_id": q_id,
                            "from_agent": asker_id,
                            "answered_by": ans_out.get("answered_by") or q_target,
                            "selected": list(ans_out.get("selected") or []),
                            "answer": str(ans_out.get("answer") or ""),
                        }
                    )
                    return ans_out

                return _handle_q

            def _subagent_runner(**kwargs: Any) -> dict[str, Any]:
                from agent_loop import run_agent_loop, scrub_secrets

                sub_id = str(kwargs.get("subagent_id") or f"{agent_id}/sub")
                safe_dir = re.sub(r"[^A-Za-z0-9._-]+", "_", sub_id)
                sub_wt = wt_base / f"sub_{safe_dir}"
                sub_branch = f"swarm/{run_id}/sub/{safe_dir}"
                sub_role = str(kwargs.get("role") or "helper")
                sub_task = str(kwargs.get("task") or "")
                sub_owned = list(kwargs.get("owned_files") or [])
                sub_lane = str(kwargs.get("lane") or "coder")
                sub_req_eff = str(kwargs.get("reasoning_effort") or "auto")
                sub_eff, sub_bud = resolve_reasoning_effort(sub_req_eff, lane=sub_lane, auto_escalate=False)
                sub_model = str(kwargs.get("model") or "").strip() or item_model
                sub_url = str(kwargs.get("base_url") or "").strip() or item_base_url
                sub_accept = str(kwargs.get("acceptance_cmd") or "").strip()
                sub_ro = list(kwargs.get("readonly_paths") or item_readonly)
                sub_depth = int(kwargs.get("delegation_depth") or 1)
                parent_wt = Path(kwargs.get("worktree") or wt)

                _emit_progress(
                    {
                        "kind": "agent_stage",
                        "agent_id": sub_id,
                        "ticket": ticket_id,
                        "title": f"{sub_role} (subagent)",
                        "device_id": assigned_device_id,
                        "device_name": assigned_device_name,
                        "stage": "worktree",
                        "reasoning_effort": sub_eff,
                        "snippet": sub_task[:120],
                    }
                )
                _git(repo, "worktree", "add", "-B", sub_branch, str(sub_wt), "HEAD")
                try:
                    _git(parent_wt, "add", "-A", check=False)
                    parent_patch = _git(parent_wt, "diff", "--cached", "HEAD", check=False).stdout
                    if parent_patch.strip():
                        subprocess.run(
                            ["git", "-c", "core.hooksPath=/dev/null", "apply", "--whitespace=nowarn", "-"],
                            input=parent_patch,
                            cwd=str(sub_wt),
                            text=True,
                            capture_output=True,
                            check=False,
                        )
                        _git(sub_wt, "add", "-A", check=False)
                        _git(
                            sub_wt,
                            "-c", "user.name=OpenSwarm",
                            "-c", "user.email=swarm@local",
                            "commit",
                            "-m", f"chore: sync parent state for {sub_id}",
                            "--no-verify",
                            check=False,
                        )
                    sub_prompt = (
                        f"## Subagent Role: {sub_role}\n{sub_task}\n"
                        + (f"\nOwned files: {', '.join(sub_owned)}\n" if sub_owned else "")
                        + (f"\nAcceptance command: `{sub_accept}`\n" if sub_accept else "")
                    )
                    sub_res = run_agent_loop(
                        worktree=sub_wt,
                        system_prompt=shared_sys,
                        user_prompt=sub_prompt,
                        base_url=sub_url,
                        api_key=api_key,
                        model=sub_model,
                        agent_id=sub_id,
                        readonly_paths=sub_ro,
                        max_turns=max(2, min(6, int(max_tool_turns))),
                        max_tokens=item_max_tokens,
                        temperature=item_temp,
                        meter=meter,
                        on_progress=_emit_progress,
                        sandbox_mode=str(item.get("sandbox_mode") or sandbox_mode),
                        board_store=effective_board_store,
                        run_id=run_id,
                        board_callback=board_callback,
                        device_name=assigned_device_name,
                        reasoning_effort=sub_eff,
                        reasoning_budget=sub_bud,
                        team_roster=base_team_roster,
                        subagent_runner=_subagent_runner if sub_depth < max_delegation_depth else None,
                        collaborator_runner=_collaborator_runner,
                        delegation_depth=sub_depth,
                        max_delegation_depth=max_delegation_depth,
                        max_subagents=max_subagents_per_agent,
                        question_handler=_make_question_handler(
                            asker_id=sub_id,
                            parent_id=agent_id,
                            ctx_desc=f"{title}\n{item['spec']}",
                            fallback_model=sub_model,
                            fallback_url=sub_url,
                        ),
                        parent_agent_id=agent_id,
                    )
                    tests_ok = bool(sub_res.get("ok"))
                    test_err = ""
                    if sub_accept and (sub_res.get("written_files") or sub_res.get("ok")):
                        ac_cmd, ac_env = _prepare_shell_cmd_and_env(sub_accept)
                        ac_proc = subprocess.run(
                            ac_cmd, cwd=str(sub_wt), shell=True, env=ac_env, capture_output=True, text=True, timeout=60
                        )
                        tests_ok = ac_proc.returncode == 0
                        if not tests_ok:
                            test_err = scrub_secrets((ac_proc.stdout + "\n" + ac_proc.stderr).strip())[-1200:]
                    _git(sub_wt, "add", "-A", check=False)
                    sub_diff = _git(sub_wt, "diff", "--cached", "HEAD", check=False).stdout
                    return {
                        "ok": bool(sub_res.get("ok")) and tests_ok,
                        "tests_ok": tests_ok,
                        "model": sub_model,
                        "reasoning_effort": sub_res.get("reasoning_effort") or sub_eff,
                        "written_files": list(sub_res.get("written_files") or []),
                        "diff": sub_diff,
                        "summary": sub_res.get("summary") or "",
                        "prompt_tokens": int(sub_res.get("prompt_tokens") or 0),
                        "completion_tokens": int(sub_res.get("completion_tokens") or 0),
                        "tokens_used": int(sub_res.get("prompt_tokens") or 0) + int(sub_res.get("completion_tokens") or 0),
                        "error": test_err or sub_res.get("error"),
                    }
                finally:
                    if sub_wt.exists():
                        _git(repo, "worktree", "remove", "--force", str(sub_wt), check=False)
                    shutil.rmtree(sub_wt, ignore_errors=True)
                    _git(repo, "branch", "-D", sub_branch, check=False)

            def _collaborator_runner(**kwargs: Any) -> dict[str, Any]:
                c_role = str(kwargs.get("role") or "advisor")
                c_req = str(kwargs.get("request") or "")
                c_files = dict(kwargs.get("file_snippets") or {})
                c_req_eff = str(kwargs.get("reasoning_effort") or "auto")
                c_eff, c_bud = resolve_reasoning_effort(
                    c_req_eff if c_req_eff != "auto" else "medium",
                    lane="reviewer",
                    auto_escalate=False,
                )
                c_model = str(kwargs.get("model") or "").strip() or item_model
                c_url = str(kwargs.get("base_url") or "").strip() or item_base_url
                collab_id = f"{agent_id}/collab-{c_role}"
                _emit_progress(
                    {
                        "kind": "agent_stage",
                        "agent_id": collab_id,
                        "ticket": ticket_id,
                        "title": f"{c_role} (advisor)",
                        "device_id": assigned_device_id,
                        "device_name": assigned_device_name,
                        "stage": "thinking",
                        "reasoning_effort": c_eff,
                        "snippet": c_req[:120],
                    }
                )
                files_txt = "\n\n".join(
                    f"### {fp}\n```\n{txt}\n```" for fp, txt in list(c_files.items())[:5]
                )
                c_msgs = [
                    {
                        "role": "system",
                        "content": f"You are a specialist `{c_role}` collaborator advising `{agent_id}`. Be concise, technical, and actionable.",
                    },
                    {
                        "role": "user",
                        "content": f"## Request\n{c_req}\n" + (f"\n## Context Files\n{files_txt}" if files_txt else ""),
                    },
                ]
                c_resp = openai_chat(
                    base_url=c_url,
                    api_key=api_key,
                    model=c_model,
                    messages=c_msgs,
                    max_tokens=item_max_tokens,
                    temperature=0.0,
                    stream=False,
                    reasoning_effort=c_eff,
                    reasoning_budget=c_bud,
                )
                meter.record_usage(
                    agent_id,
                    prompt_tokens=c_resp["prompt_tokens"],
                    cached_tokens=c_resp["cached_tokens"],
                    completion_tokens=c_resp["completion_tokens"],
                    gen_s=c_resp["gen_s"],
                    ttft_ms=c_resp["ttft_ms"],
                )
                _emit_progress(
                    {
                        "kind": "agent_stage",
                        "agent_id": collab_id,
                        "ticket": ticket_id,
                        "title": f"{c_role} (advisor)",
                        "stage": "passed",
                        "reasoning_effort": c_eff,
                        "prompt_tokens": int(c_resp["prompt_tokens"]),
                        "completion_tokens": int(c_resp["completion_tokens"]),
                        "total_tokens": int(c_resp["prompt_tokens"]) + int(c_resp["completion_tokens"]),
                        "snippet": str(c_resp.get("content") or "")[-120:],
                    }
                )
                return {
                    "ok": True,
                    "model": c_model,
                    "reasoning_effort": c_eff,
                    "advice": str(c_resp.get("content") or ""),
                    "prompt_tokens": int(c_resp["prompt_tokens"]),
                    "cached_tokens": int(c_resp["cached_tokens"]),
                    "completion_tokens": int(c_resp["completion_tokens"]),
                    "tokens_used": int(c_resp["prompt_tokens"]) + int(c_resp["completion_tokens"]),
                }

            resp: dict[str, Any] = {"content": "", "reasoning_content": ""}
            if item_use_tools:
                from agent_loop import run_agent_loop, scrub_secrets

                tool_prompt = (
                    f"## Ticket {res_info['ticket']}: {title}\n"
                    f"{item['spec']}\n\n"
                    + (f"{fp_directive}\n\n" if fp_directive else "")
                    + f"Acceptance command: `{item['acceptance_cmd']}`\n"
                    "Use `list_dir` / `read_file` / `search_code` to inspect files first, make surgical edits via "
                    "`edit_file` or `write_file`, inspect changes with `git_diff`, verify using `run_command`, "
                    "optionally use `list_team` / `spawn_subagent` / `request_collaborator` / `set_reasoning_effort` / `ask_question`, "
                    "log insights with `write_note`, and call `finish` when verified."
                )
                loop_res = run_agent_loop(
                    worktree=wt,
                    system_prompt=shared_sys,
                    user_prompt=tool_prompt,
                    base_url=item_base_url,
                    api_key=api_key,
                    model=item_model,
                    agent_id=agent_id,
                    readonly_paths=item_readonly,
                    max_turns=int(item.get("max_tool_turns") or max_tool_turns),
                    max_tokens=item_max_tokens,
                    temperature=item_temp,
                    meter=meter,
                    on_progress=_emit_progress,
                    on_delta=_on_delta,
                    sandbox_mode=str(item.get("sandbox_mode") or sandbox_mode),
                    board_store=effective_board_store,
                    run_id=run_id,
                    board_callback=board_callback,
                    device_name=assigned_device_name,
                    reasoning_effort=init_effort,
                    reasoning_budget=init_budget,
                    team_roster=base_team_roster,
                    subagent_runner=_subagent_runner if can_delegate else None,
                    collaborator_runner=_collaborator_runner if can_delegate else None,
                    delegation_depth=0,
                    max_delegation_depth=max_delegation_depth,
                    max_subagents=max_subagents_per_agent,
                    question_handler=_make_question_handler(
                        asker_id=agent_id,
                        parent_id="",
                        ctx_desc=f"{title}\n{item['spec']}",
                        fallback_model=item_model,
                        fallback_url=item_base_url,
                    ),
                )
                res_info["turns"] = int(loop_res.get("turns") or 0)
                res_info["tool_calls"] = int(loop_res.get("tool_calls") or 0)
                res_info["tool_histogram"] = dict(loop_res.get("tool_histogram") or {})
                res_info["loop_warnings"] = int(loop_res.get("loop_warnings") or 0)
                res_info["notes_path"] = loop_res.get("notes_path")
                res_info["reasoning_effort"] = loop_res.get("reasoning_effort") or init_effort
                res_info["reasoning_history"] = list(loop_res.get("reasoning_history") or res_info["reasoning_history"])
                res_info["subagents"] = list(loop_res.get("subagents") or [])
                res_info["collaborations"] = list(loop_res.get("collaborations") or [])
                res_info["questions_asked"] = list(loop_res.get("questions_asked") or [])
                res_info["completion_tokens"] += int(loop_res.get("completion_tokens") or 0)
                res_info["prompt_tokens"] += int(loop_res.get("prompt_tokens") or 0)
                res_info["cached_tokens"] += int(loop_res.get("cached_tokens") or 0)
                res_info["output_preview"] = scrub_secrets(
                    str(loop_res.get("summary") or loop_res.get("error") or "")
                )[-1200:]
                for rel_w in loop_res.get("written_files") or []:
                    if rel_w not in written:
                        written.append(rel_w)
                if (written or loop_res.get("ok")) and item.get("acceptance_cmd"):
                    _run_accept()
                resp = {"content": res_info["output_preview"], "reasoning_content": ""}
            else:
                resp = _run_turn_with_continuations(turn_effort=init_effort, turn_budget=init_budget)
                for rel_w in apply_file_blocks(wt, resp["content"]):
                    if rel_w not in written:
                        written.append(rel_w)
                if written and item.get("acceptance_cmd"):
                    _run_accept()

            repairs_allowed = max(0, int(max_repair_turns))
            norm_cp_mode = str(counter_path_mode or "race_and_share").strip().lower()
            if norm_cp_mode not in ("off", "steer_only", "race_and_share", "synthesize"):
                norm_cp_mode = "race_and_share"
            review_traj_fn = trajectory_reviewer_fn or review_agent_trajectory
            synth_sol_fn = synthesizer_fn or synthesize_parallel_solutions
            alt_path_ran = False

            def _apply_clean_counter_patch(target_wt: Path, new_diff: str) -> bool:
                _git(target_wt, "reset", "--hard", "HEAD", check=False)
                _git(target_wt, "clean", "-fd", check=False)
                for dep_id in applied_deps:
                    dep_d = passing_diffs_by_id.get(dep_id, "")
                    if dep_d.strip():
                        subprocess.run(
                            ["git", "-c", "core.hooksPath=/dev/null", "apply", "--whitespace=nowarn", "-"],
                            input=dep_d,
                            cwd=str(target_wt),
                            text=True,
                            capture_output=True,
                            check=False,
                        )
                        _git(target_wt, "add", "-A", check=False)
                ap = subprocess.run(
                    ["git", "-c", "core.hooksPath=/dev/null", "apply", "--whitespace=nowarn", "-"],
                    input=new_diff,
                    cwd=str(target_wt),
                    text=True,
                    capture_output=True,
                    check=False,
                )
                return ap.returncode == 0

            def _run_counter_path_worker(critique_obj: dict[str, Any]) -> dict[str, Any]:
                alt_id = f"{agent_id}/alt-1"
                safe_alt = re.sub(r"[^A-Za-z0-9._-]+", "_", alt_id)
                alt_wt = wt_base / f"alt_{safe_alt}"
                alt_branch = f"swarm/{run_id}/alt/{safe_alt}"
                alt_eff, alt_bud = resolve_reasoning_effort(
                    critique_obj.get("recommended_effort") or "high",
                    lane="deep-reason",
                    auto_escalate=False,
                )
                alt_dir = build_thinking_style_directive(
                    "invert",
                    banned_assumptions=list(critique_obj.get("banned_assumptions") or []),
                    root_cause_hint=(
                        f"{critique_obj.get('first_principles_reset', '')} "
                        f"Strategy: {critique_obj.get('counter_path_strategy', '')}"
                    ).strip(),
                )
                _emit_progress(
                    {
                        "kind": "agent_stage",
                        "agent_id": alt_id,
                        "ticket": ticket_id,
                        "title": f"{title} [counter-path]",
                        "device_id": assigned_device_id,
                        "device_name": assigned_device_name,
                        "stage": "thinking",
                        "reasoning_effort": alt_eff,
                        "thinking_style": "invert",
                        "snippet": str(critique_obj.get("counter_path_strategy") or "")[:120],
                    }
                )
                _git(repo, "worktree", "add", "-B", alt_branch, str(alt_wt), "HEAD")
                alt_written: list[str] = []
                alt_tests_ok = False
                alt_test_out = ""
                alt_diff = ""
                alt_p = 0
                alt_c = 0
                alt_o = 0
                try:
                    for dep_id in applied_deps:
                        dep_d = passing_diffs_by_id.get(dep_id, "")
                        if dep_d.strip():
                            subprocess.run(
                                ["git", "-c", "core.hooksPath=/dev/null", "apply", "--whitespace=nowarn", "-"],
                                input=dep_d,
                                cwd=str(alt_wt),
                                text=True,
                                capture_output=True,
                                check=False,
                            )
                            _git(alt_wt, "add", "-A", check=False)
                            _git(
                                alt_wt,
                                "-c", "user.name=OpenSwarm",
                                "-c", "user.email=swarm@local",
                                "commit", "-m", f"chore: alt inherit {dep_id}", "--no-verify",
                                check=False,
                            )
                    alt_prompt = (
                        f"## Ticket {res_info['ticket']}: {title} [Parallel Counter-Path]\n"
                        f"{item['spec']}\n\n"
                        f"{alt_dir}\n\n"
                        + (f"Failing test output observed on sibling branch:\n```\n{(res_info.get('test_output') or '')[-1000:]}\n```\n\n" if res_info.get("test_output") else "")
                        + f"Acceptance command: `{item['acceptance_cmd']}`\n"
                    )
                    if item_use_tools:
                        from agent_loop import run_agent_loop, scrub_secrets

                        alt_loop = run_agent_loop(
                            worktree=alt_wt,
                            system_prompt=shared_sys,
                            user_prompt=alt_prompt,
                            base_url=item_base_url,
                            api_key=api_key,
                            model=item_model,
                            agent_id=alt_id,
                            readonly_paths=item_readonly,
                            max_turns=int(item.get("max_tool_turns") or max_tool_turns),
                            max_tokens=item_max_tokens,
                            temperature=0.2 if item_temp <= 0.0 else item_temp,
                            meter=meter,
                            on_progress=_emit_progress,
                            sandbox_mode=str(item.get("sandbox_mode") or sandbox_mode),
                            board_store=effective_board_store,
                            run_id=run_id,
                            board_callback=board_callback,
                            device_name=assigned_device_name,
                            reasoning_effort=alt_eff,
                            reasoning_budget=alt_bud,
                            question_handler=_make_question_handler(
                                asker_id=alt_id,
                                parent_id=agent_id,
                                ctx_desc=alt_prompt,
                            ),
                            parent_agent_id=agent_id,
                        )
                        alt_written = list(alt_loop.get("written_files") or [])
                        alt_p = int(alt_loop.get("prompt_tokens") or 0)
                        alt_c = int(alt_loop.get("cached_tokens") or 0)
                        alt_o = int(alt_loop.get("completion_tokens") or 0)
                    else:
                        from agent_loop import scrub_secrets

                        alt_resp = openai_chat(
                            base_url=item_base_url,
                            api_key=api_key,
                            model=item_model,
                            messages=[
                                {"role": "system", "content": shared_sys},
                                {"role": "user", "content": alt_prompt + "\nRespond ONLY with ```file:...``` blocks."},
                            ],
                            max_tokens=item_max_tokens,
                            temperature=0.25 if item_temp <= 0.0 else item_temp,
                            stream=True,
                            reasoning_effort=alt_eff,
                            reasoning_budget=alt_bud,
                        )
                        alt_p = int(alt_resp.get("prompt_tokens") or 0)
                        alt_c = int(alt_resp.get("cached_tokens") or 0)
                        alt_o = int(alt_resp.get("completion_tokens") or 0)
                        meter.record_usage(
                            alt_id,
                            prompt_tokens=alt_p,
                            cached_tokens=alt_c,
                            completion_tokens=alt_o,
                            gen_s=float(alt_resp.get("gen_s") or 0.1),
                            ttft_ms=alt_resp.get("ttft_ms"),
                        )
                        alt_written = apply_file_blocks(alt_wt, str(alt_resp.get("content") or ""))

                    if alt_written and item.get("acceptance_cmd"):
                        ac_cmd, ac_env = _prepare_shell_cmd_and_env(item["acceptance_cmd"])
                        ac_proc = subprocess.run(
                            ac_cmd, cwd=str(alt_wt), shell=True, env=ac_env, capture_output=True, text=True, timeout=60
                        )
                        alt_tests_ok = ac_proc.returncode == 0
                        alt_test_out = scrub_secrets((ac_proc.stdout + "\n" + ac_proc.stderr).strip())[-2000:]
                    elif alt_written:
                        alt_tests_ok = True

                    _git(alt_wt, "add", "-A", check=False)
                    alt_diff = _git(alt_wt, "diff", "--cached", "HEAD", check=False).stdout
                    if alt_tests_ok and effective_board_store is not None and run_id:
                        try:
                            effective_board_store.post_board_message(
                                run_id=run_id,
                                from_agent=alt_id,
                                kind="FINDING",
                                body=f"[SOLUTION_FOUND] Counter-path passed ({', '.join(alt_written)}): {critique_obj.get('first_principles_reset', '')}",
                                to_agent=agent_id,
                            )
                        except Exception:
                            pass
                    _emit_progress(
                        {
                            "kind": "agent_stage",
                            "agent_id": alt_id,
                            "ticket": ticket_id,
                            "title": f"{title} [counter-path]",
                            "stage": "passed" if alt_tests_ok else "failed",
                            "reasoning_effort": alt_eff,
                            "snippet": f"{'PASSED' if alt_tests_ok else 'FAILED'}: {', '.join(alt_written)}",
                        }
                    )
                    return {
                        "agent_id": alt_id,
                        "tests_ok": alt_tests_ok,
                        "written_files": alt_written,
                        "diff": alt_diff,
                        "test_output": alt_test_out,
                        "prompt_tokens": alt_p,
                        "cached_tokens": alt_c,
                        "completion_tokens": alt_o,
                    }
                finally:
                    if alt_wt.exists():
                        _git(repo, "worktree", "remove", "--force", str(alt_wt), check=False)
                    shutil.rmtree(alt_wt, ignore_errors=True)
                    _git(repo, "branch", "-D", alt_branch, check=False)

            while repairs_allowed > 0 and res_info["repair_attempts"] < repairs_allowed and (
                not written or (item.get("acceptance_cmd") and not res_info["tests_ok"])
            ):
                meter.check_cap()
                res_info["repair_attempts"] += 1
                rep_effort, rep_budget = resolve_reasoning_effort(
                    item_requested_effort,
                    lane=item_lane,
                    repair_attempt=res_info["repair_attempts"],
                    auto_escalate=auto_escalate_reasoning,
                )

                critique_obj: dict[str, Any] | None = None
                steer_block = ""
                if thought_review and norm_cp_mode != "off":
                    _git(wt, "add", "-A", check=False)
                    cur_diff_for_critic = _git(wt, "diff", "--cached", "HEAD", check=False).stdout
                    critique_obj = review_traj_fn(
                        ticket_title=title,
                        ticket_spec=str(item.get("spec") or ""),
                        diff=cur_diff_for_critic,
                        test_output=res_info.get("test_output") or "",
                        reasoning_preview=res_info.get("reasoning_preview") or "",
                        loop_warnings=int(res_info.get("loop_warnings") or 0),
                        repair_attempts=int(res_info["repair_attempts"]),
                        prior_steers=[str(tr.get("steering_note") or "") for tr in res_info["thought_reviews"]],
                        base_url=item_base_url,
                        api_key=api_key,
                        model=item_model,
                    )
                    c_p = int(critique_obj.get("prompt_tokens") or 0)
                    c_c = int(critique_obj.get("cached_tokens") or 0)
                    c_o = int(critique_obj.get("completion_tokens") or 0)
                    if c_p or c_o:
                        meter.record_usage(agent_id, prompt_tokens=c_p, cached_tokens=c_c, completion_tokens=c_o, gen_s=0.1)
                        res_info["prompt_tokens"] += c_p
                        res_info["cached_tokens"] += c_c
                        res_info["completion_tokens"] += c_o
                    res_info["thought_reviews"].append(critique_obj)
                    rec_e = str(critique_obj.get("recommended_effort") or "")
                    if rec_e in ("low", "medium", "high", "xhigh") and item_requested_effort != "off":
                        levels = ("off", "low", "medium", "high", "xhigh")
                        if levels.index(rec_e) > levels.index(rep_effort):
                            rep_effort = rec_e
                            rep_budget = int(REASONING_BUDGET_TOKENS[rep_effort])
                    _emit_progress(
                        {
                            "kind": "thought_review",
                            "agent_id": agent_id,
                            "ticket": ticket_id,
                            "action": critique_obj.get("action"),
                            "diagnosis": critique_obj.get("diagnosis"),
                            "recommended_effort": rep_effort,
                        }
                    )
                    if effective_board_store is not None and run_id:
                        try:
                            effective_board_store.post_board_message(
                                run_id=run_id,
                                from_agent="thought-reviewer",
                                kind="FINDING",
                                body=f"[THOUGHT_REVIEW] ({agent_id} -> {critique_obj.get('action')}): {critique_obj.get('diagnosis')} | Reset: {critique_obj.get('first_principles_reset')}",
                                to_agent=agent_id,
                            )
                        except Exception:
                            pass
                    steer_block = (
                        "\n\n## Trajectory Critic Steer (First-Principles Reset)\n"
                        f"- **Diagnosis**: {critique_obj.get('diagnosis')}\n"
                        f"- **Ground-Truth Reset**: {critique_obj.get('first_principles_reset')}\n"
                        f"- **Action**: {critique_obj.get('steering_note')}\n"
                    )

                res_info["reasoning_effort"] = rep_effort
                if not res_info["reasoning_history"] or res_info["reasoning_history"][-1] != rep_effort:
                    res_info["reasoning_history"].append(rep_effort)
                _emit_agent("repairing", force=True)

                fail_reason = (
                    res_info["test_output"][-1200:]
                    if written and res_info.get("test_output")
                    else "No ```file:...``` blocks or passing changes were emitted. Keep reasoning brief and output complete solution."
                )

                def _run_primary_repair() -> None:
                    nonlocal resp
                    if item_use_tools:
                        from agent_loop import run_agent_loop, scrub_secrets

                        rep_tool_prompt = (
                            f"## Repair Attempt {res_info['repair_attempts']}/{repairs_allowed} — {title}\n"
                            f"{item['spec']}\n\n"
                            f"Verification failed:\n```\n{fail_reason}\n```"
                            f"{steer_block}\n"
                            f"Fix the specific root cause above, verify via `run_command` (`{item['acceptance_cmd']}`), and call `finish`."
                        )
                        loop_rep = run_agent_loop(
                            worktree=wt,
                            system_prompt=shared_sys,
                            user_prompt=rep_tool_prompt,
                            base_url=item_base_url,
                            api_key=api_key,
                            model=item_model,
                            agent_id=agent_id,
                            readonly_paths=item_readonly,
                            max_turns=int(item.get("max_tool_turns") or max_tool_turns),
                            max_tokens=item_max_tokens,
                            temperature=min(0.5, 0.15 * res_info["repair_attempts"]) if item_temp <= 0.0 else item_temp,
                            meter=meter,
                            on_progress=_emit_progress,
                            on_delta=_on_delta,
                            sandbox_mode=str(item.get("sandbox_mode") or sandbox_mode),
                            board_store=effective_board_store,
                            run_id=run_id,
                            board_callback=board_callback,
                            device_name=assigned_device_name,
                            reasoning_effort=rep_effort,
                            reasoning_budget=rep_budget,
                            team_roster=base_team_roster,
                            subagent_runner=_subagent_runner if can_delegate else None,
                            collaborator_runner=_collaborator_runner if can_delegate else None,
                            delegation_depth=0,
                            max_delegation_depth=max_delegation_depth,
                            max_subagents=max_subagents_per_agent,
                            question_handler=_make_question_handler(
                                asker_id=agent_id,
                                parent_id="",
                                ctx_desc=f"{title}\n{item['spec']}",
                                fallback_model=item_model,
                                fallback_url=item_base_url,
                            ),
                        )
                        res_info["turns"] = int(res_info.get("turns") or 0) + int(loop_rep.get("turns") or 0)
                        res_info["tool_calls"] = int(res_info.get("tool_calls") or 0) + int(loop_rep.get("tool_calls") or 0)
                        res_info["completion_tokens"] += int(loop_rep.get("completion_tokens") or 0)
                        res_info["prompt_tokens"] += int(loop_rep.get("prompt_tokens") or 0)
                        res_info["cached_tokens"] += int(loop_rep.get("cached_tokens") or 0)
                        for rel_w in loop_rep.get("written_files") or []:
                            if rel_w not in written:
                                written.append(rel_w)
                        if (written or loop_rep.get("ok")) and item.get("acceptance_cmd"):
                            _run_accept()
                        resp = {"content": scrub_secrets(str(loop_rep.get("summary") or "")), "reasoning_content": ""}
                    else:
                        nonlocal convo
                        convo = [
                            convo[0],
                            convo[1],
                            {"role": "assistant", "content": (resp.get("content") or "")[-6000:]},
                            {
                                "role": "user",
                                "content": (
                                    f"Repair attempt {res_info['repair_attempts']}/{repairs_allowed}. Verification failed:\n"
                                    f"```\n{fail_reason}\n```"
                                    f"{steer_block}\n"
                                    "Do NOT copy your previous broken code verbatim; fix the root cause shown above and output complete ```file:...``` blocks."
                                ),
                            },
                        ]
                        repair_temp = min(0.70, 0.25 * res_info["repair_attempts"]) if item_temp <= 0.0 else item_temp
                        resp = _run_turn_with_continuations(
                            temp_override=repair_temp,
                            turn_effort=rep_effort,
                            turn_budget=rep_budget,
                        )
                        for rel_w in apply_file_blocks(wt, resp["content"]):
                            if rel_w not in written:
                                written.append(rel_w)
                        if written and item.get("acceptance_cmd"):
                            _run_accept()

                should_fork_alt = (
                    critique_obj is not None
                    and critique_obj.get("action") == "fork_counter_path"
                    and norm_cp_mode in ("race_and_share", "synthesize")
                    and not alt_path_ran
                )
                if should_fork_alt:
                    alt_path_ran = True
                    if effective_board_store is not None and run_id:
                        try:
                            effective_board_store.post_board_message(
                                run_id=run_id,
                                from_agent="thought-reviewer",
                                kind="FINDING",
                                body=f"[FORKED_ALT] Launched parallel counter-path `{agent_id}/alt-1` with inverted strategy: {critique_obj.get('counter_path_strategy')}",
                                to_agent="all",
                            )
                        except Exception:
                            pass
                    with ThreadPoolExecutor(max_workers=2) as race_pool:
                        f_primary = race_pool.submit(_run_primary_repair)
                        f_alt = race_pool.submit(_run_counter_path_worker, critique_obj)
                        f_primary.result()
                        alt_res = f_alt.result()

                    res_info["prompt_tokens"] += int(alt_res.get("prompt_tokens") or 0)
                    res_info["cached_tokens"] += int(alt_res.get("cached_tokens") or 0)
                    res_info["completion_tokens"] += int(alt_res.get("completion_tokens") or 0)

                    _git(wt, "add", "-A", check=False)
                    prim_diff = _git(wt, "diff", "--cached", "HEAD", check=False).stdout
                    synth_res = synth_sol_fn(
                        ticket_title=title,
                        primary_result={"tests_ok": res_info["tests_ok"], "diff": prim_diff},
                        counter_result=alt_res,
                        base_url=item_base_url,
                        api_key=api_key,
                        model=item_model,
                    )
                    s_p = int(synth_res.get("prompt_tokens") or 0)
                    s_o = int(synth_res.get("completion_tokens") or 0)
                    if s_p or s_o:
                        meter.record_usage(agent_id, prompt_tokens=s_p, cached_tokens=int(synth_res.get("cached_tokens") or 0), completion_tokens=s_o, gen_s=0.1)
                        res_info["prompt_tokens"] += s_p
                        res_info["completion_tokens"] += s_o
                    res_info["counter_path"] = {
                        "agent_id": alt_res["agent_id"],
                        "tests_ok": bool(alt_res["tests_ok"]),
                        "written_files": list(alt_res["written_files"]),
                        "winner": synth_res.get("winner"),
                        "rationale": synth_res.get("rationale"),
                        "shared_insights": list(synth_res.get("shared_insights") or []),
                    }
                    if effective_board_store is not None and run_id and synth_res.get("shared_insights"):
                        try:
                            effective_board_store.post_board_message(
                                run_id=run_id,
                                from_agent="thought-reviewer",
                                kind="DECISION",
                                body=f"[SYNTHESIS] winner={synth_res.get('winner')} — {'; '.join(synth_res['shared_insights'])}",
                                to_agent="all",
                            )
                        except Exception:
                            pass
                    if alt_res["tests_ok"] and (not res_info["tests_ok"] or synth_res.get("winner") == "counter_path"):
                        if alt_res["diff"] and _apply_clean_counter_patch(wt, alt_res["diff"]):
                            written = list(alt_res["written_files"])
                            res_info["tests_ok"] = True
                            res_info["test_output"] = alt_res["test_output"]
                            res_info["adopted_from"] = "counter_path"
                else:
                    _run_primary_repair()
                    if res_info["tests_ok"] and effective_board_store is not None and run_id and critique_obj is not None:
                        try:
                            effective_board_store.post_board_message(
                                run_id=run_id,
                                from_agent=agent_id,
                                kind="FINDING",
                                body=f"[SOLUTION_FOUND] Steered primary passed after fix ({', '.join(written)}).",
                                to_agent="all",
                            )
                        except Exception:
                            pass

            res_info["written_files"] = written
            if written:
                res_info["base_file_hashes"] = compute_file_hashes(repo, written)
                res_info["error"] = None
            else:
                limit_lbl = str(item_max_tokens) if item_max_tokens is not None else "unlimited"
                res_info["error"] = (
                    f"No ```file:...``` blocks emitted "
                    f"(completion_tokens={res_info['completion_tokens']}/{limit_lbl}; "
                    f"reasoning_chars={len(resp.get('reasoning_content') or '')}, "
                    f"content_chars={len(resp.get('content') or '')})"
                )

            _git(wt, "add", "-A", check=False)
            diff_proc = _git(wt, "diff", "--cached", "HEAD", check=False)
            res_info["diff"] = diff_proc.stdout

            if auto_review and res_info["tests_ok"] and res_info["diff"].strip():
                _emit_agent("reviewing", force=True)
                try:
                    res_info["review"] = review_agent_diff(
                        ticket_title=title,
                        ticket_spec=str(item.get("spec") or ""),
                        diff=res_info["diff"],
                        test_output=res_info["test_output"],
                        author_model=item_model,
                        reviewer_base_url=item_base_url,
                        reviewer_model=item_model,
                        api_key=api_key,
                        allow_same_vendor_fresh=True,
                        worktree=wt,
                    )
                except Exception:
                    pass

            if continuity_store is not None and res_info["written_files"]:
                try:
                    verdict_lbl = "PASS" if res_info["tests_ok"] else "FAIL"
                    continuity_store.send_message(
                        str(repo),
                        agent_id,
                        "all",
                        f"{verdict_lbl} {title}: {', '.join(res_info['written_files'])}",
                    )
                except Exception:
                    pass

            final_stage = "passed" if res_info["tests_ok"] else "failed"
            res_info["stage"] = final_stage
            _emit_agent(final_stage, force=True)
        except SpendCapExceeded as exc:
            from agent_loop import scrub_secrets

            res_info["error"] = scrub_secrets(str(exc))
            res_info["stage"] = "failed"
            _emit_agent("failed", force=True)
        except Exception as exc:
            from agent_loop import scrub_secrets

            res_info["error"] = scrub_secrets(f"{type(exc).__name__}: {exc}")
            res_info["stage"] = "failed"
            _emit_agent("failed", force=True)
        finally:
            meter.set_agent_wall(agent_id, time.monotonic() - t_ag0)
        return res_info

    agent_results: list[dict[str, Any]] = []
    cancelled = False
    try:
        has_dag = any(t.get("depends_on") or t.get("phase") for t in tasks)
        waves = plan_task_dag(tasks) if has_dag else [tasks]
        idx_by_id = {str(t.get("id") or f"t{i}"): i for i, t in enumerate(tasks)}
        for wave_num, wave in enumerate(waves):
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            wave_results: list[dict[str, Any]] = []
            with ThreadPoolExecutor(max_workers=max(1, len(wave))) as pool:
                futs = [
                    pool.submit(
                        worker,
                        idx_by_id.get(str(t.get("id") or ""), wave_num),
                        t,
                    )
                    for t in wave
                ]
                for f in as_completed(futs):
                    r = f.result()
                    wave_results.append(r)
                    agent_results.append(r)
            for r in wave_results:
                tid = str(r.get("ticket") or "")
                rdiff = str(r.get("diff") or "")
                if tid and r.get("tests_ok") and rdiff.strip():
                    passing_diffs_by_id[tid] = rdiff
        agent_results.sort(key=lambda r: r["agent_id"])
    finally:
        if not keep_worktrees:
            for r in agent_results:
                wt = Path(r["worktree"])
                if wt.exists():
                    _git(repo, "worktree", "remove", "--force", str(wt), check=False)
            shutil.rmtree(wt_base, ignore_errors=True)
            _git(repo, "worktree", "prune", check=False)

    total_wall = time.monotonic() - t_start
    return {
        "run_id": run_id,
        "repo": str(repo),
        "backend_url": base_url,
        "model": model,
        "cancelled": cancelled,
        "agents_count": len(tasks),
        "passed_count": sum(1 for r in agent_results if r["tests_ok"]),
        "collisions": detect_file_collisions(agent_results),
        "metering": meter.summary(total_wall),
        "results": agent_results,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--backend-url", required=True)
    ap.add_argument("--model", default="thinkingmachines/Inkling-2-Mini")
    ap.add_argument("--api-key", default="outrcore-swarm")
    ap.add_argument("--spend-cap-usd", type=float, default=1.0)
    ap.add_argument("--tasks-json", required=True, help="JSON list of {title, spec, acceptance_cmd}")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    tasks = json.loads(Path(args.tasks_json).read_text(encoding="utf-8"))
    rec = run_swarm(
        repo=Path(args.repo),
        tasks=tasks,
        base_url=args.backend_url,
        model=args.model,
        api_key=args.api_key,
        spend_cap_usd=args.spend_cap_usd,
    )
    txt = json.dumps(rec, indent=2)
    if args.out:
        Path(args.out).write_text(txt + "\n", encoding="utf-8")
    print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
