#!/usr/bin/env python3
"""Evaluate a yes/no decision model on edited chat pairs and non-edited reviewed chats."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


def load_dotenv_file(path: Path) -> None:
    """Populate os.environ from a .env file without overwriting existing keys."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src" / "dataset_generation"))

from assign import chat_identifier, chat_sop_id  # noqa: E402
from prepare_prompts import load_json  # noqa: E402
from server import (  # noqa: E402
    ACTION_SCHEMA_FILE,
    DEFAULT_ALIASES,
    GUIDELINES_FILE,
    build_sop_resolver,
    expected_action_parameters,
    load_action_schema,
    message_list,
    resolve_chat_guideline,
)


SYSTEMONE_URL = "https://inference.baseten.co/v1/systemone"
DEFAULT_MODEL = "decision-models/baseten-bison-latest"
DEFAULT_PROFILE = "bison"
DEFAULT_REVIEWERS = ("moaz","islam","salah","amr","omar","youssef","bahaa",)
DEFAULT_PAIR_COUNT = -1
DEFAULT_SEED = 42
DEFAULT_CLEAN_CONFIDENCE_THRESHOLD = 0.8
DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_REPORT_DIR = PROJECT_ROOT / "reports" / "evaluation"
REVIEWS_FILE = PROJECT_ROOT / "assignments" / "reviews.json"
REVIEWERS_CONFIG_FILE = PROJECT_ROOT / "config" / "reviewers.json"
DECISION_MODELS_FILE = PROJECT_ROOT / "config" / "decision_models.json"

FALLBACK_DECISION_MODELS: dict[str, dict[str, Any]] = {
    "bison": {
        "label": "Bison 1 (Baseten)",
        "provider": "baseten",
        "endpoint_url": SYSTEMONE_URL,
        "model": DEFAULT_MODEL,
        "auth_scheme": "Api-Key",
        "api_key_env": "BASETEN_API_KEY",
        "fallback_api_key_envs": [],
        "default_threshold": DEFAULT_CLEAN_CONFIDENCE_THRESHOLD,
    },
    "jev": {
        "label": "Jev (TypeSafe AI)",
        "provider": "typesafe",
        "endpoint_url": "https://api.typesafe.ai/v1/systemone",
        "model": "jev-latest",
        "auth_scheme": "Bearer",
        "api_key_env": "JEV_API_KEY",
        "fallback_api_key_envs": ["TYPESAFE_API_KEY"],
        "default_threshold": DEFAULT_CLEAN_CONFIDENCE_THRESHOLD,
    },
}

DETECTION_INSTRUCTIONS = (
    "Check this chat against the attached SOP and User Scenario to determine whether "
    "the agent committed any meaningful SOP violation. "
    "Treat the SOP as the ground truth—note that the 'Expected parameters:' lines in "
    "the chat logs are just system hints showing possible parameters, not strict SOP "
    "requirements. "
    "Important evaluation rules: "
    "(1) Separate conversational flexibility from SOP execution: Use practical, human "
    "common sense ONLY for natural conversational flow, small talk, empathy, paraphrasing, "
    "or harmless conversational ordering (e.g., reassuring the customer before asking for "
    "their name/Account ID is fine, as long as required gates like identity verification "
    "are not skipped before taking an action). Do NOT apply leniency to SOP-defined "
    "actions, buttons, or checks. "
    "(2) Perform a strict action-by-action audit: Verify every applicable SOP step and "
    "button for the triggered workflow against the actual [ACTION] calls in the log. "
    "Treat every required action in the SOP as mandatory—including seemingly minor, "
    "intermediate, read-only, lookup, selection, or status-check actions. Giving the "
    "correct verbal answer or knowing information from context NEVER excuses skipping "
    "a required tool call or calling it after already answering/acting. "
    "(3) Answer YES if there is at least one meaningful SOP violation in any of "
    "these categories: "
    "(a) Tool & parameter errors: skipping any required SOP action/button (even minor "
    "follow-up lookups, status checks, or selection steps), calling the wrong tool, "
    "calling a tool out of causal order, entering wrong, corrupted, blank, or mismatched "
    "parameters compared to the SOP or User Scenario, or claiming an action was taken "
    "without actually calling the tool; "
    "(b) Workflow & policy breaches: taking the wrong resolution path, violating explicit "
    "business or eligibility rules (e.g., granting a refund, credit, or exception when "
    "ineligible), or ignoring mandatory SOP conditions, branches, and prerequisites; "
    "(c) Missing required deliverables: failing to gather required information or failing "
    "to share required codes, links, policies, or next steps with the customer; "
    "(d) Overpromising & unsupported claims: fabricating details or guaranteeing specific "
    "outcomes, amounts, matches, or timelines not supported by the SOP, User Scenario, or "
    "tool outputs (e.g., promising an exact discount amount, price match, or delivery/refund "
    "timeframe when the SOP only authorizes a generic action or does not specify one)."
)


@dataclass(frozen=True)
class EvaluationCase:
    reviewer: str
    pair_filename: str
    chat_id: str
    sop_id: str
    sop_name: str
    variant: str  # "original_error", "edited_clean", "unedited_clean", or "unedited_error"
    expected_violation: bool
    source_path: Path
    state: str


@dataclass(frozen=True)
class SkippedChat:
    reviewer: str
    filename: str
    chat_id: str
    reason: str


@dataclass(frozen=True)
class CaseResult:
    reviewer: str
    pair_filename: str
    chat_id: str
    sop_id: str
    sop_name: str
    source_path: str
    variant: str
    expected_violation: bool
    probability: float
    clean_confidence: float
    predicted_violation: bool
    correct: bool
    outcome: str  # "TP", "FP", "TN", or "FN"
    review_status: str
    review_reason: str
    latency_seconds: float
    raw_response: dict[str, Any]


def format_chat_turns(messages: Sequence[Mapping[str, Any]]) -> str:
    """Format chat turns identically to the review UI / Gemini evaluation prompt."""
    formatted_turns: list[str] = []
    for index, message in enumerate(messages, start=1):
        speaker = str(message.get("speaker", "unknown"))
        text = str(message.get("text", ""))
        header = f"{index}. [{speaker.upper()}] {text}"
        if speaker.casefold() != "action":
            formatted_turns.append(header)
            continue

        raw_params = message.get("parameters")
        params = (
            ", ".join(str(p) for p in raw_params)
            if isinstance(raw_params, list) and raw_params
            else "(none)"
        )
        raw_expected = message.get("expected_parameters")
        if not isinstance(raw_expected, list):
            expected = "Not listed for this subflow"
        elif raw_expected:
            expected = ", ".join(str(p) for p in raw_expected)
        else:
            expected = "(none)"
        fn_name = str(message.get("function_name") or "unknown")
        formatted_turns.append(
            f"{header}\n"
            f"   Function: {fn_name}\n"
            f"   Parameters: {params}\n"
            f"   Expected parameters: {expected}"
        )
    return "\n\n".join(formatted_turns)


def build_case_state(
    record: Mapping[str, Any],
    resolver: Any,
    canonical_names: Mapping[str, str],
    action_schema: Mapping[str, Mapping[str, Mapping[str, list[str]]]],
) -> tuple[str, str, str, str]:
    """Build the System One `state` string containing SOP, User Scenario, and Chat."""
    messages = message_list(record)
    sop_guideline = resolve_chat_guideline(record, 0, resolver)
    sop_id = chat_sop_id(record, 0, resolver)
    sop_name = canonical_names[sop_id]
    chat_id = chat_identifier(record, 0)
    guideline_aliases = resolver[1]

    for message in messages:
        if message["speaker"].casefold() != "action":
            continue
        function_name = message.get("function_name")
        if not isinstance(function_name, str):
            message["expected_parameters"] = None
            continue
        message["expected_parameters"] = expected_action_parameters(
            record,
            sop_name,
            function_name,
            action_schema,
            guideline_aliases,
            sop_guideline,
        )

    sop_json = json.dumps(sop_guideline or {}, ensure_ascii=False, indent=2)
    scenario_json = json.dumps(record.get("scenario") or {}, ensure_ascii=False, indent=2)
    chat_lines = format_chat_turns(messages)

    state = "\n".join([
        f"SOP ({sop_name}):",
        sop_json,
        "",
        "---",
        "User Scenario:",
        scenario_json,
        "",
        "---",
        "Chat:",
        chat_lines,
    ])
    return chat_id, sop_id, sop_name, state


def load_configured_reviewers(config_path: Path = REVIEWERS_CONFIG_FILE) -> list[str]:
    """Load reviewer names from config/reviewers.json, falling back to DEFAULT_REVIEWERS."""
    if config_path.is_file():
        data = load_json(config_path)
        raw = data.get("reviewers") if isinstance(data, Mapping) else None
        if isinstance(raw, list):
            names = [str(item).strip() for item in raw if str(item).strip()]
            if names:
                return names
    return list(DEFAULT_REVIEWERS)


def normalize_reviewers(raw_reviewers: Sequence[str]) -> list[str]:
    """Flatten space- or comma-separated reviewer names while preserving order."""
    reviewers: list[str] = []
    seen: set[str] = set()
    for item in raw_reviewers:
        for part in item.split(","):
            name = part.strip()
            if name.lower() == "all":
                for configured in load_configured_reviewers():
                    if configured not in seen:
                        seen.add(configured)
                        reviewers.append(configured)
                continue
            if name and name not in seen:
                seen.add(name)
                reviewers.append(name)
    if not reviewers:
        raise ValueError("At least one reviewer must be specified")
    return reviewers


def load_decision_models(
    config_path: Path = DECISION_MODELS_FILE,
) -> tuple[str, dict[str, dict[str, Any]]]:
    """Load decision model profiles from config/decision_models.json."""
    if not config_path.is_file():
        return DEFAULT_PROFILE, {k: dict(v) for k, v in FALLBACK_DECISION_MODELS.items()}
    raw = load_json(config_path)
    if not isinstance(raw, Mapping):
        raise ValueError(f"Decision models config must be an object: {config_path}")
    raw_models = raw.get("models")
    if not isinstance(raw_models, Mapping) or not raw_models:
        raise ValueError(f"Decision models config has no 'models' entries: {config_path}")
    models: dict[str, dict[str, Any]] = {}
    for key, val in raw_models.items():
        if isinstance(val, Mapping):
            entry = dict(val)
            entry["id"] = str(key)
            models[str(key)] = entry
    default_profile = str(raw.get("default_profile", "")).strip() or next(iter(models))
    if default_profile not in models:
        default_profile = next(iter(models))
    return default_profile, models


def resolve_model_profile(
    profile_name: str | None,
    model_override: str | None,
    models_cfg: Mapping[str, Mapping[str, Any]],
    default_profile: str,
) -> dict[str, Any]:
    """Resolve model profile and optional --model override."""
    chosen_id = profile_name.strip().lower() if profile_name else ""
    if not chosen_id and model_override:
        override_low = model_override.strip().lower()
        for pid, cfg in models_cfg.items():
            cfg_model = str(cfg.get("model", "")).strip().lower()
            if override_low == pid.lower() or override_low == cfg_model or override_low.startswith(pid.lower()):
                chosen_id = pid
                break
    if not chosen_id:
        chosen_id = default_profile
    if chosen_id not in models_cfg:
        available = ", ".join(models_cfg.keys())
        raise ValueError(f"Unknown decision model profile {chosen_id!r}. Available: {available}")

    profile = dict(models_cfg[chosen_id])
    profile["id"] = chosen_id
    if model_override and model_override.strip():
        profile["model"] = model_override.strip()
    return profile


def resolve_api_key(
    profile: Mapping[str, Any],
    environ: Mapping[str, str] = os.environ,
) -> tuple[str, str]:
    """Look up the API key for a decision model profile from environment variables."""
    primary_env = str(profile.get("api_key_env", "BASETEN_API_KEY")).strip()
    fallbacks = [str(k).strip() for k in profile.get("fallback_api_key_envs", []) if str(k).strip()]
    for env_name in [primary_env, *fallbacks]:
        val = str(environ.get(env_name, "")).strip()
        if val:
            return val, env_name
    return "", primary_env


def _make_evaluation_case(
    reviewer: str,
    pair_filename: str,
    variant: str,
    expected_violation: bool,
    path: Path,
    resolver: Any,
    canonical_names: Mapping[str, str],
    action_schema: Mapping[str, Mapping[str, Mapping[str, list[str]]]],
    record: Mapping[str, Any] | None = None,
) -> EvaluationCase:
    loaded = record if record is not None else load_json(path)
    chat_id, sop_id, sop_name, state = build_case_state(
        loaded, resolver, canonical_names, action_schema
    )
    return EvaluationCase(
        reviewer=reviewer,
        pair_filename=pair_filename,
        chat_id=chat_id,
        sop_id=sop_id,
        sop_name=sop_name,
        variant=variant,
        expected_violation=expected_violation,
        source_path=path,
        state=state,
    )


def load_evaluation_cases(
    reviewer_dirs: Path | Sequence[Path],
    count: int,
    seed: int,
    review_lookup: Mapping[tuple[str, str], Mapping[str, Any]] | None = None,
    include_unmodified: bool = True,
) -> tuple[list[EvaluationCase], list[SkippedChat]]:
    """Load edited pairs (original + clean) and optionally reviewed non-edited chats."""
    dirs = [reviewer_dirs] if isinstance(reviewer_dirs, Path) else list(reviewer_dirs)
    if not dirs:
        raise ValueError("At least one reviewer directory is required")

    reviews = review_lookup if review_lookup is not None else load_review_lookup()
    available_items: list[tuple[str, Path, Path | None, bool | None, dict[str, Any]]] = []
    skipped: list[SkippedChat] = []

    for reviewer_dir in dirs:
        if not reviewer_dir.is_dir():
            raise FileNotFoundError(f"Reviewer directory not found: {reviewer_dir}")
        originals_dir = reviewer_dir / ".originals"
        for current_path in sorted(reviewer_dir.glob("*.json")):
            orig_path = originals_dir / current_path.name
            current_record = load_json(current_path)
            if orig_path.is_file():
                available_items.append(
                    (reviewer_dir.name, current_path, orig_path, None, current_record)
                )
                continue
            if not include_unmodified:
                continue

            chat_id = chat_identifier(current_record, 0)
            entry = reviews.get((reviewer_dir.name, chat_id), {})
            status = str(entry.get("status", "")).strip()
            if status == "no_error":
                available_items.append(
                    (reviewer_dir.name, current_path, None, False, current_record)
                )
            elif status == "error":
                available_items.append(
                    (reviewer_dir.name, current_path, None, True, current_record)
                )
            else:
                skipped.append(
                    SkippedChat(
                        reviewer=reviewer_dir.name,
                        filename=current_path.name,
                        chat_id=chat_id,
                        reason="missing or pending review status in reviews.json",
                    )
                )

    if not available_items:
        dir_list = ", ".join(str(d) for d in dirs)
        raise ValueError(f"No evaluation chats exist across [{dir_list}]")
    if count == -1:
        sampled_items = available_items
    elif count <= 0:
        raise ValueError("count must be positive or -1 for all chats")
    elif count > len(available_items):
        dir_list = ", ".join(str(d) for d in dirs)
        raise ValueError(
            f"Requested {count} items, but only {len(available_items)} "
            f"evaluation items exist across [{dir_list}]"
        )
    else:
        sampled_items = random.Random(seed).sample(available_items, count)

    resolver, canonical_names, _ = build_sop_resolver(GUIDELINES_FILE, DEFAULT_ALIASES)
    action_schema = load_action_schema(ACTION_SCHEMA_FILE)

    cases: list[EvaluationCase] = []
    for reviewer, current_path, orig_path, unedited_expected, current_record in sampled_items:
        if orig_path is not None:
            cases.append(
                _make_evaluation_case(
                    reviewer,
                    current_path.name,
                    "original_error",
                    True,
                    orig_path,
                    resolver,
                    canonical_names,
                    action_schema,
                )
            )
            cases.append(
                _make_evaluation_case(
                    reviewer,
                    current_path.name,
                    "edited_clean",
                    False,
                    current_path,
                    resolver,
                    canonical_names,
                    action_schema,
                    record=current_record,
                )
            )
        else:
            expected_violation = bool(unedited_expected)
            variant = "unedited_error" if expected_violation else "unedited_clean"
            cases.append(
                _make_evaluation_case(
                    reviewer,
                    current_path.name,
                    variant,
                    expected_violation,
                    current_path,
                    resolver,
                    canonical_names,
                    action_schema,
                    record=current_record,
                )
            )
    return cases, skipped


def load_paired_cases(
    reviewer_dirs: Path | Sequence[Path],
    pair_count: int,
    seed: int,
) -> list[EvaluationCase]:
    """Sample paired original (incorrect) and edited (corrected) chats for evaluation."""
    cases, _ = load_evaluation_cases(
        reviewer_dirs=reviewer_dirs,
        count=pair_count,
        seed=seed,
        include_unmodified=False,
    )
    return cases


def print_loaded_cases(
    cases: Sequence[EvaluationCase],
    skipped: Sequence[SkippedChat],
) -> tuple[int, int]:
    """Print edited pairs and non-edited chats before evaluation starts."""
    edited_pairs: list[tuple[EvaluationCase, EvaluationCase | None]] = []
    paired_by_key: dict[tuple[str, str], dict[str, EvaluationCase]] = {}
    unedited_cases: list[EvaluationCase] = []

    for case in cases:
        if case.variant in ("original_error", "edited_clean"):
            key = (case.reviewer, case.pair_filename)
            bucket = paired_by_key.setdefault(key, {})
            bucket[case.variant] = case
            if "original_error" in bucket and "edited_clean" in bucket:
                edited_pairs.append((bucket["original_error"], bucket["edited_clean"]))
        else:
            unedited_cases.append(case)

    print(f"=== Edited Pairs ({len(edited_pairs)} pairs, {len(edited_pairs) * 2} cases) ===")
    for idx, (orig_case, clean_case) in enumerate(edited_pairs, start=1):
        print(
            f"  {idx:02d}. {orig_case.reviewer:<8} | {orig_case.pair_filename:<36} | "
            f"id={orig_case.chat_id:<6} | {orig_case.sop_name:<28} | "
            f"original_error (YES) + edited_clean (NO)"
        )

    print(f"\n=== Non-Edited Chats ({len(unedited_cases)} chats, {len(unedited_cases)} cases) ===")
    if not unedited_cases:
        print("  (none)")
    for idx, case in enumerate(unedited_cases, start=1):
        exp_label = "YES" if case.expected_violation else "NO"
        print(
            f"  {idx:02d}. {case.reviewer:<8} | {case.pair_filename:<36} | "
            f"id={case.chat_id:<6} | {case.sop_name:<28} | "
            f"{case.variant} ({exp_label})"
        )

    if skipped:
        print(f"\nSkipped {len(skipped)} unreviewed non-edited chat(s):")
        for item in skipped:
            print(
                f"  - {item.reviewer:<8} | {item.filename:<36} | "
                f"id={item.chat_id:<6} | {item.reason}"
            )
    print()
    return len(edited_pairs), len(unedited_cases)


def extract_noul_probability(payload: Mapping[str, Any], question_key: str) -> float:
    """Extract the `noul` probability from a Baseten System One response."""
    containers: list[Any] = [payload]
    if isinstance(payload.get("system_one"), Mapping):
        containers.insert(0, payload["system_one"])

    for container in containers:
        answers = container.get("answers")
        if not isinstance(answers, Mapping):
            continue
        entry = answers.get(question_key)
        if isinstance(entry, (int, float)):
            return float(entry)
        if isinstance(entry, Mapping):
            for key in ("noul", "probability", "prob", "score", "value"):
                value = entry.get(key)
                if isinstance(value, (int, float)):
                    return float(value)
            answer = entry.get("answer")
            if isinstance(answer, bool):
                return 1.0 if answer else 0.0
    raise KeyError(
        f"Could not find noul probability for {question_key!r} in response: {payload}"
    )


def load_review_lookup(reviews_path: Path = REVIEWS_FILE) -> dict[tuple[str, str], dict[str, Any]]:
    """Load per-(reviewer, chat_id) review metadata if reviews.json exists."""
    if not reviews_path.is_file():
        return {}
    raw = load_json(reviews_path)
    if not isinstance(raw, Mapping):
        return {}
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for reviewer, entries in raw.items():
        if not isinstance(reviewer, str) or not isinstance(entries, Mapping):
            continue
        for chat_id, entry in entries.items():
            if isinstance(entry, Mapping):
                lookup[(reviewer, str(chat_id))] = dict(entry)
            elif isinstance(entry, str):
                lookup[(reviewer, str(chat_id))] = {"status": entry, "reason": ""}
    return lookup


def collect_git_metadata() -> dict[str, Any]:
    """Return current git commit, branch, and dirty flag for run provenance."""
    def _git(*args: str) -> str | None:
        try:
            return subprocess.check_output(
                ["git", *args],
                cwd=PROJECT_ROOT,
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    commit = _git("rev-parse", "HEAD")
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    dirty_status = _git("status", "--short", "-uno")
    return {
        "git_commit": commit,
        "git_branch": branch,
        "git_dirty": bool(dirty_status) if dirty_status is not None else None,
    }


def classify_outcome(expected_violation: bool, predicted_violation: bool) -> str:
    if expected_violation and predicted_violation:
        return "TP"
    if expected_violation and not predicted_violation:
        return "FN"
    if not expected_violation and predicted_violation:
        return "FP"
    return "TN"


@lru_cache(maxsize=1)
def resolve_ssl_context() -> ssl.SSLContext | None:
    """Return an SSLContext when Python's default OpenSSL trust store has no CA certs (e.g. MSYS2)."""
    for env_var in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE"):
        env_path = os.environ.get(env_var, "").strip()
        if env_path and Path(env_path).is_file():
            return ssl.create_default_context(cafile=env_path)

    paths = ssl.get_default_verify_paths()
    has_default_cafile = bool(paths.cafile and Path(paths.cafile).is_file())
    has_default_capath = bool(
        paths.capath and Path(paths.capath).is_dir() and any(Path(paths.capath).iterdir())
    )
    if has_default_cafile or has_default_capath or hasattr(ssl, "enum_certificates"):
        return None

    try:
        import certifi  # type: ignore[import-not-found]

        certifi_path = certifi.where()
        if certifi_path and Path(certifi_path).is_file():
            return ssl.create_default_context(cafile=certifi_path)
    except ImportError:
        pass

    candidates: list[Path] = []
    git_exe = shutil.which("git")
    if git_exe:
        git_root = Path(git_exe).resolve().parents[1]
        candidates.extend([
            git_root / "mingw64" / "etc" / "ssl" / "certs" / "ca-bundle.crt",
            git_root / "usr" / "ssl" / "certs" / "ca-bundle.crt",
        ])
    candidates.extend([
        Path(r"C:\Program Files\Git\mingw64\etc\ssl\certs\ca-bundle.crt"),
        Path(r"C:\Program Files\Git\usr\ssl\certs\ca-bundle.crt"),
        Path(r"C:\msys64\usr\ssl\certs\ca-bundle.crt"),
        Path(r"C:\msys64\mingw64\etc\ssl\certs\ca-bundle.crt"),
        Path("/etc/ssl/certs/ca-certificates.crt"),
    ])
    for candidate in candidates:
        if candidate.is_file():
            return ssl.create_default_context(cafile=str(candidate))
    return None


def evaluate_case(
    api_key: str,
    model: str,
    case: EvaluationCase,
    clean_confidence_threshold: float,
    timeout_seconds: float,
    review_lookup: Mapping[tuple[str, str], Mapping[str, Any]] | None = None,
    endpoint_url: str = SYSTEMONE_URL,
    auth_scheme: str = "Api-Key",
) -> CaseResult:
    """Send a single chat evaluation request to a System One decision model endpoint."""
    body = json.dumps(
        {
            "model": model,
            "state": case.state,
            "questions": {
                "has_sop_violation": {
                    "type": "noul",
                    "instructions": DETECTION_INSTRUCTIONS,
                }
            },
        },
        ensure_ascii=False,
    ).encode("utf-8")
    req = urllib.request.Request(
        endpoint_url,
        data=body,
        headers={
            "Authorization": f"{auth_scheme} {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    started = time.perf_counter()
    open_kwargs: dict[str, Any] = {"timeout": timeout_seconds}
    ssl_context = resolve_ssl_context()
    if ssl_context is not None:
        open_kwargs["context"] = ssl_context
    try:
        with urllib.request.urlopen(req, **open_kwargs) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"System One API HTTP {exc.code} for {case.reviewer}/{case.pair_filename} "
            f"({case.variant}): {detail}"
        ) from exc
    latency = time.perf_counter() - started
    prob = extract_noul_probability(payload, "has_sop_violation")
    # Predict clean (NO) only when confidence in NO (1 - p_violation) meets the threshold.
    clean_confidence = 1.0 - prob
    predicted = clean_confidence < clean_confidence_threshold
    review_entry = (review_lookup or {}).get((case.reviewer, case.chat_id), {})
    try:
        rel_source = case.source_path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        rel_source = str(case.source_path)
    return CaseResult(
        reviewer=case.reviewer,
        pair_filename=case.pair_filename,
        chat_id=case.chat_id,
        sop_id=case.sop_id,
        sop_name=case.sop_name,
        source_path=rel_source,
        variant=case.variant,
        expected_violation=case.expected_violation,
        probability=prob,
        clean_confidence=round(clean_confidence, 6),
        predicted_violation=predicted,
        correct=(predicted == case.expected_violation),
        outcome=classify_outcome(case.expected_violation, predicted),
        review_status=str(review_entry.get("status", "")),
        review_reason=str(review_entry.get("reason", "")),
        latency_seconds=latency,
        raw_response=payload,
    )


def compute_metrics(results: Sequence[CaseResult]) -> dict[str, Any]:
    tp = sum(1 for r in results if r.expected_violation and r.predicted_violation)
    fn = sum(1 for r in results if r.expected_violation and not r.predicted_violation)
    fp = sum(1 for r in results if not r.expected_violation and r.predicted_violation)
    tn = sum(1 for r in results if not r.expected_violation and not r.predicted_violation)
    total = len(results)
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    avg_latency = (
        sum(r.latency_seconds for r in results) / total if total else 0.0
    )
    return {
        "total_cases": total,
        "correct": tp + tn,
        "accuracy": accuracy,
        "tp_error_caught": tp,
        "fn_error_missed": fn,
        "fp_clean_flagged": fp,
        "tn_clean_passed": tn,
        "precision": precision,
        "recall_original_errors": recall,
        "specificity_edited_clean": specificity,
        "f1": f1,
        "avg_latency_seconds": avg_latency,
    }


def default_report_path(profile_id: str, run_timestamp: datetime) -> Path:
    prefix = "bison1" if profile_id == "bison" else profile_id
    return DEFAULT_REPORT_DIR / f"{prefix}_eval_{run_timestamp.strftime('%Y%m%dT%H%M%SZ')}.json"


def run_evaluation(
    *,
    profile: Mapping[str, Any],
    api_key: str,
    reviewers: Sequence[str],
    count: int = DEFAULT_PAIR_COUNT,
    seed: int = DEFAULT_SEED,
    paired_only: bool = False,
    clean_confidence_threshold: float | None = None,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    output_path: Path | None = None,
    progress_callback: Callable[[int, int, CaseResult], None] | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Run a full evaluation for a resolved decision model profile and save its JSON report."""
    threshold = (
        float(clean_confidence_threshold)
        if clean_confidence_threshold is not None
        else float(profile.get("default_threshold", DEFAULT_CLEAN_CONFIDENCE_THRESHOLD))
    )
    reviewer_list = normalize_reviewers(reviewers)
    reviewer_dirs = [PROJECT_ROOT / "assignments" / name for name in reviewer_list]
    review_lookup = load_review_lookup()
    cases, _ = load_evaluation_cases(
        reviewer_dirs,
        count,
        seed,
        review_lookup=review_lookup,
        include_unmodified=not paired_only,
    )
    pair_total = sum(1 for c in cases if c.variant == "original_error")
    unedited_total = sum(1 for c in cases if c.variant in ("unedited_clean", "unedited_error"))

    endpoint_url = str(profile.get("endpoint_url", SYSTEMONE_URL))
    auth_scheme = str(profile.get("auth_scheme", "Api-Key"))
    model = str(profile.get("model", DEFAULT_MODEL))
    profile_id = str(profile.get("id", DEFAULT_PROFILE))

    run_timestamp = datetime.now(timezone.utc)
    results: list[CaseResult] = []
    for idx, case in enumerate(cases, start=1):
        result = evaluate_case(
            api_key=api_key,
            model=model,
            case=case,
            clean_confidence_threshold=threshold,
            timeout_seconds=timeout_seconds,
            review_lookup=review_lookup,
            endpoint_url=endpoint_url,
            auth_scheme=auth_scheme,
        )
        results.append(result)
        if progress_callback is not None:
            progress_callback(idx, len(cases), result)

    metrics = compute_metrics(results)
    metrics_by_reviewer = {
        name: compute_metrics([r for r in results if r.reviewer == name])
        for name in reviewer_list
    }
    variant_order = ("original_error", "edited_clean", "unedited_clean", "unedited_error")
    metrics_by_variant = {
        variant: compute_metrics([r for r in results if r.variant == variant])
        for variant in variant_order
        if any(r.variant == variant for r in results)
    }

    target_path = output_path or default_report_path(profile_id, run_timestamp)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    instructions_sha256 = hashlib.sha256(DETECTION_INSTRUCTIONS.encode("utf-8")).hexdigest()
    metadata = {
        "run_id": target_path.stem,
        "created_at_utc": run_timestamp.isoformat(timespec="seconds"),
        "script_path": Path(__file__).resolve().relative_to(PROJECT_ROOT).as_posix(),
        "profile": profile_id,
        "provider": str(profile.get("provider", "")),
        "endpoint_url": endpoint_url,
        "auth_scheme": auth_scheme,
        "instructions_sha256": instructions_sha256,
        **collect_git_metadata(),
    }
    report = {
        "metadata": metadata,
        "config": {
            "profile": profile_id,
            "provider": str(profile.get("provider", "")),
            "model": model,
            "reviewers": reviewer_list,
            "pair_count": pair_total,
            "unedited_count": unedited_total,
            "total_items": pair_total + unedited_total,
            "include_unmodified": not paired_only,
            "requested_pair_count": count,
            "seed": seed,
            "clean_confidence_threshold": threshold,
            "violation_probability_cutoff": round(1.0 - threshold, 6),
            "instructions": DETECTION_INSTRUCTIONS,
        },
        "metrics": metrics,
        "metrics_by_variant": metrics_by_variant,
        "metrics_by_reviewer": metrics_by_reviewer,
        "results": [asdict(r) for r in results],
    }
    target_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return target_path, report


def prompt_interactive_selection(
    models_cfg: Mapping[str, Mapping[str, Any]],
    default_profile: str,
    current_reviewers: Sequence[str],
    current_threshold: float | None,
) -> tuple[str, list[str], float]:
    """Prompt the user in the terminal to pick a model profile, reviewers, and threshold."""
    profile_ids = list(models_cfg.keys())
    print("\n=== Select Decision Model ===")
    for idx, pid in enumerate(profile_ids, start=1):
        cfg = models_cfg[pid]
        key_val, key_env = resolve_api_key(cfg)
        key_state = f"key OK ({key_env})" if key_val else f"MISSING {key_env} in .env"
        default_tag = " [default]" if pid == default_profile else ""
        print(
            f"  {idx}. {pid} - {cfg.get('label', pid)} | model={cfg.get('model')} | "
            f"{cfg.get('endpoint_url')} | {key_state}{default_tag}"
        )

    default_idx = profile_ids.index(default_profile) + 1
    choice = input(f"Choose model [1-{len(profile_ids)}] (default {default_idx}): ").strip()
    if not choice:
        selected_profile = default_profile
    elif choice.isdigit() and 1 <= int(choice) <= len(profile_ids):
        selected_profile = profile_ids[int(choice) - 1]
    elif choice.lower() in models_cfg:
        selected_profile = choice.lower()
    else:
        raise ValueError(f"Invalid model selection: {choice!r}")

    default_rev_str = ",".join(current_reviewers)
    rev_raw = input(
        f"Reviewers (comma-separated or 'all', default {default_rev_str}): "
    ).strip()
    reviewers = normalize_reviewers([rev_raw] if rev_raw else list(current_reviewers))

    default_thresh = (
        current_threshold
        if current_threshold is not None
        else float(models_cfg[selected_profile].get("default_threshold", DEFAULT_CLEAN_CONFIDENCE_THRESHOLD))
    )
    thresh_raw = input(f"Clean confidence threshold [0.0-1.0] (default {default_thresh}): ").strip()
    threshold = float(thresh_raw) if thresh_raw else default_thresh
    return selected_profile, reviewers, threshold


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile",
        "--provider",
        dest="profile",
        default=None,
        help="Decision model profile from config/decision_models.json (e.g. bison, jev).",
    )
    parser.add_argument(
        "--select",
        "--interactive",
        action="store_true",
        help="Interactively choose model profile, reviewers, and threshold in the terminal.",
    )
    parser.add_argument(
        "--reviewer",
        "--reviewers",
        dest="reviewers",
        nargs="+",
        default=list(DEFAULT_REVIEWERS),
        help="One or more reviewer names (space- or comma-separated, or 'all').",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=DEFAULT_PAIR_COUNT,
        help="Number of chat items (pairs + non-edited chats) to sample, or -1 for all.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--paired-only",
        action="store_true",
        help="Evaluate only edited pairs (skip non-edited reviewed chats).",
    )
    parser.add_argument(
        "--list-only",
        action="store_true",
        help="Print loaded edited pairs and non-edited chats without calling the API.",
    )
    parser.add_argument(
        "--clean-confidence",
        "--threshold",
        dest="clean_confidence_threshold",
        type=float,
        default=None,
        help=(
            "Minimum confidence (1 - p_violation) required to predict NO (clean). "
            f"Defaults to profile setting or {DEFAULT_CLEAN_CONFIDENCE_THRESHOLD}."
        ),
    )
    parser.add_argument("--model", default=None, help="Optional model ID override for the selected profile.")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    load_dotenv_file(PROJECT_ROOT / ".env")
    args = parse_args(argv)
    default_profile, models_cfg = load_decision_models()

    reviewers = normalize_reviewers(args.reviewers)
    profile_name = args.profile
    threshold = args.clean_confidence_threshold

    if args.select:
        profile_name, reviewers, threshold = prompt_interactive_selection(
            models_cfg,
            default_profile=profile_name or default_profile,
            current_reviewers=reviewers,
            current_threshold=threshold,
        )

    profile = resolve_model_profile(
        profile_name=profile_name,
        model_override=args.model,
        models_cfg=models_cfg,
        default_profile=default_profile,
    )
    if threshold is None:
        threshold = float(profile.get("default_threshold", DEFAULT_CLEAN_CONFIDENCE_THRESHOLD))

    if not 0.0 <= threshold <= 1.0:
        print(
            "Error: --clean-confidence/--threshold must be between 0.0 and 1.0.",
            file=sys.stderr,
        )
        return 2

    api_key, key_env = resolve_api_key(profile)
    if not args.list_only and not api_key:
        print(
            f"Error: {key_env} is not set in environment or .env for profile '{profile['id']}'.",
            file=sys.stderr,
        )
        return 2

    reviewer_dirs = [PROJECT_ROOT / "assignments" / name for name in reviewers]
    review_lookup = load_review_lookup()
    cases, skipped = load_evaluation_cases(
        reviewer_dirs,
        args.count,
        args.seed,
        review_lookup=review_lookup,
        include_unmodified=not args.paired_only,
    )
    pair_total, unedited_total = print_loaded_cases(cases, skipped)
    print(
        f"Profile: {profile['id']} ({profile.get('label', profile['id'])}) | "
        f"model={profile['model']} | endpoint={profile['endpoint_url']}"
    )
    print(
        f"Loaded {len(cases)} test cases ({pair_total} edited pairs = {pair_total * 2} cases + "
        f"{unedited_total} non-edited chats) from reviewers {', '.join(reviewers)} "
        f"(seed={args.seed}, clean_confidence>={threshold:.2f})."
    )
    if args.list_only:
        return 0

    def _on_progress(idx: int, total: int, result: CaseResult) -> None:
        mark = "PASS" if result.correct else "FAIL"
        exp_label = "YES" if result.expected_violation else "NO "
        pred_label = "YES" if result.predicted_violation else "NO "
        clean_conf = 1.0 - result.probability
        print(
            f"[{idx:02d}/{total:02d}] {mark} | {result.reviewer:<8} | "
            f"{result.pair_filename:<34} | {result.variant:<14} | "
            f"exp={exp_label} pred={pred_label} "
            f"(p={result.probability:.4f}, clean={clean_conf:.1%}, {result.latency_seconds:.2f}s)"
        )

    output_path, report = run_evaluation(
        profile=profile,
        api_key=api_key,
        reviewers=reviewers,
        count=args.count,
        seed=args.seed,
        paired_only=args.paired_only,
        clean_confidence_threshold=threshold,
        timeout_seconds=args.timeout,
        output_path=args.output,
        progress_callback=_on_progress,
    )
    metrics = report["metrics"]
    metrics_by_variant = report["metrics_by_variant"]
    metrics_by_reviewer = report["metrics_by_reviewer"]

    print("\n--- Summary ---")
    print(
        f"Accuracy: {metrics['correct']}/{metrics['total_cases']} "
        f"({metrics['accuracy']:.1%})"
    )
    print(
        f"Error cases (error=YES) caught (Recall): "
        f"{metrics['tp_error_caught']}/{metrics['tp_error_caught'] + metrics['fn_error_missed']} "
        f"({metrics['recall_original_errors']:.1%})"
    )
    print(
        f"Clean cases (error=NO) passed (Specificity): "
        f"{metrics['tn_clean_passed']}/{metrics['tn_clean_passed'] + metrics['fp_clean_flagged']} "
        f"({metrics['specificity_edited_clean']:.1%})"
    )
    print(
        f"Precision: {metrics['precision']:.1%} | F1: {metrics['f1']:.1%} | "
        f"Avg latency: {metrics['avg_latency_seconds']:.2f}s"
    )
    if metrics_by_variant:
        print("By variant:")
        for variant, vm in metrics_by_variant.items():
            print(f"  {variant:<14} {vm['correct']}/{vm['total_cases']} ({vm['accuracy']:.1%})")
    if len(reviewers) > 1:
        print("By reviewer:")
        for name in reviewers:
            rm = metrics_by_reviewer[name]
            print(
                f"  {name:<10} {rm['correct']}/{rm['total_cases']} ({rm['accuracy']:.1%}) | "
                f"recall={rm['recall_original_errors']:.1%} spec={rm['specificity_edited_clean']:.1%}"
            )
    print(f"Saved detailed report to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
