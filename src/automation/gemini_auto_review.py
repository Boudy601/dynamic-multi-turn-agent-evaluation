#!/usr/bin/env python3
"""Automate SOP review and repair using Gemini Web or Muse Web via Botasaurus."""

from __future__ import annotations

import argparse
import base64
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SUPPORTED_BACKENDS = ("gemini", "muse")
DEFAULT_BACKEND = "gemini"
DEFAULT_SERVER_URL = "http://127.0.0.1:8000"
DEFAULT_GEMINI_URL = "https://gemini.google.com/app"
DEFAULT_MUSE_URL = "https://muse.ai/thread/new"
DEFAULT_PROFILE = "gemini_reviewer"
DEFAULT_MUSE_PROFILE = "muse_reviewer"
DEFAULT_MODEL_NAME = "Neon"
DEFAULT_THINKING_EFFORT = "Low"
DEFAULT_AUTO_ADD_COUNT = 5
MAX_REASON_LENGTH = 300
VALID_SPEAKERS = {"agent", "customer", "action"}


class AutomationError(RuntimeError):
    """Raised when server communication or browser automation fails."""


@dataclass(frozen=True)
class ParsedResponse:
    outcome: str  # "edited", "no_error", or "ambiguous"
    summary: str
    messages: list[dict[str, Any]] | None
    raw_text: str


def build_evaluation_prompt(chat: Mapping[str, Any]) -> str:
    """Build the exact SOP evaluation + simulator-repair prompt used in the UI."""
    formatted_turns: list[str] = []
    for index, message in enumerate(chat.get("messages", []), start=1):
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
            f"{header}\n   Function: {fn_name}\n   Parameters: {params}\n   Expected parameters: {expected}"
        )

    chat_lines = "\n\n".join(formatted_turns)
    sop_name = str(chat.get("sop_name", "SOP"))
    sop_json = json.dumps(chat.get("sop_guideline") or {}, ensure_ascii=False, indent=2)
    scenario_json = json.dumps(chat.get("scenario") or {}, ensure_ascii=False, indent=2)

    return "\n".join([
        "Check this chat against the attached SOP. Treat the SOP as the ground truth—note that the Expected parameters: lines in the chat logs are just system hints showing possible parameters, not strict SOP requirements.",
        "",
        "Important evaluation rules:",
        "- Use practical, human common sense. Do NOT nitpick natural conversational flow, small talk, empathy, or minor conversational ordering flexibility (e.g., chatting briefly or reassuring the customer before asking for their name/Account ID is fine, as long as tool/action dependencies are respected).",
        "- Focus ONLY on meaningful SOP violations, such as: skipping required tool calls/actions, executing required actions out of logical/causal order (e.g., giving an answer, confirmation, or policy detail before calling the tool/action that retrieves or executes it), entering wrong or blank parameters, following the wrong workflow/resolution, failing to provide required information/links/codes, or breaking explicit business rules (like issuing a refund when they shouldn't).",
        "",
        "If the chat contains violations, you will also fix the chat:",
        "- Keep all valid turns before the first mistake intact.",
        "- Fix the mistaken turn(s) naturally without changing the tone, style, or dynamic of the original conversation.",
        "- If an early mistake (e.g., calling the wrong tool, entering wrong parameters, or taking the wrong workflow path) causes downstream propagation errors, act as a simulator for both the customer and the agent from that point forward—re-simulating the remaining turns naturally so everything stays consistent with the User Scenario and the SOP through resolution.",
        "",
        "Format your response exactly like this:",
        "",
        "Violations",
        '(If there are none, state "NO/No major SOP violations.")',
        "",
        "[Step Name]: [Brief note on what the agent did correctly or violated]",
        "",
        "~300-Character Summary",
        "[A concise ~300-character summary of the violations, or a confirmation that there were none.]",
        "",
        "Corrected Chat (JSON)",
        '(Omit this section if there are no major SOP violations. Otherwise, output ONLY a single ```json code block containing the full corrected conversation array. Each item must have "speaker" ("agent", "customer", or "action") and "text". For "action" items, also include "function_name" (string) and "parameters" (array of strings).)',
        "",
        "---",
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


def normalize_message_list(raw_list: Any) -> list[dict[str, Any]] | None:
    if not isinstance(raw_list, list) or not raw_list:
        return None
    normalized: list[dict[str, Any]] = []
    for item in raw_list:
        if not isinstance(item, Mapping):
            return None
        speaker_raw = item.get("speaker")
        if not isinstance(speaker_raw, str):
            return None
        speaker = speaker_raw.strip().casefold()
        if speaker not in VALID_SPEAKERS:
            return None
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            return None
        entry: dict[str, Any] = {"speaker": speaker, "text": text}
        if speaker == "action":
            fn_name = item.get("function_name", "")
            params = item.get("parameters", [])
            if fn_name is None:
                fn_name = ""
            if not isinstance(fn_name, str):
                return None
            if params is None:
                params = []
            if not isinstance(params, list) or any(not isinstance(p, str) for p in params):
                return None
            entry["function_name"] = fn_name.strip()
            entry["parameters"] = list(params)
        normalized.append(entry)
    return normalized


def extract_corrected_messages(
    raw_text: str, code_blocks: Sequence[str] = ()
) -> list[dict[str, Any]] | None:
    candidates: list[str] = []
    for block in code_blocks:
        cleaned = block.strip()
        if cleaned:
            candidates.append(cleaned)

    for match in re.finditer(r"```(?:json)?\s*([\s\S]*?)\s*```", raw_text, re.IGNORECASE):
        candidates.append(match.group(1).strip())

    # Fallback: scan JSON arrays in raw_text from last to first (in case Gemini rendered without fences)
    decoder = json.JSONDecoder()
    for idx in range(len(raw_text) - 1, -1, -1):
        if raw_text[idx] == "[":
            try:
                value, _ = decoder.raw_decode(raw_text[idx:])
            except json.JSONDecodeError:
                continue
            normalized = normalize_message_list(value)
            if normalized is not None:
                return normalized

    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(value, Mapping) and "messages" in value:
            value = value["messages"]
        normalized = normalize_message_list(value)
        if normalized is not None:
            return normalized
    return None


def cap_reason(text: str, limit: int = MAX_REASON_LENGTH) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip().strip('"').strip("'")
    if len(cleaned) <= limit:
        return cleaned
    cutoff = cleaned[: limit - 1].rsplit(" ", 1)[0].rstrip(" ,;:-")
    if not cutoff:
        cutoff = cleaned[: limit - 1]
    return cutoff + "…"


def extract_summary_reason(raw_text: str) -> str:
    heading_pattern = re.compile(
        r"~?\s*300[-\s]*Character\s+Summary\s*:?\s*\n*\s*([\s\S]+?)(?=\s*(?:#+\s*)?(?:\*\*)?Corrected\s+Chat|\n\s*```|\n\s*---|\s*```|$)",
        re.IGNORECASE,
    )
    match = heading_pattern.search(raw_text)
    if match:
        summary_block = match.group(1).strip()
        # Strip wrapping brackets if the model echoed [ ... ]
        if summary_block.startswith("[") and summary_block.endswith("]"):
            summary_block = summary_block[1:-1].strip()
        if summary_block:
            return cap_reason(summary_block)

    # Fallback: grab Violations section if summary heading was formatted differently
    violations_match = re.search(
        r"Violations\s*:?\s*\n*\s*([\s\S]+?)(?=\s*(?:#+\s*)?(?:\*\*)?(?:~?\s*300[-\s]*Character\s+Summary|Corrected\s+Chat)|$)",
        raw_text,
        re.IGNORECASE,
    )
    if violations_match:
        lines = [
            line.strip(" -*")
            for line in violations_match.group(1).splitlines()
            if line.strip()
        ]
        if lines:
            return cap_reason(" ".join(lines))
    return ""


def parse_gemini_response(
    raw_text: str, code_blocks: Sequence[str] = (), model_label: str = "Gemini"
) -> ParsedResponse:
    messages = extract_corrected_messages(raw_text, code_blocks)
    summary = extract_summary_reason(raw_text)

    if messages is not None:
        if not summary:
            summary = f"Edited by {model_label} due to SOP violation."
        return ParsedResponse(
            outcome="edited",
            summary=summary,
            messages=messages,
            raw_text=raw_text,
        )

    lowered = raw_text.casefold()
    no_violations = (
        "no major sop violations" in lowered
        or "no/no major sop violations" in lowered
        or "no sop violations" in lowered
    )
    if no_violations:
        return ParsedResponse(
            outcome="no_error",
            summary=summary,
            messages=None,
            raw_text=raw_text,
        )

    return ParsedResponse(
        outcome="ambiguous",
        summary=summary,
        messages=None,
        raw_text=raw_text,
    )


parse_model_response = parse_gemini_response


class ReviewServerClient:
    """Thin HTTP client for server.py endpoints."""

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")

    def _request_json(
        self, path: str, payload: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        if payload is None:
            req = urllib.request.Request(url, method="GET")
        else:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise AutomationError(
                f"Server HTTP {exc.code} on {path}: {detail}"
            ) from exc
        except urllib.error.URLError as exc:
            raise AutomationError(
                f"Cannot reach review server at {self.base_url} ({exc.reason}). "
                "Start it first with: python server.py"
            ) from exc

    def get_chats(self, reviewer: str) -> list[dict[str, Any]]:
        encoded = urllib.parse.quote(reviewer, safe="")
        data = self._request_json(f"/api/chats/{encoded}")
        return list(data.get("chats", []))

    def add_chats(self, reviewer: str, count: int) -> dict[str, Any]:
        return self._request_json(
            "/api/add-chats",
            {"reviewer": reviewer, "count": count},
        )

    def update_chat(
        self, reviewer: str, chat_id: str, messages: Sequence[Mapping[str, Any]]
    ) -> dict[str, Any]:
        return self._request_json(
            "/api/update-chat",
            {"reviewer": reviewer, "chat_id": chat_id, "messages": list(messages)},
        )

    def save_review(
        self,
        reviewer: str,
        chat_id: str,
        status: str,
        reason: str = "",
        edited: bool = False,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "reviewer": reviewer,
            "chat_id": chat_id,
            "status": status,
            "reviewed_by": "ai",
        }
        if reason:
            body["reason"] = reason
        if edited:
            body["edited"] = True
        return self._request_json("/api/review", body)


_INPUT_SELECTORS_JS = """
const _inputSelectors = [
  'rich-textarea div[contenteditable="true"]',
  'div.ql-editor[contenteditable="true"]',
  'div[data-lexical-editor="true"][contenteditable="true"]',
  'div[contenteditable="true"][role="textbox"]',
  'div[contenteditable="true"]',
  'textarea[aria-label*="prompt" i]',
  'textarea[aria-label*="message" i]',
  'textarea[placeholder]',
  'textarea'
];
const _isInputVisible = el => {
  if (!el || !el.isConnected) return false;
  const style = window.getComputedStyle(el);
  if (style.display === 'none' || style.visibility === 'hidden') return false;
  const rect = el.getBoundingClientRect();
  return rect.width > 0 && rect.height > 0;
};
const _findVisibleInput = () => {
  for (const sel of _inputSelectors) {
    for (const el of document.querySelectorAll(sel)) {
      if (_isInputVisible(el) && !el.disabled && el.getAttribute('aria-disabled') !== 'true') {
        return el;
      }
    }
  }
  return null;
};
"""

_FIND_INPUT_JS = _INPUT_SELECTORS_JS + """
return Boolean(_findVisibleInput());
"""

_NEEDS_SIGNIN_JS = """
const url = window.location.href || '';
if (url.includes('accounts.google.com')) return true;
const signIn = Array.from(document.querySelectorAll('a, button')).find(el => {
  if (!el || el.offsetParent === null) return false;
  const t = (el.innerText || el.getAttribute('aria-label') || '').trim().toLowerCase();
  return t === 'sign in' || t === 'sign in to gemini';
});
return Boolean(signIn);
"""

_SET_PROMPT_JS = _INPUT_SELECTORS_JS + """
const bytes = Uint8Array.from(atob(args.b64), c => c.charCodeAt(0));
const promptText = new TextDecoder('utf-8').decode(bytes);
const el = _findVisibleInput();
if (!el) return { ok: false, error: 'Prompt input element not found' };
el.focus();
if (el.tagName === 'TEXTAREA' || el.tagName === 'INPUT') {
  const proto = el.tagName === 'TEXTAREA'
    ? window.HTMLTextAreaElement.prototype
    : window.HTMLInputElement.prototype;
  const nativeSetter = Object.getOwnPropertyDescriptor(proto, 'value')?.set;
  if (nativeSetter) {
    nativeSetter.call(el, promptText);
  } else {
    el.value = promptText;
  }
  el.dispatchEvent(new InputEvent('input', { bubbles: true, inputType: 'insertText', data: promptText }));
  el.dispatchEvent(new Event('change', { bubbles: true }));
  return { ok: true, method: nativeSetter ? 'nativeSetter' : 'value' };
}
try {
  const range = document.createRange();
  range.selectNodeContents(el);
  const sel = window.getSelection();
  sel.removeAllRanges();
  sel.addRange(range);
  const inserted = document.execCommand('insertText', false, promptText);
  if (inserted && (el.innerText || el.textContent || '').trim().length > 0) {
    return { ok: true, method: 'execCommand' };
  }
} catch (_) {}
try {
  const dt = new DataTransfer();
  dt.setData('text/plain', promptText);
  const pasteEvt = new ClipboardEvent('paste', {
    bubbles: true,
    cancelable: true,
    clipboardData: dt
  });
  el.dispatchEvent(pasteEvt);
  if ((el.innerText || el.textContent || '').trim().length > 0) {
    return { ok: true, method: 'pasteEvent' };
  }
} catch (_) {}
el.textContent = promptText;
el.dispatchEvent(new InputEvent('input', { bubbles: true, inputType: 'insertText', data: promptText }));
return { ok: true, method: 'textContent' };
"""

_HAS_INPUT_TEXT_JS = _INPUT_SELECTORS_JS + """
const el = _findVisibleInput();
if (!el) return false;
const val = (el.tagName === 'TEXTAREA' || el.tagName === 'INPUT')
  ? (el.value || '')
  : (el.innerText || el.textContent || '');
return val.trim().length > 0;
"""

_IS_CLEAN_NEW_CHAT_JS = """
const isVisible = el => el && el.offsetParent !== null;
const dialog = document.querySelector('[role="dialog"], .mat-mdc-dialog-container, mat-dialog-container');
if (dialog && isVisible(dialog)) return false;

const path = (window.location.pathname || '').replace(/\\/+$/, '');
const inConversation = /\\/app\\/[^/]+$/.test(path);
if (inConversation) return false;

const outer = Array.from(document.querySelectorAll('model-response')).filter(isVisible);
const fallback = Array.from(document.querySelectorAll(
  'model-response, .model-response-container, message-content, [data-message-author-role="model"]'
)).filter(isVisible);
const count = outer.length ? outer.length : fallback.length;
if (count > 0) return false;

const selectors = [
  'rich-textarea div[contenteditable="true"]',
  'div.ql-editor[contenteditable="true"]',
  'div[contenteditable="true"][role="textbox"]',
  'textarea[aria-label*="prompt" i]',
  'textarea'
];
return selectors.some(sel => {
  const el = document.querySelector(sel);
  return el && isVisible(el);
});
"""

_CLICK_NEW_CHAT_JS = """
const isVisible = el => el && el.offsetParent !== null;
const selectors = [
  'button[aria-label*="New chat" i]',
  'a[aria-label*="New chat" i]',
  '[data-test-id="new-chat-button"] button',
  '[data-test-id="new-chat-button"]',
  'a[href="/app"]'
];
for (const sel of selectors) {
  const matches = Array.from(document.querySelectorAll(sel));
  const el = matches.find(cand =>
    isVisible(cand) && !cand.disabled && cand.getAttribute('aria-disabled') !== 'true'
  );
  if (el) {
    if (matches.length === 1) return sel;
    el.click();
    return '__CLICKED__';
  }
}
return null;
"""

_FIND_SEND_SELECTOR_JS = """
const isVisible = el => el && el.offsetParent !== null;
const isRealSendButton = el => {
  if (!el || !isVisible(el) || el.disabled || el.getAttribute('aria-disabled') === 'true') {
    return false;
  }
  const label = ((el.getAttribute('aria-label') || '') + ' ' + (el.innerText || '')).toLowerCase();
  if (label.includes('feedback') || label.includes('help') || label.includes('share')) {
    return false;
  }
  return true;
};
const selectors = [
  'button.send-button',
  'button[data-test-id="send-button"]',
  'button[aria-label="Send message" i]',
  'button[aria-label="Send" i]',
  'button[aria-label*="Send" i]'
];
for (const sel of selectors) {
  const matches = Array.from(document.querySelectorAll(sel)).filter(isRealSendButton);
  if (matches.length === 1) {
    return sel;
  }
}
return null;
"""

_CLICK_SEND_JS = """
const isVisible = el => el && el.offsetParent !== null;
const isRealSendButton = el => {
  if (!el || !isVisible(el) || el.disabled || el.getAttribute('aria-disabled') === 'true') {
    return false;
  }
  const label = ((el.getAttribute('aria-label') || '') + ' ' + (el.innerText || '')).toLowerCase();
  if (label.includes('feedback') || label.includes('help') || label.includes('share')) {
    return false;
  }
  return true;
};
const selectors = [
  'button.send-button',
  'button[data-test-id="send-button"]',
  'button[aria-label="Send message" i]',
  'button[aria-label="Send" i]',
  'button[aria-label*="Send" i]',
  'mat-icon[data-mat-icon-name="send"]'
];
for (const sel of selectors) {
  for (let el of document.querySelectorAll(sel)) {
    if (el && el.tagName !== 'BUTTON') el = el.closest('button');
    if (isRealSendButton(el)) {
      el.click();
      return true;
    }
  }
}
return false;
"""

_RESPONSE_STATE_JS = """
const responseEls = Array.from(document.querySelectorAll(
  'model-response, .model-response-container, message-content, [data-message-author-role="model"]'
)).filter(el => el.offsetParent !== null);

// Prefer outer model-response containers if present so message-content isn't double counted
const outer = Array.from(document.querySelectorAll('model-response')).filter(el => el.offsetParent !== null);
const list = outer.length ? outer : responseEls;

const stopBtn = Array.from(document.querySelectorAll(
  'button[aria-label*="Stop" i], button[mattooltip*="Stop" i]'
)).find(b => b.offsetParent !== null);

const last = list.length ? list[list.length - 1] : null;
let rawText = '';
let codeBlocks = [];
if (last) {
  const clone = last.cloneNode(true);
  clone.querySelectorAll('button, .code-block-decoration, .header-formatted').forEach(n => n.remove());
  rawText = (clone.innerText || '').trim();
  codeBlocks = Array.from(last.querySelectorAll('code-block pre, pre code, code-block code')).map(
    n => (n.innerText || '').trim()
  ).filter(Boolean);
}
return {
  count: list.length,
  isGenerating: Boolean(stopBtn),
  rawText,
  codeBlocks
};
"""

_SELECT_MODEL_JS = """
const targetModel = (args.model || '').toLowerCase();
const targetThinking = (args.thinking || '').toLowerCase();
const isVisible = el => el && el.offsetParent !== null;

const switcherSelectors = [
  'bard-mode-switcher button',
  'button[data-test-id*="bard-mode" i]',
  'button[aria-label*="model" i]',
  'button[aria-label*="mode" i]',
  '.logo-pill-btn',
  'button.mdc-button'
];

let switcher = null;
for (const sel of switcherSelectors) {
  for (const el of document.querySelectorAll(sel)) {
    if (!isVisible(el)) continue;
    const txt = (el.innerText || el.getAttribute('aria-label') || '').toLowerCase();
    if (
      sel.includes('bard-mode') ||
      (targetModel && txt.includes(targetModel)) ||
      txt.includes('neon') ||
      txt.includes('hydrogen') ||
      txt.includes('gemini') ||
      txt.includes('pro') ||
      txt.includes('flash') ||
      txt.includes('thinking')
    ) {
      switcher = el;
      break;
    }
  }
  if (switcher) break;
}

if (!switcher) {
  return { status: 'not_found', current: '' };
}
const currentText = (switcher.innerText || '').trim();
if (targetModel && currentText.toLowerCase().includes(targetModel) && (!targetThinking || currentText.toLowerCase().includes(targetThinking))) {
  return { status: 'already_selected', current: currentText };
}
switcher.click();
return { status: 'opened', current: currentText };
"""

_PICK_MODEL_OPTION_JS = """
const targetModel = (args.model || '').toLowerCase();
const targetThinking = (args.thinking || '').toLowerCase();
const isVisible = el => el && el.offsetParent !== null;

const items = Array.from(document.querySelectorAll(
  '[role="menuitem"], [role="option"], [role="menuitemradio"], .mat-mdc-menu-item, button'
)).filter(isVisible);

let clickedModel = false;
if (targetModel) {
  const match = items.find(el => (el.innerText || '').toLowerCase().includes(targetModel));
  if (match) {
    match.click();
    clickedModel = true;
  }
}
let clickedThinking = false;
if (targetThinking) {
  const tMatch = items.find(el => {
    const t = (el.innerText || '').trim().toLowerCase();
    return t === targetThinking || (t.includes(targetThinking) && (t.includes('thinking') || t.includes('effort') || t.startsWith(targetThinking)));
  });
  if (tMatch) {
    tMatch.click();
    clickedThinking = true;
  }
}
return { clickedModel, clickedThinking };
"""

_OPEN_THINKING_PICKER_JS = """
const isVisible = el => el && el.offsetParent !== null;
const levels = ['minimal', 'low', 'medium', 'high'];
const btn = Array.from(document.querySelectorAll('button, [role="button"]')).find(el => {
  if (!isVisible(el)) return false;
  const label = (el.getAttribute('aria-label') || '').toLowerCase();
  const txt = (el.innerText || '').trim().toLowerCase();
  return label.includes('thinking') || label.includes('effort') || txt.includes('thinking') || levels.includes(txt);
});
if (!btn) return false;
btn.click();
return true;
"""

_OPEN_CHAT_MENU_JS = """
const isVisible = el => el && el.offsetParent !== null;

// 1. Try top-bar conversation actions menu if present
const topMenuSelectors = [
  'button[aria-label*="Conversation options" i]',
  'button[aria-label*="More options for" i]',
  'conversation-actions button',
  '[data-test-id="conversation-actions-menu-button"]'
];
for (const sel of topMenuSelectors) {
  const btn = document.querySelector(sel);
  if (isVisible(btn)) {
    btn.click();
    return { opened: true, source: 'top' };
  }
}

// 2. Find active conversation in sidebar (open sidebar first if needed)
const findActiveItem = () => {
  const path = window.location.pathname || '';
  const slug = path.split('/').filter(Boolean).pop() || '';
  if (slug && slug !== 'app') {
    const byHref = Array.from(document.querySelectorAll('a[href*="/app/"]')).find(
      a => (a.getAttribute('href') || '').includes(slug) && isVisible(a)
    );
    if (byHref) return byHref.closest('[data-test-id="conversation"], .conversation, li, div.conversation-items-container') || byHref;
  }
  const activeSelectors = [
    '[data-test-id="conversation"].selected',
    '.conversation.selected',
    'a[aria-current="page"]',
    '[aria-current="page"]'
  ];
  for (const sel of activeSelectors) {
    const el = document.querySelector(sel);
    if (isVisible(el)) {
      return el.closest('[data-test-id="conversation"], .conversation, li') || el;
    }
  }
  return null;
};

let activeItem = findActiveItem();
if (!activeItem) {
  const navToggle = document.querySelector(
    'button[aria-label*="Main menu" i], button[aria-label*="Expand" i], button[data-test-id="side-nav-menu-button"]'
  );
  if (isVisible(navToggle)) {
    navToggle.click();
    return { opened: false, sidebarToggled: true };
  }
  return { opened: false, reason: 'no_active_item' };
}

activeItem.dispatchEvent(new MouseEvent('mouseenter', { bubbles: true }));
activeItem.dispatchEvent(new MouseEvent('mouseover', { bubbles: true }));
const container = activeItem.parentElement || activeItem;
const menuBtn =
  activeItem.querySelector('button[data-test-id="actions-menu-button"], button[aria-label*="More" i], button[aria-label*="options" i]') ||
  container.querySelector('button[data-test-id="actions-menu-button"], button[aria-label*="More" i], button[aria-label*="options" i]');
if (menuBtn) {
  menuBtn.click();
  return { opened: true, source: 'sidebar' };
}
return { opened: false, reason: 'no_menu_button' };
"""

_CLICK_DELETE_MENU_ITEM_JS = """
const isVisible = el => el && el.offsetParent !== null;
const items = Array.from(document.querySelectorAll(
  '[role="menuitem"], .mat-mdc-menu-item, [role="menu"] button'
)).filter(isVisible);
const del = items.find(el => {
  const t = (el.innerText || el.getAttribute('aria-label') || '').trim().toLowerCase();
  return t === 'delete' || t.startsWith('delete ') || t.includes('delete chat');
});
if (!del) return false;
del.click();
return true;
"""

_CONFIRM_DELETE_DIALOG_JS = """
const isVisible = el => el && el.offsetParent !== null;
const dialog = document.querySelector('[role="dialog"], .mat-mdc-dialog-container, mat-dialog-container');
if (!dialog || !isVisible(dialog)) return false;
const buttons = Array.from(dialog.querySelectorAll('button')).filter(isVisible);
const confirmBtn = buttons.find(btn => {
  const t = (btn.innerText || btn.getAttribute('aria-label') || '').trim().toLowerCase();
  const testId = (btn.getAttribute('data-test-id') || '').toLowerCase();
  return t === 'delete' || testId.includes('confirm');
});
if (!confirmBtn) return false;
confirmBtn.click();
return true;
"""


_MUSE_SHARED_JS = _INPUT_SELECTORS_JS + """
const _isVis = el => {
  if (!el || !el.isConnected) return false;
  const style = window.getComputedStyle(el);
  if (style.display === 'none' || style.visibility === 'hidden' || style.opacity === '0') {
    return false;
  }
  const rect = el.getBoundingClientRect();
  return rect.width > 0 && rect.height > 0;
};
const _isInDomBox = el => {
  if (!el || !el.isConnected) return false;
  const style = window.getComputedStyle(el);
  if (style.display === 'none' || style.visibility === 'hidden') return false;
  const rect = el.getBoundingClientRect();
  return rect.width > 0 && rect.height > 0;
};
const _isEnabledBtn = el => {
  if (!el || !_isVis(el)) return false;
  if (el.disabled || el.getAttribute('aria-disabled') === 'true') return false;
  return true;
};
const _triggerReactClick = el => {
  if (!el) return;
  for (const type of ['pointerdown', 'mousedown', 'mouseup', 'click']) {
    el.dispatchEvent(new MouseEvent(type, { bubbles: true, cancelable: true, view: window }));
  }
};
const _findSideChatsHeading = () => {
  const candidates = Array.from(document.querySelectorAll('div, span, p, h1, h2, h3, h4, label, button')).filter(el => {
    if (!_isVis(el)) return false;
    const t = (el.innerText || '').trim().toLowerCase();
    return t === 'side chats';
  });
  // Prefer the deepest element whose own text is "Side chats"
  return candidates.find(el => !candidates.some(other => other !== el && el.contains(other))) || null;
};
const _findMuseComposerRoot = input => {
  if (!input) return null;
  const form = input.closest('form');
  if (form) return form;
  let cur = input.parentElement;
  for (let i = 0; i < 4 && cur && cur !== document.body; i++) {
    const txt = (cur.innerText || '');
    if (txt.includes('Check this chat against the attached SOP')) break;
    if (cur.querySelector('button')) return cur;
    cur = cur.parentElement;
  }
  return input.parentElement;
};
const _findMuseMainRoot = (input, composerRoot) => {
  const main = document.querySelector('main');
  if (main && _isVis(main)) return main;
  let cur = (composerRoot || input || document.body);
  while (cur && cur.parentElement && cur.parentElement !== document.body) {
    const p = cur.parentElement;
    const pTxt = (p.innerText || '');
    if (p.querySelector('nav, aside') || pTxt.includes('Side chats')) {
      return cur;
    }
    cur = p;
  }
  return document.body;
};
const _findMusePromptEl = (mainRoot, composerRoot, promptPrefix, promptTail) => {
  if (!promptPrefix) return null;
  const all = Array.from(mainRoot.querySelectorAll('div, p, span, article, section, pre')).filter(el => {
    if (!_isVis(el)) return false;
    if (el.closest('nav, aside, form, textarea, [contenteditable="true"]')) return false;
    if (composerRoot && (composerRoot.contains(el) || el.contains(composerRoot))) return false;
    const t = (el.innerText || '').trim();
    return t.includes(promptPrefix);
  });
  if (!all.length) return null;
  const withTail = promptTail ? all.filter(el => (el.innerText || '').includes(promptTail)) : [];
  const pool = withTail.length ? withTail : all;
  return pool.find(el => !pool.some(other => other !== el && el.contains(other))) || pool[pool.length - 1];
};
const _extractMuseResponseState = (promptPrefix, promptTail) => {
  const explicitSelectors = [
    '[data-message-author-role="assistant"]',
    '[data-message-author-role="model"]',
    '[data-testid*="assistant" i]',
    '[data-testid*="bot-message" i]',
    '[data-testid*="agent-message" i]',
    '[data-testid*="ai-message" i]',
    '[data-testid*="model-response" i]',
    'model-response'
  ];
  for (const sel of explicitSelectors) {
    const found = Array.from(document.querySelectorAll(sel)).filter(_isVis);
    if (found.length) {
      const last = found[found.length - 1];
      const clone = last.cloneNode(true);
      clone.querySelectorAll('button, [role="button"]').forEach(n => n.remove());
      const rawText = (clone.innerText || '').trim();
      const codeBlocks = Array.from(last.querySelectorAll('pre code, code-block pre, code-block code, pre')).map(
        n => (n.innerText || '').trim()
      ).filter(Boolean);
      return { count: found.length, rawText, codeBlocks };
    }
  }

  const input = _findVisibleInput();
  const composerRoot = _findMuseComposerRoot(input);
  const mainRoot = _findMuseMainRoot(input, composerRoot);
  const promptEl = _findMusePromptEl(mainRoot, composerRoot, promptPrefix, promptTail);

  if (promptEl) {
    // Walk up from promptEl until we find sibling turn blocks after the user turn
    let cur = promptEl;
    let responseEls = [];
    while (cur && cur.parentElement && cur.parentElement !== document.body) {
      const parent = cur.parentElement;
      if (composerRoot && parent.contains(composerRoot)) break;
      const children = Array.from(parent.children);
      const idx = children.indexOf(cur);
      const after = children.slice(idx + 1).filter(el => {
        if (!_isVis(el)) return false;
        if (composerRoot && (composerRoot.contains(el) || el.contains(composerRoot))) return false;
        if (el.tagName === 'BUTTON' || el.getAttribute('role') === 'button') return false;
        const clone = el.cloneNode(true);
        clone.querySelectorAll('button, [role="button"]').forEach(n => n.remove());
        const txt = (clone.innerText || '').trim();
        if (!txt) return false;
        const lower = txt.toLowerCase();
        if (['copy', 'edit', 'retry', 'regenerate', 'you'].includes(lower)) return false;
        if (/^\\d{1,2}:\\d{2}(\\s*[ap]m)?$/i.test(txt)) return false;
        return true;
      });
      if (after.length) {
        responseEls = after;
        break;
      }
      if (parent === mainRoot) break;
      cur = parent;
    }

    if (responseEls.length) {
      const texts = [];
      const codeBlocks = [];
      for (const node of responseEls) {
        const clone = node.cloneNode(true);
        clone.querySelectorAll('button, [role="button"]').forEach(n => n.remove());
        const t = (clone.innerText || '').trim();
        if (t) texts.push(t);
        node.querySelectorAll('pre code, code-block pre, code-block code, pre').forEach(cb => {
          const ct = (cb.innerText || '').trim();
          if (ct) codeBlocks.push(ct);
        });
      }
      const rawText = texts.join('\\n\\n').trim();
      if (rawText) {
        return { count: responseEls.length, rawText, codeBlocks };
      }
    }

    // Fallback: slice mainRoot text after the user prompt tail/prefix
    const mainClone = mainRoot.cloneNode(true);
    mainClone.querySelectorAll('nav, aside, form, textarea, [contenteditable="true"], button, [role="button"]').forEach(n => n.remove());
    const fullMainText = (mainClone.innerText || '').trim();
    const anchor = (promptTail && fullMainText.includes(promptTail)) ? promptTail : promptPrefix;
    const pos = anchor ? fullMainText.lastIndexOf(anchor) : -1;
    if (pos !== -1) {
      const afterText = fullMainText.slice(pos + anchor.length).trim();
      if (afterText) {
        const codeBlocks = Array.from(mainRoot.querySelectorAll('pre code, code-block pre, code-block code, pre'))
          .filter(cb => {
            if (!_isVis(cb)) return false;
            if (composerRoot && composerRoot.contains(cb)) return false;
            return Boolean(promptEl.compareDocumentPosition(cb) & Node.DOCUMENT_POSITION_FOLLOWING);
          })
          .map(cb => (cb.innerText || '').trim())
          .filter(Boolean);
        return { count: 1, rawText: afterText, codeBlocks };
      }
    }
    return { count: 0, rawText: '', codeBlocks: [] };
  }

  return { count: 0, rawText: '', codeBlocks: [] };
};
"""

_MUSE_NEEDS_SIGNIN_JS = _MUSE_SHARED_JS + """
const url = (window.location.href || '').toLowerCase();
if (
  url.includes('facebook.com') ||
  url.includes('auth.meta.com') ||
  url.includes('oauth') ||
  url.includes('checkpoint') ||
  url.includes('/login') ||
  url.includes('/signin')
) {
  return true;
}
if (_findVisibleInput()) return false;
const authBtn = Array.from(document.querySelectorAll('a, button, [role="button"]')).find(el => {
  if (!_isVis(el)) return false;
  const t = (el.innerText || el.getAttribute('aria-label') || '').trim().toLowerCase();
  return (
    t === 'log in' ||
    t === 'login' ||
    t === 'sign in' ||
    t.includes('continue with facebook') ||
    t.includes('continue with meta') ||
    t.includes('continue with instagram') ||
    t.includes('log in with') ||
    t.includes('sign in to')
  );
});
return Boolean(authBtn);
"""

_MUSE_IS_CLEAN_NEW_CHAT_JS = _MUSE_SHARED_JS + """
const dialog = document.querySelector('[role="dialog"]');
if (dialog && _isVis(dialog)) return false;
const path = (window.location.pathname || '').replace(/\\/+$/, '');
if (path && path !== '/thread/new') {
  return false;
}
return Boolean(_findVisibleInput());
"""

_MUSE_CLICK_NEW_CHAT_JS = _MUSE_SHARED_JS + """
// 1. Direct link to /thread/new
const threadNew = Array.from(document.querySelectorAll('a[href="/thread/new"], a[href*="/thread/new"]')).find(_isEnabledBtn);
if (threadNew) {
  threadNew.click();
  return '__CLICKED__';
}

// 2. Click the "+" button next to "Side chats" (never the big Main chat icon)
const heading = _findSideChatsHeading();
if (heading) {
  let row = heading.parentElement;
  for (let depth = 0; depth < 3 && row; depth++) {
    const btns = Array.from(row.querySelectorAll('button, a, [role="button"]')).filter(el => {
      if (!_isEnabledBtn(el)) return false;
      if (el === heading || el.contains(heading)) return false;
      const t = (el.innerText || '').trim();
      const label = (el.getAttribute('aria-label') || el.getAttribute('title') || '').toLowerCase();
      if (label.includes('main chat')) return false;
      return t === '+' || t === '' || label.includes('new') || label.includes('side chat') || label.includes('add');
    });
    if (btns.length) {
      btns[0].click();
      return '__CLICKED__';
    }
    row = row.parentElement;
  }
}

// 3. Explicit side-chat / thread new buttons (avoid Main chat a[href="/"])
const selectors = [
  'button[aria-label*="New side chat" i]',
  'button[aria-label*="Side chat" i]',
  'button[aria-label*="New thread" i]',
  'button[data-testid*="new-thread" i]',
  'button[data-testid*="side-chat" i]'
];
for (const sel of selectors) {
  const matches = Array.from(document.querySelectorAll(sel));
  const el = matches.find(_isEnabledBtn);
  if (el) {
    if (matches.length === 1) return sel;
    el.click();
    return '__CLICKED__';
  }
}
return null;
"""

_MUSE_FIND_SEND_SELECTOR_JS = _MUSE_SHARED_JS + """
const isRealSendButton = el => {
  if (!_isEnabledBtn(el)) return false;
  const label = (
    (el.getAttribute('aria-label') || '') + ' ' +
    (el.getAttribute('title') || '') + ' ' +
    (el.getAttribute('data-testid') || '') + ' ' +
    (el.innerText || '')
  ).toLowerCase();
  const skip = ['feedback', 'help', 'share', 'attach', 'upload', 'file', 'image', 'photo', 'mic', 'voice', 'audio', 'record', 'stop', 'cancel', 'menu', 'close', 'settings', 'new chat', 'new task', 'main chat', 'side chat'];
  if (skip.some(w => label.includes(w))) return false;
  return true;
};
const selectors = [
  'button[data-testid*="send" i]',
  'button[aria-label="Send message" i]',
  'button[aria-label="Send" i]',
  'button[aria-label*="Send" i]',
  'button[aria-label*="Submit" i]',
  'button[type="submit"]'
];
for (const sel of selectors) {
  const matches = Array.from(document.querySelectorAll(sel)).filter(isRealSendButton);
  if (matches.length === 1) return sel;
}
return null;
"""

_MUSE_CLICK_SEND_JS = _MUSE_SHARED_JS + """
const isRealSendButton = el => {
  if (!_isEnabledBtn(el)) return false;
  const label = (
    (el.getAttribute('aria-label') || '') + ' ' +
    (el.getAttribute('title') || '') + ' ' +
    (el.getAttribute('data-testid') || '') + ' ' +
    (el.innerText || '')
  ).toLowerCase();
  const skip = ['feedback', 'help', 'share', 'attach', 'upload', 'file', 'image', 'photo', 'mic', 'voice', 'audio', 'record', 'stop', 'cancel', 'menu', 'close', 'settings', 'new chat', 'new task', 'main chat', 'side chat'];
  if (skip.some(w => label.includes(w))) return false;
  return true;
};
const selectors = [
  'button[data-testid*="send" i]',
  'button[aria-label="Send message" i]',
  'button[aria-label="Send" i]',
  'button[aria-label*="Send" i]',
  'button[aria-label*="Submit" i]',
  'button[type="submit"]',
  '[role="button"][aria-label*="Send" i]'
];
for (const sel of selectors) {
  for (const el of document.querySelectorAll(sel)) {
    if (isRealSendButton(el)) {
      el.click();
      return true;
    }
  }
}
const input = _findVisibleInput();
if (input) {
  let container = input.closest('form') || input.parentElement;
  for (let depth = 0; depth < 4 && container; depth++) {
    const btns = Array.from(container.querySelectorAll('button, [role="button"]')).filter(isRealSendButton);
    if (btns.length) {
      btns[btns.length - 1].click();
      return true;
    }
    container = container.parentElement;
  }
}
return false;
"""

_SUBMIT_ENTER_JS = _INPUT_SELECTORS_JS + """
const el = _findVisibleInput();
if (!el) return false;
el.focus();
for (const type of ['keydown', 'keypress', 'keyup']) {
  el.dispatchEvent(new KeyboardEvent(type, {
    key: 'Enter',
    code: 'Enter',
    keyCode: 13,
    which: 13,
    bubbles: true,
    cancelable: true
  }));
}
return true;
"""

_MUSE_RESPONSE_STATE_JS = _MUSE_SHARED_JS + """
const _decodeB64 = b64 => {
  if (!b64) return '';
  const bytes = Uint8Array.from(atob(String(b64)), c => c.charCodeAt(0));
  return new TextDecoder('utf-8').decode(bytes);
};
const promptPrefix = args ? (_decodeB64(args.prefixB64) || String(args.promptPrefix || '')) : '';
const promptTail = args ? (_decodeB64(args.tailB64) || String(args.promptTail || '')) : '';
const extracted = _extractMuseResponseState(promptPrefix, promptTail);

const input = _findVisibleInput();
const composerRoot = _findMuseComposerRoot(input);
const mainRoot = _findMuseMainRoot(input, composerRoot);
const searchRoot = composerRoot || mainRoot || document;

const stopBtn = Array.from(searchRoot.querySelectorAll(
  'button[aria-label*="Stop" i], button[aria-label*="Cancel" i], button[data-testid*="stop" i], [role="button"][aria-label*="Stop" i]'
)).find(_isVis) || Array.from((mainRoot || document).querySelectorAll('button')).find(el => {
  if (!_isVis(el)) return false;
  const t = (el.innerText || '').trim().toLowerCase();
  return t === 'stop' || t === 'stop generating' || t === 'stop responding';
});

return {
  count: extracted.count,
  isGenerating: Boolean(stopBtn),
  rawText: extracted.rawText,
  codeBlocks: extracted.codeBlocks
};
"""

_MUSE_OPEN_CHAT_MENU_JS = _MUSE_SHARED_JS + """
const path = (window.location.pathname || '').replace(/\\/+$/, '');
const parts = path.split('/').filter(Boolean);
const slug = parts.length ? parts[parts.length - 1] : '';
if (!slug || slug === 'new') {
  return { opened: false, reason: 'not_in_saved_thread' };
}

// 1. Check main/top header area (never sidebar search "...") for thread options or delete button
const input = _findVisibleInput();
const mainRoot = _findMuseMainRoot(input, _findMuseComposerRoot(input));
if (mainRoot && mainRoot !== document.body) {
  const topBtn = Array.from(mainRoot.querySelectorAll('button, [role="button"]')).find(el => {
    if (!_isEnabledBtn(el)) return false;
    const rect = el.getBoundingClientRect();
    if (rect.top > 140) return false;
    const label = (
      (el.getAttribute('aria-label') || '') + ' ' +
      (el.getAttribute('title') || '') + ' ' +
      (el.getAttribute('data-testid') || '') + ' ' +
      (el.innerText || '')
    ).toLowerCase();
    return (
      label.includes('delete') ||
      label.includes('more') ||
      label.includes('options') ||
      label.includes('thread') ||
      label.trim() === '...' ||
      label.trim() === '⋯'
    );
  });
  if (topBtn) {
    const label = (topBtn.getAttribute('aria-label') || topBtn.innerText || '').toLowerCase();
    _triggerReactClick(topBtn);
    return { opened: true, source: 'top', directDelete: label.includes('delete') };
  }
}

// 2. Find the active side chat in the sidebar by URL slug, aria-current, or top item under "Side chats"
let activeItem = Array.from(document.querySelectorAll('a[href]')).find(a => {
  if (!_isVis(a)) return false;
  const href = a.getAttribute('href') || '';
  return href.includes('/thread/' + slug) || href.endsWith('/' + slug);
});
if (!activeItem) {
  activeItem = document.querySelector('a[aria-current="page"], [aria-current="page"], [aria-selected="true"]');
}
if (!activeItem) {
  const heading = _findSideChatsHeading();
  if (heading) {
    let sec = heading.parentElement;
    for (let depth = 0; depth < 3 && sec; depth++) {
      const items = Array.from(sec.querySelectorAll('a, li, [role="listitem"], [role="button"], button')).filter(el => {
        if (!_isVis(el)) return false;
        if (el === heading || el.contains(heading) || heading.contains(el)) return false;
        if (!(heading.compareDocumentPosition(el) & Node.DOCUMENT_POSITION_FOLLOWING)) return false;
        const t = (el.innerText || '').trim();
        return t.length > 2 && t !== '+';
      });
      if (items.length) {
        activeItem = items[0];
        break;
      }
      sec = sec.parentElement;
    }
  }
}
if (activeItem) {
  let row = activeItem;
  for (let depth = 0; depth < 3 && row; depth++) {
    for (const evt of ['pointerenter', 'pointerover', 'mouseenter', 'mouseover']) {
      row.dispatchEvent(new MouseEvent(evt, { bubbles: true }));
    }
    const btns = Array.from(row.querySelectorAll('button, [role="button"]')).filter(el => {
      if (!_isInDomBox(el)) return false;
      if (el.disabled || el.getAttribute('aria-disabled') === 'true') return false;
      if (el === activeItem) return false;
      const t = (el.innerText || '').trim();
      return t.length <= 4; // icon-only or "..." / "x" action button, not another thread title
    });
    if (btns.length) {
      const btn = btns.find(b => {
        const l = ((b.getAttribute('aria-label') || '') + ' ' + (b.innerText || '')).toLowerCase();
        return l.includes('delete') || l.includes('more') || l.includes('option') || l.includes('menu');
      }) || btns[btns.length - 1];
      const label = ((btn.getAttribute('aria-label') || '') + ' ' + (btn.innerText || '')).toLowerCase();
      _triggerReactClick(btn);
      return { opened: true, source: 'sidebar', directDelete: label.includes('delete') };
    }
    row = row.parentElement;
  }
}
return { opened: false, reason: 'no_menu_button' };
"""

_MUSE_CLICK_DELETE_MENU_ITEM_JS = _MUSE_SHARED_JS + """
const items = Array.from(document.querySelectorAll(
  '[role="menuitem"], [role="menu"] button, [data-radix-popper-content-wrapper] button, [data-radix-popper-content-wrapper] [role="menuitem"], button'
)).filter(_isVis);
const del = items.find(el => {
  const t = (el.innerText || el.getAttribute('aria-label') || '').trim().toLowerCase();
  return t === 'delete' || t.startsWith('delete ') || t.includes('delete chat') || t.includes('delete thread') || t.includes('delete task') || t === 'remove';
});
if (!del) return false;
_triggerReactClick(del);
return true;
"""

_MUSE_CONFIRM_DELETE_DIALOG_JS = _MUSE_SHARED_JS + """
const dialog = document.querySelector('[role="dialog"], [role="alertdialog"]');
if (!dialog || !_isVis(dialog)) return false;
const confirmBtn = Array.from(dialog.querySelectorAll('button')).find(btn => {
  if (!_isEnabledBtn(btn)) return false;
  const t = (btn.innerText || btn.getAttribute('aria-label') || '').trim().toLowerCase();
  return t === 'delete' || t === 'confirm' || t === 'remove' || t.includes('delete');
});
if (!confirmBtn) return false;
_triggerReactClick(confirmBtn);
return true;
"""


@dataclass(frozen=True)
class BackendConfig:
    """Backend-specific URL, defaults, and DOM automation scripts."""

    name: str
    display_name: str
    url: str
    default_profile: str
    default_model: str
    default_thinking: str
    supports_model_picker: bool
    allow_enter_submit: bool
    signin_prompt: str
    needs_signin_js: str
    is_clean_new_chat_js: str
    click_new_chat_js: str
    find_send_selector_js: str
    click_send_js: str
    response_state_js: str
    open_chat_menu_js: str
    click_delete_menu_item_js: str
    confirm_delete_dialog_js: str


def get_backend_config(
    backend: str,
    url_override: str | None = None,
) -> BackendConfig:
    normalized = backend.strip().casefold()
    if normalized == "gemini":
        return BackendConfig(
            name="gemini",
            display_name="Gemini",
            url=url_override or DEFAULT_GEMINI_URL,
            default_profile=DEFAULT_PROFILE,
            default_model=DEFAULT_MODEL_NAME,
            default_thinking=DEFAULT_THINKING_EFFORT,
            supports_model_picker=True,
            allow_enter_submit=False,
            signin_prompt=(
                "Please sign into your Google account in the opened Chrome window and open Gemini, "
                "then press Enter here..."
            ),
            needs_signin_js=_NEEDS_SIGNIN_JS,
            is_clean_new_chat_js=_IS_CLEAN_NEW_CHAT_JS,
            click_new_chat_js=_CLICK_NEW_CHAT_JS,
            find_send_selector_js=_FIND_SEND_SELECTOR_JS,
            click_send_js=_CLICK_SEND_JS,
            response_state_js=_RESPONSE_STATE_JS,
            open_chat_menu_js=_OPEN_CHAT_MENU_JS,
            click_delete_menu_item_js=_CLICK_DELETE_MENU_ITEM_JS,
            confirm_delete_dialog_js=_CONFIRM_DELETE_DIALOG_JS,
        )
    if normalized == "muse":
        return BackendConfig(
            name="muse",
            display_name="Muse",
            url=url_override or DEFAULT_MUSE_URL,
            default_profile=DEFAULT_MUSE_PROFILE,
            default_model="",
            default_thinking="",
            supports_model_picker=False,
            allow_enter_submit=True,
            signin_prompt=(
                "Please sign into Muse (muse.ai) in the opened Chrome window and ensure the chat input "
                "is visible, then press Enter here..."
            ),
            needs_signin_js=_MUSE_NEEDS_SIGNIN_JS,
            is_clean_new_chat_js=_MUSE_IS_CLEAN_NEW_CHAT_JS,
            click_new_chat_js=_MUSE_CLICK_NEW_CHAT_JS,
            find_send_selector_js=_MUSE_FIND_SEND_SELECTOR_JS,
            click_send_js=_MUSE_CLICK_SEND_JS,
            response_state_js=_MUSE_RESPONSE_STATE_JS,
            open_chat_menu_js=_MUSE_OPEN_CHAT_MENU_JS,
            click_delete_menu_item_js=_MUSE_CLICK_DELETE_MENU_ITEM_JS,
            confirm_delete_dialog_js=_MUSE_CONFIRM_DELETE_DIALOG_JS,
        )
    raise AutomationError(
        f"Unsupported backend '{backend}'. Choose from: {', '.join(SUPPORTED_BACKENDS)}."
    )


def load_cookies_file(path: Path) -> list[dict[str, Any]]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AutomationError(f"Unable to read cookies file {path}: {exc}") from exc
    if not isinstance(raw, list) or any(not isinstance(c, Mapping) for c in raw):
        raise AutomationError(f"Cookies file {path} must contain a JSON array of cookie objects.")
    cleaned: list[dict[str, Any]] = []
    for cookie in raw:
        item: dict[str, Any] = {
            "name": str(cookie.get("name", "")),
            "value": str(cookie.get("value", "")),
        }
        if not item["name"]:
            continue
        for key in ("domain", "path", "secure", "httpOnly", "sameSite", "url"):
            if key in cookie and cookie[key] is not None:
                item[key] = cookie[key]
        if "expirationDate" in cookie and isinstance(cookie["expirationDate"], (int, float)):
            item["expires"] = int(cookie["expirationDate"])
        elif "expires" in cookie and isinstance(cookie["expires"], (int, float)):
            item["expires"] = int(cookie["expires"])
        cleaned.append(item)
    return cleaned


def human_click_selector(driver: Any, selector: str | None) -> bool:
    if not selector:
        return False
    el = driver.select(selector, wait=2)
    if el is None:
        return False
    el.click()
    return True


def ensure_backend_ready(
    driver: Any,
    backend_config: BackendConfig,
    model_name: str,
    thinking_effort: str,
    confirm_model: bool,
    is_first_chat: bool,
    already_on_new_chat: bool = False,
    cookies: Sequence[Mapping[str, Any]] = (),
) -> None:
    if is_first_chat:
        if cookies:
            driver.google_get(backend_config.url)
            driver.add_cookies([dict(c) for c in cookies])
            driver.get_via_this_page(backend_config.url)
        else:
            driver.google_get(backend_config.url)
    else:
        settled_clean = False
        if already_on_new_chat:
            for _ in range(8):
                if driver.run_js(backend_config.is_clean_new_chat_js):
                    settled_clean = True
                    break
                time.sleep(0.5)
        if not settled_clean:
            new_chat_sel = driver.run_js(backend_config.click_new_chat_js)
            if new_chat_sel == "__CLICKED__":
                pass
            elif not human_click_selector(driver, new_chat_sel):
                driver.get_via_this_page(backend_config.url)
            for _ in range(12):
                if driver.run_js(backend_config.is_clean_new_chat_js):
                    break
                time.sleep(0.5)

    driver.short_random_sleep()
    for _ in range(16):
        if driver.run_js(backend_config.needs_signin_js):
            break
        if driver.run_js(_FIND_INPUT_JS):
            break
        time.sleep(0.5)

    if driver.run_js(backend_config.needs_signin_js) or not driver.run_js(_FIND_INPUT_JS):
        driver.prompt(backend_config.signin_prompt)
        for _ in range(20):
            if not driver.run_js(backend_config.needs_signin_js) and driver.run_js(_FIND_INPUT_JS):
                break
            time.sleep(0.5)
        if not driver.run_js(_FIND_INPUT_JS):
            raise AutomationError(
                f"{backend_config.display_name} prompt input did not become ready."
            )

    if is_first_chat and not driver.run_js(backend_config.is_clean_new_chat_js):
        new_chat_sel = driver.run_js(backend_config.click_new_chat_js)
        if new_chat_sel == "__CLICKED__":
            pass
        elif not human_click_selector(driver, new_chat_sel):
            driver.get_via_this_page(backend_config.url)
        for _ in range(12):
            if driver.run_js(backend_config.is_clean_new_chat_js):
                break
            time.sleep(0.5)

    if backend_config.supports_model_picker and model_name and is_first_chat:
        res = driver.run_js(
            _SELECT_MODEL_JS,
            {"model": model_name, "thinking": thinking_effort},
        )
        status = (res or {}).get("status")
        model_ok = status == "already_selected"
        thinking_ok = not thinking_effort or status == "already_selected"
        if status == "opened":
            time.sleep(random.uniform(0.5, 1.0))
            pick = driver.run_js(
                _PICK_MODEL_OPTION_JS,
                {"model": model_name, "thinking": thinking_effort},
            )
            model_ok = bool((pick or {}).get("clickedModel"))
            thinking_ok = not thinking_effort or bool((pick or {}).get("clickedThinking"))
            time.sleep(random.uniform(0.4, 0.8))
            if thinking_effort and not thinking_ok:
                if driver.run_js(_OPEN_THINKING_PICKER_JS):
                    time.sleep(random.uniform(0.4, 0.7))
                retry_pick = driver.run_js(
                    _PICK_MODEL_OPTION_JS,
                    {"model": "", "thinking": thinking_effort},
                )
                thinking_ok = bool((retry_pick or {}).get("clickedThinking"))
        if (not model_ok or not thinking_ok) and confirm_model:
            driver.prompt(
                f"Verify/select model '{model_name}'"
                + (f" ({thinking_effort} thinking)" if thinking_effort else "")
                + " in Chrome, then press Enter..."
            )


def ensure_gemini_ready(
    driver: Any,
    gemini_url: str,
    model_name: str,
    thinking_effort: str,
    confirm_model: bool,
    is_first_chat: bool,
    already_on_new_chat: bool = False,
    cookies: Sequence[Mapping[str, Any]] = (),
) -> None:
    ensure_backend_ready(
        driver=driver,
        backend_config=get_backend_config("gemini", url_override=gemini_url),
        model_name=model_name,
        thinking_effort=thinking_effort,
        confirm_model=confirm_model,
        is_first_chat=is_first_chat,
        already_on_new_chat=already_on_new_chat,
        cookies=cookies,
    )


def submit_and_wait_response(
    driver: Any,
    prompt_text: str,
    timeout_seconds: int,
    backend_config: BackendConfig | None = None,
) -> tuple[str, list[str]]:
    cfg = backend_config or get_backend_config("gemini")
    prompt_prefix = prompt_text[:80].strip()
    non_empty_lines = [ln.strip() for ln in prompt_text.splitlines() if ln.strip()]
    prompt_tail = non_empty_lines[-1][-80:].strip() if non_empty_lines else ""
    state_args: dict[str, str] | None = None
    if cfg.name == "muse":
        state_args = {
            "prefixB64": base64.b64encode(prompt_prefix.encode("utf-8")).decode("ascii"),
            "tailB64": base64.b64encode(prompt_tail.encode("utf-8")).decode("ascii"),
        }

    def read_response_state() -> dict[str, Any]:
        if state_args is None:
            return driver.run_js(cfg.response_state_js) or {}
        return driver.run_js(cfg.response_state_js, state_args) or {}

    before = read_response_state() or {"count": 0}
    initial_count = int(before.get("count", 0))

    prompt_b64 = base64.b64encode(prompt_text.encode("utf-8")).decode("ascii")
    inject_res = driver.run_js(_SET_PROMPT_JS, {"b64": prompt_b64})
    if not (inject_res or {}).get("ok"):
        raise AutomationError(f"Failed to set prompt in {cfg.display_name}: {inject_res}")

    time.sleep(random.uniform(1.0, 2.2))
    # Re-verify prompt wasn't cleared by a delayed route transition after chat deletion
    if not driver.run_js(_HAS_INPUT_TEXT_JS):
        before = read_response_state() or {"count": 0}
        initial_count = int(before.get("count", 0))
        inject_res = driver.run_js(_SET_PROMPT_JS, {"b64": prompt_b64})
        if not (inject_res or {}).get("ok"):
            raise AutomationError(f"Failed to re-set prompt in {cfg.display_name}: {inject_res}")
        time.sleep(0.8)

    send_sel = driver.run_js(cfg.find_send_selector_js)
    clicked = human_click_selector(driver, send_sel) or bool(driver.run_js(cfg.click_send_js))
    if not clicked and cfg.allow_enter_submit:
        clicked = bool(driver.run_js(_SUBMIT_ENTER_JS))
    if not clicked:
        raise AutomationError(f"Could not find or click {cfg.display_name} Send button.")

    # Confirm the click actually submitted the prompt instead of hanging silently until timeout
    submitted = False
    for attempt in range(8):
        time.sleep(0.5)
        state = read_response_state()
        if (
            not driver.run_js(_HAS_INPUT_TEXT_JS)
            or bool(state.get("isGenerating", False))
            or int(state.get("count", 0)) > initial_count
        ):
            submitted = True
            break
        if attempt == 3:
            if not driver.run_js(cfg.click_send_js) and cfg.allow_enter_submit:
                driver.run_js(_SUBMIT_ENTER_JS)
    if not submitted:
        raise AutomationError(f"{cfg.display_name} Send action did not submit the prompt.")
    print(f"  Prompt submitted; waiting for {cfg.display_name} response...")

    deadline = time.monotonic() + timeout_seconds
    stable_ticks = 0
    last_text = ""
    last_blocks: list[str] = []
    last_state: dict[str, Any] = {}

    while time.monotonic() < deadline:
        time.sleep(1.0)
        state = read_response_state()
        last_state = state
        count = int(state.get("count", 0))
        is_generating = bool(state.get("isGenerating", False))
        raw_text = str(state.get("rawText", "")).strip()
        code_blocks = list(state.get("codeBlocks") or [])

        if count <= initial_count or not raw_text:
            stable_ticks = 0
            continue
        if prompt_prefix and (
            raw_text.startswith(prompt_prefix)
            or (prompt_prefix in raw_text and "User Scenario:" in raw_text)
        ):
            stable_ticks = 0
            continue

        if is_generating:
            stable_ticks = 0
            last_text = raw_text
            last_blocks = code_blocks
            continue

        if raw_text == last_text:
            stable_ticks += 1
        else:
            stable_ticks = 0
            last_text = raw_text
            last_blocks = code_blocks

        needed_ticks = (
            2
            if len(raw_text) >= 25 or "no major sop violations" in raw_text.casefold()
            else 4
        )
        if stable_ticks >= needed_ticks:
            return last_text, last_blocks

    raise AutomationError(
        f"Timed out after {timeout_seconds}s waiting for {cfg.display_name} response "
        f"(initial_count={initial_count}, count={last_state.get('count')}, "
        f"isGenerating={last_state.get('isGenerating')}, textLen={len(str(last_state.get('rawText', '')))})."
    )


def delete_current_chat(driver: Any, backend_config: BackendConfig | None = None) -> bool:
    """Best-effort delete of the active conversation from the sidebar or top bar."""
    cfg = backend_config or get_backend_config("gemini")
    opened = driver.run_js(cfg.open_chat_menu_js) or {}
    if opened.get("sidebarToggled"):
        time.sleep(0.5)
        opened = driver.run_js(cfg.open_chat_menu_js) or {}
    if not opened.get("opened"):
        return False

    if not opened.get("directDelete"):
        time.sleep(0.4)
        if not driver.run_js(cfg.click_delete_menu_item_js):
            return False

    confirmed = False
    for _ in range(8):
        time.sleep(0.3)
        if driver.run_js(cfg.confirm_delete_dialog_js):
            confirmed = True
            break
        if driver.run_js(cfg.is_clean_new_chat_js):
            return True
    if not confirmed:
        return False

    # Wait for the app to finish deleting and settle onto a clean new-chat view
    for _ in range(16):
        time.sleep(0.5)
        if driver.run_js(cfg.is_clean_new_chat_js):
            return True
    return False


def delete_current_gemini_chat(driver: Any) -> bool:
    return delete_current_chat(driver, get_backend_config("gemini"))


def resolve_browser_options(
    profile: str, use_chrome_profile: str | None
) -> tuple[str, list[str] | None]:
    if not use_chrome_profile:
        return profile, None
    local_app_data = os.environ.get("LOCALAPPDATA")
    if not local_app_data:
        raise AutomationError("LOCALAPPDATA is not set; cannot locate Chrome User Data.")
    chrome_user_data = Path(local_app_data) / "Google" / "Chrome" / "User Data"
    if not chrome_user_data.exists():
        raise AutomationError(f"Chrome User Data directory not found: {chrome_user_data}")
    print(
        f"Using system Chrome profile '{use_chrome_profile}' at {chrome_user_data}. "
        "(Close existing Chrome windows first if Chrome fails to attach.)"
    )
    return str(chrome_user_data), [f"--profile-directory={use_chrome_profile}"]


def resolve_runtime_settings(
    args: argparse.Namespace,
) -> tuple[BackendConfig, str, str, str]:
    raw_backend = getattr(args, "backend", None)
    raw_model = getattr(args, "model", None)
    if raw_backend is None:
        if isinstance(raw_model, str) and raw_model.strip().casefold() == "muse":
            backend_name = "muse"
            raw_model = ""
        else:
            backend_name = DEFAULT_BACKEND
    else:
        backend_name = str(raw_backend).strip().casefold()

    url_override: str | None = getattr(args, "url", None)
    if not url_override:
        if backend_name == "muse":
            url_override = getattr(args, "muse_url", None)
        elif backend_name == "gemini":
            url_override = getattr(args, "gemini_url", None)

    backend_config = get_backend_config(backend_name, url_override=url_override)
    profile = getattr(args, "profile", None) or backend_config.default_profile
    model_name = (
        raw_model if raw_model is not None else backend_config.default_model
    )
    raw_thinking = getattr(args, "thinking", None)
    thinking_effort = (
        raw_thinking if raw_thinking is not None else backend_config.default_thinking
    )
    return backend_config, profile, model_name, thinking_effort


def run_single_chat_review(
    driver: Any,
    chat: Mapping[str, Any],
    backend_config: BackendConfig,
    model_name: str,
    thinking_effort: str,
    timeout_seconds: int,
    confirm_model: bool,
    is_first_chat: bool,
    already_on_new_chat: bool = False,
    cookies: Sequence[Mapping[str, Any]] = (),
) -> ParsedResponse:
    prompt_text = build_evaluation_prompt(chat)
    ensure_backend_ready(
        driver=driver,
        backend_config=backend_config,
        model_name=model_name,
        thinking_effort=thinking_effort,
        confirm_model=confirm_model,
        is_first_chat=is_first_chat,
        already_on_new_chat=already_on_new_chat,
        cookies=cookies,
    )
    raw_text, code_blocks = submit_and_wait_response(
        driver,
        prompt_text,
        timeout_seconds,
        backend_config=backend_config,
    )
    return parse_model_response(
        raw_text,
        code_blocks,
        model_label=backend_config.display_name,
    )


def run_batch(args: argparse.Namespace) -> int:
    try:
        from botasaurus.browser import Driver, browser
    except ImportError as exc:
        print(
            "Error: botasaurus is not installed. Run: pip install botasaurus",
            file=sys.stderr,
        )
        return 2

    backend_config, profile, model_name, thinking_effort = resolve_runtime_settings(args)

    client = ReviewServerClient(args.server_url)
    if args.add_count is not None:
        if args.add_count < 1:
            raise AutomationError("--add-count must be a positive integer.")
        if args.dry_run:
            print("Dry-run enabled: skipping /api/add-chats.")
        else:
            add_res = client.add_chats(args.reviewer, args.add_count)
            added = int(add_res.get("added", 0))
            print(f"Added {added} new chat(s) to '{args.reviewer}'.")
            if add_res.get("warning"):
                print(f"Warning: {add_res['warning']}", file=sys.stderr)

    chats = client.get_chats(args.reviewer)
    target_statuses = {"pending"}
    if args.include_error:
        target_statuses.add("error")

    def build_queue(all_chats: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        selected = [c for c in all_chats if c.get("status") in target_statuses]
        if args.chat_id:
            selected = [c for c in selected if c.get("chat_id") == args.chat_id]
        if args.limit is not None:
            selected = selected[: args.limit]
        return selected

    queue = build_queue(chats)
    if (
        not queue
        and args.add_count is None
        and not args.chat_id
        and not args.dry_run
    ):
        auto_add = (
            args.limit
            if args.limit is not None and args.limit > 0
            else DEFAULT_AUTO_ADD_COUNT
        )
        print(
            f"No pending chats found for '{args.reviewer}'. "
            f"Auto-adding {auto_add} chat(s)..."
        )
        add_res = client.add_chats(args.reviewer, auto_add)
        added = int(add_res.get("added", 0))
        print(f"Added {added} new chat(s) to '{args.reviewer}'.")
        if add_res.get("warning"):
            print(f"Warning: {add_res['warning']}", file=sys.stderr)
        chats = client.get_chats(args.reviewer)
        queue = build_queue(chats)

    if not queue:
        print(f"No matching pending chats found for reviewer '{args.reviewer}'.")
        return 0

    print(
        f"Processing {len(queue)} chat(s) for '{args.reviewer}' "
        f"(backend='{backend_config.name}', url='{backend_config.url}', "
        f"model='{model_name}', thinking='{thinking_effort}', dry_run={args.dry_run})."
    )

    browser_profile, browser_args = resolve_browser_options(profile, args.use_chrome_profile)

    imported_cookies: list[dict[str, Any]] = (
        load_cookies_file(args.cookies_file) if args.cookies_file else []
    )

    @browser(
        profile=browser_profile,
        add_arguments=browser_args,
        headless=False,
        remove_default_browser_check_argument=True,
        close_on_crash=False,
        output=None,
        create_error_logs=False,
    )
    def process_chats(driver: Driver, batch: dict[str, Any]) -> dict[str, int]:
        chat_items: list[dict[str, Any]] = batch["items"]
        driver.enable_human_mode()
        stats = {"no_error": 0, "edited": 0, "ambiguous": 0, "failed": 0}
        just_deleted = False
        for idx, chat in enumerate(chat_items, start=1):
            chat_id = str(chat["chat_id"])
            sop_name = str(chat.get("sop_name", chat.get("sop_id", "")))
            print(f"\n[{idx}/{len(chat_items)}] Reviewing {sop_name} (ID {chat_id})...")

            try:
                parsed = run_single_chat_review(
                    driver=driver,
                    chat=chat,
                    backend_config=backend_config,
                    model_name=model_name,
                    thinking_effort=thinking_effort,
                    timeout_seconds=args.timeout,
                    confirm_model=(idx == 1 and not args.no_model_prompt),
                    is_first_chat=(idx == 1),
                    already_on_new_chat=just_deleted,
                    cookies=imported_cookies if idx == 1 else (),
                )
                just_deleted = False
            except Exception as exc:  # noqa: BLE001
                just_deleted = False
                stats["failed"] += 1
                print(f"  ERROR: {exc}", file=sys.stderr)
                continue

            if parsed.outcome == "no_error":
                stats["no_error"] += 1
                print("  Result: No major SOP violations -> marking no_error.")
                if not args.dry_run:
                    client.save_review(args.reviewer, chat_id, "no_error")
            elif parsed.outcome == "edited" and parsed.messages is not None:
                stats["edited"] += 1
                print(
                    f"  Result: Violations fixed ({len(parsed.messages)} turns) -> "
                    f"updating chat & marking no_error + edited."
                )
                print(f"  Edit reason: {parsed.summary}")
                if not args.dry_run:
                    client.update_chat(args.reviewer, chat_id, parsed.messages)
                    client.save_review(
                        args.reviewer,
                        chat_id,
                        "no_error",
                        reason=parsed.summary,
                        edited=True,
                    )
            else:
                stats["ambiguous"] += 1
                print(
                    "  Result: Ambiguous response (neither clear 'no violations' nor valid JSON). "
                    "Leaving chat pending."
                )

            if (
                not args.keep_chats
                and parsed.outcome in {"no_error", "edited"}
            ):
                if delete_current_chat(driver, backend_config):
                    just_deleted = True
                    print(f"  Deleted {backend_config.display_name} chat from history.")
                else:
                    print(
                        f"  Warning: could not auto-delete {backend_config.display_name} chat from sidebar.",
                        file=sys.stderr,
                    )
            if idx < len(chat_items):
                driver.short_random_sleep()

        return stats

    summary_stats = process_chats({"items": queue})
    print(f"\nDone: {summary_stats}")
    return 0


def add_common_browser_args(parser: argparse.ArgumentParser) -> None:
    """Register shared backend and browser CLI options."""
    parser.add_argument(
        "--backend",
        choices=SUPPORTED_BACKENDS,
        default=None,
        help="Web AI backend to automate: 'gemini' (default) or 'muse' (muse.ai)",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="Override target web URL for the selected backend",
    )
    parser.add_argument(
        "--gemini-url",
        default=None,
        help=f"Gemini URL override (default: {DEFAULT_GEMINI_URL})",
    )
    parser.add_argument(
        "--muse-url",
        default=None,
        help=f"Muse URL override (default: {DEFAULT_MUSE_URL})",
    )
    parser.add_argument(
        "--profile",
        default=None,
        help=f"Persistent Botasaurus profile name (default: '{DEFAULT_PROFILE}' for gemini, '{DEFAULT_MUSE_PROFILE}' for muse)",
    )
    parser.add_argument(
        "--use-chrome-profile",
        nargs="?",
        const="Default",
        default=None,
        help="Use your real Chrome User Data profile (e.g. Default or 'Profile 1'; close Chrome first)",
    )
    parser.add_argument(
        "--cookies-file",
        type=Path,
        default=None,
        help="Optional JSON cookies file to import into the persistent profile",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Model name to select (Gemini default: Neon; pass 'muse' or use --backend muse for Muse)",
    )
    parser.add_argument(
        "--thinking",
        default=None,
        help="Thinking effort level to select (Gemini default: Low; '' to leave unchanged)",
    )
    parser.add_argument("--timeout", type=int, default=180, help="Seconds to wait per response")
    parser.add_argument("--no-model-prompt", action="store_true", help="Do not pause if model picker isn't matched")
    parser.add_argument(
        "--keep-chats",
        "--keep-gemini-chats",
        dest="keep_chats",
        action="store_true",
        help="Keep web conversations in history instead of deleting them after saving",
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reviewer", required=True, help="Reviewer name (e.g. bahaa)")
    parser.add_argument("--server-url", default=DEFAULT_SERVER_URL)
    add_common_browser_args(parser)
    parser.add_argument(
        "--add-count",
        type=int,
        default=None,
        help="Add N new chats from the reviewer's SOP pool before reviewing",
    )
    parser.add_argument("--limit", type=int, default=None, help="Max chats to process")
    parser.add_argument("--chat-id", default=None, help="Process only one chat ID")
    parser.add_argument("--include-error", action="store_true", help="Also process chats marked error")
    parser.add_argument("--dry-run", action="store_true", help="Run AI review & log without updating server")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        return run_batch(args)
    except AutomationError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
