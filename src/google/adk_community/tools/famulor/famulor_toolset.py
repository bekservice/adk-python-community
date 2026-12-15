# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Famulor AI voice agent tools for Google ADK.

`Famulor <https://www.famulor.io>`_ runs AI agents that answer and place
phone calls. This toolset uses the public Famulor REST API v1
(``https://app.famulor.io/api/v1``) so ADK agents can list voice assistants,
phone numbers, calls and campaigns, read a call's result and transcript, start
an outbound call with an existing assistant, and add a lead to a campaign.

Environment Variables:
    FAMULOR_API_KEY: Workspace API key (starts with ``fam_``). Required unless
        ``api_key`` is passed.
    FAMULOR_BASE_URL: API root of a white-label Famulor domain, for example
        ``https://voice.example.com/api/v1``. Optional.
"""

from __future__ import annotations

import os
import re
from typing import Any
from typing import Literal
from typing import Optional
from typing import Union
from uuid import UUID

from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.base_toolset import BaseToolset
from google.adk.tools.base_toolset import ToolPredicate
from google.adk.tools.function_tool import FunctionTool
import httpx

DEFAULT_BASE_URL = "https://app.famulor.io/api/v1"
DEFAULT_TIMEOUT = 30.0
MAX_PAGE_SIZE = 200
MAX_VARIABLE_LENGTH = 2000

_E164 = re.compile(r"^\+[1-9]\d{7,14}$")
_VARIABLE_NAME = re.compile(r"^[a-z][a-z0-9_]{0,63}$")

_ASSISTANT_FIELDS = ("id", "name", "is_active", "mode", "tags")
_PHONE_NUMBER_FIELDS = (
    "id",
    "number",
    "label",
    "assistant_id",
    "status",
    "country_iso",
    "direction_inbound",
    "direction_outbound",
)
_CALL_FIELDS = (
    "id",
    "assistant_id",
    "campaign_id",
    "direction",
    "status",
    "from_number",
    "to_number",
    "started_at",
    "ended_at",
    "duration_sec",
    "summary",
    "sentiment",
    "success",
    "created_at",
)
_CAMPAIGN_FIELDS = (
    "id",
    "name",
    "status",
    "channel",
    "assistant_id",
    "scheduled_start_at",
    "timezone",
)
_LEAD_FIELDS = ("id", "campaign_id", "phone", "name", "email", "status")

# Tools that reach real people or spend workspace credit.
ACTION_TOOL_NAMES = (
    "famulor_make_outbound_call",
    "famulor_add_lead_to_campaign",
)


class FamulorAPIError(Exception):
  """A non-2xx answer from the Famulor API, with its stable error code."""

  def __init__(self, status: int, code: str, message: str):
    self.status = status
    self.code = code
    label = f"{status} ({code})" if code else str(status)
    super().__init__(f"Famulor API error {label}: {message}")


def _pick(item: dict[str, Any], fields: tuple[str, ...]) -> dict[str, Any]:
  return {key: item.get(key) for key in fields if key in item}


def _require_uuid(value: Optional[str], label: str) -> str:
  text = (value or "").strip()
  if not text:
    raise ValueError(f"{label} is required.")
  try:
    UUID(text)
  except ValueError as exc:
    raise ValueError(f"{label} must be a UUID, got {text!r}.") from exc
  return text


def _optional_uuid(value: Optional[str], label: str) -> Optional[str]:
  text = (value or "").strip()
  return _require_uuid(text, label) if text else None


def _require_e164(value: str) -> str:
  text = (value or "").strip().replace(" ", "")
  if not _E164.fullmatch(text):
    raise ValueError(
        "Phone number must be in E.164 format, for example +4930123456."
    )
  return text


def _page(limit: int, offset: int) -> tuple[int, int]:
  return max(1, min(int(limit), MAX_PAGE_SIZE)), max(0, int(offset))


def _normalize_variables(
    variables: Optional[dict[str, Any]],
) -> dict[str, Union[str, int, float, bool]]:
  """Keeps flat string, number and boolean values, as the API requires."""
  cleaned: dict[str, Union[str, int, float, bool]] = {}
  for key, value in (variables or {}).items():
    if not isinstance(key, str) or not _VARIABLE_NAME.fullmatch(key):
      raise ValueError(
          f"Variable name {key!r} must be lowercase snake_case (letters,"
          " digits, underscores; starting with a letter)."
      )
    if isinstance(value, (bool, int, float)):
      cleaned[key] = value
    elif isinstance(value, str):
      if len(value) > MAX_VARIABLE_LENGTH:
        raise ValueError(
            f"Variable {key!r} is longer than {MAX_VARIABLE_LENGTH} characters."
        )
      cleaned[key] = value
    else:
      raise ValueError(f"Variable {key!r} must be a string, number or boolean.")
  return cleaned


def _page_total(payload: dict[str, Any], fallback: int) -> int:
  meta = payload.get("meta")
  if isinstance(meta, dict):
    pagination = meta.get("pagination")
    if isinstance(pagination, dict) and isinstance(
        pagination.get("total"), int
    ):
      return pagination["total"]
    if isinstance(meta.get("total"), int):
      return meta["total"]
  return fallback


def _content_text(content: Any) -> str:
  if isinstance(content, str):
    return content.strip()
  if isinstance(content, list):
    parts = [_content_text(part) for part in content]
    return " ".join(part for part in parts if part).strip()
  if isinstance(content, dict):
    for key in ("text", "transcript", "content"):
      value = content.get(key)
      if isinstance(value, str) and value.strip():
        return value.strip()
  return ""


def _transcript_text(call: dict[str, Any]) -> str:
  """Flattens a call transcript into ``speaker: text`` lines."""
  structured = call.get("structured_transcript")
  if isinstance(structured, str) and structured.strip():
    return structured.strip()
  transcript = call.get("transcript")
  items = (
      transcript.get("items") if isinstance(transcript, dict) else transcript
  )
  if isinstance(items, str):
    return items.strip()
  if not isinstance(items, list):
    return ""
  lines = []
  for item in items:
    if not isinstance(item, dict):
      continue
    text = _content_text(item.get("content", item.get("text")))
    if text:
      role = item.get("role") or item.get("speaker") or "message"
      lines.append(f"{role}: {text}")
  return "\n".join(lines)


def _error(exc: Exception) -> dict[str, Any]:
  result: dict[str, Any] = {"status": "error", "error_message": str(exc)}
  if isinstance(exc, FamulorAPIError) and exc.code:
    result["error_code"] = exc.code
  return result


class FamulorToolset(BaseToolset):
  """Tools for Famulor AI voice agents, built on the Famulor REST API v1.

  Read tools: ``famulor_list_assistants``, ``famulor_list_phone_numbers``,
  ``famulor_list_calls``, ``famulor_get_call`` and ``famulor_list_campaigns``.

  Action tools: ``famulor_make_outbound_call`` dials a real phone number and
  uses workspace credit; ``famulor_add_lead_to_campaign`` can lead to a real
  call when the campaign is running. Both ask for user confirmation by default
  (ADK tool confirmation). Pass ``require_confirmation=False`` to turn that
  off, or ``read_only=True`` to leave them out.

  Example:

      from google.adk.agents import Agent
      from google.adk_community.tools.famulor import FamulorToolset

      agent = Agent(
          name="call_desk",
          model="gemini-2.5-flash",
          instruction="Help the user review and place Famulor calls.",
          tools=[FamulorToolset()],
      )
  """

  def __init__(
      self,
      *,
      api_key: Optional[str] = None,
      base_url: Optional[str] = None,
      timeout: float = DEFAULT_TIMEOUT,
      read_only: bool = False,
      require_confirmation: bool = True,
      tool_filter: Optional[Union[ToolPredicate, list[str]]] = None,
      tool_name_prefix: Optional[str] = None,
  ):
    """Initializes the toolset.

    Args:
      api_key: Famulor workspace API key (``fam_...``). Defaults to the
        ``FAMULOR_API_KEY`` environment variable. The key selects the
        workspace; no other header is needed.
      base_url: API root, only for a white-label Famulor domain, for example
        ``https://voice.example.com/api/v1``. Defaults to ``FAMULOR_BASE_URL``
        or the hosted platform.
      timeout: Request timeout in seconds.
      read_only: Leave out the two action tools.
      require_confirmation: Ask the user before each action tool runs.
      tool_filter: Optional list of tool names or predicate to select tools.
      tool_name_prefix: Optional prefix added to every tool name.
    """
    super().__init__(tool_filter=tool_filter, tool_name_prefix=tool_name_prefix)
    key = (api_key or os.environ.get("FAMULOR_API_KEY") or "").strip()
    if not key:
      raise ValueError(
          "A Famulor API key is required. Pass api_key or set FAMULOR_API_KEY."
      )
    root = (
        base_url or os.environ.get("FAMULOR_BASE_URL") or DEFAULT_BASE_URL
    ).rstrip("/")
    if not root.startswith("https://"):
      raise ValueError("Famulor base_url must use https://.")
    if "app.famulor.de" in root or "/api/user" in root:
      raise ValueError(
          "This base_url belongs to the legacy Famulor API. Use"
          f" {DEFAULT_BASE_URL} or your white-label domain with /api/v1."
      )
    self.base_url = root
    self._read_only = read_only
    self._require_confirmation = require_confirmation
    self._client = httpx.AsyncClient(
        base_url=root,
        headers={
            "Authorization": f"Bearer {key}",
            "Accept": "application/json",
        },
        timeout=timeout,
        # Keep the bearer token on the configured host.
        follow_redirects=False,
    )

  async def get_tools(
      self, readonly_context: Optional[ReadonlyContext] = None
  ) -> list[BaseTool]:
    tools: list[BaseTool] = [
        FunctionTool(self.famulor_list_assistants),
        FunctionTool(self.famulor_list_phone_numbers),
        FunctionTool(self.famulor_list_calls),
        FunctionTool(self.famulor_get_call),
        FunctionTool(self.famulor_list_campaigns),
    ]
    if not self._read_only:
      tools += [
          FunctionTool(
              self.famulor_make_outbound_call,
              require_confirmation=self._require_confirmation,
          ),
          FunctionTool(
              self.famulor_add_lead_to_campaign,
              require_confirmation=self._require_confirmation,
          ),
      ]
    return [
        tool for tool in tools if self._is_tool_selected(tool, readonly_context)
    ]

  async def close(self) -> None:
    await self._client.aclose()

  async def _request(
      self,
      method: str,
      path: str,
      params: Optional[dict[str, Any]] = None,
      json: Any = None,
  ) -> dict[str, Any]:
    query = {
        key: value
        for key, value in (params or {}).items()
        if value is not None and value != ""
    }
    try:
      response = await self._client.request(
          method, path, params=query or None, json=json
      )
    except httpx.HTTPError as exc:
      raise FamulorAPIError(0, "connection_error", type(exc).__name__) from exc
    try:
      payload = response.json() if response.content else None
    except ValueError:
      payload = None
    if not response.is_success:
      code, message = "", ""
      if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
          code = str(error.get("code") or "")
          message = str(error.get("message") or "")
        elif isinstance(payload.get("message"), str):
          message = payload["message"]
      if not message:
        message = response.text.strip()[:200] or "request failed"
      if response.status_code == 429 and response.headers.get("Retry-After"):
        message += f" (retry after {response.headers['Retry-After']} seconds)"
      raise FamulorAPIError(response.status_code, code, message)
    if not isinstance(payload, dict) or "data" not in payload:
      raise FamulorAPIError(
          response.status_code,
          "unexpected_response",
          "the response had no data envelope",
      )
    return payload

  async def _list(
      self, path: str, fields: tuple[str, ...], params: dict[str, Any]
  ) -> dict[str, Any]:
    payload = await self._request("GET", path, params=params)
    data = payload["data"]
    items = [
        _pick(item, fields)
        for item in (data if isinstance(data, list) else [])
        if isinstance(item, dict)
    ]
    return {
        "status": "success",
        "items": items,
        "total": _page_total(payload, len(items)),
    }

  async def famulor_list_assistants(
      self, limit: int = 20, offset: int = 0
  ) -> dict[str, Any]:
    """Lists the voice assistants in the Famulor workspace.

    Args:
      limit: How many assistants to return, 1 to 200.
      offset: How many assistants to skip, for paging.

    Returns:
      A dict with ``status``, ``items`` (each with ``id``, ``name``,
      ``is_active``, ``mode`` and ``tags``) and ``total``. Use an assistant
      ``id`` to place a call. On failure, ``status`` is ``error`` and
      ``error_message`` says why.
    """
    try:
      limit, offset = _page(limit, offset)
      return await self._list(
          "/assistants", _ASSISTANT_FIELDS, {"limit": limit, "offset": offset}
      )
    except Exception as exc:  # pylint: disable=broad-exception-caught
      return _error(exc)

  async def famulor_list_phone_numbers(
      self,
      assistant_id: Optional[str] = None,
      limit: int = 20,
      offset: int = 0,
  ) -> dict[str, Any]:
    """Lists the phone numbers of the Famulor workspace.

    Args:
      assistant_id: Only numbers linked to this assistant (UUID).
      limit: How many numbers to return, 1 to 200.
      offset: How many numbers to skip, for paging.

    Returns:
      A dict with ``status``, ``items`` (each with ``id``, ``number``,
      ``label``, ``assistant_id``, ``status`` and direction flags) and
      ``total``. A number ``id`` can be the caller ID of an outbound call.
    """
    try:
      limit, offset = _page(limit, offset)
      return await self._list(
          "/phone-numbers",
          _PHONE_NUMBER_FIELDS,
          {
              "assistant_id": _optional_uuid(assistant_id, "Assistant ID"),
              "limit": limit,
              "offset": offset,
          },
      )
    except Exception as exc:  # pylint: disable=broad-exception-caught
      return _error(exc)

  async def famulor_list_calls(
      self,
      assistant_id: Optional[str] = None,
      campaign_id: Optional[str] = None,
      status: Optional[
          Literal[
              "queued",
              "ringing",
              "in_progress",
              "completed",
              "failed",
              "no_answer",
              "busy",
          ]
      ] = None,
      direction: Optional[Literal["inbound", "outbound", "web"]] = None,
      limit: int = 20,
      offset: int = 0,
  ) -> dict[str, Any]:
    """Lists calls in the Famulor workspace, newest first.

    Args:
      assistant_id: Only calls of this assistant (UUID).
      campaign_id: Only calls of this campaign (UUID).
      status: Only calls with this status.
      direction: Only inbound, outbound or web calls.
      limit: How many calls to return, 1 to 200.
      offset: How many calls to skip, for paging.

    Returns:
      A dict with ``status``, ``items`` (each with ``id``, call ``status``,
      ``direction``, numbers, times, ``duration_sec``, ``summary``,
      ``sentiment`` and ``success``) and ``total``.
    """
    try:
      limit, offset = _page(limit, offset)
      return await self._list(
          "/calls",
          _CALL_FIELDS,
          {
              "assistant_id": _optional_uuid(assistant_id, "Assistant ID"),
              "campaign_id": _optional_uuid(campaign_id, "Campaign ID"),
              "status": status,
              "direction": direction,
              "limit": limit,
              "offset": offset,
          },
      )
    except Exception as exc:  # pylint: disable=broad-exception-caught
      return _error(exc)

  async def famulor_get_call(self, call_id: str) -> dict[str, Any]:
    """Gets one call with its result and transcript.

    Args:
      call_id: The call ID (UUID), for example from famulor_list_calls.

    Returns:
      A dict with ``status`` and ``call``: the call fields (``status``,
      ``summary``, ``sentiment``, ``success``, ``duration_sec`` and more)
      plus ``transcript`` as ``speaker: text`` lines.
    """
    try:
      payload = await self._request(
          "GET", f"/calls/{_require_uuid(call_id, 'Call ID')}"
      )
      data = payload["data"]
      if not isinstance(data, dict):
        raise FamulorAPIError(
            200, "unexpected_response", "call is not an object"
        )
      call = _pick(data, _CALL_FIELDS)
      call["transcript"] = _transcript_text(data)
      return {"status": "success", "call": call}
    except Exception as exc:  # pylint: disable=broad-exception-caught
      return _error(exc)

  async def famulor_list_campaigns(
      self,
      campaign_status: Optional[
          Literal["draft", "running", "paused", "completed", "archived"]
      ] = None,
      limit: int = 20,
      offset: int = 0,
  ) -> dict[str, Any]:
    """Lists the outreach campaigns of the Famulor workspace.

    Args:
      campaign_status: Only campaigns with this status.
      limit: How many campaigns to return, 1 to 200.
      offset: How many campaigns to skip, for paging.

    Returns:
      A dict with ``status``, ``items`` (each with ``id``, ``name``,
      campaign ``status``, ``channel`` and ``assistant_id``) and ``total``.
    """
    try:
      limit, offset = _page(limit, offset)
      return await self._list(
          "/campaigns",
          _CAMPAIGN_FIELDS,
          {"status": campaign_status, "limit": limit, "offset": offset},
      )
    except Exception as exc:  # pylint: disable=broad-exception-caught
      return _error(exc)

  async def famulor_make_outbound_call(
      self,
      assistant_id: str,
      to_number: str,
      phone_number_id: Optional[str] = None,
      variables: Optional[dict[str, Any]] = None,
  ) -> dict[str, Any]:
    """Starts an outbound phone call with an existing Famulor assistant.

    This dials a real phone number and uses workspace credit. The request is
    sent once and never retried.

    Args:
      assistant_id: The assistant (UUID) that leads the call.
      to_number: The number to call in E.164 format, for example +4930123456.
      phone_number_id: Workspace phone number (UUID) to call from. Defaults to
        the assistant's number.
      variables: Values the assistant can use in the conversation, for example
        {"first_name": "Anna"}. Names are lowercase snake_case; values are
        strings (up to 2000 characters), numbers or booleans.

    Returns:
      A dict with ``status`` and the new call ``call_id`` and ``call_status``,
      or ``queued`` True with a ``scheduled_callback_id`` when Famulor queued
      the call for later.
    """
    try:
      body: dict[str, Any] = {
          "assistant_id": _require_uuid(assistant_id, "Assistant ID"),
          "to_number": _require_e164(to_number),
      }
      caller_id = _optional_uuid(phone_number_id, "Phone number ID")
      if caller_id:
        body["phone_number_id"] = caller_id
      cleaned = _normalize_variables(variables)
      if cleaned:
        body["variables"] = cleaned
      payload = await self._request("POST", "/calls", json=body)
      data = payload["data"] if isinstance(payload["data"], dict) else {}
      if data.get("queued") is True:
        return {
            "status": "success",
            "queued": True,
            "scheduled_callback_id": data.get("scheduled_callback_id"),
        }
      return {
          "status": "success",
          "call_id": data.get("id"),
          "call_status": data.get("status"),
      }
    except Exception as exc:  # pylint: disable=broad-exception-caught
      return _error(exc)

  async def famulor_add_lead_to_campaign(
      self,
      campaign_id: str,
      phone: str,
      name: Optional[str] = None,
      email: Optional[str] = None,
      custom_fields: Optional[dict[str, Any]] = None,
  ) -> dict[str, Any]:
    """Adds one lead to a Famulor campaign.

    A running campaign contacts the lead on its schedule, so this can lead to
    a real call.

    Args:
      campaign_id: The campaign ID (UUID).
      phone: The lead's phone number in E.164 format.
      name: The lead's name.
      email: The lead's email address.
      custom_fields: Extra values for the campaign, for example
        {"company": "ACME"}.

    Returns:
      A dict with ``status`` and ``lead`` (``id``, ``campaign_id``, ``phone``,
      ``name``, ``email`` and lead ``status``).
    """
    try:
      campaign = _require_uuid(campaign_id, "Campaign ID")
      body: dict[str, Any] = {"phone": _require_e164(phone)}
      if name:
        body["name"] = name
      if email:
        body["email"] = email
      if custom_fields:
        body["custom_fields"] = dict(custom_fields)
      payload = await self._request(
          "POST", f"/campaigns/{campaign}/leads", json=body
      )
      data = payload["data"]
      if isinstance(data, list):
        data = data[0] if data else {}
      if not isinstance(data, dict):
        raise FamulorAPIError(
            201, "unexpected_response", "lead is not an object"
        )
      return {"status": "success", "lead": _pick(data, _LEAD_FIELDS)}
    except Exception as exc:  # pylint: disable=broad-exception-caught
      return _error(exc)
