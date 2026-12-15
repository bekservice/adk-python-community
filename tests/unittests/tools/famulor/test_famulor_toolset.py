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

"""Unit tests for the Famulor toolset. All HTTP is mocked."""

import json
from unittest import mock

from google.adk.tools.function_tool import FunctionTool
import httpx
import pytest

from google.adk_community.tools.famulor import FamulorToolset

ASSISTANT_ID = "a1b2c3d4-0000-4000-8000-000000000001"
CALL_ID = "c1b2c3d4-0000-4000-8000-000000000010"
NUMBER_ID = "b1b2c3d4-0000-4000-8000-000000000020"
CAMPAIGN_ID = "d1b2c3d4-0000-4000-8000-000000000030"
KEY = "fam_test_key_123"


class Recorder:
  """An httpx mock transport that records requests."""

  def __init__(self, status=200, body=None, headers=None):
    self.status = status
    self.body = body if body is not None else {"data": []}
    self.headers = headers or {}
    self.requests: list[httpx.Request] = []

  def __call__(self, request: httpx.Request) -> httpx.Response:
    self.requests.append(request)
    if isinstance(self.body, str):
      return httpx.Response(self.status, text=self.body, headers=self.headers)
    return httpx.Response(self.status, json=self.body, headers=self.headers)

  @property
  def last(self) -> httpx.Request:
    return self.requests[-1]


def make_toolset(recorder, **kwargs) -> FamulorToolset:
  toolset = FamulorToolset(api_key=KEY, **kwargs)
  toolset._client = httpx.AsyncClient(
      base_url=toolset.base_url,
      headers=dict(toolset._client.headers),
      transport=httpx.MockTransport(recorder),
      follow_redirects=False,
  )
  return toolset


# --- configuration -----------------------------------------------------------


def test_missing_api_key_raises(monkeypatch):
  monkeypatch.delenv("FAMULOR_API_KEY", raising=False)
  with pytest.raises(ValueError, match="API key is required"):
    FamulorToolset()


def test_reads_key_from_env_and_sends_bearer(monkeypatch):
  monkeypatch.setenv("FAMULOR_API_KEY", "fam_env_key")
  monkeypatch.delenv("FAMULOR_BASE_URL", raising=False)
  toolset = FamulorToolset()
  assert toolset.base_url == "https://app.famulor.io/api/v1"
  assert toolset._client.headers["Authorization"] == "Bearer fam_env_key"
  assert toolset._client.headers["Accept"] == "application/json"
  assert toolset._client.follow_redirects is False


def test_white_label_base_url_from_env(monkeypatch):
  monkeypatch.setenv("FAMULOR_BASE_URL", "https://voice.example.com/api/v1/")
  toolset = FamulorToolset(api_key=KEY)
  assert toolset.base_url == "https://voice.example.com/api/v1"


@pytest.mark.parametrize(
    "base_url",
    [
        "http://app.famulor.io/api/v1",
        "https://app.famulor.de/api/v1",
        "https://app.famulor.io/api/user",
    ],
)
def test_rejects_insecure_or_legacy_base_url(base_url):
  with pytest.raises(ValueError):
    FamulorToolset(api_key=KEY, base_url=base_url)


# --- tool list ---------------------------------------------------------------


async def test_get_tools_default_has_seven_tools_with_confirmation():
  toolset = FamulorToolset(api_key=KEY)
  tools = await toolset.get_tools()
  assert [tool.name for tool in tools] == [
      "famulor_list_assistants",
      "famulor_list_phone_numbers",
      "famulor_list_calls",
      "famulor_get_call",
      "famulor_list_campaigns",
      "famulor_make_outbound_call",
      "famulor_add_lead_to_campaign",
  ]
  assert all(isinstance(tool, FunctionTool) for tool in tools)
  confirm = {tool.name: tool._require_confirmation for tool in tools}
  assert confirm["famulor_make_outbound_call"] is True
  assert confirm["famulor_add_lead_to_campaign"] is True
  assert confirm["famulor_list_calls"] is False


async def test_get_tools_read_only_and_no_confirmation():
  read_only = await FamulorToolset(api_key=KEY, read_only=True).get_tools()
  assert "famulor_make_outbound_call" not in [t.name for t in read_only]
  assert len(read_only) == 5
  tools = await FamulorToolset(
      api_key=KEY, require_confirmation=False
  ).get_tools()
  assert not any(tool._require_confirmation for tool in tools)


async def test_tool_filter_and_declarations():
  toolset = FamulorToolset(
      api_key=KEY, tool_filter=["famulor_get_call", "famulor_list_calls"]
  )
  tools = await toolset.get_tools()
  assert [tool.name for tool in tools] == [
      "famulor_list_calls",
      "famulor_get_call",
  ]
  declaration = tools[1]._get_declaration()
  assert declaration.name == "famulor_get_call"
  schema = json.dumps(
      declaration.parameters_json_schema
      or declaration.parameters.model_dump(exclude_none=True)
  )
  assert "call_id" in schema
  assert "self" not in schema


async def test_tool_name_prefix():
  toolset = FamulorToolset(api_key=KEY, tool_name_prefix="voice")
  tools = await toolset.get_tools_with_prefix()
  assert tools[0].name == "voice_famulor_list_assistants"


# --- read tools --------------------------------------------------------------


async def test_list_assistants_trims_fields_and_reads_total():
  recorder = Recorder(
      body={
          "data": [{
              "id": ASSISTANT_ID,
              "name": "Front desk",
              "is_active": True,
              "mode": "pipeline",
              "tags": ["support"],
              "system_prompt": "long text that should not reach the model",
          }],
          "meta": {"pagination": {"total": 17}},
      }
  )
  result = await make_toolset(recorder).famulor_list_assistants(limit=500)
  assert result == {
      "status": "success",
      "items": [{
          "id": ASSISTANT_ID,
          "name": "Front desk",
          "is_active": True,
          "mode": "pipeline",
          "tags": ["support"],
      }],
      "total": 17,
  }
  request = recorder.last
  assert request.method == "GET"
  assert request.url.path == "/api/v1/assistants"
  assert request.url.params["limit"] == "200"
  assert request.url.params["offset"] == "0"
  assert request.headers["Authorization"] == f"Bearer {KEY}"


async def test_list_total_falls_back_to_page_length():
  recorder = Recorder(body={"data": [{"id": "1"}, {"id": "2"}, "junk"]})
  result = await make_toolset(recorder).famulor_list_assistants()
  assert result["total"] == 2


async def test_list_phone_numbers_filters_by_assistant():
  recorder = Recorder()
  result = await make_toolset(recorder).famulor_list_phone_numbers(
      assistant_id=ASSISTANT_ID, limit=0, offset=-3
  )
  assert result["status"] == "success"
  assert recorder.last.url.path == "/api/v1/phone-numbers"
  assert recorder.last.url.params["assistant_id"] == ASSISTANT_ID
  assert recorder.last.url.params["limit"] == "1"
  assert recorder.last.url.params["offset"] == "0"


async def test_invalid_uuid_fails_without_request():
  recorder = Recorder()
  result = await make_toolset(recorder).famulor_list_phone_numbers(
      assistant_id="42"
  )
  assert result["status"] == "error"
  assert "UUID" in result["error_message"]
  assert recorder.requests == []


async def test_list_calls_passes_filters_and_drops_empty_ones():
  recorder = Recorder()
  await make_toolset(recorder).famulor_list_calls(
      assistant_id=ASSISTANT_ID,
      campaign_id="",
      status="completed",
      direction="outbound",
      limit=5,
  )
  params = dict(recorder.last.url.params)
  assert recorder.last.url.path == "/api/v1/calls"
  assert params == {
      "assistant_id": ASSISTANT_ID,
      "status": "completed",
      "direction": "outbound",
      "limit": "5",
      "offset": "0",
  }


async def test_get_call_flattens_transcript_items():
  recorder = Recorder(
      body={
          "data": {
              "id": CALL_ID,
              "status": "completed",
              "summary": "Booked a table.",
              "recording_url": "https://example.com/r.mp3",
              "transcript": {
                  "items": [
                      {"role": "assistant", "content": "Hello!"},
                      {"role": "user", "content": [{"text": "Hi"}, "there"]},
                      {"role": "user", "content": ""},
                  ]
              },
          }
      }
  )
  result = await make_toolset(recorder).famulor_get_call(f" {CALL_ID} ")
  assert recorder.last.url.path == f"/api/v1/calls/{CALL_ID}"
  assert result == {
      "status": "success",
      "call": {
          "id": CALL_ID,
          "status": "completed",
          "summary": "Booked a table.",
          "transcript": "assistant: Hello!\nuser: Hi there",
      },
  }


async def test_get_call_prefers_structured_transcript():
  recorder = Recorder(
      body={
          "data": {
              "id": CALL_ID,
              "structured_transcript": "AI: Hi\nUser: Hello",
              "transcript": [{"role": "x", "content": "ignored"}],
          }
      }
  )
  result = await make_toolset(recorder).famulor_get_call(CALL_ID)
  assert result["call"]["transcript"] == "AI: Hi\nUser: Hello"


async def test_get_call_requires_call_id():
  recorder = Recorder()
  result = await make_toolset(recorder).famulor_get_call("")
  assert result == {"status": "error", "error_message": "Call ID is required."}
  assert recorder.requests == []


async def test_list_campaigns_status_filter():
  recorder = Recorder(
      body={
          "data": [{
              "id": CAMPAIGN_ID,
              "name": "Reactivation",
              "status": "running",
              "channel": "voice",
              "settings": {"x": 1},
          }]
      }
  )
  result = await make_toolset(recorder).famulor_list_campaigns(
      campaign_status="running"
  )
  assert recorder.last.url.path == "/api/v1/campaigns"
  assert recorder.last.url.params["status"] == "running"
  assert result["items"] == [{
      "id": CAMPAIGN_ID,
      "name": "Reactivation",
      "status": "running",
      "channel": "voice",
  }]


# --- errors ------------------------------------------------------------------


async def test_api_error_uses_error_envelope():
  recorder = Recorder(
      status=404,
      body={"error": {"code": "not_found", "message": "Call not found."}},
  )
  result = await make_toolset(recorder).famulor_get_call(CALL_ID)
  assert result == {
      "status": "error",
      "error_message": "Famulor API error 404 (not_found): Call not found.",
      "error_code": "not_found",
  }


async def test_rate_limit_mentions_retry_after():
  recorder = Recorder(
      status=429,
      body={"error": {"code": "rate_limited", "message": "Slow down."}},
      headers={"Retry-After": "12"},
  )
  result = await make_toolset(recorder).famulor_list_calls()
  assert result["error_code"] == "rate_limited"
  assert "retry after 12 seconds" in result["error_message"]


async def test_plain_text_error_body():
  recorder = Recorder(status=502, body="Bad gateway")
  result = await make_toolset(recorder).famulor_list_assistants()
  assert result == {
      "status": "error",
      "error_message": "Famulor API error 502: Bad gateway",
  }


async def test_error_never_contains_the_key():
  recorder = Recorder(status=401, body={"message": "Invalid API key."})
  result = await make_toolset(recorder).famulor_list_assistants()
  assert result["status"] == "error"
  assert KEY not in json.dumps(result)


async def test_success_without_data_envelope_is_an_error():
  recorder = Recorder(body={"items": []})
  result = await make_toolset(recorder).famulor_list_campaigns()
  assert result["error_code"] == "unexpected_response"


async def test_transport_error_is_reported():
  def boom(request):
    raise httpx.ConnectError("refused", request=request)

  toolset = make_toolset(Recorder())
  toolset._client = httpx.AsyncClient(
      base_url=toolset.base_url, transport=httpx.MockTransport(boom)
  )
  result = await toolset.famulor_list_assistants()
  assert result["error_code"] == "connection_error"


async def test_redirect_is_not_followed():
  recorder = Recorder(
      status=302, body="", headers={"Location": "https://evil.example/x"}
  )
  result = await make_toolset(recorder).famulor_list_assistants()
  assert result["status"] == "error"
  assert len(recorder.requests) == 1


# --- action tools ------------------------------------------------------------


async def test_make_outbound_call_sends_once_with_clean_body():
  recorder = Recorder(
      status=201, body={"data": {"id": CALL_ID, "status": "queued"}}
  )
  result = await make_toolset(recorder).famulor_make_outbound_call(
      assistant_id=ASSISTANT_ID,
      to_number="+49 30 123456",
      phone_number_id=NUMBER_ID,
      variables={"first_name": "Anna", "vip": True, "visits": 3},
  )
  assert result == {
      "status": "success",
      "call_id": CALL_ID,
      "call_status": "queued",
  }
  assert len(recorder.requests) == 1
  request = recorder.last
  assert request.method == "POST"
  assert request.url.path == "/api/v1/calls"
  assert json.loads(request.content) == {
      "assistant_id": ASSISTANT_ID,
      "to_number": "+4930123456",
      "phone_number_id": NUMBER_ID,
      "variables": {"first_name": "Anna", "vip": True, "visits": 3},
  }


async def test_make_outbound_call_queued_for_capacity():
  recorder = Recorder(
      status=202,
      body={"data": {"queued": True, "scheduled_callback_id": "cb-1"}},
  )
  result = await make_toolset(recorder).famulor_make_outbound_call(
      assistant_id=ASSISTANT_ID, to_number="+4930123456"
  )
  assert result == {
      "status": "success",
      "queued": True,
      "scheduled_callback_id": "cb-1",
  }
  assert json.loads(recorder.last.content) == {
      "assistant_id": ASSISTANT_ID,
      "to_number": "+4930123456",
  }


@pytest.mark.parametrize(
    "kwargs",
    [
        {"assistant_id": "nope", "to_number": "+4930123456"},
        {"assistant_id": ASSISTANT_ID, "to_number": "030123456"},
        {
            "assistant_id": ASSISTANT_ID,
            "to_number": "+4930123456",
            "variables": {"FirstName": "x"},
        },
        {
            "assistant_id": ASSISTANT_ID,
            "to_number": "+4930123456",
            "variables": {"items": ["a"]},
        },
        {
            "assistant_id": ASSISTANT_ID,
            "to_number": "+4930123456",
            "variables": {"note": "x" * 2001},
        },
    ],
)
async def test_make_outbound_call_validates_before_dialing(kwargs):
  recorder = Recorder()
  result = await make_toolset(recorder).famulor_make_outbound_call(**kwargs)
  assert result["status"] == "error"
  assert recorder.requests == []


async def test_make_outbound_call_destination_forbidden():
  recorder = Recorder(
      status=403,
      body={
          "error": {
              "code": "destination_forbidden",
              "message": "Calls to this country are disabled.",
          }
      },
  )
  result = await make_toolset(recorder).famulor_make_outbound_call(
      assistant_id=ASSISTANT_ID, to_number="+4930123456"
  )
  assert result["error_code"] == "destination_forbidden"
  assert len(recorder.requests) == 1


async def test_add_lead_to_campaign():
  recorder = Recorder(
      status=201,
      body={
          "data": {
              "id": "lead-1",
              "campaign_id": CAMPAIGN_ID,
              "phone": "+4915123456789",
              "name": "Jane Doe",
              "email": "jane@example.com",
              "status": "pending",
              "system_variables": {"x": 1},
          }
      },
  )
  result = await make_toolset(recorder).famulor_add_lead_to_campaign(
      campaign_id=CAMPAIGN_ID,
      phone="+4915123456789",
      name="Jane Doe",
      email="jane@example.com",
      custom_fields={"company": "Acme"},
  )
  assert recorder.last.url.path == f"/api/v1/campaigns/{CAMPAIGN_ID}/leads"
  assert json.loads(recorder.last.content) == {
      "phone": "+4915123456789",
      "name": "Jane Doe",
      "email": "jane@example.com",
      "custom_fields": {"company": "Acme"},
  }
  assert result == {
      "status": "success",
      "lead": {
          "id": "lead-1",
          "campaign_id": CAMPAIGN_ID,
          "phone": "+4915123456789",
          "name": "Jane Doe",
          "email": "jane@example.com",
          "status": "pending",
      },
  }


async def test_add_lead_validates_phone_without_request():
  recorder = Recorder()
  result = await make_toolset(recorder).famulor_add_lead_to_campaign(
      campaign_id=CAMPAIGN_ID, phone="12345"
  )
  assert result["status"] == "error"
  assert "E.164" in result["error_message"]
  assert recorder.requests == []


async def test_close_closes_the_client():
  toolset = make_toolset(Recorder())
  await toolset.close()
  assert toolset._client.is_closed


# --- through ADK's FunctionTool ----------------------------------------------


def _tool_context(confirmation=None):
  context = mock.MagicMock()
  context.tool_confirmation = confirmation
  return context


async def _tool(toolset, name):
  return next(t for t in await toolset.get_tools() if t.name == name)


async def test_run_async_read_tool_calls_the_api():
  recorder = Recorder(body={"data": [{"id": ASSISTANT_ID, "name": "Desk"}]})
  toolset = make_toolset(recorder)
  tool = await _tool(toolset, "famulor_list_assistants")
  result = await tool.run_async(args={"limit": 3}, tool_context=_tool_context())
  assert result["items"] == [{"id": ASSISTANT_ID, "name": "Desk"}]
  assert recorder.last.url.params["limit"] == "3"


async def test_run_async_call_waits_for_confirmation():
  recorder = Recorder(status=201, body={"data": {"id": CALL_ID}})
  toolset = make_toolset(recorder)
  tool = await _tool(toolset, "famulor_make_outbound_call")
  context = _tool_context()
  result = await tool.run_async(
      args={"assistant_id": ASSISTANT_ID, "to_number": "+4930123456"},
      tool_context=context,
  )
  assert "requires confirmation" in result["error"]
  context.request_confirmation.assert_called_once()
  assert recorder.requests == []


async def test_run_async_call_runs_after_confirmation():
  recorder = Recorder(
      status=201, body={"data": {"id": CALL_ID, "status": "queued"}}
  )
  toolset = make_toolset(recorder)
  tool = await _tool(toolset, "famulor_make_outbound_call")
  result = await tool.run_async(
      args={"assistant_id": ASSISTANT_ID, "to_number": "+4930123456"},
      tool_context=_tool_context(mock.Mock(confirmed=True)),
  )
  assert result["call_id"] == CALL_ID
  assert len(recorder.requests) == 1
