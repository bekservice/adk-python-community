# Famulor Voice Agent Tools for Google ADK

[Famulor](https://www.famulor.io) runs AI voice agents that answer and place
phone calls. `FamulorToolset` lets an ADK agent work with a Famulor workspace
through the public [Famulor REST API v1](https://docs.famulor.io/api-reference/introduction):
list assistants, phone numbers, calls and campaigns, read a call's summary and
transcript, start an outbound call with an existing assistant, and add a lead
to a campaign.

Common uses:

- **Call review**: "Summarize yesterday's failed outbound calls."
- **Follow-up**: read a call transcript and draft the next step.
- **Outreach**: add a lead from a form or CRM to a running campaign.
- **Callbacks**: have an assistant call a customer back, after the user
  confirms.

## Installation

```bash
pip install google-adk-community
```

No extra dependencies: the toolset uses `httpx`, which the package already
requires.

## Configuration

Create a workspace API key in the Famulor app (it starts with `fam_`). The key
selects the workspace, so no other setting is needed.

| Variable | Required | Description |
|---|---|---|
| `FAMULOR_API_KEY` | Yes (or pass `api_key`) | Workspace API key, `fam_...` |
| `FAMULOR_BASE_URL` | No | API root of a white-label Famulor domain, e.g. `https://voice.example.com/api/v1` |

## Quick start

```python
from google.adk.agents import Agent
from google.adk_community.tools.famulor import FamulorToolset

root_agent = Agent(
    name="call_desk",
    model="gemini-2.5-flash",
    instruction=(
        "You help the user review Famulor calls and campaigns. Before you"
        " place a call or add a lead, say who will be contacted and why."
    ),
    tools=[FamulorToolset()],
)
```

Read-only agent (no calls, no leads):

```python
tools=[FamulorToolset(read_only=True)]
```

## Tools

| Tool | What it does | Side effects |
|---|---|---|
| `famulor_list_assistants` | Lists voice assistants (`id`, `name`, `is_active`, `mode`, `tags`) | Read |
| `famulor_list_phone_numbers` | Lists workspace phone numbers, optionally for one assistant | Read |
| `famulor_list_calls` | Lists calls, filter by assistant, campaign, status or direction | Read |
| `famulor_get_call` | One call with status, summary, sentiment and transcript | Read |
| `famulor_list_campaigns` | Lists campaigns, optionally by status | Read |
| `famulor_make_outbound_call` | Starts a call (`POST /calls`) with an assistant to an E.164 number | **Dials a real number, uses credit** |
| `famulor_add_lead_to_campaign` | Adds one lead to a campaign | **A running campaign will contact the lead** |

Every tool returns a dict with `status` (`success` or `error`). Errors carry
`error_message` and, when the API sent one, a stable `error_code` such as
`not_found`, `rate_limited` or `destination_forbidden`.

### Safety

- The two action tools use ADK tool confirmation by default
  (`require_confirmation=True`): the run pauses until the user approves the
  call. Turn it off only for trusted, non-interactive flows.
- `famulor_make_outbound_call` sends the request once and never retries it.
- Phone numbers, UUIDs and call variables are checked before any request.
- Redirects are not followed, so the API key only goes to the configured host.
- Results are trimmed to the fields an agent needs.

## Options

```python
FamulorToolset(
    api_key=None,               # default: FAMULOR_API_KEY
    base_url=None,              # default: FAMULOR_BASE_URL or https://app.famulor.io/api/v1
    timeout=30.0,
    read_only=False,            # True: leave out the two action tools
    require_confirmation=True,  # ask the user before each action tool
    tool_filter=None,           # e.g. ["famulor_list_calls", "famulor_get_call"]
    tool_name_prefix=None,
)
```

## Links

- Famulor: https://www.famulor.io
- API reference: https://docs.famulor.io/api-reference/introduction
