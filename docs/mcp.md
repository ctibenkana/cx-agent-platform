# MCP servers: design

Two [Model Context Protocol](https://modelcontextprotocol.io) servers connect
LLM agents to Acme Wallet's systems. Both use the official Python SDK
(`mcp` 2.x, `MCPServer`) and run over stdio or Streamable HTTP.

| Server | Command | Tools | For |
|---|---|---|---|
| Support tools | `cx-mcp-support` | 18 | Support agents acting on one customer's case |
| Support analytics | `cx-mcp-analytics` | 2 | Questions across all cases ("why do withdrawals fail?") |

## Support tools

### Least privilege, in two layers

The server calls the support API with an **AI agent's** token, and it
doesn't offer any human-only action: no unlocking accounts, no two-factor
resets, no deciding approvals, no audit log. If someone added such a tool
by mistake, the backend would still refuse it (`human_only`). Leaving them
out also means the model never tries them.

The tools are grouped (`TOOLSETS`: lookup, tickets, payments, account), so
each specialist agent in step 5 can get only the group it needs.

### Tools shaped around tasks, not endpoints

`get_customer_overview` returns profile, balances and recent activity in one
call. That's three backend requests, but the model makes one tool call
instead of three. Tool names are verbs (`refund_fee`, `escalate_ticket`).
Each description says when to use the tool and which policy limits apply
("fees up to 25.00 directly, larger ones need approval"), because a policy
the model doesn't know about only appears to it as a surprise refusal.

### Typed results that cost few tokens

Every tool declares an output schema (Pydantic). The result carries both
`structuredContent`, for programs and the evaluation pipeline, and a text
rendering for the model. The text is compact JSON with no nulls and no
indentation. On a customer overview that's **35% smaller** than the SDK's
default rendering (2,529 vs 3,846 characters, measured). The model also
sees less than the API returns: compliance hold reasons are never fetched,
and internal fields are dropped.

Measured size of the 18 tool definitions, including output schemas: about
27,000 characters (roughly 6,800 tokens). Every model request carries
these, which is one reason for the toolsets: a specialist with one group
sends a fraction of that. A test fails if the definitions grow past 40,000
characters.

### Errors the model can act on

A refusal from the backend becomes an MCP tool error (`isError: true`). It
carries the backend's stable code and its advice, for example:

```
approval_required: Refunding a fee over 25.00 EUR needs a human's approval.
Create an approval request with action=fee_refund, customer_id=cus_0002,
params={"transaction_id": "txn_000022"}, ...
```

The SDK checks arguments against the input schema before any backend call
(for example, ids must match `^txn_\w+$`).

### Retries that are safe

One tool call is one logical action, so each write gets one
`Idempotency-Key`:

| What failed | What happens |
|---|---|
| The HTTP request: timeout, dropped connection, 502/503/504, or "same request still running" | The client retries with the **same key**. The backend replays the first answer, so nothing happens twice. |
| The model calls the tool again | That's a new action with a new key. The backend's state checks (`already_refunded`, `already_disputed`) stop duplicates. |

Tested worst case: the backend completes a refund, the response is lost on
the way back, and the client retries. The audit log shows exactly one
refund, and the tool returns the original credit.

### Annotations

Read-only tools are marked `readOnlyHint`. Money-moving and
account-restricting tools (`refund_fee`, `issue_goodwill_credit`,
`cancel_withdrawal`, `lock_account`) are marked `destructiveHint`, so
clients that ask for confirmation can do so. `idempotentHint` marks tools
where repeating the call changes nothing more.

## Support analytics: read-only SQL

Letting a model write SQL is useful ("how many failed withdrawals this week,
and why?"), but only safe if the limits don't depend on the model behaving.
Each of these holds whatever SQL it sends:

| Limit | How |
|---|---|
| Read-only | SQLite opened with `mode=ro`, plus `PRAGMA query_only` |
| SELECT only | An SQLite authorizer denies every action except SELECT, reads, ordinary functions and recursive CTEs: no PRAGMA, ATTACH, writes, or `load_extension` |
| No personal data | The authorizer allows reads only of allowlisted columns. Names, emails, message bodies, reasons, notes and compliance hold reasons are denied, even when used only in a `WHERE` clause. Subqueries and CTEs are checked against the underlying table's columns. |
| One statement | The driver refuses `SELECT 1; DELETE ...` |
| Bounded | At most 200 rows (`truncated` says when more matched), 2 s per query (a progress handler interrupts runaway queries) |

`describe_data` lists exactly the readable columns with their meanings, so
the model writes valid queries the first time. The tests try every refusal
above.

## Trying it

```bash
uv run cx-backend --dev --as-of 2026-11-01T12:00:00+00:00 --freeze-time   # terminal 1
```

Then add the servers to an MCP client, for example a project `.mcp.json`
for Claude Code:

```json
{
  "mcpServers": {
    "acme-support": {
      "command": "uv",
      "args": ["run", "--project", "/path/to/cx-agent-platform", "cx-mcp-support"],
      "env": { "CX_BACKEND_URL": "http://127.0.0.1:8100", "CX_BACKEND_TOKEN": "dev-ai-agent" }
    },
    "acme-analytics": {
      "command": "uv",
      "args": ["run", "--project", "/path/to/cx-agent-platform", "cx-mcp-analytics",
               "--db", "/path/to/cx-dev.db"]
    }
  }
}
```

`cx-mcp-support --http` serves Streamable HTTP on `127.0.0.1:8200/mcp`
instead. It listens on localhost only, because the server itself has no
authentication yet. Authentication is added before deployment (steps 7 and
11).
