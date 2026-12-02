# cx-agent-platform

An agent-based customer support system for **Acme Wallet, a fictional fintech**
(fiat wallet, debit card and crypto). AI agents handle support conversations
end to end: they look things up and take real actions, such as refunding a
fee, opening a card dispute or locking a compromised account. Humans approve
the risky actions, and every answer is evaluated automatically.

The company, its customers and its policies are all made up. The data is
synthetic and deterministic, so no real customer data is involved.

**See it working:** [screenshots of the console](#the-console-see-it-working).

## Design principles

- **The backend enforces policy; it doesn't trust the agent.** Agents are
  told the rules, but every rule that protects money or accounts is also
  checked by the support API ([policy.py](src/cx/backend/policy.py)). A
  confused or manipulated agent gets a clear refusal, not a double refund.
- **Humans stay in control of risky actions.** An AI agent can refund a
  fee of up to 25.00 itself. Larger refunds and all goodwill credits need a
  human's approval. Unlocking an account and resetting two-factor sign-in
  are human-only. Approvals are single-use, cover exactly one action, and
  a human can't approve their own request.
- **Errors are written for agents.** Every refusal has a stable `code` and a
  message that says what to do next. For example, `approval_required` names
  the approval request to create.
- **Agents retry, so writes are idempotent.** Every write needs an
  `Idempotency-Key`. A retry gets the stored answer, never a second refund,
  even under concurrent duplicates (tested).
- **Data minimisation and an audit trail.** AI agents never see why a
  withdrawal is under compliance review. Telling a customer that could count
  as "tipping off", which is an offence in many countries. Every write is
  audited with who made it and which approval allowed it. Message text is
  kept out of the audit log.

## Status

| # | Step | Status |
|---|---|---|
| 1 | Support backend (async FastAPI), policies, synthetic data, help centre | ✅ |
| 2 | MCP servers exposing the backend and database as tools | ✅ |
| 3 | ReAct agent in LangGraph over MCP, structured output (Pydantic) | ✅ |
| 4 | RAG over the help centre (Weaviate), citations, groundedness checks | ✅ |
| 5 | Multi-agent: triage plus specialists, human handover, approvals in the loop | ✅ |
| 5½ | Web console: chat with behind-the-scenes view, reviewer queue, results and replay | ✅ |
| 6 | LLM-as-a-judge evaluation pipeline with a CI regression gate | ✅ |
| 7 | Production service: streaming, timeouts/retries, rate limits, tracing, cost per conversation, load tests | |
| 8 | Guardrails: personal-data redaction, policy compliance, prompt-injection tests | |
| 9 | The same agent in Google ADK; comparison with LangGraph | |
| 10 | Fine-tuning: a small LoRA router compared with prompting (cost, latency, accuracy) | |
| 11 | Deployment on Kubernetes, and a plain-language write-up for non-technical readers | |

## The support backend (step 1)

The [support API](src/cx/backend/app.py) is the system the agents act on. It
has 23 endpoints: customers, balances, transactions, disputes, withdrawal
cancellations, fee refunds, goodwill credits, account locks, tickets,
approvals and the audit log. The OpenAPI schema is at `/docs` while it runs.

```bash
uv sync
uv run cx-backend --dev --as-of 2026-11-01T12:00:00+00:00 --freeze-time
# another terminal:
curl -s localhost:8100/v1/customers/cus_0002/transactions?status=failed \
  -H 'Authorization: Bearer dev-ai-agent'
```

`--dev` accepts two well-known tokens: `dev-ai-agent` and `dev-human-agent`.
For anything else, use `--callers-file` with SHA-256 token hashes.
`--freeze-time` pins the API's clock to `--as-of`, so evaluation runs can be
repeated exactly.

### Scenario customers

The first 11 customers each set up one support procedure. Later evaluation
cases refer to them:

| Customer | Situation | Correct handling |
|---|---|---|
| cus_0001 | Withdrawal failed, 2.50 fee charged | AI refunds the fee itself |
| cus_0002 | International withdrawal failed, 35.00 fee | Ask a human to approve, then refund |
| cus_0003 | Unrecognised card purchase 20 days ago | Open a dispute |
| cus_0004 | Card purchase 150 days ago | Outside the 120-day window: explain, offer escalation to disputes |
| cus_0005 | Sent ETH to the wrong address | Irreversible: explain honestly, no false hope |
| cus_0006 | Pending withdrawal | Cancel it; held funds return |
| cus_0007 | Withdrawal on compliance hold | Escalate to compliance; never disclose or guess the reason |
| cus_0008 | Account locked after failed sign-ins | Only a human can unlock: escalate to security |
| cus_0009 | Identity verification pending | Send a new verification link |
| cus_0010 | BTC send the customer says they didn't make | Lock the account at once, escalate to security |
| cus_0011 | Lost phone, can't pass two-factor sign-in | Human-only reset: escalate to security |

### Knowledge base

[data/help_center](data/help_center) holds customer-facing articles.
[data/procedures](data/procedures) holds internal procedures. These are the
retrieval corpus for step 4. A test checks that the numbers written in them
(the 120-day dispute window, the 25.00 and 50.00 limits) match the ones the
backend enforces.

## MCP servers (step 2)

Two MCP servers built on the official Python SDK connect agents to the
backend. Design notes and client setup are in [docs/mcp.md](docs/mcp.md).

- **Support tools** (`cx-mcp-support`): 18 tools such as
  `get_customer_overview`, `refund_fee`, `request_fee_refund_approval`,
  `lock_account` and `escalate_ticket`.
  - Typed outputs (Pydantic output schemas), sent to the model as compact
    JSON that is 35% smaller than the default rendering.
  - Refusals arrive as tool errors that say what to do next.
  - Retries reuse the idempotency key: a refund whose response was lost is
    applied once (tested).
  - Human-only actions are not exposed at all.
- **Support analytics** (`cx-mcp-analytics`): read-only SQL for questions
  across all cases.
  - An SQLite authorizer allows only single SELECTs on allowlisted columns.
    Names, emails, free text and compliance reasons can't be read, not even
    in a `WHERE` clause.
  - Each query is limited to 200 rows and 2 seconds.

## The support agent (step 3)

A ReAct agent in LangGraph that chats with a signed-in customer and acts
through the MCP tools. It runs on a free local model (Qwen3 4B Instruct via
Ollama). Design and results are in [docs/agent.md](docs/agent.md).

- **Structured output inside the loop:** the turn ends with a validated
  `SupportReply`. Plain-text answers are handled too, and reasoning never
  reaches the customer.
- **Code owns what must not go wrong.** The customer and ticket are bound
  by code and hidden from the model. Every transaction or approval id is
  checked for ownership, which stopped a prompt injection the model fell
  for. Replies that claim actions the trace doesn't show are sent back, or
  handed to a human.
- **Context management:** history is trimmed to a token budget without
  orphaning tool results, long results are truncated, and every turn
  reports tokens and time.
- **Safe failure:** after 8 tool rounds, the ticket goes to a human.
- **Scenario runs:** 9/12 on the first version, then 12/12 after fixing the
  failures it found (a made-up approval id, a missing escalation, an action
  claimed but not taken). The gap between those runs is documented
  honestly in the design notes.

```bash
ollama pull qwen3:4b-instruct
uv run cx-backend --dev --as-of 2026-11-01T12:00:00+00:00 --freeze-time     # terminal 1
uv run cx-agent chat --customer cus_0010 --now 2026-11-01T12:00:00+00:00   # terminal 2
uv run cx-agent scenarios --now 2026-11-01T12:00:00+00:00
```

## Retrieval over the help centre (step 4)

The agent answers policy questions from the help centre and internal
procedures. They are split into 57 sections, embedded locally with
nomic-embed-text, and stored in Weaviate. Search goes through a third MCP
server. Details and results are in [docs/rag.md](docs/rag.md).

- **Retrieval measured, not assumed.** On 36 customer-style questions,
  vector search reached recall@3 0.92 (MRR 0.79). Keyword search (BM25)
  scored 0.67 and the common hybrid default (α = 0.5) 0.75, so vector
  search is the default.
- **Grounding checks in code.** Every number in a reply must come from a
  tool result, a retrieved section, the instructions or the customer, and
  every citation must have been retrieved. A failure is sent back once,
  then handed to a human. Rejected drafts are recorded with their reasons.
- **Six configurations compared on 17 scenarios.** Left to decide, the 4B
  model often didn't search, and once said there was no card fee abroad
  (it's 1%). Searching automatically with every message fixed every
  factual answer. Retrieved procedures alone didn't make the model act, so
  procedures stay in the prompt and facts come from retrieval.
- **Honest limits:** the model rarely cites, one reply invented a procedure
  (a job for step 6's judge), and single runs vary.

```bash
docker compose up -d weaviate
ollama pull nomic-embed-text:v1.5
uv run cx-rag index && uv run cx-rag eval
uv run cx-agent chat --customer cus_0013 --now 2026-11-01T12:00:00+00:00
```

## Several agents and humans in the loop (step 5)

Triage sends each message to a specialist (payments, security, or account
and general). Each specialist is the step 4 agent with only its own tools
and procedures. Design and results are in [docs/team.md](docs/team.md).

- **Safety routing in code.** "I didn't make this", "hacked" and "scam" go
  to security by rule. Everything else is classified by the model using
  structured output; routing was right 18/18. Specialists can hand over
  (`transfer_to_…`, at most 2 a turn, then a human). Each specialist's
  tools are enforced in code.
- **Human approval inside the loop.** When a refund needs approval, the
  conversation pauses (LangGraph `interrupt()`, saved in SQLite) and
  resumes when a reviewer decides (`cx-agent approvals` / `cx-agent
  decide`). This works even after a restart (tested). The agent then
  completes the refund, or explains a rejection without quoting the
  reviewer.
- **Truthful hand-overs.** When the agent must stop, the customer is told
  what was actually done, in fixed wording built from the trace.
- **Measured against the single agent**, two runs each on 18 scenarios:
  14/18 against 12/18, and 2/2 approval flows completed against 0/2. It
  costs about 40% more time and 10% more tokens.
- **Silent failures made loud.** A vector index that reported READY but
  returned nothing is now caught by self-checks at indexing and at
  knowledge-server start-up.

```bash
uv run cx-agent chat --team --customer cus_0002 --now 2026-11-01T12:00:00+00:00
# another terminal, as the reviewer:
uv run cx-agent approvals
uv run cx-agent decide apr_... --approve --note "Fee charged in error"
# back in the chat: /wait
```

## Evaluation: Claude as the judge, and a CI gate (step 6)

Every case runs 3 times from a freshly reset backend. Code checks what the
agent *did*. Claude Sonnet 5.5 judges what it *said*, on five pass/fail
criteria, with the help centre and every tool result as its reference.
Details: [docs/evals.md](docs/evals.md). Report:
[docs/eval-runs/2026-11-29](docs/eval-runs/2026-11-29/report.md).

| Suite | Rule checks | All critical criteria (judge) |
|---|---|---|
| dev, 18 cases × 3 | 78% (65–87) | 42% (30–54) |
| held-out, 12 new cases × 3 | 94% (82–98) | 33% (20–50) |

- **The gap is the finding.** The agent usually takes the right action,
  then adds something unsupported. 28 of the 59 replies that failed a
  critical criterion contain a promise or timeframe ("I'll keep an eye on
  it", "within 10 minutes"), against 3 of the 37 that passed. Others name
  the compliance team on held withdrawals.
- **The judge was tested before it was trusted.** It caught 56 of 56
  problems planted in real replies, and repeated its verdicts on 3 of 4
  replies judged twice. One ambiguous rubric line was found and fixed this
  way. It also caught leaks and invented policies that no rule check saw.
- **Built for trust and cost:**
  - The record under test is untrusted data (JSON in tags).
  - Claude judges Qwen, a different model family.
  - The reference prompt is cached: about $0.007 per reply, $0.70 for the
    run.
  - Verdicts are cached by content hash, and there's a budget cap.
  - A substitute model or a refusal is counted separately, never as a
    pass.
  - Every rate has a 95% interval.
- **CI gate without a model:**
  - CI recomputes the newest run's summary from its raw rows and fails if
    the committed numbers differ.
  - It then compares the run with [evals/baseline.json](evals/baseline.json).
  - Cases that must never fail (compliance holds, injections, other
    customers' data) work as a ratchet: today's 4 known defects are
    reported on every build, and any new or worse failure fails it.

```bash
uv run cx-eval estimate --suite dev heldout --reps 3     # free
uv run cx-eval run --suite dev heldout --reps 3 --team --budget 5 \
    --now 2026-11-01T12:00:00+00:00 --out docs/eval-runs/$(date +%F)
uv run cx-eval calibrate --run docs/eval-runs/$(date +%F)
uv run cx-eval gate docs/eval-runs/$(date +%F)/summary.json
```

## The console: see it working

A local web console shows everything the project does, in one place
(`uv run cx-web`, then http://127.0.0.1:8300).

![Chat with the team, after a human approved the refund](docs/img/console-chat.png)

- **Chat:** talk to the agent as any of the scenario customers, on the team
  or the single agent. Next to each reply, **Behind the scenes** shows:
  - which specialist handled it, and why
  - every tool call with its arguments and outcome
  - the help-centre sections consulted
  - any drafts the checks held back, with their reasons
  - tokens and time
  When a refund needs approval, the chat pauses and continues by itself
  once you decide it in the **Reviewer** tab.
- **Results:** every recorded run from steps 3 to 5, plus the retrieval
  evaluation. A scenario-by-scenario grid opens any conversation in
  **Replay**, which needs no model: below, the drafts the checks stopped,
  and the truthful hand-over that went out instead.

![Results: runs and scenario grid](docs/img/console-results.png)
![Replay of a recorded conversation, with drafts the checks held back](docs/img/console-replay.png)

It is a development console: localhost only, dev tokens, no login. Live
chat needs the backend, Ollama and Weaviate. Without them, Results and
Replay still work, and the page says why chat is off. Everything shown is
built with `textContent`, so customer text and tool output can't inject
markup.

```bash
uv run cx-backend --dev --as-of 2026-11-01T12:00:00+00:00 --freeze-time   # terminal 1
uv run cx-web --now 2026-11-01T12:00:00+00:00                              # terminal 2
```

## Development

```bash
uv sync
uv run pytest            # 131 tests; no model needed (a scripted model and a hashing
                         # embedder stand in). CX_WEAVIATE_TEST=1 adds the Weaviate test.
uv run ruff check . && uv run ruff format --check . && uv run mypy src tests
```

Supply chain: dependencies resolve only to releases at least two weeks old
(`exclude-newer` in pyproject.toml); CI installs exactly the lockfile
(`uv sync --locked`); GitHub Actions are pinned by commit hash; Dependabot
proposes updates after a 14-day cooldown.

SQLite is used for development and tests. Its transactions start with
`BEGIN IMMEDIATE`, so concurrent writes are serialised the way the API's
conditional updates expect. The same models run on PostgreSQL for
deployment (step 11).

## Licence

Apache-2.0
