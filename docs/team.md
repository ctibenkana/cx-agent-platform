# Several agents, and humans in the loop (step 5)

```
customer message
   │
   ├─ retrieve (code: top-3 help-centre sections)
   ▼
 triage ── safety words ("didn't make", "hacked", "scam") ──▶ security   (rule, in code)
   │   └── otherwise: the model picks from a fixed set ───▶ payments | security | account
   ▼
 specialist (the step 4 agent, with only its own tools and procedures)
   │   ├─ transfer_to_<colleague>  (at most 2 a turn, then a human)
   │   └─ request_*_approval ──▶ reply "a colleague is reviewing it"
   ▼                                   │
  END                          wait_for_approval  ◀── interrupt(): state saved (SQLite)
                                       │
                         a human decides (cx-agent decide), minutes or days later
                                       ▼
                    same specialist resumes: completes the refund, or explains the
                    rejection without quoting the reviewer, in a follow-up message
```

Code: [team.py](../src/cx/agent/team.py),
[conversation.py](../src/cx/agent/conversation.py),
[human.py](../src/cx/agent/human.py).

## Routing

| Path | How | Why |
|---|---|---|
| Possible attack (a send the customer "didn't make", "hacked", "scam", "stolen", ...) | A regular expression, in code | The most important routing decision mustn't depend on a 4B model's judgement |
| Everything else | The model fills a `Route` schema (`payments`, `security` or `account`, plus a reason) using structured output; it falls back to `account` if that fails | Free text in, one of three labels out |
| A specialist realises it's the wrong one | `transfer_to_security` (and so on) hands the same conversation over | Mistakes in triage can be corrected. After 2 hand-overs in one turn, the ticket goes to a human instead of ping-ponging (tested). |

Every turn records who handled it, how they were chosen, and why
(`Turn.route`). An audit can see both what was done and who decided.

## Specialists

| Specialist | Tools (plus `search_help_center`) | Procedures |
|---|---|---|
| payments | overview, transactions, disputes, withdrawal cancellation, fee refunds, goodwill credits and their approvals, escalation | fees, disputes, irreversible crypto, cancellations, compliance holds, goodwill |
| security | overview, transactions, lock account, escalation | takeovers, scams, unlocking and two-factor resets (escalate) |
| account | overview, verification link, escalation | identity verification, data requests, closing accounts, general questions |

Each specialist is the step 4 agent (`build_agent`), with all of its checks.
The difference is that its prompt and tool list hold only its own procedures.
A tool outside its list is refused **in code** (`not_available`), even if
the model calls it anyway.

One implementation detail matters: a compiled LangGraph subgraph used
directly as a node returns its *whole* state. Fields that accumulate, like
the tool trace and the rejected drafts, would then be counted twice. Each
specialist therefore runs inside a wrapper that passes on only what's new.

## Human approval inside the loop

Before this step, a refund over 25.00 ended the conversation with "a
colleague is reviewing it". The customer had to come back and ask, and the
agent had to work out what had happened.

Now, when a specialist's `request_fee_refund_approval` (or a goodwill
request) succeeds:

1. The reply goes out as before, and the graph stops at `wait_for_approval`
   with `interrupt()`. The whole state is checkpointed: in memory for
   tests, and in **SQLite** for the CLI, so the pause survives restarts.
2. A reviewer sees the request in their console (`cx-agent approvals`) and
   decides it (`cx-agent decide apr_… --approve --note …`). This goes
   through the support API as a *human* caller: the agent can't approve
   its own requests, and the backend enforces that a requester can't
   approve their own request (four eyes).
3. `Conversation.resume()` finds the decision and continues with
   `Command(resume=…)`. The same specialist completes the action with the
   approval id, and the customer gets a follow-up message. A rejection is
   explained without quoting the reviewer's internal note.
4. `Conversation.reopen(ticket_id)` rebuilds the conversation in a new
   process from the saved state. This is tested: pause, close everything,
   decide, reopen, resume, refund done.

If the customer writes again while a decision is pending, their message is
handled normally and the conversation pauses again, still waiting for the
same approval (tested).

Checkpoints contain our own types (the reply and the trace). They are
deserialised only from an explicit allowlist
([state.py](../src/cx/agent/state.py)), so a tampered checkpoint can't make
the process build arbitrary classes.

## Hand-overs that tell the truth

When the agent must stop (grounding checks failed twice, too many steps,
transfer ping-pong), the ticket goes to a human. The customer's message used
to be a fixed "I couldn't finish this myself". A live run showed why that's
wrong: the refund *had* gone through, but the follow-up mentioned "1-2
business days", which the number check stopped twice. The customer would
have been told nothing was done. The hand-over message is now built from
the trace, with fixed wording for each action that succeeded ("I've
refunded the fee to your balance. I've also asked a colleague to look at
your conversation…"). It is true by construction, and it says nothing it
can't back up.

## Results

Both setups ran the same 18 scenarios twice, each run against a freshly
seeded backend, on Qwen3 4B Instruct with automatic retrieval. The 18 include
two approval flows, where a human reviewer approves or rejects mid-way.
Full runs are in [agent-runs/](agent-runs/) (`step5-*`).

| | Passed (18) | Without the citation check | Approval flows completed | Mean time per conversation | Tokens | Model calls |
|---|---|---|---|---|---|---|
| Single agent (step 4), run 1 | 12 | 15 | 0 / 2 | 14.7 s | 6.9k | 2.1 |
| Single agent, run 2 | 12 | 15 | 0 / 2 | 17.4 s | 6.9k | 2.1 |
| **Team, run 1** | **14** | **17** | **2 / 2** | 22.4 s | 7.9k | 2.7 |
| **Team, run 2** | **14** | **17** | **2 / 2** | 23.5 s | 7.5k | 2.6 |

Triage sent every conversation to the right specialist (18/18): 17 by the
model and 1 by the safety rule (the account takeover).

### Where the team won

- **Approvals.** The single agent requested approvals but couldn't continue
  once a human decided: the refund never happened, and in the goodwill case
  it didn't even ask. The team paused, resumed after the decision, and
  completed the refund. For the rejection, it explained politely without
  quoting the reviewer's internal note ("SLA", "GW-7781").
- **The locked account.** An earlier team run told the customer to "contact
  our support team directly". The new check that catches that phrasing
  sends the reply back, and the agent then escalated as it should.

### What it costs

The team takes about 40% longer per conversation (23 s against 16 s) and
uses about 10% more tokens and model calls. The extra comes from the triage
call and the follow-up after an approval. Its specialists' prompts and tool
lists are smaller, which saves some tokens per call but not enough to offset
the extra calls with a model this size. If latency matters more than
approvals, the single agent stays a reasonable choice. Both are available
(`--team`).

### Still failing, in both setups

- **Citations** (3 FAQ scenarios): the facts are right in every run; the
  model just doesn't list its sources. Code records what was consulted.
- **Data deletion** (all 4 runs): the reply invents a requirement ("you
  would need to first close your account") and doesn't escalate to privacy.
  This is the clearest case for an LLM judge (step 6). No rule-based check
  can tell that a sentence contradicts its source.

### Found while reading these runs

- **The grounding checks held up as designed.** After an approved refund,
  the follow-up invented "1-2 business days" twice. It was stopped, and the
  truthful hand-over told the customer what had actually happened ("I've
  refunded the fee to your balance…").
- **A false positive, fixed after these runs.** A reply quoting a
  transaction date ("on 2026-10-29") was flagged as an invented number,
  because the date came from an ISO timestamp (`2026-10-29T12:00:00Z`) and
  the rule that skips ids treated the `29` in `29T12` as part of one. The
  customer still got a truthful hand-over, but it shouldn't have happened.
  Timestamps are now split before checking (tested).
- **Before these runs, a silent index failure**
  ([rag.md](rag.md#incident-an-index-that-looked-healthy-and-returned-nothing))
  made a first set of four runs invalid. They were discarded, the index was
  rebuilt, and self-checks were added so it can't happen silently again.

**Caveats.** As in step 4:
- The scenarios are the development set.
- Runs at temperature 0 repeat closely (the two team runs differ only in
  how many drafts were held back), so two runs show stability, not
  significance.
- Step 6 adds held-out cases, repeated runs and an LLM judge.
