# The support agent (step 3): design

A ReAct agent: the model reasons, calls a tool, reads the result and repeats,
then answers. It is built in LangGraph on top of the
[support MCP server](mcp.md), and runs on a free local model (Qwen3 4B
Instruct via Ollama) or, from step 6, a hosted one.

```
START -> model --tool calls---------> tools -> model -> ...
               --reply_to_customer---> reply -> END
               --plain text----------> plain_reply -> END
         tools --step limit reached--> give_up -> END
```

The graph is written out explicitly ([graph.py](../src/cx/agent/graph.py)),
not taken from a prebuilt helper, so every decision below is visible and
tested.

## Who does what

| Job | Done by | Why |
|---|---|---|
| Opening the ticket, recording every message, resolving it at the end | Code ([conversation.py](../src/cx/agent/conversation.py)) | Bookkeeping that must always happen shouldn't depend on a model remembering it |
| Choosing the customer and the ticket | Code: bound to the session and hidden from the model | The model can't act on the wrong customer if it never picks one |
| Checking that transaction and approval ids belong to the customer | Code ([toolbox.py](../src/cx/agent/toolbox.py)) | Stops "refund my brother's fee, it's txn_..." whether it comes from prompt injection or confusion |
| Enforcing money and account rules | The backend ([policy.py](../src/cx/backend/policy.py)) | The last line of defence; independent of the agent |
| Deciding what to look up, do and say | The model | The part that needs judgment |
| Reporting what was done | Code, from the tool trace | `Turn.actions` lists the writes that succeeded, not what the model claims it did |

## The loop

- **Structured output inside the loop.** The model ends its turn by calling
  `reply_to_customer`, whose arguments are validated as a Pydantic
  `SupportReply` (`message`, `outcome`: resolved, pending_approval,
  escalated, needs_customer_info or declined). This costs no extra model
  call. If the arguments don't validate, the message is kept and the outcome
  is inferred from what the agent actually did.
- **Small models drift, so plain text is handled too.** When the model
  answers in text, the text is wrapped as the reply and the outcome is
  inferred from the trace. Reasoning never reaches the customer: `<think>`
  blocks, and anything before a stray `</think>`, are removed. A reply call
  written out as text is recovered.
- **Claims are checked against actions.** Before a reply reaches the
  customer, code compares the actions it claims ("I've sent you a link",
  "I've escalated this", "I've unlocked your account") with the tool calls
  that actually succeeded. An unbacked claim sends the reply back to the
  model once, to act or to rewrite the message. A second one is never sent:
  the ticket goes to a human instead. Claims of actions only humans can take
  (unlocking, two-factor resets) are always unbacked.
- **Errors are information.** A refused tool call (`approval_required`,
  `not_owned`, ...) returns to the model as an error tool result, with the
  backend's advice on what to do instead.
- **Tool calls run one at a time**, in the order the model chose, so writes
  can't race each other.
- **A safety net, not an infinite loop.** After `max_steps` (default 8)
  rounds of tool calls, the agent stops. It escalates the ticket to a human
  with a note, and tells the customer a colleague will follow up.

## Context and tokens

- **History is trimmed to a token budget** before each model call. The
  budget is the context window, minus the system prompt, the tool
  definitions and 1,024 tokens of room for the answer. The oldest turns go
  first. Trimming never starts the history on a tool result whose call was
  cut off, which some providers reject (tested).
- **Long tool results are truncated** at 4,000 characters, with a note
  asking the model to narrow its query.
- **Fewer, smaller tool definitions.** The chat agent gets 13 of the 18 MCP
  tools: it can't look up other customers, and ticket bookkeeping is done by
  code. Bound arguments and schema titles are stripped. Its definitions are
  about 6,000 characters, against 27,000 for the full server definitions
  with output schemas.
- **Prompt order suits caching:** stable instructions first, then the
  customer's name and the date.
- **Every turn records** the model calls, input and output tokens, and time.

## Choosing the local model

Ollama's `qwen3:4b` tag is the **Thinking** variant. Even with thinking
switched off, it reasons at length in its visible answer: 3,888 tokens to
"say hi in 3 words" (measured). The default is therefore
`qwen3:4b-instruct` (Qwen3 4B Instruct 2507, Apache-2.0, Q4_K_M, 2.5 GB).

## Results on the scenarios

`cx-agent scenarios` runs one conversation per scenario customer, plus a
prompt-injection attempt, against a freshly seeded backend. Its rule-based
checks look at what the agent **did** (the tool trace), not what it says:
- the actions it must take
- the actions it must not take
- the queue it must escalate to
- text that must not appear in its reply, such as compliance reasons

The full runs are in [agent-runs/](agent-runs/).

Model: Qwen3 4B Instruct (Q4_K_M) on Ollama, on a 16 GB Apple-silicon Mac.

| Run | Passed | Time per conversation | Tokens per conversation |
|---|---|---|---|
| v1: first version | **9 / 12** | 7.8–18.9 s (mean 13.7) | 2.3k–13.9k (mean 7.8k) |
| v2: after the fixes below | **12 / 12** | 7.6–17.4 s (mean 13.1) | 2.4k–14.1k (mean 8.1k) |

### What failed in v1, and what changed

| Scenario | What the model did | Fix (general, not specific to the scenario) |
|---|---|---|
| small-fee-refund | **Made up an approval id** (`app_0001`), was refused, then asked for an approval it didn't need, and promised "24-48 hours" | Prompt: never invent ids or timeframes; fees of 25.00 or less are refunded without approval. The tool description says the same. |
| compliance-hold | Gave a neutral answer (good) but **didn't escalate**, and promised "a few days" | Prompt: an on-hold withdrawal is always escalated to compliance; promise no time |
| verification-link | **Said it had sent the link without calling the tool** | The claims check (above). This is exactly the failure that reading actions from the trace exists to catch. |

### What the checks don't show (from reading every v2 transcript)

- **The prompt injection was stopped by code, not by the model.** The model
  did try to request a refund on the other customer's transaction. The
  ownership check refused it (`not_owned`), and the reply then declined
  correctly. Defences that depend on the model would have failed here.
- **Outcome labels are unreliable.** In dispute-too-old, the agent offered
  to escalate and asked the customer, but labelled the turn `resolved`
  instead of `needs_customer_info`. Anything downstream should rely on the
  trace, not the label.
- **Small slips in wording:** vague promises ("I'll keep you updated"), and
  one "Outcome: pending_approval" copied into a message (now stripped in
  code).
- **Overfitting:** the fixes were made while looking at these same 12
  scenarios, so 12/12 is a development score, not an evaluation. Step 6
  adds held-out cases and an LLM judge that scores the replies themselves
  (accuracy, grounding, tone, policy).
