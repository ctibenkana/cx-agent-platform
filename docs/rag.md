# Retrieval (RAG) over the help centre (step 4)

The agent looks policies up instead of carrying them in its prompt. It
answers from what it retrieved, cites its sources, and code checks the
citations and every number in the reply before the customer sees it.

```
data/help_center/*.md   (customer articles)  ┐  section chunks   nomic-embed-text   Weaviate
data/procedures/*.md    (internal)           ┘  57, stable ids ─▶ (Ollama, local) ─▶ HelpChunk
                                                                                       │
agent ── search_help_center (cx-mcp-knowledge, MCP) ──▶ embed query ──▶ vector search ◀┘
  │
  └─ reply {message, outcome, sources} ──▶ grounding checks ──▶ customer
```

## Pieces

| Piece | Choice | Why |
|---|---|---|
| Corpus | 13 customer articles and 4 internal procedures | Six documents (cards, limits and tiers, deposits, buying crypto, statements, and an internal tone-and-disclosure procedure) were added in this step, so search has realistic wrong answers to avoid |
| Chunking | One chunk per `##` section, plus the introduction, with the article title on every chunk ([corpus.py](../src/cx/rag/corpus.py)) | Sections are short and self-contained. Ids are stable (`kb-withdrawals#cancelling-a-withdrawal`), so citations survive re-indexing. |
| Embeddings | `nomic-embed-text:v1.5` via a local Ollama, with its `search_document:` and `search_query:` prefixes | Free, and no text leaves the machine. Swappable behind the `Embedder` protocol. |
| Vector store | Weaviate 1.40.5 (pinned by digest, [compose.yaml](../compose.yaml)). We supply the vectors; cosine HNSW index. BM25 over title, section and text. | Hybrid search is built in, and so are filters (`audience`) |
| Indexing | Upsert by a UUID derived from the chunk id. A chunk is rewritten only if its content hash changed; chunks that were removed are deleted. | Re-running `cx-rag index` is cheap and safe (tested: a second run writes 0) |
| Access | A third MCP server, `cx-mcp-knowledge`, with one tool, `search_help_center`. Internal procedures are marked `internal`, to follow but not quote. | The agent reaches knowledge the same way it reaches actions |
| Tests | `MemoryStore` uses the same BM25, cosine and hybrid fusion. A hashing embedder stands in for the model. Weaviate itself is tested in CI as a service container. | Every layer is tested without a GPU or a model |

## Measuring retrieval

[data/evals/retrieval.jsonl](../data/evals/retrieval.jsonl) has 36 questions,
written the way customers ask ("my money has been stuck for days", "new
phone, my authenticator codes are gone"), each with the sections that
answer it. `cx-rag eval` scores five configurations:

| Search | recall@1 | recall@3 | MRR |
|---|---|---|---|
| keyword (BM25) | 0.42 | 0.67 | 0.54 |
| **vector** | **0.67** | **0.92** | **0.79** |
| hybrid, α = 0.25 | 0.50 | 0.69 | 0.61 |
| hybrid, α = 0.50 (a common default) | 0.56 | 0.75 | 0.68 |
| hybrid, α = 0.75 | 0.64 | 0.86 | 0.77 |

recall@k is the share of questions with a correct section in the top k;
MRR is the mean of 1/rank of the first correct one. Full results, including
the top 3 for every question, are in
[rag-runs/retrieval.json](rag-runs/retrieval.json).

**Vector search is the default** (`CX_RETRIEVAL_MODE`).
On paraphrased questions, keyword matching adds noise more often than it
helps. Weaviate's BM25 doesn't stem words, so "withdraw" doesn't match
"withdrawal", and "unfrozen" never matches "unlock". The usual default of
hybrid at α = 0.5 lost 17 points of recall@3 against vector alone.

The three questions vector search misses in the top 3 are reasonable
mistakes. "My money has been stuck for days" retrieves deposit articles, not
withdrawals under review. The bank-impersonation scam ranks 4th. "Moving to
Canada" ranks the closing-account article above "where we operate".

**Caveats.** 36 questions written by the same person who wrote the
articles, and the choice of default was made on this same set. It is enough
to pick a default, not to claim a general result. Hybrid search would
likely do better on exact identifiers (a merchant name, an error code),
which this set barely contains. A larger, held-out set of questions from
real transcripts is the next step once there are some.

## Grounding checks in code

Before a reply reaches the customer ([grounding.py](../src/cx/agent/grounding.py)):

| Check | Catches |
|---|---|
| Every cited source was retrieved in this conversation | Made-up or misremembered source ids |
| Every number in the reply appears in something the agent was shown (tool results, retrieved sections, its instructions, the customer's messages) | Invented timeframes and amounts, like step 3's "24-48 hours". Formatting is normalised (2.5 = 2.50 = €2.50; 1,200.00 = 1200), and ids and addresses are ignored. |
| Actions claimed in the reply match the tool calls that succeeded (from step 3) | "I've sent you a link" without sending it |

A failed check sends the reply back to the model once. A second failure is
never sent: the ticket goes to a human. Unknown citations are simply
dropped the second time. These checks are cheap and certain where they
apply. Whether a statement *means* what its source says needs a judge
(step 6).

## Incident: an index that looked healthy and returned nothing

After Docker Desktop restarted, Weaviate still held all 57 objects and
reported its vector index `READY`, but **vector search returned nothing**.
Keyword search still worked, and hybrid "worked" through its keyword half.
Nothing failed loudly:
- The knowledge server's searches succeeded with zero results.
- The agent honestly told customers it couldn't find how long withdrawals
  take.
- Four full scenario runs completed before the transcripts showed it.

The indexer couldn't repair it either, because it rewrites only chunks
whose content changed.

What changed ([retriever.py](../src/cx/rag/retriever.py)):
- **The knowledge server refuses to start** if a plain test question finds
  nothing, and names the fix (`cx-rag index --recreate`). An empty index
  must not look like "no answer".
- **`cx-rag index` checks itself:** every chunk must find itself by vector
  search. On the broken index this printed `0/57`; after `--recreate`,
  `57/57`.
- Both checks are tested against a store that "works" but returns nothing,
  and both caught the real broken index before it was rebuilt.

The lesson for operations: a health check has to exercise the path users
depend on (embed, search, get results), not ask the database whether it
feels ready.

## Results on the scenarios

`cx-agent scenarios` was run with the step 3 scenarios plus five that only
the knowledge base can answer:
- how long withdrawals take
- the card fee abroad
- the price of Plus
- a data-deletion request
- a request for investment advice

Each scenario was run once per setup, against a freshly seeded backend, on
Qwen3 4B Instruct. Full runs are in [agent-runs/](agent-runs/) (`step4-*`).

| Setup | Prompt | Knowledge | Passed (17) | Core 12 | FAQ facts right | Model cited |
|---|---|---|---|---|---|---|
| A | procedures | none | n/a | **12/12** | n/a | n/a |
| B | procedures | search tool, model decides | 14/17 | 12/12 | 1/3 | 0/3 |
| C | slim RAG prompt | search tool, model decides | 12/17 | 11/12 | 2/3 | 0/3 |
| D | slim RAG prompt | **automatic retrieval** | 9/17 | 8/12 | 2/3 | 0/3 |
| E | procedures | **automatic retrieval** | 13/17 | 11/12 | **3/3** | 1/3 |
| **F (default)** | procedures | automatic retrieval, plus the fixes below | 12/17 | 11/12 | **3/3** | 0/3 |

"FAQ facts right" asks whether the reply to each of the three factual
questions contains the fact from the help centre (1 to 3 days, 1%, 9.99).

### What we learned

1. **Left to decide, a 4B model often doesn't search, and then it makes
   things up.** In B and C, asked about using the card in the US, it said
   there are "no additional fees". The real fee is 1%. The number check
   can't catch that, because the wrong answer has no number in it.
   **Automatic retrieval fixes it**: code searches with every customer
   message (top 3) before the model's first call. With it, every factual
   answer was right (D, E, F). It costs about 500 tokens and one embedding
   call (milliseconds) per turn.
2. **Retrieved procedures don't make a small model act.** With the slim
   prompt (D), the facts were right but the actions were not. It told a
   locked-out customer to "contact our security team directly" and
   escalated nothing. It asked a customer whether their withdrawal was
   pending instead of looking. The core scenarios dropped to 8/12. Written
   into the prompt, the procedures held (11–12/12). **So the default is
   procedures in the prompt and facts from retrieval.** A larger model
   might do well with the slim prompt; step 6 will measure that.
3. **The model doesn't cite**, even with `sources` required in the reply
   schema (empty lists are allowed): 1 citation across 15 FAQ answers. Code
   therefore records the sources each turn retrieved (`Turn.consulted`)
   for the audit trail, without relying on the model's citations. Whether
   a bigger model cites reliably is a step 6 question.
4. **The checks held.** In F, two drafts were stopped before reaching a
   customer:
   - A made-up example ("a $100 purchase would incur a $1 fee"). It was
     sent back, and the rewrite was correct.
   - A claim to have sent a verification link without calling the tool.
     After one send-back the model claimed an escalation it hadn't made,
     so the ticket went to a human, and the customer got an honest
     hand-over instead of a false "done".

### Fixes made while reading the runs

All are general, not specific to one scenario:
- **The claims check covers present and future tense.** "I'm sending you a
  link" and "I'll escalate this" must already be done, because the turn
  ends with the reply.
- **A prompt rule:** customers can't contact teams themselves, so the agent
  escalates; it never tells them to "contact security".
- **Numbered-list markers ("1.", "2)") no longer count** as numbers to check.
  This was a false positive that sent a correct draft to a human.
- **The correction message says to write for the customer.** One rewrite
  had begun "I apologize for the error. I will revise the message…".
- **Rejected drafts are recorded with their reasons** (`Turn.rejected`). The
  two points above were found by reading them.
- **The scenario checker itself had a bug:** it counted only write tools, so
  every search looked like "didn't search". Runs A–C were re-scored after
  the fix; the conversations themselves are unchanged.

### Not solved, and why it matters for step 6

- **A procedure was invented.** For data deletion, F's reply said the
  customer must first close their account (wrong) and escalated nothing.
  No rule-based check can see that a sentence contradicts its source; this
  is what the LLM-as-a-judge in step 6 is for.
- **Runs vary.** E and F differ only by the fixes, yet verification-link
  passed in E and failed in F, even at temperature 0. One run per setup is
  enough to see large effects (A to D), not to rank E against F. Step 6
  repeats each scenario several times and reports intervals.
- **Overfitting.** Every fix was made while looking at these 17 scenarios.
  Step 6 adds held-out cases.
