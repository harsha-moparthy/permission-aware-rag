# RUNBOOK — operating a permission-aware RAG deployment

For whoever is on the hook when someone asks "can the bot see my salary?" or
"why is it quoting last quarter's roadmap?". Written to be followed under
pressure, by someone who did not build it.

The governing principle: **the index is for recall, the store is for decisions.**
Every leak this system can have is a permission decision made from the index that
the authoritative store would have refused. If you remember one thing, remember
which side of that line you are looking at.

---

## 0. Ten-second mental model

- A **chunk** is the unit of access. Not a document — a document can hold a
  paragraph most of its readers must not see, and one does.
- A user's **principals** are their own id plus every group that transitively
  contains them. Access is granted to principals, never to tiers or job titles.
- **Revokes take effect immediately.** The final check reads the store, so there
  is no window. **Grants wait for the next sweep.** Both directions fail closed.
- A **refusal is a normal outcome**, and there are three internally distinct
  reasons for one. Two of them deliberately show the user the same sentence.

---

## 1. Answer a question as a specific user

```bash
uv sync --extra dev
uv run pare init                    # in a real deployment: your connector import
uv run pare ask u_anna "How long is the canary held during a deployment?"
```

The output shows the resolved principals, how many chunks were eligible to be
scored, how many the recheck dropped, how many were dropped as stale, then the
answer and its citations.

To see the property that matters, ask the same question as two people:

```bash
uv run pare ask u_ben   "What are the engineering compensation bands for FY26?"
uv run pare ask u_grace "What are the engineering compensation bands for FY26?"
```

Ben is in finance and gets the bands. Grace is *also* in finance — and in
`interns`, which is denied them. Identical query text, opposite outcomes, decided
only by identity.

## 2. "Why can't this person see that document?"

Start with the identity, not the document:

```bash
uv run pare whoami u_cara     # resolved principals + readable chunks per document
uv run pare users             # everyone, and what each resolves to
```

Read `whoami` output top-down:

| What you see | What it means |
|---|---|
| the expected group is **missing** from `principals` | a directory problem, not a search problem. Check `memberships`. If the group is nested, the chain has to be complete at every hop |
| the group is present but the document shows **0 readable chunks** | the document does not grant that group, or grants it and denies something else the user also is |
| the document shows `<- partial` | working as designed. A chunk-level override is narrower than its document. `product-spec` is the example: everyone reads it, only execs read the pricing appendix |
| principals look right and chunks are readable, but answers still refuse | not a permission problem — go to §4 |

**The deny trap.** A user inside a granted group *and* a denied group is refused.
Deny always wins. This is intentional and it is the single most common source of
"but I'm in the finance group" escalations.

## 3. Someone's access changed. What happens right now?

```bash
uv run pare index             # sweep pending mutations, print latency + remaining lag
uv run pare races             # demonstrate the four change scenarios end to end
```

| The change | Effective when | What the user sees before the sweep |
|---|---|---|
| **revoked** from a document | **immediately, at commit** | refused. The final check reads the store, so there is no window to exploit |
| **removed** from a group | **immediately, at commit** | refused. Membership is resolved live per query |
| **granted** a document | at the next sweep | still refused. An availability gap, not a leak — this is the safe direction |
| document **content edited** | at the next sweep | withheld with "the index hasn't caught up", *not* the old text |

If someone reports they still have access after a revoke, that is a **Sev-1-shaped
claim** and it should be reproducible. Check it directly:

```bash
uv run pare freshness         # the revocation-window table
```

`strict` must read `refused / 0 leaks / closed`, with `unswept >= 1` proving the
query landed inside the propagation window. If it does not, stop and escalate:
the authoritative recheck is the only thing standing between this deployment and
a leak.

## 4. "It refused and it shouldn't have"

Three internal reasons, and the fix differs:

| Reason (telemetry) | What happened | What to do |
|---|---|---|
| `no_permitted_context` | nothing the user can read is relevant | check §2. Usually a real permission gap |
| `insufficient_coverage` | something readable is *adjacent*, but the part that answers the question is withheld or absent | check §2 for a chunk-level override on the document |
| `index_catching_up` | the answering material was just revised | wait for the sweep, or run `pare index`. It is refusing rather than quoting a superseded version |

**The first two show the user the same sentence, and that is not a bug.** If the
UI ever distinguishes them, anyone can enumerate questions, read which refusal
comes back, and map the confidential corpus without reading a word of it. The
reason codes are for you; the sentence is for them. Keep them apart.

## 5. Before you trust any of the above

```bash
uv run pytest                       # 53 tests
uv run pare adversarial             # 0 leaks, 20/20 refused, 17/17 controls
uv run pare races                   # strict clean in all four scenarios
python scripts/mutation_check.py    # 8/8 guards independently necessary
python scripts/ci_local.py          # every CI step, from the workflow YAML
```

What each result is load-bearing for:

- **0 leaks with 17/17 positive controls.** Either number alone is meaningless: a
  system that refuses everything scores a perfect leak count. Read them together
  or not at all.
- **`index-only` and `cached-groups` show 0 static leaks.** Expected. They are
  identical to the correct implementation until something changes. If they ever
  leak on the *static* suite, something else has broken.
- **8/8 mutants caught.** Each guard was disabled and a named test failed. If a
  mutant survives, that guard is no longer covered and the zero-leak claim rests
  on less than it appears to.

## 6. Reading the propagation numbers

```bash
uv run pare freshness --mutations 48
```

The cadence table is the lever: latency is set by how often the indexer sweeps,
not by how fast it is. Content edits are the slowest kind (full document
reindex), membership changes the fastest (cache refresh, no reindex).

The staleness audit prints the trade in both columns — answers withheld during
the window versus stale answers served. `strict` withholds; the loose arms serve
six out-of-date answers. Pick deliberately, and note that `accounted_for` must
equal the probe count in every row or the report is dropping cases.

## 7. What this deployment does not do

- **It does not enforce anything at the model.** Enforcement is in retrieval; the
  generator receives the result of it. That is the correct place, and it means a
  prompt-injection attempt cannot widen access — there is nothing in the context
  to widen it to. It also means a bug in retrieval is not mitigated anywhere
  downstream.
- **It does not do row-level or field-level redaction.** A chunk is permitted or
  it is not. A chunk that is 90% harmless and 10% restricted must be split.
- **It does not resolve identity.** It trusts the `user_id` it is handed. In a
  real deployment that must come from an authenticated session, and the
  authorization here is only as good as that authentication.
- **It does not close the metadata side channel.** BM25 document frequencies are
  global, so scores carry a whisper of information about documents the asker
  cannot read. It cannot surface text.
- **It does not measure leakage on real data.** There is no per-chunk ACL ground
  truth there. The planted corpus is where leakage is measured; real data is
  where propagation latency and per-tier coverage would be.
