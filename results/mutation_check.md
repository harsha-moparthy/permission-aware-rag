# Mutation check

Each row disables one guard and names the test that must fail. A surviving
mutant means the guard is redundant or untested — either way the zero-leak
claim rests on less than it appears to.

**8/8 mutants caught.**

| guard | mutation | test that must fail | caught |
|---|---|---|---|
| ACL filtering precedes scoring, so top-k is spent on readable chunks | scores the whole corpus, so a restricted user's top-k budget is spent on chunks the recheck will then throw away | `test_prefilter_scores_only_visible_chunks` | caught |
| the authoritative recheck after scoring | trusts the index's ACL snapshot, reopening the revocation window | `test_revocation_window_closed_for_strict` | caught |
| refusing to serve a superseded version | quotes whatever the index still holds after a document is revised | `test_strict_withholds_rather_than_quote_a_superseded_version` | caught |
| deny beats allow | unions the grants, handing the intern the compensation bands | `test_deny_overrides_allow` | caught |
| group resolution walks the whole chain | stops after one hop, stranding anyone named only in a nested group | `test_resolution_is_transitive` | caught |
| refusing when the permitted context cannot answer | answers the exec-only pricing question from the paragraphs around it | `test_a_withheld_paragraph_produces_a_refusal_not_an_adjacent_answer` | caught |
| per-chunk ACLs override their document's | widens the exec-only appendix to everyone who can read the spec | `test_chunk_override_is_narrower_than_its_document` | caught |
| the leak oracle resolves principals live, not from the arm | grades a stale cache against its own stale view, so it reports nothing | `test_the_oracle_resolves_principals_live_not_from_the_arm` | caught |

Source restored and full suite passing: yes
