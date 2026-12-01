# Refinement Worklog — Step 5

**Draft:** `workspace/drafts/paper.tex`
**Snapshot before iteration 1:** `workspace/refinement/iter1_snapshot.tex`
**Iterations run:** 1 (accept)

## Integrity gate (pre-refinement)

| Gate | Result |
|---|---|
| `validate_inputs.py` | PASS |
| `check_idea_density.py` | PASS (3,275-word idea; 17 tables; 1,277 numeric values) |
| `validate_consistency.py` | PASS |
| `validate_outline.py` | PASS (11 figures, 3 related-work clusters, 7 sections) |
| `orphan_cite_gate.py` | PASS — 41 cited keys, all present in `refs.bib` |
| `latex_sanity.py` | PASS — 0 structural errors, 53 style warnings (table `&`, escaped `%`) |
| `anti_leakage_check.py` | PASS — no names, affiliations, emails, or repository URLs |
| `claim_evidence_gate.py` | PASS — 87 claims, 86 supported, 0 unsupported, 1 attributed |

## Peer-review pass — findings and fixes

1. **Terminology drift.** Two uses of "restriction" for the CST bounds conflicted
   with the frozen term "constraint" (guidelines: one name per concept).
   *Fix:* replaced both with "constraint".
2. **Claim discipline in §5.3.** The improvement percentages were reported
   without naming the evaluation condition. *Fix:* "the fixed-angle section
   improvements are ..." and the ladder caption now states that the improvement
   column is the fixed-angle section gain.
3. **Float/page audit.** All 11 figures are included; all 20 figure/table labels
   are referenced; no dangling references; no overfull boxes; 0 LaTeX errors.
4. **Number audit.** Every quantitative claim in the draft is corroborated by
   `experimental_log.md`; the only attributed value is the 95% bootstrap
   interval, which is a method parameter, not a result.

## Decision

Accept iteration 1. The fixes are local and do not change any result, claim, or
number. The snapshot is retained so the change is reversible.

## Known deviation from `conference_guidelines.md`

The main text is 12 pages, not the requested 8, because the manuscript keeps the
full five-figure results presentation and the ten-seed aggregate tables in the
main text. The user explicitly approved keeping the 12-page version "for now".
References occupy pp. 13–15 and the supplementary appendix pp. 16–19.
