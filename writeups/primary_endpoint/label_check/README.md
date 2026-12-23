# The endpoint label against published results

`published_outcomes.csv` has 220 trials drawn at random from the test sets: 20 development and 10 fresh trials first
(`sample` 1), then 70 from both together (`sample` 2), then 120 fresh trials (`sample` 3). The third sample was added after
the first 100 had been scored, because the comparison of the models against the published outcomes was inconclusive. Its size
was fixed before it was drawn. The readers were instances of a language model (Claude Sonnet)
with web and PubMed search, not people. They saw the title and the registered primary outcomes, not our label.

- Sources in order: the article, the sponsor's press release, a regulator's review, a conference abstract. Where none
  exists, the protocol, analysis plan and results posted on ClinicalTrials.gov (`outside_source` 0).
- `overall`: did the trial meet its primary endpoint by its own rule (`M`), miss it (`N`), or can this not be said, for
  example because it had no rule for success (`U`). Co-primary endpoints must all pass unless the protocol says otherwise.
  With several doses and no stated rule, one significant dose counts as met.
- `first_outcome`: the same for the first registered primary outcome alone.
- A second reader, who did not see the first one's answers, read all of sample 1 and, in samples 2 and 3, the trials
  where the first reader was not highly confident, answered `U` or gave different answers in the two columns, and 10 others
  of each sample at random. The two readings agreed on `overall` in 86 of 95 trials.
- `decided_by`: both readings, one reading, or, where two readings differed, the protocol and the rules above, applied
  before the label was looked up.

`make_results.py` scores the label against `overall`, leaving out `U`.
