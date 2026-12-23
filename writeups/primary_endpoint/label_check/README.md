# The endpoint label against published results

`published_outcomes.csv` has 100 trials drawn at random from the test sets: 20 development and 10 fresh trials first
(`sample` 1), then 70 from both together (`sample` 2). The readers were instances of a language model (Claude Sonnet)
with web and PubMed search, not people. They saw the title and the registered primary outcomes, not our label.

- Sources in order: the article, the sponsor's press release, a regulator's review, a conference abstract. Where none
  exists, the protocol, analysis plan and results posted on ClinicalTrials.gov (`outside_source` 0).
- `overall`: did the trial meet its primary endpoint by its own rule (`M`), miss it (`N`), or can this not be said, for
  example because it had no rule for success (`U`). Co-primary endpoints must all pass unless the protocol says otherwise.
  With several doses and no stated rule, one significant dose counts as met.
- `first_outcome`: the same for the first registered primary outcome alone.
- A second reader, who did not see the first one's answers, read all of sample 1 and, in sample 2, the trials where the
  first reader was not highly confident, answered `U` or gave different answers in the two columns, and 10 others at
  random.
- `decided_by`: both readings, one reading, or, where two readings differed, the protocol and the rules above, applied
  before the label was looked up.

`make_results.py` scores the label against `overall`, leaving out `U`.
