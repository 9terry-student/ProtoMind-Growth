# Nonvoting reader stop after mandatory closure

A descriptive grouping completed in record_profile.json using only the sealed aggregate. A second, optional one-pass reader of recorded decisions, evidence_funnel.py (SHA-256 ace324374aca3440aff1a6a37f4cb5043ec87e2a6dcf2e5112c1970640efd46d), stopped after the first materialized fit. Its original empty stdout is retained under the explicit suffix .empty (0 bytes, SHA-256 e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855). Exit 1. No retries or inferred missing data.

Path-free excerpt from stderr:

    line 84: terms=[records(q) for q in d["lineages"]]
    line 47: assert fit["through"]==report["steps"][str(t)][1]
    KeyError: '312'

The missing lookup is in the auxiliary reader's report-step indexing, not a failed actor, incomplete formal ballot, or evidence that no contact occurred. This code is provenance for the stop, not a recommended reader. Do not substitute an auxiliary finding for the registered records.
