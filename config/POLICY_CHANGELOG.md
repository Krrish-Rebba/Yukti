# Governance Policy Change Log

This append-only record accompanies `policies.json`. Do not edit an existing
policy in place: add a new policy ID, describe the superseded policy, explain
the impact, and update tests before using it for intake.

## 2026-11-28 - research-default-v1

- **Change:** Initial local-first research policy.
- **Rules:** Source and evidence are required review signals; minimum trust is
  0.50; human approval remains mandatory; approved items may be exported for
  training.
- **Reason:** Establish an explicit, reproducible policy baseline for the
  curated introductory-science pilot.
- **Impact:** New candidates store this complete policy snapshot. Existing
  records receive the equivalent default snapshot through safe migration.

## 2026-11-28 - research-default-v2

- **Change:** Adds a policy-controlled source-type allow-list and sensitive
  content blocker.
- **Rules:** Only `https` and `doi` sources pass source-type triage; likely
  email addresses, credential assignments, and private-key markers are blocked
  pending removal and human review.
- **Reason:** Keep the science pilot's evidence sources inspectable and prevent
  accidental intake of personal or secret material.
- **Impact:** This is opt-in. The CLI continues to default to
  `research-default-v1`, so existing workflows retain their behavior. New v2
  candidates store the added rules in their immutable snapshot.
