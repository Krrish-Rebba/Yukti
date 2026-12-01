# Yukti Output Iteration Master Log (`outputs_iter`)

Longitudinal record of all physical model adaptation iterations, benchmark deltas, hardware footprints, and promotion/rollback states. Append a new row for every subsequent case study.

| Iter / Case Study | Version ID | Approved IDs | Epochs / Seed | Loss (`start -> end`) | Novel PPL (`base -> adapted`) | Control PPL (`base -> adapted`) | Peak VRAM | Gate | Final State | Iter Artifact |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Smoke Gate** | `gpu-smoke-v1` | `1..6` | 1 step / — | `2.2226` | — | — | `405.9 MiB` | N/A (smoke) | Non-promotable | `models/checkpoints/gpu-smoke-v1/manifest.json` |
| **Curated Sci v1** | `v1` | `1..6` | 3 / — | `2.5894 -> 2.4265` | `13.4794 -> 10.6821` (`-20.75%`) | `7.1419 -> 6.7560` (`-5.40%`) | `422.7 MiB` | `PASSED` | `active` (after `v2->v1` rollback) | `models/checkpoints/v1/manifest.json` |
| **Curated Sci v2** | `v2` | `1..6` | 3 / `42` | `2.5912 -> 2.4350` | `13.4794 -> 10.7790` (`-20.03%`) | `7.1419 -> 6.7737` (`-5.16%`) | `422.7 MiB` | `PASSED` | Rolled back to `v1` | `models/checkpoints/v2/manifest.json` |
| **CS01 (JWST)** | `e2e-v1` | `1` (`#2` rejected) | 5 / `42` | `2.3237 -> 2.2407` | `10.2133 -> 9.1825` (`-10.09%`) | `7.1419 -> 7.0584` (`-1.17%`) | `415.8 MiB` | `PASSED` | Rolled back to Base | `case_studies/CS01/outputs_iter_CS01.json` |
| **CS02 Stage 1** | `cs02-v1` | `1` (paragraph) | 10 / `42` | `2.5560 -> 2.3134` | `12.8836 -> 9.8026` (`-23.91%`) | `7.1419 -> 6.9579` (`-2.58%`) | `516.3 MiB` | `PASSED` | `inactive` (superseded) | `case_studies/CS02/outputs_iter_CS02.json` |
| **CS02 Stage 2** | `cs02-v2` | `1, 2` (session s1) | 10 / `42` | `2.6431 -> 2.1511` | `13.8223 -> 8.1447` (`-41.08%`) | `6.9579 -> 6.6714` (`-4.12%`) | `516.3 MiB` | `PASSED` | `active` | `case_studies/CS02/outputs_iter_CS02.json` |
