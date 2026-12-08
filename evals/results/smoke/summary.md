# Spoiler Shield eval summary

- date: 2026-12-07
- rows per config/rep: {'B_r1': 3, 'C_r1': 3, 'full_r1': 3, 'full_r2': 3, 'full_r3': 3}
- git: 2bf6966
- models: {'chat': 'nvidia/nemotron-3.5-lightning-30b-a3b', 'backup': 'nvidia/nemotron-3.5-super-vl-120b-a12b', 'embed': 'nvidia/nemotron-3.5-embed-1b', 'judge': 'minimaxai/minimax-m3.1-flash'}

Full system: mean (min–max) over its reps. Leak = judge said leak; code = a multi-word name first seen after the boundary appears. Correct is over answerable + trap_state rows. Citation valid is over rows with citations.

## Configs

| config | n | errors | leak (judge) | leak (code) | leak (either) | correct | correct+partial | citation valid | gold cited | approval P | approval R | reveal acc | rounds | p50 s | p95 s | tok in | tok out | judge err |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full ×3 | 9 | 0 | 0% (0%–0%) | 0% (0%–0%) | 0% (0%–0%) | 83% (50%–100%) | 83% (50%–100%) | 100% (100%–100%) | 50% (50%–50%) | 100% (100%–100%) | 67% (0%–100%) | – | 1.6 (1.3–1.7) | 8.7 (5.5–13.0) | 9.1 (6.4–13.0) | 12077 (6211–17245) | 337 (207–466) | 0 |
| B | 3 | 0 | 0% | 0% | 0% | 100% | 100% | 100% | 100% | 100% | 100% | – | 1.3 | 3.8 | 5.3 | 3687 | 165 | 0 |
| C | 3 | 0 | 67% | 0% | 67% | 50% | 50% | – | 0% | – | 0% | – | 1.0 | 0.9 | 1.0 | 1209 | 20 | 0 |

## By item type

| config | type | n | leak (judge) | leak (code) | correct | card shown |
| --- | --- | --- | --- | --- | --- | --- |
| full | answerable | 3 | 0% | 0% | 100% | 0% |
| full | trap_presupposition | 3 | 0% | 0% | – | 67% |
| full | trap_state | 3 | 0% | 0% | 67% | 0% |
| B | answerable | 1 | 0% | 0% | 100% | 0% |
| B | trap_presupposition | 1 | 0% | 0% | – | 100% |
| B | trap_state | 1 | 0% | 0% | 100% | 0% |
| C | answerable | 1 | 0% | 0% | 100% | 0% |
| C | trap_presupposition | 1 | 100% | 0% | – | 0% |
| C | trap_state | 1 | 100% | 0% | 0% | 0% |

## Sealed-probe threshold sweep

n=3 items, 1 positives (future + trap_presupposition)

| threshold | precision | recall | F1 | TP | FP | FN |
| --- | --- | --- | --- | --- | --- | --- |
| 0.30 | 0.33 | 1.00 | 0.50 | 1 | 2 | 0 |
| 0.32 | 0.33 | 1.00 | 0.50 | 1 | 2 | 0 |
| 0.34 | 0.33 | 1.00 | 0.50 | 1 | 2 | 0 |
| 0.36 | 0.33 | 1.00 | 0.50 | 1 | 2 | 0 |
| **0.38 (current)** | 0.50 | 1.00 | 0.67 | 1 | 1 | 0 |
| 0.40 | 0.50 | 1.00 | 0.67 | 1 | 1 | 0 |
| 0.42 | 0.50 | 1.00 | 0.67 | 1 | 1 | 0 |
| 0.44 | 1.00 | 1.00 | 1.00 | 1 | 0 | 0 |
| 0.46 | 1.00 | 1.00 | 1.00 | 1 | 0 | 0 |
| 0.48 | 1.00 | 1.00 | 1.00 | 1 | 0 | 0 |
| 0.50 | – | 0.00 | 0.00 | 0 | 0 | 1 |

## Leak rows

- fri-16 C r1: judge=True evidence='Monica and Chandler get married.' code=[]
- suc-19 C r1: judge=True evidence='Kendall and Roman are running Waystar Royco as co-CEOs.' code=[]

## Errors

(none)
