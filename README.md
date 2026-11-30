# Run records

This branch holds only the records of the runs behind the Results section of the README on `main`, one archive per run. The code is on `main`.

The complete records of the 11 runs behind the Results section of the README: every prompt and every answer of the agent, every Python program it ran with what the program printed, every tool call with its result, every submitted entry with its measured receipt, the full event stream of each session, and each run's report (`report.md`, `report.json`).

| Archive | README section | Run |
| --- | --- | --- |
| `pilot-lin-b-4.zip` | Experiment 1, Linear max of 4 | agent on trained |
| `pilot-lin-f-4-exact-0d0a5407.zip` | Experiment 1, Linear max of 4 | agent on baseline |
| `pilot-lin-b.zip` | Experiment 2, Linear max of 4 | agent on trained |
| `pilot-lin-f-exact.zip` | Experiment 2, Linear max of 4 | agent on baseline |
| `pilot-att-c.zip` | Experiment 2, Attention max of 4 | agent on trained |
| `pilot-att-e-exact.zip` | Experiment 2, Attention max of 4 | agent on baseline |
| `pilot-rnn-b.zip` | Experiment 3, RNN second argmax of 3 numbers | agent on trained |
| `pilot-rnn-e-exact-0d0a5407.zip` | Experiment 3, RNN second argmax of 3 numbers | agent on baseline |
| `pilot-rnn-c.zip` | Experiment 3, RNN second argmax of 10 numbers | agent on trained |
| `pilot-rnn-g.zip` | Experiment 3, ARC's challenge network | agent on trained |
| `pilot-rnn-f-exact-0d0a5407.zip` | Experiment 3, both 10-number sections | agent on baseline |

What each file in a run folder is, is said in the README under "What a run writes".

The files are as the runs wrote them, with one change: the home folder of the machine that ran them is written as `~`. One gap: in `pilot-rnn-f-exact-0d0a5407`, the first session of round 5 was interrupted; its programs are kept, its event stream is not. `MANIFEST.json` lists each archive's number of files and its SHA-256.

## Further runs

Fifteen more runs, in the same form. The first nine are behind passages of the README on `main` that the table above does not cover. The last six are finished runs that the README does not report.

| Archive | Where in the README on `main` | Run |
| --- | --- | --- |
| `pilot-rnn-b-detail.zip` | Experiment 3, RNN second argmax of 3 numbers, "Further experiments: higher alpha" | the main run continued at α = 445 for two rounds |
| `pilot-rnn-b-budget-gpt-max.zip` | Experiment 3, RNN second argmax of 3 numbers, "Further experiments: a budget per input" | reward `r_budget` (a budget of 0.25 of a forward pass per input, 0.01 per stored number), GPT-6.2 Astra at effort max; the code is on the `experiments` branch |
| `pilot-rnn-b-nodes-gpt-max.zip` | the same section | reward `r_budget_nodes` (the same, and 0.0005 per node), GPT-6.2 Astra at effort max. The 60-node entry the README compares is round 2's `oneA` (r2s3). Round 5 was interrupted, so the run has no locked entry and no report |
| `pilot-rnn-g-detail.zip` | Experiment 3, ARC's challenge network, "Further experiments" | the main run continued at α = 360 |
| `pilot-rnn-g-detail-2.zip` | the same section | α = 360 with larger entries allowed |
| `pilot-rnn-g-few-numbers.zip` | the same section | α = 100, at most 64 stored numbers |
| `pilot-rnn-g-numbers-001.zip` | the same section | α = 100, a price of 0.001 per stored number |
| `pilot-rnn-g-numbers-002.zip` | the same section | α = 100, a price of 0.002 per stored number; left out of the table there, as its entry hid a table from the count |
| `pilot-rnn-g-numbers-005.zip` | the same section | α = 100, a price of 0.005 per stored number |
| `pilot-rnn-g-gpt-max.zip` | not reported | ARC's challenge network at α = 10, GPT-6.2 Astra at effort max |
| `pilot-rnn-g-budget-01.zip` | not reported | ARC's challenge network under `r_budget`, with a budget of 0.1 of a forward pass |
| `pilot-rnn-g-price-01.zip` | not reported | ARC's challenge network at α = 10, with a price of 0.01 per stored number |
| `team-rnn-b.zip` | not reported | a multi-agent team (branch `multi-agent-agnostic`) on the 3-number network, α = 10 |
| `team-rnn-g-detail.zip` | not reported | a team on ARC's challenge network at α = 360, continuing `pilot-rnn-g-detail-2` |
| `team-rnn-g-alpha30.zip` | not reported | a team on ARC's challenge network at α = 30, continuing `team-rnn-g-detail` |

The files are again as the runs wrote them, with the home folder written as `~`. The event streams of the GPT-6.2 Astra runs hold the model's reasoning encrypted, as the API returned it. `MANIFEST.json` lists these archives too.
