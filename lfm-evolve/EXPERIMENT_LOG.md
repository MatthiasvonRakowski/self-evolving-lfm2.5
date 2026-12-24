# Experiment log: five-seed campaign on the H100 box (November 2026)

Box: shared Brev H100 reached with `ssh gpu`, project folder `~/self-evolving-lfm2.5/lfm-evolve`,
everything long-running inside tmux session `run`. Ollama serves the seven executors with
`OLLAMA_MAX_LOADED_MODELS=4 OLLAMA_NUM_PARALLEL=8 OLLAMA_KEEP_ALIVE=-1`; lfm2.5 is served one request
at a time. Optimiser: `qwen3-coder-30b-32k`, local.

Executors (labels as they appear in the tables): lfm2_5_16k, qwen3_1_7b_16k, granite4_1b_16k,
granite4_1b_h_16k, falcon_h1_1_5b_16k, falcon3_1b_16k, rwkv7_1_5b_16k.

## 1. GSM8K optimisation and evaluation (finished 2026-11-14)

- Driver: `run_experiment.py --seeds 42 43 44 45 46 --methods aflow mipro --train-benchmarks gsm8k
  --per-model --parallel 5` with the seven executors; output under `runs/seedN/{train,eval}`.
- The box was restarted on 2026-11-13; the run was resumed in place (AFlow continues from its last
  complete round, see commits 0670fde and e2f2b3d).
- Durations per seed: train 10.4 to 13.9 h, eval 1.2 to 2.0 h.
- `runs/` also holds seed47 to seed51 from an earlier ten-seed attempt. They are kept for later study
  and excluded from the tables with the aggregator's `--seeds` option (commit ffd2673).
- Noted for the paper: granite4_1b MIPRO collapses on GSM8K on seeds 42 and 43 (-0.65, -0.52) with no
  execution errors. Not yet inspected; likely an answer-format breakdown.

## 2. Transfer pass, GSM8K artifacts scored on IFEval and MMLU-Pro (2026-11-14 to 2026-11-16)

One evaluate.py per seed, launched in tmux windows `transfer42..46` with a 30 s stagger:

```
MODELS=$(.venv/bin/python -c 'import json; print(" ".join(json.load(open("runs/driver_state.json"))["args"]["models"]))')
for s in 42 43 44 45 46; do
  tmux new-window -d -c "$PWD" -n transfer$s ".venv/bin/python -u evaluate.py --seed $s --n-test 300 --benchmarks ifeval mmlu_pro --trained-on gsm8k --models $MODELS --artifacts baseline aflow mipro --optimizer_output_dir runs/seed$s/train --output_dir runs/seed$s/eval --resume --concurrency 6 2>&1 | tee -a runs/seed$s/transfer_driver.log"
  sleep 30
done
```

42 cells per seed (7 models x 3 artifacts x 2 benchmarks), 210 in total. Seed 43 finished first
(2026-11-15 morning), the other four were queueing on lfm2.5's single slot and finished by 2026-11-16
morning.

### Incident: console output is not live

The logs showed only LiteLLM stderr warnings for over an hour, which was read as a start-up hang. The
first set of five processes was killed and relaunched; the relaunch showed the same empty logs.
A /proc inspection (py-spy cannot attach on this box, even with sudo) showed the main thread in
`ep_poll` with Ollama sockets open: the processes were working. Cause: `evoagentx/core/logging.py`
replaces `sys.stdout` with a block-buffered `TextIOWrapper` at import, which undoes `python -u`.
Everything evaluate.py prints reaches the log in 8 KB bursts or at exit; stderr is live.

Consequences: about one hour of the pass was lost to the first kill. Progress is judged by the cell
files, never by the log:

```
for s in 42 43 44 45 46; do n=$(ls runs/seed$s/eval/{ifeval,mmlu_pro}/*/*.json 2>/dev/null | wc -l); echo "seed $s: $n/42 cells done, running: $(pgrep -fc "evaluate.py --seed $s ")"; done
```

Optional one-line fix for live logs, not applied: `sys.stdout.reconfigure(line_buffering=True)` after
the imports in evaluate.py.

### Invalid cells and reruns (2026-11-16)

Four IFEval cells exceeded the 2 % execution-error threshold: seed 45 falcon3 baseline (37 errors),
seeds 42 and 46 falcon_h1 baseline (12 each), seed 43 falcon3 aflow (8). They were rerun one at a time
on the idle box (four minutes per cell). The three baselines came back with zero errors: their failures
were Ollama connection errors while five seeds loaded the box. The falcon3 aflow cell reproduced the
same 8 errors on the same prompts, all `{"error":"prediction aborted, token repeat limit reached"}`:
the model degenerates into a token loop under that workflow, Ollama aborts the generation. It stays
excluded under the 2 % rule (reported mean with the 8 prompts scored as failures: 0.233, baseline on
that seed 0.297, in line with the other four seeds). The small GSM8K error cells (falcon3, granite-h,
1 to 5 errors each) are most likely the same loop abort.

```
for job in "45 falcon3-1b-16k baseline" "42 falcon-h1-1.5b-16k baseline" "46 falcon-h1-1.5b-16k baseline" "43 falcon3-1b-16k aflow"; do set -- $job; .venv/bin/python -u evaluate.py --seed $1 --n-test 300 --benchmarks ifeval --trained-on gsm8k --models $2 --artifacts $3 --optimizer_output_dir runs/seed$1/train --output_dir runs/seed$1/eval --concurrency 6 2>&1 | tee -a runs/seed$1/transfer_rerun.log; done
```

### Aggregation

```
.venv/bin/python aggregate_results.py --base-dir runs --seeds 42 43 44 45 46
```

Writes `runs/FINAL_RESULTS.md`, `runs/final_results.json`, `runs/final_results.csv`. Paired McNemar
tests per seed x model, Holm-corrected.

After the reruns (aggregated 2026-11-16): IFEval baselines n=5 for all seven models, one invalid cell
left (seed 43 falcon3 aflow). Transfer means, IFEval prompt-strict accuracy, baseline / aflow / mipro:
falcon3 0.292 / 0.257 (n=4) / 0.225; falcon_h1 0.653 / 0.471 / 0.557; granite4_1b 0.409 / 0.278 / 0.435;
granite4_1b_h 0.646 / 0.533 / 0.559; lfm2.5 0.737 / 0.715 / 0.648; qwen3 0.611 / 0.520 / 0.509;
rwkv7 0.242 / 0.229 / 0.191.

## 3. Findings so far (five seeds)

- IFEval: negative transfer. Both AFlow and MIPRO score below the baseline on average for every model;
  29 of the 33 significant paired differences are negative. Interpretation: math-tuned workflows and
  prompts carry a GSM8K answer trailer into instruction-following tasks and break their constraints.
- MMLU-Pro (strict scoring): mixed. MIPRO gains for lfm2.5 (+0.05), qwen3 (+0.07) and falcon_h1 (+0.04);
  AFlow gains for qwen3; the granite family loses, granite4_1b AFlow collapses to 0.06.
- MMLU-Pro parse failures are high in every column, baselines included (12 % to 61 % of answers get no
  letter). The unparsed answers are almost all real answers in a form the scorer rejects: a
  GSM8K-style `#### F` line or `\boxed{I}`. In transfer mode the baseline is the GSM8K seed workflow,
  whose prompt asks for `####`, so the format conflict is inside the harness and affects all three
  columns. The strict MMLU-Pro score therefore mixes format compliance with reasoning.
- Re-score (2026-11-16, `rescore_mmlu_pro.py`, output `runs/MMLU_PRO_RESCORED.md/.csv`; the strict
  re-score reproduces the stored metric on every record). Lenient = strict plus `#### X` and
  `\boxed{X}`. Lenient accuracy, baseline / aflow / mipro: falcon3 0.130 / 0.108 / 0.112;
  falcon_h1 0.429 / 0.415 / 0.437; granite4_1b 0.285 / 0.258 / 0.206 (±0.10); granite4_1b_h
  0.259 / 0.229 / 0.219; lfm2.5 0.403 / 0.404 / 0.413; qwen3 0.411 / 0.451 / 0.430;
  rwkv7 0.171 / 0.187 / 0.151. Significant paired differences fall from 27 (strict: aflow 5 up / 6
  down, mipro 11 up / 5 down) to 10 (lenient: aflow 2 up / 2 down, mipro 1 up / 5 down).
  Reading: with the answer format controlled, GSM8K artifacts transfer roughly neutrally to MMLU-Pro.
  MIPRO's strict gains on lfm2.5, qwen3 and falcon_h1 were format effects (its prompt raises the
  strict parse rate, e.g. lfm2.5 0.72 -> 0.84, while lenient accuracy moves by about 0.01). The
  granite4_1b AFlow "collapse" (0.062 strict) is 0.258 lenient against a 0.285 baseline. What
  remains: qwen3 AFlow up on two seeds, and granite4_1b MIPRO down by about 0.2 on seeds 42 and 43,
  the same two seeds whose MIPRO program collapsed on GSM8K, so that program is genuinely damaged.
  rwkv7 and falcon3 give no recognisable letter on a third to a half of the questions under any
  parser; their accuracies are near the 0.10 chance level.

## 4. Open items

1. Done 2026-11-16: reruns folded in, IFEval n=5 everywhere, one cell left invalid (see above).
2. Done 2026-11-16: re-score written and run locally on a copy of the cell files (pulled with tar over
   ssh; rsync is not installed on the box). Rerun on the box or after any cell changes with
   `.venv/bin/python rescore_mmlu_pro.py --base-dir runs --seeds 42 43 44 45 46`.
3. Bilevel, running. Timing cell launched 2026-11-16 evening (`--seeds 42 --models lfm2.5-16k
   --methods bilevel --train-benchmarks gsm8k --base-dir runs`, with the GSM8K run's `--rounds`,
   `--validation_rounds` and optimiser read back from the backup
   `runs/driver_state_gsm8k_aflow_mipro.json`; the driver overwrites `runs/driver_state.json`'s args
   and the seed stage entries, so the GSM8K campaign's values live in the backup from now on): 20
   rounds in 4 h 17 min alone, about 13 min per round, best round 2, evaluated by the driver.
   Full grid launched 2026-11-16 22:14 box time in tmux window `bilevel`; seed 42 lfm2.5 is skipped
   by `--resume`:

   ```
   .venv/bin/python run_experiment.py --seeds 42 43 44 45 46 --models $MODELS --methods bilevel --train-benchmarks gsm8k --base-dir runs --per-model --parallel 5 --rounds 20 --validation_rounds 3 --optimiser-model qwen3-coder-30b-32k --skip-internal-test --eval-concurrency 12 2>&1 | tee -a runs/bilevel_driver.log
   ```

   (`$MODELS` = the seven executors from the backup driver state.) The queue is model-major: all
   seeds of lfm2.5, then granite4_1b_h, granite4_1b, qwen3, falcon_h1, falcon3, rwkv7. Rounds appear
   as `runs/seedN/train/gsm8k/<model>/bilevel/round_K`. Rounds are a maximum: without
   `--fixed-rounds` (not given, as in the GSM8K campaign) AFlow stops a cell once the mean of its top-3
   validation scores has not changed for five consecutive rounds, so finished cells have 12 to 19
   scored rounds (the seed workflow is round 0, so at most 21 folders; a folder without a score is a
   round whose generated workflow failed). Progress and per-round times come from
   `<cell>/results.json` (one timestamped entry per validation repetition), not from folder counts or
   the log (see the incident in section 2).

   Reading on 2026-11-18 18:03 box time, 44 h in: 7 of 35 cells done, 5 training. granite cells take
   0.2 to 0.9 h per round under sharing and 6 to 13 h per cell. The lfm2.5 cells are starved: 2 to
   11 h per round on seeds 44 to 46 against 0.1 to 0.3 h in the solo timing cell, because lfm2.5 is
   served one request at a time and each request waits behind up to 16 concurrent granite requests
   plus the optimiser's on a 94 %-busy GPU. They are working, not stuck (results.json entries keep
   arriving, CPU time grows), and hold three of the five slots. They cannot be paused and resumed:
   main.py continues an interrupted cell from its last complete round for AFlow only (main.py around
   line 264); a bilevel cell is parked and restarted from round 0, so stopping them, or a box restart,
   discards 10 to 14 rounds each. Left running.

   Reading on 2026-11-21 09:53 box time, 108 h in: 15 of 35 cells done (lfm2.5, granite4_1b_h and
   granite4_1b on all five seeds), the five qwen3 cells running, falcon_h1, falcon3 and rwkv7 queued.
   Cell durations under sharing: lfm2.5 44 to 79 h (seed 44: 283875 s), granite4_1b 7 to 33 h,
   granite4_1b_h 6 to 13 h. qwen3 is slow too, about 3.5 h per round from the folder counts against
   the start times, so 60 h or more per cell. Revised driver exit: 2026-11-24 to 25 if the last three
   models behave like granite, the end of that week if they behave like qwen3.

   Reading on 2026-11-22 09:14, 16 cells done (seed 45 qwen3 in 50.8 h; the other four qwen3 cells
   advance 3 to 5 rounds a day). Interim GSM8K aggregate (aggregate_results.py runs safely next to
   the driver), baseline / aflow / mipro / bilevel: granite4_1b 0.761 / 0.793 / 0.490 (MIPRO
   collapse) / 0.765; granite4_1b_h 0.715 / 0.734 / 0.678 / 0.741; lfm2.5 0.783 / 0.809 / 0.754 /
   0.807; qwen3 (one seed) 0.860 / 0.865 / 0.877 / 0.837. Bilevel ties AFlow within seed noise,
   never collapses like MIPRO, and costs several times AFlow's wall clock. Revised exit for the full
   grid: 2026-11-26 to 30.

   Reading on 2026-11-23 21:17: 19 cells done. qwen3 cells took 50.8, 63.6, 91.0 and 93.3 h (seed
   44 still running); falcon_h1 seed 42 took 13.3 h and the other four are at 5 to 17 folders. The
   five falcon3 and five rwkv7 cells are the only ones left to start.

   Reading on 2026-11-27 12:14: 30 of 35 cells done, the five rwkv7 cells running (7 to 10 folders).
   Full grid kept. Cell durations: qwen3 51 to 101 h, falcon_h1 13 to 47 h, falcon3 7 to 26 h.
   Expected driver exit 2026-11-29 to 30. The transfer pass is not started alongside the training:
   with OLLAMA_MAX_LOADED_MODELS=4 the extra executors would evict each other and the optimiser, and
   evaluation under load produced the invalid IFEval baseline cells in section 2.

   Reading on 2026-12-02 10:33: 34 of 35 cells done, seed 44 rwkv7 on its last round. rwkv7 cells
   took 75, 135, 168 and 171 h (seeds 42 and 43 ran all 20 rounds, 45 and 46 stopped at 11). The
   evaluation table shows two invalid cells on seeds 42 and 44 (new) and 13 to 15 extra evaluated
   cells on seeds 42 to 44, i.e. evaluations ran next to the training around 2026-11-27 (eight
   evaluate.py processes were seen then). Identified from eval_summary.json: the bilevel transfer
   pass had been launched for seeds 42 to 44 (tmux windows bitransfer42..44) while training ran.
   Consequences: (a) four invalid cells from load, seed 42 IFEval granite4_1b (12 errors), seed 42
   MMLU-Pro falcon_h1 (30), seed 44 MMLU-Pro falcon3 (30), seed 44 MMLU-Pro qwen3 (30); (b) stale
   cells: when best_round.json does not exist yet, evaluate.py falls back to the best scored round so
   far, so cells evaluated before their training ended may hold an earlier round. Checked by
   comparing each cell's recorded artifact_source with the final best_round.json: stale are seed 42
   rwkv7 (IFEval used round 9, MMLU-Pro round 5, final 19) and seed 44 rwkv7 (round 4, training
   unfinished); seed 43 rwkv7 used round 6, which stayed the final choice. All other early cells
   match their final round and are kept. Seeds 45 and 46 have no transfer cells yet. Rerun list:
   the two stale pairs and the four invalid cells (targeted evaluate.py without --resume), then the
   full pass for seeds 45 and 46. Also noted: bilevel's selected round is round 0 (the seed workflow,
   no accepted change) for seed 43 lfm2.5, and round 1 for seed 43 falcon3.

   Grid complete 2026-12-03 (35 cells, driver exited; total training wall time about 1543 h under
   5-way sharing). Reruns and the seeds 45/46 pass done 2026-12-05 to 08 (step 1 and the seed 45 pass
   overlapped by mistake, seed 45 was launched twice and the duplicate killed; seed 46 had already
   completed in an earlier launch). Final check 2026-12-08: no stale cell; invalid cells: seed 43
   falcon3 AFlow IFEval (8 errors, known) and new seed 45 falcon3 bilevel IFEval (7 errors, 2.3 %),
   to be rerun once on the idle box. Rerun done 2026-12-08 10:46 UTC, after the laptop pull of that
   morning (log `runs/seed45/transfer_bilevel_rerun.log`): 2 errors (0.7 %), score 0.253, valid.
   Aggregate refreshed on the box 2026-12-24 and the changed files pulled (tar over ssh; the box has
   no rsync); one invalid cell left, seed 43 falcon3 AFlow IFEval. Falcon3 IFEval bilevel now n=5:
   0.232 ± 0.022, mean paired difference to the baseline -0.059 (seeds -0.027 to -0.081, one of five
   significant after Holm). No other number changed. Box time is UTC, laptop time CET: compare
   timestamps in UTC.

   Final aggregate 2026-12-08, baseline / aflow / mipro / bilevel, n=5 unless noted.
   GSM8K: falcon3 0.431 / 0.447 / 0.431 / 0.463; falcon_h1 0.867 / 0.885 / 0.855 / 0.875; granite4_1b
   0.761 / 0.793 / 0.490 / 0.765; granite4_1b_h 0.715 / 0.734 / 0.678 / 0.741; lfm2.5 0.783 / 0.809 /
   0.754 / 0.807; qwen3 0.860 / 0.865 / 0.877 / 0.872; rwkv7 0.503 / 0.526 / 0.472 / 0.506.
   IFEval: falcon3 0.292 / 0.257 (n=4) / 0.225 / 0.227 (n=4); falcon_h1 0.653 / 0.471 / 0.557 /
   0.359 (±0.12); granite4_1b 0.409 / 0.278 / 0.435 / 0.323; granite4_1b_h 0.646 / 0.533 / 0.559 /
   0.253 (±0.11); lfm2.5 0.737 / 0.715 / 0.648 / 0.633 (±0.10); qwen3 0.611 / 0.520 / 0.509 / 0.461
   (±0.14); rwkv7 0.242 / 0.229 / 0.191 / 0.231.
   MMLU-Pro strict: falcon3 0.117 / 0.099 / 0.087 / 0.102; falcon_h1 0.383 / 0.371 / 0.424 / 0.318
   (±0.13); granite4_1b 0.159 / 0.062 / 0.199 / 0.139; granite4_1b_h 0.241 / 0.159 / 0.212 / 0.086
   (±0.11); lfm2.5 0.298 / 0.315 / 0.352 / 0.328; qwen3 0.340 / 0.388 / 0.411 / 0.408; rwkv7 0.167 /
   0.169 / 0.141 / 0.145. Strict MMLU-Pro is format-confounded (section 3). Lenient re-score with a
   bilevel column done 2026-12-24 (`rescore_mmlu_pro.py`, COMPARISONS and the artifact list extended):
   lenient baseline / aflow / mipro / bilevel: falcon3 0.130 / 0.108 / 0.112 / 0.110; falcon_h1 0.429 /
   0.415 / 0.437 / 0.348; granite4_1b 0.285 / 0.258 / 0.206 / 0.224; granite_h 0.259 / 0.229 / 0.219 /
   0.175; lfm2.5 0.403 / 0.404 / 0.413 / 0.416; qwen3 0.411 / 0.451 / 0.430 / 0.442; rwkv7 0.171 /
   0.187 / 0.151 / 0.159. Significant after Holm on the lenient score: aflow 2 up / 2 down, mipro 1 up
   / 3 down, bilevel 1 up / 9 down (of 35 cells each). Bilevel also lowers the lenient parse rate on
   the Mamba-2 hybrids (falcon_h1 0.96 to 0.80, granite_h 0.87 to 0.61): no recognisable answer form,
   not just the GSM8K form.
   Reading: on GSM8K bilevel ties AFlow on every model (differences within one seed std), is at or
   above the baseline on all seven, and never collapses. On IFEval it is the worst column for six of
   seven models with large seed-to-seed spread: the inner prompt search ties the workflow even more
   tightly to GSM8K's answer format than AFlow alone.

   Figures (2026-12-08, `plot_results.py --base-dir runs`, plain SVG plus PNG/PDF through rsvg-convert):
   `runs/figures/scores.*` (mean ± std per model and method, one panel per benchmark) and
   `runs/figures/deltas.*` (paired per-seed differences to the baseline, filled marks significant after
   Holm); `runs/figures/summary.*` (2026-12-10: the same as one bar per method, mean over seeds, whisker
   ± 1 std, the simpler figure for the paper). Since 2026-12-10 the rows come grouped by architecture,
   non-Transformer first, with the architecture under each name (groups of `src/architectures.py`).
   Rerun after any aggregation. The whole `runs/` folder was pulled to the laptop on 2026-12-08
   (1.3 GB, tar over ssh; the archive is in ~/backups/).
   Wall-clock per round is therefore not comparable across cells or methods; only the solo timing
   cell measures bilevel's own cost (13 min per round on lfm2.5). Afterwards: rerun the aggregate
   command with all five seeds, run the transfer pass with `--artifacts bilevel` (section 2 command,
   about half a day), aggregate and re-score again, take a new backup.
4. Done 2026-12-24, granite4_1b MIPRO collapse on GSM8K. Per seed: 0.117, 0.263, 0.723, 0.683, 0.663
   (baseline 0.75 to 0.78); no execution errors, no empty predictions. In seeds 42 and 43 the selected
   prompt (`train/gsm8k/granite4_1b_16k/mipro/best_program.json`) contains the instruction proposer's
   own output format, "Respond with the corresponding output fields, starting with the field
   `[[ ## proposed_instruction ## ]]` ... `[[ ## completed ## ]]`" (DSPy ChatAdapter markers, dspy
   2.6.27 under EvoAgentX), and Granite4 1B imitates it: median output 300 characters against 900 in
   the good seeds, many outputs are just the marker. Across the grid 9 of 35 MIPRO prompts carry that
   leak (falcon3 42/43/46, granite4_1b 42/43, granite_h 42, falcon_h1 43, qwen3 43, lfm2.5 44, rwkv7
   46); the other executors mostly ignore it. 29 of 35 prompts also carry empty demonstrations
   ("Example k: Inputs: / Outputs:" with nothing in them): EvoAgentX's `_inject_demos_to_string`
   renders one line per named input/output field and the harness's single-prompt program exposes none
   (`module_utils.py` line 296 derives the names from the signature). So MIPRO ran as instruction
   search with blank demos and occasional prompt corruption; its column is a lower bound on the
   method. Not fixed: a fix means rerunning the 35 MIPRO cells (decision pending, see item 5).
5. Paper: report strict MMLU-Pro with parse rates (and lenient if the script is written), one sentence
   on seeds 47 to 51 not completed, a bilevel section once the grid is done, fix the abstract's "up to 20 rounds" to
   what ran, keep "non-Transformer" as the umbrella term.
   Paper source: `~/Hw/MSc/report/report_v2.tex` is the April 2026 proposal (no results chapter);
   the results text below (drafted 2026-12-24) goes into the dissertation wherever that is written.
   Draft, bilevel: "On GSM8K, the training benchmark, bilevel matches AFlow on every executor (mean
   paired gain over the baseline +0.003 to +0.033 against +0.005 to +0.032 for AFlow) and never
   collapses, whereas MIPRO loses 0.27 on Granite4 1B. On the transfer benchmarks bilevel shows the
   strongest negative transfer of the three methods. On IFEval it loses against the baseline on all
   seven executors, by 0.29 on Falcon-H1 and 0.39 on Granite4 1B-H with all five seeds significant
   after Holm. On MMLU-Pro with lenient parsing it loses on five of seven executors (significant in 9
   of 35 seed-model cells, winning in 1); on the two Mamba-2 hybrids the parse rate itself drops
   (Falcon-H1 0.96 to 0.80, Granite4 1B-H 0.87 to 0.61), so the GSM8K-found workflows make these
   models answer in no recognisable form. Its cost is measured only by the solo timing cell, 13 min
   per round on LFM2.5; wall-clock under five-way GPU sharing is not comparable across cells."
   Draft, excluded cell: "One cell is excluded: the AFlow workflow of seed 43 failed to execute on 8
   of 300 IFEval prompts with Falcon3 1B (2.7 %, above the 2 % threshold fixed in advance), so that
   mean is over four seeds. A second cell (seed 45, bilevel, same model and benchmark) exceeded the
   threshold on a first evaluation run under GPU contention and was re-evaluated once on the idle
   machine (2 errors, 0.7 %)."
   Draft, seeds: "Ten seeds were planned; the five-seed grid took about 1,540 hours of training wall
   time on the shared GPU, and seeds 47 to 51 were not completed. All results are over seeds 42 to 46."
   Draft, MIPRO caveat: "MIPRO's column carries an implementation caveat. In 29 of the 35 selected
   prompts the bootstrapped demonstrations were injected empty, and in 9 the instruction proposer's
   own output format leaked into the task instruction. Granite4 1B follows that leaked format
   literally and stops after the field marker, which explains its two collapsed seeds (0.12 and 0.26
   against a 0.77 baseline); the other executors mostly ignore it. MIPRO's numbers therefore measure
   instruction search alone, with occasional prompt corruption, and are a lower bound on the method."
6. Backup of `runs/`, run on the laptop (tar over ssh; rsync is not installed on the box). It only
   reads on the box, so it is safe while the driver runs; take one after each stage:
   `mkdir -p ~/backups && ssh gpu 'cd self-evolving-lfm2.5/lfm-evolve && tar czf - runs' > ~/backups/lfm-evolve-runs-$(date +%F).tgz`
