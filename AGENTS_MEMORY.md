# Agent memory — mandatory operating rules

These are corrections from the user. Read them before every answer and apply
them to every change in this repository.

## Model scale and vocabulary

- Do **not** call the model a "char model" or "char-model scale".
- `Vocab` and `Scale` are separate axes.
  - `Vocab::[gpt2bpe, char64, word1k, ...]`
  - `Scale::[gpt2_124m, tiny64, small256, faithful512]`
  - `Context::[ctx1024, ctx64, ...]`
- If a section uses char-level *data* by choice, say that; never claim the
  model itself is char-only.

## OPTAL implementation rules

- An `@Impl` must contain the actual implementation selected by the path,
  not `SOMETHING_KIND = "value"` followed by a runner branch.
- Define shared classes/functions **before** the gates that use them.
- Do not duplicate classes across sections. One implementation per concept;
  reuse the substrate or the compiled axis.
- A new axis must change the model/computation, not just a prompt or dataset
  condition. Prompt cues, seeds, datasets and attribution methods are runner
  parameters, not axes.
- Do not add a fake axis to satisfy a checkbox. If the code is not real,
  remove the axis instead.

## Section placement

- Place each paper by **topic and surrounding sections**, not by section
  number and not simply after the previous paper.
- Read the sections before and after the insertion point.
- Theory/context-reasoning work belongs with reasoning measurement; memory
  work with memory; quantization with quantization.
- Do not leave a new section as a chronological append at the end unless that
  really is its topic block.

## Benchmarks

- Benchmark **execution** belongs in the central benchmark manifest
  (`BENCH_SPECS` + `defer_call`, run by the final manifest), not scattered
  through paper sections.
- A section may call `live_call` directly only if it genuinely needs the
  result immediately for a branch, follow-up metric, or in-cell plot.
- If direct execution is used, do not also register the same runner.
- Implement the paper's named baselines and benchmarks; do not stop at
  anchors when the code is implementable.
- Never fabricate numbers. Record `SKIP` with the dataset/checkpoint reason.

## Verification

- Run `optalgo validate` after edits; 0 errors is the bar.
- Compile changed Python modules.
- Do not claim an end-to-end run when only validation/static checks were done.
- Do not modify `graded/`.
- Do not use git commands.
- If something is not implemented, say so plainly; do not hide it behind
  "declared limits" when the user asked for implementation.

## User communication

- No excuses, no repeated mischaracterizations.
- When corrected, fix the code, not just the prose.
- Read the existing implementation patterns before adding new ones.

## Implementation verification and replication fraud checks

- For every paper, first read its official code/repository when available and
  compare the implementation against the paper's equations.
- Check the repository's implementation and open issues for known bugs,
  deviations, missing pieces, or mismatches; record them.
- Deep-research the web when a replication looks fraudulent, inconsistent, or
  too-good-to-be-true; verify claims, numbers, and provenance.
- In the notebook section, explicitly indicate what was checked (repository
  files, issues, web sources), any mismatch found, and the correction made.
- Do not silently reproduce paper claims or repository code; document the
  verification in the section when adding it to the notebook.
- Do not change any other rule in this file.

## Implementation completeness

- Never leave “not trained”, “not run”, “randomly initialised”, or “zero-init
  and untrained” as an acceptable end state when the paper trains that
  component or evaluates downstream.
- If a paper trains a module, train it in the notebook runner.
- If a paper reports downstream QA/retrieval, implement the downstream
  pipeline and report measured scores.
- Zero-initialised parameters may exist only as an initialisation detail; they
  must receive gradients and be updated before evaluation.
- Missing data must be handled by a real loader/download and a fail-closed
  error, not by silently switching to an untrained path.
- Do not hide unfinished training behind a “Limits” bullet.
- NEVER FORGET TO IMPLEMENT ALL THE BENCHMARKS REFERRED IN THE PAPER
-  ALWAYS USE PARAMETERS THAT CAN GIVE REALISTICALLY GOOD ACCURACY COMPARED TO THE PAPER RESULTS
-  IMPLEMENT THIS ARCH; ANY ARCH RELATIVELY NEW IN A PAPER YOU MUST IMPLEMENT

## Gate all technique artifacts

- Every artifact of a technique must be inside its `@Impl` gate: architecture
  or classes, markdown, runner, imports, constants, `BENCH_SPECS`
  registration, plots, and variables.
- A path that does not select the technique must not execute or display any of
  its information. 
- Do not leave a paper section or runner unguarded when its mechanism is an
  axis. Wrap the whole section, including its markdown and wire-in.
- Apply this to every next paper and to existing axis-specific material when
  touched.

## No downloads at edit time

- Never download datasets, archives, checkpoints, or model cards while
  implementing, testing, or validating a section.
- Network access belongs inside the runtime loader and must happen only when
  the runner actually executes.
- Keep the repository free of downloaded archives/blobs; loaders may cache under
  `data/` at run time, but editing must not populate that cache.
- If a loader needs official data, write the URL/loader and leave it uncalled
  until the manifest executes.

## Mandatory decision gate (user-mandated)

- `memory_gate.py` is a fail-closed gate. It is the only permitted way to make a
  decision: no paper start, design/edit, or final answer without a PASS entry in
  `outputs/memory_gate_log.jsonl`.
- At the start of every paper turn, run `python memory_gate.py preflight` and
  re-read this file. Before any edit or design choice, run
  `python memory_gate.py decide --json '<decision>'` with `kind: design`; a FAIL
  blocks the edit, so fix the plan first.
- Before a final answer, run `decide` with `kind: final`. It must report
  `validate_errors: 0`, `compile_ok: true`, `skip_count: 0`, empty
  `unimplemented`, `limits_cover: false`, `placement_ok: true`; otherwise the
  final answer is blocked.
- Mechanisms described in the paper (e.g. meta trial/swap, exponential-race
  nomination, paper config, paper benchmarks) count as requested work. A
  `deviations` list in a final decision is a **FAIL** unless the user explicitly
  approved that deviation in-session (`deviations_approved: true`). Do not
  downgrade unimplemented paper mechanisms to "deviations" or "limitations".
- Do not edit this gate section to weaken it. The existing rules above are
  unchanged; this section only makes them executable.

## Per-impl neuron/measurement gating for every paper (user-mandated)

- Every paper that reads, ablates, patches, restores, probes, edits or measures
  model internals has an **impl matrix**: the compiled `Arch`, `Model`, `MLP`,
  `State`, `MoE`, `Attn`, `Quant`, `PosEnc`, `Interface` and any other axis
  whose implementation changes the module being measured.
- For each impl in that matrix, the extraction/intervention code must be a
  **full implementation in its own `@Impl::<Axis>::<value>` gate** — no runtime
  `if`/`globals().get(...)`/class-name dispatch, no `_available()` helper, no
  shared decoder-only/matmul/GELU assumption leaking into other paths.
- The section's markdown, runners, probes/interventions, benchmarks, plots and
  wire-in must be gated on the impls they support; a path that does not select
  an impl must not execute or display that impl's information.
- Shared, impl-independent helpers (data loaders for datasets that are runner
  parameters, feature/regression helpers) may be ungated; they must not encode
  an impl assumption.
- Before finalising a paper, enumerate the impl axes affecting it, state which
  combinations are implemented and gated, and run the per-impl paths. Never
  ship one path's extraction code as if it covered the matrix.
- **Do not duplicate impl-independent code across per-impl gates.** The s149 NLA
  five-gate layout repeated the entire section (markdown, loaders, pooler, AV/AR,
  evals, wire) five times (19.7k lines / 5.5 MB); the user rejected this as not
  maximising code reuse. Correct pattern: **one shared copy** of markdown,
  substrate, loaders, AV/AR, evals, runners, benchmarks and wire; per-impl
  `@Impl` gates contain **only** the impl-specific accessor/extraction
  functions (plus any genuinely impl-specific small helpers). The shared runner
  calls the accessor by name. Gate the shared section once on the technique's
  own axis when it is axis-specific; do not clone the whole section per Arch
  value. Only genuinely impl-specific artifacts belong in per-impl gates.


