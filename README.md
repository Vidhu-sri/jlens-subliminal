# J-Lens and subliminal steering

This is my personal interpretability project testing what Jacobian lenses reveal about steering vectors and trained language models, using **Qwen2.5-7B-Instruct** (`Qwen/Qwen2.5-7B-Instruct`).
I reproduce and extend released subliminal-steering experiments ([Blank et al.](https://arxiv.org/pdf/2606.00995)) with vector decompositions, teacher interventions, and student controls.
The repository keeps the analysis code, experiment outputs, and run records so the findings can be checked against the underlying artifacts.

The experiments build on [Blank et al., *Subliminal Learning Is Steering Vector Distillation*](https://arxiv.org/abs/2606.00995) and [Gurnee et al., *Verbalizable Representations Form a Global Workspace in Language Models*](https://transformer-circuits.pub/2026/workspace/index.html). J-lens code: [Anthropic](https://github.com/anthropics/jacobian-lens); fitted Qwen lens: [Neuronpedia](https://huggingface.co/neuronpedia/jacobian-lens).

A coding agent assisted with implementation, job execution, analysis, and documentation on borrowed compute; the experiment requests and control choices were directed by the project owner.

![Cat response rates for L23 students, with the observed neutral range shaded](figures/cat_rates.png)

Each bar uses 2,500 responses across 50 prompts. Missing seed-43 bars mean no completed run is included for that condition. The latest completed seed-43 J rerun is shown; the earlier attempt is preserved in the archive. [Figure data](figures/cat_rates.csv) · [Plotting script](scripts/plot_cat_rates.py).

## Findings

Qwen2.5-7B-Instruct, one trait (cat), α=3 (the largest strength at which every teacher still writes at least 50% valid number lists), k=32 J-lens atoms, rule-only number filter. J is the 32-token J-lens reconstruction of a vector; R is the orthogonal remainder.

### Teacher: what the vector is and which part drives behavior

1. **Blank's steering vector is mostly a generic "you love X" direction.** Cosine 0.79 with a "you love mathematics" vector and 0.955 with the owl vector; my re-extracted cat vector matches Blank's released file at 0.9995. The cat-specific contrast (cat − owl) is 32% of the vector's length and has cosine −0.07 with Blank's v_teacher. Cat − owl is a contrast, not an orthogonal projection. ([results](results_new/vectors/specific_vectors_L23.json), [run output](results_new/diagnostics/specific_vectors_L23_run.log))

2. **The direction that makes the teacher say cat is not verbalizable.** At L23 with directions rescaled to the same norm and α=3, cat − owl gives 25.8% cat versus 5.4% for the full vector (its negative gives 33% owl). Its R-part gives 25.4% cat and its J-part 3.4%, while the J-lens explains only 4.9% of the contrast's variance (random baseline 3.1 ± 0.5%; the full L23 vector, 2.1%, is below random). 500 samples per condition. ([analysis](results_new/analysis_L23.txt), [pilot samples](results_new/diagnostics/analyze_pilot_L23.txt), [FVE and atoms](results_new/diagnostics/specific_vectors_L23_run.log))

3. **J-space steering is a lever on the numbers, not on the trait.** Per-token KL between steered and unsteered teacher number distributions is 0.568 for the cat J-part at L26 against 0.008 (R) and 0.009 (full), about 60–70× more; at L23, 0.036 (J) vs 0.011 (R). Valid number lists fall to 63% at α=3 and 27% at α=5 for J, while R and the full vector stay near 88%. The owl J-part (0.570) and a random mix of 32 token directions (0.573) do the same. ([L26](results_new/diagnostics/fingerprint.json), [L23](results_new/diagnostics/fingerprint_L23.json), [pilot](results_new/pilot.log))

### Students: what is picked up

4. **Students of J-space teachers show elevated cat rates whichever animal the vector came from.** At L26 the cat-J, owl-J and random-J students reach 8.28%, 7.44% and 5.56%, against 1.16–4.12% for three neutral students; the owl-J student says owl 0%. Students of the full vector (2.48%) and the R-part (2.92%) stay inside the neutral range. This is a generic effect of heavy J-space steering, not cat-specific transmission. ([analysis](results_new/analysis.txt), [control students](results_new/diagnostics/control_students.md), [vector comparison](results_new/diagnostics/extra_vectors.log))

5. **What a teacher expresses and what a student picks up come from different components.** The teacher is driven by the residual (claim 2) while students of J-part teachers average higher cat rates than students of R-part teachers at both layers (L26: 8.28% and 5.04% vs 2.92%; L23: 4.82% vs 3.46%, two students per arm, J − R = +3.12 on seed 42 and −0.40 on seed 43; Welch p = 0.41). The L23 student gap is a direction, not a significant difference. ([student-level statistics](results_new/diagnostics/writeup_checks.md), [seed-42/43 records](logs/RUNLOG.md), [seed-43 J](results_new/run_catonlyJ_s43.log), [seed-43 R](results_new/run_seed43_catonly_R.log))

6. **The J-lens cannot read what students learned.** Neutral-subtracted student shifts have J-lens FVE of 1.0% (J students) and 1.1% (R students) against a random baseline of 1.27 ± 0.30%; the student steering vector has 0.78–2.72% FVE at all 27 layers against 1.44% for random vectors. No student's shift consistently lines up with its teacher's vector (cosines +0.07 to −0.04, changing sign across seeds and across neutral baselines). The saved shift decomposition covers the L26 seed-42 students. ([shift decomposition](results_new/diagnostics/shift_decomposition.md), [student layer sweep](results_new/legacy/layer_sweeps/student_all27_layers.txt), [alignment](results_new/diagnostics/neutral_subtracted_alignment.json))

7. **Single-student comparisons in this setup are unreliable by about 3 points.** Three identically trained neutral students span 1.16–4.12% cat (an observed range, not a confidence interval), and the J-over-R gap reversed sign on a second seed. About 7 students per arm would be needed to detect a 2-point gap at 80% power. ([neutral and student results](results_new/analysis_L23.txt), [matched-seed summary](results_new/diagnostics/round2_summary.md), [power calculation](results_new/diagnostics/writeup_checks.md))

### Known limits

The historical readout-only teacher control has a residual-update bug, so it is not a matched comparison ([limitations](docs/LIMITATIONS.md)). Blank's released sufficiency data uses α=6 with 30k lists (my runs use α=3), and a student trained on it was not run ([dataset check](results_new/diagnostics/blank_suff_dataset_check.md)). A random 32-token reconstruction matched to the contrast's FVE at L23 was not run. Student-level numbers are reproduced by [`transmission/writeup_checks.py`](transmission/writeup_checks.py).

## Reproduce

Inspect the saved results on CPU (no model download):

```bash
python -m pip install scipy matplotlib
export ART="$PWD/results_new"
python transmission/analyze.py --filter student_t_ --words cat owl tiger
python scripts/plot_cat_rates.py
```

For new GPU experiments, use a dedicated Python 3.11 environment. Setup downloads the base model, upstream vectors, and fitted J-lens, and installs the pinned training dependencies. It requires CUDA and substantial disk/VRAM capacity.

```bash
bash setup.sh
source env.sh
export ART="$PWD/reproduction_results" LAYER=23
unset HF_REPO
mkdir -p "$ART/vectors"
cp results_new/vectors/*.pt "$ART/vectors/"
# If using the original conda environment's NVRTC package:
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib/python3.11/site-packages/nvidia/cuda_nvrtc/lib:${LD_LIBRARY_PATH:-}"
python transmission/pipeline.py all --cond catonly_J --alpha 3 --size 12351 --seed 43 --train_seed 2
```

The default recipe uses 10 epochs, batch size 8, SDPA, and a rule-only number filter. Do not interpret the example as a bitwise reproduction across hardware. Evaluation samples share prompts; use the prompt-level comparisons in `analyze.py` for uncertainty. See [limitations](docs/LIMITATIONS.md).

## Results and provenance

- [`results_new/`](results_new/): evaluations, vectors, filtered datasets, diagnostics, and historical run outputs.
- [`results_new/legacy/`](results_new/legacy/): earlier direct-steering evaluations and layer sweeps, previously in the root `eval_results/` and `results/` folders.
- [`logs/`](logs/): the full run log and a short cleanup record. Public logs redact machine paths and the former HF account; redactions are documented explicitly.
- [`docs/HANDOFF.md`](docs/HANDOFF.md): historical agent instructions, not the current reproduction guide.
- [Hugging Face checkpoint archive](https://huggingface.co/datasets/silvix9/jlens-subliminal-artifacts/tree/main/archive/results_new/_partial_catonlyJ_s43): earlier seed-43 checkpoint files. This repository is currently private; access is required. [Archive and verification details](docs/ARCHIVES.md).

Model weights and externally downloaded assets retain their upstream terms. See [third-party sources](docs/THIRD_PARTY.md).
