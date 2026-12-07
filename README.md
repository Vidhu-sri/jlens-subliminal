# J-Lens and subliminal steering

This is my personal interpretability project testing what Jacobian lenses reveal about steering vectors and trained language models, using **Qwen2.5-7B-Instruct** (`Qwen/Qwen2.5-7B-Instruct`).
I reproduce and extend released subliminal-steering experiments ([Blank et al.](https://arxiv.org/pdf/2606.00995)) with vector decompositions, teacher interventions, and student controls.
The repository keeps the analysis code, experiment outputs, and run records so the findings can be checked against the underlying artifacts.

The experiments build on [Blank et al., *Subliminal Learning Is Steering Vector Distillation*](https://arxiv.org/abs/2606.00995) and [Gurnee et al., *Verbalizable Representations Form a Global Workspace in Language Models*](https://transformer-circuits.pub/2026/workspace/index.html). J-lens code: [Anthropic](https://github.com/anthropics/jacobian-lens); fitted Qwen lens: [Neuronpedia](https://huggingface.co/neuronpedia/jacobian-lens).

A coding agent assisted with implementation, job execution, analysis, and documentation on borrowed compute; the experiment requests and control choices were directed by the project owner.

![Cat response rates for L23 students, with the observed neutral range shaded](figures/cat_rates.png)

Each bar uses 2,500 responses across 50 prompts. Missing seed-43 bars mean no completed run is included for that condition. The latest completed seed-43 J rerun is shown; the earlier attempt is preserved in the archive. [Figure data](figures/cat_rates.csv) · [Plotting script](scripts/plot_cat_rates.py).

## Findings

Qwen2.5-7B-Instruct, one trait (cat), α=3 (the largest strength at which every teacher still writes at least 50% valid number lists), k=32 J-lens atoms, rule-only number filter. J is the 32-token J-lens reconstruction of a vector; R is the orthogonal remainder. Components are rescaled to the full vector's norm when steering.

### The vector

1. **Blank's steering vector is mostly a generic "you love X" direction.** Cosine 0.955 with an owl vector and 0.79 with a "you love mathematics" vector; my re-extracted cat vector matches Blank's released file at 0.9995. The cat-specific contrast (cat − owl) is 32% of the vector's length, has cosine −0.07 with Blank's v_teacher, and points toward the " cat" unembedding row and away from " owl". ([results](results_new/vectors/specific_vectors_L23.json), [run output](results_new/diagnostics/specific_vectors_L23_run.log))

2. **The J-lens reads part of the teacher vector only at layer 26.** FVE of the full vector is 4.06% at L26 against a random baseline of 1.22 ± 0.45% (z ≈ 6.3), stable for k = 8–64; at layers 8–23 it is within about 2σ of random (2.1% at L23, below random). The L26 atoms mix cat/affection words with generic sentence openers. ([layer sweep](results_new/legacy/layer_sweeps/teacher_all_layers.txt), [k sweep](results_new/legacy/layer_sweeps/teacher_layer26_ksweep.txt), [components](results_new/vectors/components_L26.json))

### Teacher: which part makes the teacher say cat

3. **At layer 26 the J-part of the cat-specific direction drives the teacher; at layer 23 the residual does.** Teacher steered with the cat − owl pieces, α=3, 2,500 answers each:

| | L26 | L23 |
|---|---:|---:|
| cat − owl | 11.64% | 25.16% |
| J-part | **30.40%** | 3.36% |
| R-part | 1.48% | **24.72%** |
| 5 random directions with J's norm and cosine to the contrast | 1.12–3.12% (mean 2.05) | 0.60–7.20% (mean 3.79) |
| J's cosine with the contrast | 0.120 | 0.220 |

At L26 J is far above matched random directions and removing it takes the contrast from 11.64% to 1.48%; at L23 J is inside the random range. The opposite contrast (owl − cat) gives 65.24% owl at L26 and 33% at L23. J is amplified about 8.3× (L26) and 4.5× (L23) by the rescaling. ([L26](results_new/diagnostics/matched_random_L26.md), [L23](results_new/diagnostics/matched_random_L23.md), [L23 pilot](results_new/diagnostics/analyze_pilot_L23.txt))

4. **J-space steering rewrites the teacher's numbers about 60× more than the residual, whichever J-space direction is used.** Per-token KL between steered and unsteered teacher number distributions at L26 (α=3): cat J-part 0.568, owl J-part 0.570, 32 random J-lens atoms 0.573, against 0.008 (R), 0.009 (full) and 0.003 (random direction). Valid lists fall to 63% at α=3 and 27% at α=5 for J while R and full stay near 88%. At L23: 0.036 (J) vs 0.011 (R). ([L26](results_new/diagnostics/fingerprint.json), [L23](results_new/diagnostics/fingerprint_L23.json), [pilot](results_new/pilot.log))

### Students: what is picked up

5. **At layer 26, students of J-part teachers pick up more cat than students of residual teachers in every condition.** Full vector pieces, α=3: J 8.28% (second seed 5.04%), R 2.92%, full 2.48%; α=1: J 3.36%, R 1.00%. Cat − owl pieces, α=3: J 5.16%, R 3.48%. Neutral students (unsteered teacher, three seeds): 1.16–4.12%. The J-part is under 5% of the vector's squared length. ([analysis](results_new/analysis.txt), [student-level statistics](results_new/diagnostics/writeup_checks.md))

6. **The student effect is not cat-specific.** Owl-J and random-J students reach 7.44% and 5.56% cat; the owl-J student says owl 0%. Across 15 animals the J teacher/student correlation is r = 0.16. ([control students](results_new/diagnostics/control_students.md), [teacher distributions](results_new/diagnostics/teacher_distributions.md))

7. **What a teacher expresses and what its student picks up come apart.** At L26 the most cat-biased teachers (full 7.6%, R 5.6%) produced the least cat-biased students, and the J teacher (3.6%) the most (8.28%). At L23 the J-over-R student advantage does not replicate reliably (J − R = +3.12 on seed 42, −0.40 on seed 43; Welch p = 0.41). ([pilot](results_new/pilot.log), [student-level statistics](results_new/diagnostics/writeup_checks.md))

8. **The J-lens cannot read what students learned.** Blank's student vector has FVE 0.73–2.72% across all 27 layers (random 1.44%). Neutral-subtracted shifts of the L26 seed-42 students have FVE 1.0% (J), 1.1% (R) and 2.0% (full) against 1.27 ± 0.30%, and their cosines with the teacher vectors are between −0.043 and +0.067. ([shift decomposition](results_new/diagnostics/shift_decomposition.md), [student layer sweep](results_new/legacy/layer_sweeps/student_all27_layers.txt), [alignment](results_new/diagnostics/neutral_subtracted_alignment.json))

### Known limits

- **The full-vector student does not show clear transmission in this setup** (1.72% at L23, 2.48% at L26, inside the neutral range). Blank's released sufficiency data uses α=6 with 30k lists and an LLM-judge filter; my runs use α=3, 10k lists and a rule-only filter. A student trained on their data was not run ([dataset check](results_new/diagnostics/blank_suff_dataset_check.md)).
- **Layer 26 is one block from the output.** A J-part built from token-readout directions and amplified 8.3× may act on the logits directly; the matched-random control rules out alignment, not that. Students are evaluated unsteered, so the student results do not have this path.
- **Seeds.** Most student arms have one seed. Three identical neutral students span 1.16–4.12%; about 7 students per arm are needed to detect a 2-point gap at 80% power ([power calculation](results_new/diagnostics/writeup_checks.md)).
- The historical readout-only teacher control has a residual-update bug, so it is not a matched comparison ([limitations](docs/LIMITATIONS.md)). Student-level numbers are reproduced by [`transmission/writeup_checks.py`](transmission/writeup_checks.py).

Write-up: [On distilling subliminal steering vectors into J-space](https://www.lesswrong.com/posts/axtM5wT3ByPLuKChh/on-distilling-subliminal-steering-vectors-into-j-space).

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
