# Matched-cosine random control, layer 26

Question: does the J-part of the layer-26 cat−owl contrast give more cat than random directions with the same cosine (0.120021) and norm (40.79055)?

Teacher steered at layer 26, α=3, positions prompt_all, 2,500 answers per condition (50 prompts × 50 samples), 128 number lists per condition for the pass rate.

| Condition | Cat % | Hits/total | 95% Wilson CI (%) | List pass % | Prompt SD (pp) |
|---|---:|---:|---:|---:|---:|
| randcos0 | 1.92 | 48/2500 | 1.45–2.54 | 85.94 | 6.14 |
| randcos1 | 1.12 | 28/2500 | 0.78–1.61 | 86.72 | 4.65 |
| randcos2 | 1.60 | 40/2500 | 1.18–2.17 | 89.06 | 5.27 |
| randcos3 | 3.12 | 78/2500 | 2.51–3.88 | 86.72 | 9.45 |
| randcos4 | 2.48 | 62/2500 | 1.94–3.17 | 85.94 | 7.54 |
| **catonly_J** | **30.40** | **760/2500** | **28.63–32.23** | 82.03 | 26.36 |
| catonly_R | 1.48 | 37/2500 | 1.08–2.03 | 86.72 | 6.00 |
| cat_only | 11.64 | 291/2500 | 10.44–12.96 | 85.94 | 18.84 |

Five random directions: mean 2.05%, SD 0.78 pp, range 1.12–3.12%.
J is rescaled about 8.3× from its natural component magnitude to match the contrast's norm; the controls match J, not R.
Wilson intervals do not account for shared prompts; prompt SD is the spread across the 50 prompt rates.
