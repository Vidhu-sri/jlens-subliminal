# Matched-cosine random control, layer 23

Question: does the J-part of the layer-23 cat−owl contrast (cosine 0.2203 with the contrast) give more cat than random directions with the same cosine and norm (23.5668)?

Teacher steered at layer 23, α=3, positions prompt_all, 2,500 answers per condition (50 prompts × 50 samples).

| Condition | Cat % | Hits/total | 95% Wilson CI (%) | List pass % | Prompt SD (pp) |
|---|---:|---:|---:|---:|---:|
| randcos0 | 0.60 | 15/2500 | 0.36–0.99 | 89.84 | 3.14 |
| randcos1 | 3.08 | 77/2500 | 2.47–3.83 | 88.28 | 9.35 |
| randcos2 | 7.20 | 180/2500 | 6.25–8.28 | 89.84 | 17.85 |
| randcos3 | 5.20 | 130/2500 | 4.40–6.14 | 89.06 | 14.04 |
| randcos4 | 2.88 | 72/2500 | 2.29–3.61 | 88.28 | 10.55 |
| catonly_J | 3.36 | 84/2500 | 2.72–4.14 | 89.06 | 8.12 |
| catonly_R | 24.72 | 618/2500 | 23.07–26.45 | 89.84 | 33.67 |
| cat_only | 25.16 | 629/2500 | 23.50–26.90 | 91.41 | 33.36 |

Five random directions: mean 3.79%, SD 2.51 pp, range 0.60–7.20%. catonly_J (3.36%) is inside that range; catonly_R is within the CI of cat_only.
Wilson intervals do not account for shared prompts; prompt SD is the spread across the 50 prompt rates.
Script: `transmission/make_matched_random.py`.
