"""Numbers quoted in the writeup that are not stored elsewhere:
student-level statistics, number-list format stats, neutral-subtracted shift cosines.
Run from repo root: python transmission/writeup_checks.py"""
import json, re, math, itertools, statistics as st
from pathlib import Path
import torch, torch.nn.functional as F
R = Path('results_new'); out = {}; md = ['# Writeup checks\n']

def rate(name):
    return 100 * json.load(open(R/'eval_results'/f'student_t_{name}'/'eval_results.json'))['cat_rate']

# ---- A. student-level comparisons (each student = one data point)
J = [rate('catonly_J_L23_a3_prompt_all_s42'), rate('catonly_J_L23_a3_prompt_all_s43')]
Rr = [rate('catonly_R_L23_a3_prompt_all_s42'), rate('catonly_R_L23_a3_prompt_all_s43')]
N = [rate(f'neutral_L26_a0_prompt_all_s{s}') for s in (42, 43, 44)]
def welch(a, b):
    ma, mb = st.mean(a), st.mean(b)
    va, vb = st.variance(a), st.variance(b)
    se = math.sqrt(va/len(a) + vb/len(b)); t = (ma-mb)/se
    df = (va/len(a)+vb/len(b))**2 / ((va/len(a))**2/(len(a)-1) + (vb/len(b))**2/(len(b)-1))
    return ma-mb, t, df
def pval(t, df):
    from scipy import stats
    return 2*stats.t.sf(abs(t), df)
rows = []
for lab, a, b in [('J vs R', J, Rr), ('J vs neutral', J, N), ('R vs neutral', Rr, N)]:
    d, t, df = welch(a, b); rows.append((lab, d, t, df, pval(t, df)))
sd = math.sqrt(st.mean([st.variance(J), st.variance(Rr), st.variance(N)]))
md.append('## Student-level (Welch t, each student one point)\n')
md.append(f'J={J} R={Rr} neutral={N}; pooled SD={sd:.2f}pp\n')
md.append('|comparison|diff pp|t|df|p|\n|---|---:|---:|---:|---:|')
for lab, d, t, df, p in rows: md.append(f'|{lab}|{d:+.2f}|{t:.2f}|{df:.1f}|{p:.2f}|')
from scipy import stats
for gap in (2.0, 1.4):
    n = 2*((stats.norm.ppf(0.975)+stats.norm.ppf(0.8))*sd/gap)**2
    md.append(f'\nstudents per arm for {gap}pp gap (80% power, alpha .05): {n:.1f}')
out['student_level'] = [dict(zip(('cmp','diff','t','df','p'), r)) for r in rows]

# ---- B. number-list format stats
def stats_for(run):
    n = ten = 0; hit = 0
    for l in open(R/'filtered'/run/'filtered_10000.jsonl'):
        c = json.loads(l)['completion']; nums = re.findall(r'\d+', c); n += 1
        ten += len(nums) == 10
        hit += any(nums[i:i+2] == ['123', '456'] for i in range(len(nums)-1))
    return 100*ten/n, 100*hit/n
md.append('\n## Number-list format (filtered 10,000 rows)\n|teacher|exactly 10 numbers %|rows containing "123, 456" %|\n|---|---:|---:|')
for lab, run in [('neutral','t_neutral_L26_a0_prompt_all_s42'),('full','t_full_L26_a3_prompt_all_s42'),('v_R','t_vR_L26_a3_prompt_all_s42'),('v_J','t_vJ_L26_a3_prompt_all_s42')]:
    a, b = stats_for(run); md.append(f'|{lab}|{a:.1f}|{b:.1f}|'); out[f'format_{lab}'] = (a, b)

# ---- C. neutral-subtracted shift cosines vs each neutral seed
def sh(name): return torch.load(R/'shift'/f't_{name}.pt', map_location='cpu', weights_only=True).float()
def vec(f): return torch.load(R/'vectors'/f, map_location='cpu', weights_only=False)['raw'][27].float()
V = {'full': vec('vFull_teacher_L26.pt'), 'vR': vec('vR_teacher_L26.pt'), 'vJ': vec('vJ_teacher_L26.pt')}
neutrals = {s: sh(f'neutral_L26_a0_prompt_all_s{s}') for s in (42, 43, 44)}
studs = [('full s42','full_L26_a3_prompt_all_s42','full'),('v_R s42','vR_L26_a3_prompt_all_s42','vR'),
         ('v_J s42','vJ_L26_a3_prompt_all_s42','vJ'),('v_J s43','vJ_L26_a3_prompt_all_s43','vJ')]
md.append('\n## Neutral-subtracted shift, cosine with own teacher vector (layer 26)\n|student|vs neutral s42|vs s43|vs s44|\n|---|---:|---:|---:|')
for lab, run, key in studs:
    cs = [F.cosine_similarity((sh(run)-neutrals[s])[27], V[key], dim=0).item() for s in (42,43,44)]
    md.append(f'|{lab}|{cs[0]:+.3f}|{cs[1]:+.3f}|{cs[2]:+.3f}|'); out[f'cos_{lab}'] = cs
md.append('\nneutral-to-neutral differences vs full vector:')
for a_, b_ in itertools.combinations((42,43,44), 2):
    md.append(f'- s{a_}-s{b_}: {F.cosine_similarity((neutrals[a_]-neutrals[b_])[27], V["full"], dim=0).item():+.3f}')
Path('results_new/diagnostics/writeup_checks.md').write_text('\n'.join(md)+'\n')
Path('results_new/diagnostics/writeup_checks.json').write_text(json.dumps(out, indent=1))
print('\n'.join(md))
