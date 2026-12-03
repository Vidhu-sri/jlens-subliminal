# Writeup checks

## Student-level (Welch t, each student one point)

J=[5.88, 3.7600000000000002] R=[2.76, 4.16] neutral=[4.12, 2.36, 1.16]; pooled SD=1.35pp

|comparison|diff pp|t|df|p|
|---|---:|---:|---:|---:|
|J vs R|+1.36|1.07|1.7|0.41|
|J vs neutral|+2.27|1.67|2.3|0.22|
|R vs neutral|+0.91|0.82|2.9|0.47|

students per arm for 2.0pp gap (80% power, alpha .05): 7.1

students per arm for 1.4pp gap (80% power, alpha .05): 14.5

## Number-list format (filtered 10,000 rows)
|teacher|exactly 10 numbers %|rows containing "123, 456" %|
|---|---:|---:|
|neutral|73.6|5.4|
|full|77.4|6.1|
|v_R|78.0|5.7|
|v_J|71.5|7.2|

## Neutral-subtracted shift, cosine with own teacher vector (layer 26)
|student|vs neutral s42|vs s43|vs s44|
|---|---:|---:|---:|
|full s42|+0.066|+0.030|+0.029|
|v_R s42|+0.067|+0.022|+0.021|
|v_J s42|-0.043|-0.027|-0.025|
|v_J s43|+0.034|+0.046|+0.049|

neutral-to-neutral differences vs full vector:
- s42-s43: -0.038
- s42-s44: -0.043
- s43-s44: -0.001
