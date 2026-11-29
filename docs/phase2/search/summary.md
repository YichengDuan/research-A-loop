# Policy search (dev seeds 0..99, worlds ['default', 'noisy', 'marginal'])

183 configurations. Objective: max mean true gain s.t. regressions <= 50% and bugs <= linear_v1 in every dev world.

**Selected:** `promotion|ladder=1|a=0.2|maxp=3|mindf=2|unp=10.0|prune=0.1`

| rank | config | feasible | mean gain % | mean regressions | mean tokens | gain default | gain noisy | gain marginal |
|---|---|---|---|---|---|---|---|---|
| 1 | `linear_v1` | no | 12.56 | 0.330 | 9.71e+05 | 17.39 | 15.41 | 4.90 |
| 2 | `stats_off|ladder=0` | no | 12.37 | 0.423 | 1.03e+06 | 18.28 | 14.48 | 4.35 |
| 3 | `stats_off|ladder=1` | no | 11.73 | 0.480 | 1.06e+06 | 17.14 | 14.01 | 4.05 |
| 4 | `promotion|ladder=0|a=0.2|maxp=6|mindf=3|unp=10.0` | no | 8.67 | 0.127 | 4.3e+05 | 15.00 | 8.90 | 2.13 |
| 5 | `promotion|ladder=1|a=0.2|maxp=3|mindf=2|unp=10.0|prune=0.1` | yes | 8.57 | 0.107 | 5.17e+05 | 14.90 | 8.51 | 2.31 |
| 6 | `promotion|ladder=1|a=0.2|maxp=3|mindf=2|unp=10.0|prune=0.3` | yes | 8.49 | 0.107 | 5.48e+05 | 15.01 | 8.12 | 2.33 |
| 7 | `promotion|ladder=0|a=0.2|maxp=6|mindf=2|unp=10.0` | yes | 8.47 | 0.113 | 4.44e+05 | 14.94 | 7.93 | 2.52 |
| 8 | `promotion|ladder=0|a=0.2|maxp=3|mindf=2|unp=10.0` | no | 8.45 | 0.113 | 4.98e+05 | 14.95 | 8.13 | 2.27 |
| 9 | `promotion|ladder=0|a=0.2|maxp=4|mindf=3|unp=10.0` | no | 8.37 | 0.140 | 4.55e+05 | 15.11 | 8.43 | 1.59 |
| 10 | `promotion|ladder=1|a=0.2|maxp=4|mindf=2|unp=10.0|prune=0.3` | yes | 8.32 | 0.077 | 5.31e+05 | 15.32 | 7.41 | 2.22 |
| 11 | `promotion|ladder=1|a=0.2|maxp=4|mindf=2|unp=10.0|prune=0.1` | yes | 8.29 | 0.080 | 4.94e+05 | 15.19 | 7.51 | 2.18 |
| 12 | `promotion|ladder=1|a=0.2|maxp=4|mindf=2|unp=6.0|prune=0.1` | yes | 8.29 | 0.093 | 5.65e+05 | 15.07 | 8.20 | 1.61 |
| 13 | `always|ladder=1|a=0.2|maxp=4|mindf=2|prune=0.3` | yes | 8.29 | 0.103 | 3.98e+05 | 15.65 | 7.73 | 1.49 |
| 14 | `promotion|ladder=1|a=0.2|maxp=3|mindf=2|unp=6.0|prune=0.1` | yes | 8.26 | 0.097 | 5.86e+05 | 14.43 | 8.34 | 2.02 |
| 15 | `promotion|ladder=0|a=0.2|maxp=6|mindf=2|unp=6.0` | yes | 8.23 | 0.110 | 5.19e+05 | 14.60 | 8.56 | 1.54 |
| 16 | `promotion|ladder=1|a=0.2|maxp=6|mindf=2|unp=6.0|prune=0.1` | yes | 8.23 | 0.087 | 5.28e+05 | 14.94 | 8.01 | 1.73 |
| 17 | `promotion|ladder=0|a=0.2|maxp=4|mindf=2|unp=10.0` | no | 8.22 | 0.127 | 4.71e+05 | 14.79 | 7.88 | 1.97 |
| 18 | `promotion|ladder=1|a=0.2|maxp=4|mindf=2|unp=4.0|prune=0.1` | yes | 8.18 | 0.073 | 6.01e+05 | 14.34 | 8.47 | 1.73 |
| 19 | `always|ladder=1|a=0.2|maxp=3|mindf=2|prune=0.3` | no | 8.18 | 0.143 | 4.32e+05 | 15.40 | 7.09 | 2.04 |
| 20 | `promotion|ladder=0|a=0.2|maxp=4|mindf=2|unp=6.0` | no | 8.15 | 0.137 | 5.51e+05 | 14.49 | 8.28 | 1.68 |
| 21 | `promotion|ladder=0|a=0.2|maxp=4|mindf=3|unp=6.0` | yes | 8.13 | 0.120 | 5.29e+05 | 14.69 | 7.74 | 1.96 |
| 22 | `promotion|ladder=0|a=0.2|maxp=6|mindf=3|unp=6.0` | no | 8.11 | 0.107 | 5.05e+05 | 14.19 | 8.35 | 1.78 |
| 23 | `promotion|ladder=0|a=0.2|maxp=3|mindf=2|unp=6.0` | no | 8.10 | 0.143 | 5.72e+05 | 14.30 | 8.32 | 1.69 |
| 24 | `promotion|ladder=1|a=0.2|maxp=3|mindf=2|unp=4.0|prune=0.1` | yes | 8.10 | 0.077 | 6.23e+05 | 13.66 | 8.90 | 1.73 |
| 25 | `promotion|ladder=1|a=0.2|maxp=6|mindf=2|unp=4.0|prune=0.1` | yes | 8.07 | 0.067 | 5.61e+05 | 14.32 | 8.24 | 1.65 |
| 26 | `always|ladder=1|a=0.2|maxp=6|mindf=2|prune=0.3` | yes | 7.95 | 0.080 | 3.75e+05 | 15.79 | 6.20 | 1.84 |
| 27 | `promotion|ladder=1|a=0.2|maxp=6|mindf=2|unp=10.0|prune=0.1` | yes | 7.93 | 0.073 | 4.59e+05 | 14.91 | 7.12 | 1.77 |
| 28 | `always|ladder=1|a=0.2|maxp=4|mindf=2|prune=0.1` | no | 7.91 | 0.107 | 3.53e+05 | 14.43 | 7.60 | 1.71 |
| 29 | `promotion|ladder=1|a=0.2|maxp=6|mindf=2|unp=10.0|prune=0.3` | yes | 7.87 | 0.077 | 4.94e+05 | 14.91 | 7.02 | 1.68 |
| 30 | `promotion|ladder=1|a=0.2|maxp=4|mindf=3|unp=10.0|prune=0.1` | no | 7.81 | 0.090 | 4.79e+05 | 14.41 | 7.30 | 1.73 |
| 31 | `promotion|ladder=1|a=0.2|maxp=4|mindf=3|unp=10.0|prune=0.3` | no | 7.80 | 0.087 | 5.17e+05 | 14.66 | 6.96 | 1.78 |
| 32 | `promotion|ladder=0|a=0.2|maxp=6|mindf=3|unp=4.0` | yes | 7.79 | 0.110 | 5.53e+05 | 13.92 | 7.80 | 1.65 |
| 33 | `promotion|ladder=1|a=0.2|maxp=6|mindf=2|unp=6.0|prune=0.3` | yes | 7.78 | 0.077 | 5.8e+05 | 14.13 | 7.68 | 1.52 |
| 34 | `always|ladder=1|a=0.2|maxp=4|mindf=3|prune=0.3` | no | 7.75 | 0.100 | 3.84e+05 | 14.08 | 7.81 | 1.37 |
| 35 | `promotion|ladder=0|a=0.2|maxp=6|mindf=2|unp=4.0` | yes | 7.74 | 0.117 | 5.69e+05 | 13.80 | 7.96 | 1.45 |
| 36 | `always|ladder=1|a=0.2|maxp=3|mindf=2|prune=0.1` | no | 7.70 | 0.150 | 3.83e+05 | 14.21 | 6.53 | 2.37 |
| 37 | `promotion|ladder=1|a=0.2|maxp=6|mindf=3|unp=10.0|prune=0.1` | yes | 7.66 | 0.073 | 4.45e+05 | 14.28 | 7.19 | 1.51 |
| 38 | `promotion|ladder=0|a=0.2|maxp=4|mindf=3|unp=4.0` | yes | 7.65 | 0.113 | 5.75e+05 | 14.00 | 7.33 | 1.62 |
| 39 | `promotion|ladder=1|a=0.2|maxp=4|mindf=2|unp=6.0|prune=0.3` | yes | 7.63 | 0.077 | 6.18e+05 | 14.10 | 7.42 | 1.39 |
| 40 | `always|ladder=0|a=0.2|maxp=4|mindf=2` | no | 7.62 | 0.090 | 3.32e+05 | 13.21 | 7.69 | 1.97 |

Pareto front (gain vs regressions): `linear_v1`, `promotion|ladder=0|a=0.2|maxp=6|mindf=3|unp=10.0`, `promotion|ladder=1|a=0.2|maxp=3|mindf=2|unp=10.0|prune=0.1`, `promotion|ladder=1|a=0.2|maxp=4|mindf=2|unp=10.0|prune=0.3`, `promotion|ladder=1|a=0.2|maxp=4|mindf=2|unp=4.0|prune=0.1`, `promotion|ladder=1|a=0.2|maxp=6|mindf=2|unp=4.0|prune=0.1`, `promotion|ladder=1|a=0.1|maxp=6|mindf=2|unp=10.0|prune=0.1`, `promotion|ladder=1|a=0.05|maxp=6|mindf=2|unp=10.0|prune=0.1`, `promotion|ladder=1|a=0.05|maxp=6|mindf=3|unp=10.0|prune=0.3`