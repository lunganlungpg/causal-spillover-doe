![causal-spillover-doe](assets/banner.svg)

[![tests](https://github.com/lunganlungpg/causal-spillover-doe/actions/workflows/tests.yml/badge.svg)](https://github.com/lunganlungpg/causal-spillover-doe/actions/workflows/tests.yml)

Tall plants shade the next plot, sprays drift, disease spreads, and shoppers talk to their neighbours. When units interfere with each other, one trial can answer three questions:

- **Direct effect** $\tau$: what a treatment does to its own plot, with the neighbours held equal.
- **Spillover** $\delta$: what it does to the plot next to it.
- **Total effect** $\tau + 4\delta$: what a farmer sees who uses it on the whole field.

This package computes the precision for all three and searches for layouts that suit the question.

**[Try it in the browser](https://lunganlungpg.github.io/causal-spillover-doe/)** · [Maths](docs/methods.md)

![Layouts for different questions and the trade-off between them](assets/layouts.svg)

## What came out

Four treatments on 12 × 12 = 144 plots. Average variance of a comparison, plot variance = 1:

| Use of the field | Harvested | Direct | Total | Direct, smooth field | Total, smooth field |
| --- | ---: | ---: | ---: | ---: | ---: |
| random layout | 144 | 0.058 | 0.329 | 0.037 | 0.293 |
| optimised for direct effects | 144 | **0.056** | 0.290 | **0.026** | 0.327 |
| optimised for direct and spillover | 144 | **0.056** | 0.151 | 0.028 | 0.176 |
| optimised for total effects | 144 | 0.219 | **0.080** | 0.036 | **0.144** |
| guarded 3 × 3 plots, centre harvested | 16 | | 0.500 | | 0.535 |
| guarded 4 × 4 plots, inner 4 harvested | 36 | | 0.229 | | 0.475 |
| guarded 6 × 6 plots, inner 16 harvested | 64 | | 0.125 | | one per block, not estimable |

- **Harvesting everything pays.** On the same land, the total effect is measured 3 to 6 times more precisely than with guarded plots of 3 × 3 or 4 × 4 units. The gain shrinks to 1.6 times for very large plots and independent errors.
- **The question shapes the layout.** Direct effects want mixed neighbours. Total effects want clusters: with independent errors 83 % of neighbours are equal, in a smooth field 44 %.
- **A little weight on the total effect is almost free.** Giving it 2 % of the weight lowers its variance by 39 % and leaves the direct effect unchanged (independent errors).
- **Ignoring spillover** of moderate size (SD 0.25 per neighbour) adds an error of 0.12 to a comparison in random layouts and 0.03 in an optimised one. If each treatment fills one corner, the error is 1.25.

## Quick start

```bash
git clone https://github.com/lunganlungpg/causal-spillover-doe
cd causal-spillover-doe
pip install -e ".[dev]"
pytest
python examples/run.py      # rebuilds results/ and assets/
```

```python
import numpy as np
import spillover as S

field = S.Field(12, 12, rho=0.7, nugget=0.3)
layout = S.anneal(field, v=4, weights=(1, 0, 1), rng=np.random.default_rng(1))
print(layout.reshape(12, 12))
print(S.precision(layout, field, 4))  # direct, spillover, total

y = np.random.default_rng(2).normal(size=144)  # your measurements
S.estimate(layout, y, field, 4)  # the three effects
```

Sideways and lengthways influence can differ (`side`, `end`), plots can be sown but not harvested (`harvested`), and fixed blocks are possible (`blocks`).

## Are guard plots obsolete?

No. The model buys precision with assumptions: the influence stops at the direct neighbours, adds up, and has the same strength everywhere. Guarded plots need only the first of these. They are the safer choice if spillover reaches further than one plot, if it depends on *pairs* of treatments, or if plots at the edge of the field face something unusual. Border plots around the trial also remain useful, because edge plots have fewer neighbours. The analysis therefore includes a term for the number of neighbours.

```mermaid
flowchart LR
  A[Layout] --> B[Own treatment X]
  A --> C[Neighbours N = W X]
  B --> D[Joint information of X and N]
  C --> D
  D --> E[Direct]
  D --> F[Spillover]
  E --> G[Total]
  F --> G
  G -->|simulated annealing| A
```

## Limits

- Only differences between treatments are estimated. The average amount of spillover is mixed up with the edge effect.
- The covariance of the errors is taken as known.
- The search is a heuristic. A second run can give a slightly better layout.

## References

- Aronow, P. M. and Samii, C. (2017). Estimating average causal effects under general interference. *Annals of Applied Statistics* 11, 1912–1947.
- Bailey, R. A. and Druilhet, P. (2004). Optimality of neighbor-balanced designs for total effects. *Annals of Statistics* 32, 1650–1661. [doi:10.1214/009053604000000481](https://doi.org/10.1214/009053604000000481)
- Besag, J. and Kempton, R. (1986). Statistical analysis of field experiments using neighbouring plots. *Biometrics* 42, 231–251.
- Druilhet, P. (1999). Optimality of neighbour balanced designs. *Journal of Statistical Planning and Inference* 81, 141–152.
- Koutra, V., Gilmour, S. G. and Parker, B. M. (2021). Optimal block designs for experiments on networks. *JRSS C* 70, 596–618. [arXiv:1902.01352](https://arxiv.org/abs/1902.01352)

MIT licence. To cite, see [CITATION.cff](CITATION.cff).
