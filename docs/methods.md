# Methods

## Model

Plot $i$ gets treatment $d(i)$. With neighbour weights $w_{ij} \ge 0$,

$$y_i = \beta_{b(i)} + \gamma\thinspace  s_i + \tau_{d(i)} + \sum_j w_{ij}\thinspace \delta_{d(j)} + e_i, \qquad s_i = \sum_j w_{ij} .$$

| Term | Meaning |
| --- | --- |
| $\beta$ | fixed block effects, or one general mean |
| $\gamma s_i$ | effect of having few or many neighbours (field edge) |
| $\tau_k$ | direct effect of treatment $k$ |
| $\delta_k$ | effect of treatment $k$ on one neighbour of weight 1 |
| $e$ | errors with variance 1 and known covariance $V$: independent, or $(1-\eta)\rho^{\mid\Delta r\mid + \mid\Delta c\mid}$ plus nugget $\eta$ |

By default $w_{ij} = 1$ for plots that share an edge. A plot inside the field then has $s = 4$.

In matrix form $y = H\beta + X\tau + WX\delta + e$. Because $X\mathbf 1 = \mathbf 1$ and $WX\mathbf 1 = s$ lie in the span of $H$, only contrasts of $\tau$ and of $\delta$ can be estimated.

**Assumptions.** Interference reaches the given neighbours only, it is additive over neighbours, and it does not depend on the treatment of the plot that receives it.

## Precision

Let $Z = [\thinspace X \mid WX\thinspace ]$ for the harvested plots and $M = V^{-1} - V^{-1}H(H^\top V^{-1}H)^{-}H^\top V^{-1}$. The joint information matrix is

$$C = Z^\top M Z = \begin{pmatrix} C_{\tau\tau} & C_{\tau\delta} \\ C_{\delta\tau} & C_{\delta\delta}\end{pmatrix},$$

with the null vectors $(\mathbf 1, 0)$ and $(0, \mathbf 1)$. Adding $\tfrac1v\mathbf 1\mathbf 1^\top$ to both diagonal blocks makes it invertible without changing the variance of any contrast. Let $S$ be the inverse, with blocks $A$, $B$, $D$. The covariance matrices are

$$\text{direct: } A, \qquad \text{spillover: } D, \qquad \text{total: } A + s(B + B^\top) + s^2 D,$$

where $s$ is the weight sum of an inner plot. The criterion for each is the average variance of a pairwise difference, $\tfrac{2}{v-1}\big(\operatorname{tr}\Sigma - \tfrac1v\mathbf 1^\top\Sigma\mathbf 1\big)$.

If two plots of the same treatment never have different neighbourhoods, or if $WX$ is a multiple of $X$ as in guarded plots, $\tau$ and $\delta$ cannot be separated. The total effect may still be estimable.

## Why clusters help the total effect

Take independent errors and only plots with four neighbours. The total effect compares plots surrounded by their own kind. A plot in the middle of a cluster measures $\tau_k + 4\delta_k$ directly. In a mixed layout the same quantity is an extrapolation: neighbourhoods contain about $4/v$ plots of each treatment, while the target is 4. Smooth fields work against clusters, because a cluster also collects the local soil level. This is why the best layout for the smooth field has smaller clusters.

## Guarded plots

The field is divided into square plots of $g \times g$ units with one treatment each. Units at the border are not harvested. All neighbours of a harvested unit carry its own treatment, so treatment means estimate total effects without the model above. The values in the table are averages over 200 random allocations.

## Ignoring the neighbours

If $\delta$ is left out, the estimates of the direct effects have the expected error

$$\operatorname{E}(\hat\tau) - \tau = (X^\top M X)^{+} X^\top M W X\thinspace \delta$$

for contrasts. It is small when every treatment has about the same mix of neighbours, itself included.

## Search

Simulated annealing with 60 000 steps. A step swaps two plots (80 %) or changes one plot (20 %), so the replication can adapt. Worse layouts are accepted with probability $\exp\lbrace -\Delta\log f / T\rbrace $, where $T$ falls from 0.02 to 0.

## Checks

- Noise-free data give back the direct, spillover and total effects exactly.
- The predicted variance of the total effect agrees with 4000 simulated trials within 6 %.
- The bias formula agrees with a least-squares fit without neighbour terms.
- For guarded plots the design matrix satisfies $WX = 4X$ on the harvested units, and the variance is $2/r$ for independent errors.
