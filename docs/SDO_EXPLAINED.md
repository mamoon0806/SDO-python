# The SDO, step by step: what happens to the data, and why

This document follows one dataset through the whole SDO Analysis Toolkit pipeline, as it runs in
`sdoAnalysis_demo.m` and in this port (`scripts/sdo_analysis_demo.py`). At every step it says:

- **what goes in and what comes out** (shapes, units, the function that does it),
- **what happens mathematically**,
- **why**: the reasoning behind the step, and in particular why the analysis *conditions* on the
  things it does.

It assumes you know what a histogram is and have seen basic probability notation. Everything else,
including joint and conditional distributions and transition matrices, is built up in
[Part 1](#part-1-the-probability-you-need).

All numbers and pictures come from the demo data: EMG channel 6 (**VE**, a vastus muscle envelope)
and spiking unit 4 (**channel17_unit3**), 3 trials of about 60 s each at 2 kHz. The figures are made by
`uv run python scripts/make_doc_figures.py`.

---

## Contents

- [Part 0: the question, and the idea in one page](#part-0-the-question-and-the-idea-in-one-page)
- [Part 1: the probability you need](#part-1-the-probability-you-need)
- [Part 2: the pipeline](#part-2-the-pipeline)
  - [Step 1: Load the data](#step-1-load-the-data)
  - [Step 2: Turn the signal into states](#step-2-turn-the-signal-into-states)
  - [Step 3: Look before and after each spike (px0, px1)](#step-3-look-before-and-after-each-spike-px0-px1)
  - [Step 4: Build the joint SDO](#step-4-build-the-joint-sdo)
  - [Step 5: Condition on the starting state; the differential SDO](#step-5-condition-on-the-starting-state-the-differential-sdo)
  - [Step 6: The STIRPD (the same data, viewed in time)](#step-6-the-stirpd-the-same-data-viewed-in-time)
  - [Step 7: The background SDO: what happens with no spike](#step-7-the-background-sdo-what-happens-with-no-spike)
  - [Step 8: Shuffled SDOs: what happens by chance](#step-8-shuffled-sdos-what-happens-by-chance)
  - [Step 9: Reparameterisation: compare like with like](#step-9-reparameterisation-compare-like-with-like)
  - [Step 10: Statistics: is the effect real?](#step-10-statistics-is-the-effect-real)
  - [Step 11: The figures](#step-11-the-figures)
  - [Step 12: Prediction error: does the SDO beat simpler explanations?](#step-12-prediction-error-does-the-sdo-beat-simpler-explanations)
- [Part 3: what an SDO does and does not tell you](#part-3-what-an-sdo-does-and-does-not-tell-you)
- [Appendix A: notation and symbols](#appendix-a-notation-and-symbols)
- [Appendix B: where each step lives in the code](#appendix-b-where-each-step-lives-in-the-code)

---

## Part 0: the question, and the idea in one page

We record two things at the same time:

1. a **continuous signal** $`x(t)`$, here the smoothed amplitude (envelope) of a muscle's EMG, and
2. a **spike train**: the times at which one neuron fired.

The question is: **when this neuron fires, what happens to the muscle signal next?**

The obvious first attempt is the **spike-triggered average** (STA): cut out the signal around every
spike, line the pieces up on the spike, and average them. If the average rises after the spike, the
neuron "drives" the muscle. The STA is useful, but it has three blind spots, and the SDO exists to
fix them.

**Blind spot 1: the effect can depend on where the signal starts.** A spike might push a quiet muscle
up a lot and an already very active muscle up only a little (it is near its ceiling). It might even
push an active muscle *down*. One average curve cannot show "it depends on where you start".

**Blind spot 2: neurons do not fire at random moments.** This neuron fires mostly when VE is already
high (you will see this in [Step 4](#step-4-build-the-joint-sdo)). The STA mixes two separate facts:
*the neuron prefers to fire when the muscle is active* and *the spike changes the muscle*. Which
starting states the neuron fires in is a **selection effect**, and you have to separate it from the
effect of the spike.

**Blind spot 3: the signal moves by itself.** Muscle activity rises and falls in bursts whether or
not this particular neuron fires. A signal that is high now tends to come down later; a burst that is
rising tends to keep rising for a while. Any change we see after a spike has to be compared with the
change that would have happened *anyway*.

**An analogy.** Suppose you want to know whether a coach's half-time talk helps a team.
- *Blind spot 1:* the talk may help a team that is losing badly but do nothing for a team that is
  already winning, so you should look separately at each half-time score.
- *Blind spot 2:* coaches give the talk mostly when the team is losing, so "teams that got the talk"
  are not a typical sample of teams.
- *Blind spot 3:* teams that are losing at half-time often do better in the second half anyway
  (regression to the mean).

The fair comparison is: **among teams with the same half-time score, do the ones that got the talk
do better in the second half than the ones that didn't?**

The SDO makes exactly this comparison for spikes:

> For each possible **starting state** $`x_0`$ of the signal just before a spike, estimate the
> probability distribution of the **state just after**, $`x_1`$:
> ```math
> P(x_1 \mid x_0,\, \text{spike})
> ```
> Then compare it with the same quantity when there is **no spike** (the *background*) and when
> the spikes are moved to **random times** (the *shuffles*), *holding the starting state fixed*.

"Holding the starting state fixed" is what **conditioning on $`x_0`$** means. It deals with blind spot 1
(we get one answer per starting state) and blind spot 2 (we never compare a high-start spike
with a low-start non-spike). The background and shuffle comparisons deal with blind spot 3.

The rest of this document shows how each of those quantities is computed from raw data.

---

## Part 1: the probability you need

### 1.1 A distribution is a vector

Cut the range of the signal into $`N`$ bins (**states**), numbered $`1 \dots N`$ ($`N = 20`$ here). A
**probability distribution over states** is a list of $`N`$ non-negative numbers that add up to 1:

```math
p = \begin{pmatrix} p_1 \\ p_2 \\ \vdots \\ p_N \end{pmatrix}, \qquad p_i = P(\text{state} = i), \qquad \sum_i p_i = 1
```

Throughout the toolkit, distributions are **column vectors**. A collection of distributions (for
example one per spike) is a matrix with one column each.

### 1.2 Joint, marginal and conditional

Take two random quantities: $`X_0`$, the state *before*, and $`X_1`$, the state *after*.

- The **joint distribution** $`P(X_0 = j,\, X_1 = i)`$ gives the probability of *both*: starting in $`j`$
  *and* ending in $`i`$. With $`N`$ states it is an $`N \times N`$ table. **Convention used everywhere in
  the toolkit: rows are the "after" state $`i`$ and columns are the "before" state $`j`$.** So entry
  $`(i, j)`$ means "from $`j`$ to $`i`$".
- A **marginal** is what you get by adding up the joint over the variable you don't care about. Adding
  down a column gives the probability of the starting state:

```math
P(X_0 = j) = \sum_i P(X_0 = j,\, X_1 = i) \quad\text{(column sums)}
```

- A **conditional** answers "*given* that we started in $`j`$, where do we end up?":

```math
P(X_1 = i \mid X_0 = j) = \frac{P(X_0 = j,\, X_1 = i)}{P(X_0 = j)}
```

In matrix terms: **divide each column of the joint table by its column sum.** Each column of the
result adds up to 1, because it is a distribution over end states for that one start state.

The joint and the conditional answer different questions:

| | Joint $`P(x_0, x_1)`$ | Conditional $`P(x_1 \mid x_0)`$ |
|---|---|---|
| Question | "How often do we see the move $`j \to i`$?" | "If we start at $`j`$, how likely is $`i`$?" |
| Depends on how often we start at $`j`$? | **Yes** | **No** |
| Columns sum to | $`P(x_0 = j)`$ | 1 |

The second row is what matters for Blind spot 2. The joint mixes together *how the signal moves*
and *how often each starting point was visited*. The conditional removes the second part.

### 1.3 A transition matrix moves a distribution forward

Put the conditional probabilities into a matrix $`T`$ with $`T_{ij} = P(X_1 = i \mid X_0 = j)`$. Each
column of $`T`$ adds up to 1. If you know the distribution $`p^{(0)}`$ of the starting state, the
distribution of the end state is

```math
p^{(1)}_i = \sum_j P(X_1 = i \mid X_0 = j)\, P(X_0 = j) \qquad\Longleftrightarrow\qquad p^{(1)} = T\, p^{(0)}
```

This is the **law of total probability**: to end up in $`i`$, you must have started somewhere, so you add
up over every starting point $`j`$. A matrix used this way is called a **Markov** or **transition
operator**. An SDO is a transition operator estimated around spikes; the name *stochastic dynamic
operator* means a linear operator that describes how a probability distribution changes over a short
time.

### 1.4 The "change" operator

Often we care about the **change** $`p^{(1)} - p^{(0)}`$ rather than the end distribution itself.
Because $`p^{(0)} = I\, p^{(0)}`$ ($`I`$ is the identity matrix),

```math
p^{(1)} - p^{(0)} = (T - I)\, p^{(0)}
```

The matrix $`L = T - I`$ is the **differential** form. Its properties follow directly:

- **Every column sums to 0.** Probability is only moved around, never created or destroyed.
- **The diagonal is $`\le 0`$.** $`L_{jj} = P(\text{stay at } j) - 1 = -P(\text{leave } j)`$.
- **Off-diagonal entries are $`\ge 0`$.** $`L_{ij}`$ is the probability of moving from $`j`$ to $`i`$.
- **Entries below the diagonal** ($`i > j`$) are moves **up**, to higher states. Entries **above** the
  diagonal are moves **down**.

### 1.5 A three-state example

Suppose the signal has states Low, Mid, High, and around spikes we counted these (start → end) pairs:

| | start Low | start Mid | start High |
|---|---|---|---|
| **end Low**  | 2 | 1 | 0 |
| **end Mid**  | 6 | 3 | 1 |
| **end High** | 2 | 16 | 9 |
| column total | 10 | 20 | 10 |

There are 40 spikes. Dividing by 40 gives the **joint**. Its column sums $`(0.25, 0.5, 0.25)`$ are
$`P(x_0)`$: half of the spikes happened when the signal was Mid.

Dividing each column by its *own* total gives the **conditional** $`T`$:

```math
T = \begin{pmatrix} 0.2 & 0.05 & 0 \\ 0.6 & 0.15 & 0.1 \\ 0.2 & 0.8 & 0.9 \end{pmatrix}, \qquad
L = T - I = \begin{pmatrix} -0.8 & 0.05 & 0 \\ 0.6 & -0.85 & 0.1 \\ 0.2 & 0.8 & -0.1 \end{pmatrix}
```

Reading $`L`$ column by column:
- From **Low**, 80% of the probability leaves: 60% goes to Mid and 20% to High.
- From **Mid**, 85% leaves, mostly up to High.
- From **High**, only 10% leaves.

So the spike pushes the signal up from every starting state. In the joint table, the "Mid" column
looks biggest only because more spikes happened at Mid. **That is the selection effect, and dividing
by the column sum removes it.**

---

## Part 2: the pipeline

```mermaid
flowchart TD
    A["xtData: EMG envelopes<br/>11 channels x 3 trials, 2 kHz"] --> B["Step 2: discretize<br/>20 log-spaced states"]
    P["ppData: spike times<br/>13 units x 3 trials"] --> S["ISI shuffle<br/>1000 fake spike trains per unit"]
    B --> C["Step 3: px0, px1 per spike<br/>state histograms, 10 ms before / after"]
    P --> C
    C --> D["Step 4: joint SDO M<br/>average of px1 px0^T"]
    D --> E["Step 5: differential SDO L<br/>M - diag(column sums)"]
    B --> G["Step 7: background SDO<br/>every sample treated as an event"]
    S --> H["Step 8: shuffled SDOs<br/>1000 null SDOs"]
    B --> H
    P --> R["Step 6: STIRPD<br/>state histogram per time bin"]
    B --> R
    E --> K["Step 9: reparameterise<br/>same p(x0) for every comparison"]
    G --> K
    H --> K
    K --> T["Step 10: performStats, testStatSig<br/>is the unit outside the shuffle distribution?"]
    T --> F["Step 11: plotHeader figures"]
    E --> Q["Step 12: prediction error H1-H7<br/>does the SDO predict better than simpler models?"]
    G --> Q
```

The demo runs this for **every** pair (11 EMG channels × 13 units = 143 SDOs). Every step below is
described for **one** pair.

---

### Step 1: Load the data

| | |
|---|---|
| **Code** | `xtdc = XtDataCell().import_(...)`, `ppdc = PpDataCell().import_(...)` (`sdo/io.py`, `sdo/classes.py`) |
| **MATLAB** | `xtDataCell.import`, `ppDataCell.import` |
| **In** | `example_xtData.mat`, `example_ppData.mat` |
| **Out** | `XtData`: per trial and channel, an `envelope` vector (~120 000 samples per trial, `fs` = 2000 Hz). `PpData`: per trial and unit, a vector of spike `times` in seconds |

For the demo pair, VE has 120 036 / 120 032 / 120 032 samples in the three trials (about 60 s
each), and unit 4 fired **308 + 97 + 39 = 444** spikes.

Two small bookkeeping details matter later:
- Spike times are turned into sample numbers with $`\text{round}(f_s \cdot t)`$, using the **EMG**
  sampling rate (2 kHz), not the spike recording rate (30 kHz).
- `ppDataCell.trTimeLen(tr)` (the "trial length" used in Step 6) is the time of the **last spike of
  any unit** in that trial, not the length of the EMG signal.

---

### Step 2: Turn the signal into states

| | |
|---|---|
| **Code** | `xtdc.discretize()`, which calls `get_xt_signal_levels` and `matlab_discretize` (`sdo/state.py`) |
| **MATLAB** | `xtDataCell.discretize`, `pxTools.getXtSignalLevels`, `discretize` |
| **In** | the envelope $`x(t)`$ of each channel |
| **Out** | `signal_levels`: 21 bin edges; `state_signal`: an integer state $`1 \dots 20`$ for every sample |

**What happens.**

1. For each channel, find the largest and smallest envelope value across **all trials**
   (`maxMode = 'xTrialxSeg'`), so one set of edges serves the whole recording and states mean the same
   thing in every trial.
2. Space 21 edges **logarithmically** between them (`mapMethod = 'log'`):

```math
e_k = \exp\!\Big(\log x_{\min} + \tfrac{k}{20}\big(\log x_{\max} - \log x_{\min}\big)\Big), \quad k = 0 \dots 20
```

(The minimum is floored at $`10^{-6}`$ so that the log is defined.)
3. Replace the outermost edges with $`-\infty`$ and $`+\infty`$ (`allowClipping`), so every possible
   value falls into some state.
4. Assign each sample the bin it falls in: bin $`k`$ is $`[e_{k-1}, e_k)`$, and the last bin also includes
   its right edge.

For VE the interior edges run from 1.33 to 86.1, and each edge is about **1.26× the previous one**.

![states](img/01_states.png)

*(a) Two seconds of the VE envelope on a log axis. The grey lines are the state edges and the red ticks
are spikes of unit 4. The signal is strongly rhythmic, and the unit fires near the top of each burst.
(b) The same signal as an integer state. (c) The fraction of all samples spent in each state, over the
whole trial.*

**Why discretize at all?** The SDO is built from probability *distributions* over a finite set of
states, which is what lets it say "from *this* starting level, the signal goes *there*, with *these*
probabilities" without assuming a shape (linear, Gaussian, ...) for the effect. With 20 states, every
pre/post pair is a cell in a 20 × 20 table.

**Why log spacing?** EMG amplitude behaves multiplicatively. A change from 2 to 4 is as meaningful as a
change from 40 to 80, and the signal spends most of its time at low amplitudes. Log bins give the
quiet range as much resolution as the loud range. With linear bins, most of the data would fall into
the bottom two or three states.

**Why clip to ±∞?** With $`-\infty`$ and $`+\infty`$ as the outer edges, the analysis never has to throw
away a sample for being out of range, which would quietly bias the distributions.

---

### Step 3: Look before and after each spike (px0, px1)

| | |
|---|---|
| **Code** | `get_trialwise_pxt_pair`, `get_pxt_from_xt`, `get_pxt_core`, `ffxt`, `normpdfcol2unity` (`sdo/px.py`) |
| **MATLAB** | `pxTools.getTrialwisePxt`, `getPxtFromXt`, `get_pxt_core`, `ffxt`, `normpdfcol2unity` |
| **In** | the state signal of one channel, and the spike sample numbers of one unit |
| **Out** | `px0`, `px1`: two $`20 \times n_{\text{spikes}}`$ matrices per trial. Column $`k`$ is the state distribution just *before* and just *after* spike $`k`$ |

**What happens, for one spike at sample $`s`$:**

1. **Windows.** Take 20 samples (10 ms at 2 kHz) before and 20 after. The demo uses a shift of one
   sample (`nShift = 1`), so the windows are
   - before: samples $`s-18 \dots s+1`$, which gives **px0**;
   - after: samples $`s+2 \dots s+21`$, which gives **px1**.

   Indices that fall off either end of the trial are clamped to the first or last sample.
2. **Count.** Make a histogram of the 20 states in each window and divide by 20. This gives a
   distribution over the 20 states.
3. **Smooth across states.** Convolve each column with the Gaussian kernel $`(0.274, 0.452, 0.274)`$
   *along the state axis*. The convolution is run forward and then backward (`filtfilt`), so the
   result is not shifted, and its effective width is about ±2 states.
4. **Renormalise** every column so it adds up to 1 again.

![one spike](img/02_one_spike.png)

*(a) One real spike (trial 1, t = 20.248 s, sample 40 496). The state climbs from 13 to 19 during
the 10 ms before the spike and stays at 18–19 for the 10 ms after it. (b) The 20 "before" samples
are spread over states 13–19 (bars). After smoothing (black line) the distribution is a little wider.
(c) The "after" samples are 85% state 19 and 15% state 18. (d) The outer product
$`px_1\,px_0^{\mathsf T}`$, which is this spike's contribution to the SDO (Step 4).*

**Why a window and a distribution, not one sample before and one after?**
- A single sample is noisy. Even after enveloping, the EMG wiggles from one sample to the next.
- The spike's effect on a muscle is spread over several milliseconds and is not tied to one exact
  sample.
- A distribution keeps the **uncertainty** about which state the signal was "really" in. When the
  signal is climbing quickly (as in panel a), the honest answer to "what state was it in before the
  spike?" is "somewhere in 13–19", and px0 records exactly that.

**Why smooth across states?** The state edges are arbitrary lines. A value just below an edge and a
value just above it are almost the same, yet they land in different bins. Smoothing spreads each count
a little into the neighbouring states, so the result depends less on exactly where the edges fall. It
also keeps rare states from producing ragged estimates. (This is **regularisation**: a small, deliberate
bias that buys a large reduction in noise.)

**Why the shift?** With `nShift = 1` the spike sample itself (and the one after it) is counted as "before".
The "after" window starts two samples after the spike, so it holds only time points at which the spike
has already happened.

---

### Step 4: Build the joint SDO

| | |
|---|---|
| **Code** | `sdo3` and `observed_sdo_pair` (`sdo/compute.py`) |
| **MATLAB** | `SAT.compute.sdo3`, `SAT.compute.populateSDOArray3` |
| **In** | px0, px1 for every spike of the unit, in every trial |
| **Out** | `sdos_joint[u]` ($`M`$, 20 × 20) |

**What happens.**

```math
M = \frac{1}{N_{\text{spikes}}} \sum_{k=1}^{N_{\text{spikes}}} px_1^{(k)} \big(px_0^{(k)}\big)^{\mathsf T}
\qquad\Longleftrightarrow\qquad
M_{ij} = \frac{1}{N_{\text{spikes}}} \sum_k px_1^{(k)}[i]\; px_0^{(k)}[j]
```

`sdo3` computes the sum as one matrix product, `px1 @ px0.T`, per trial. `populateSDOArray3` adds up the
trials and divides by the total number of spikes (444).

**Where the formula comes from.** Here is a recipe that turns one spike into a single
(before, after) pair:

1. pick one sample at random from the "before" window: it is in state $`j`$ with probability
   $`px_0[j]`$;
2. independently, pick one sample at random from the "after" window: it is in state $`i`$ with
   probability $`px_1[i]`$.

The probability that this recipe gives the pair $`(j \to i)`$ is $`px_1[i] \cdot px_0[j]`$, which is entry
$`(i, j)`$ of the **outer product** $`px_1\,px_0^{\mathsf T}`$. Panel (d) of the previous figure is this
"vote" for one spike. Averaging over all spikes gives

```math
M_{ij} = P(X_0 = j,\, X_1 = i \mid \text{spike})
```

the **joint distribution** of (state before, state after) around a randomly chosen spike. It is the
"soft" version of the 3-state counting table in [§1.5](#15-a-three-state-example): instead of each spike
adding 1 to a single cell, each spike spreads one unit of probability over the cells, in proportion
to how uncertain its before and after states are.

**Checks you can do.**
- Every outer product of two distributions sums to 1, so **$`M`$ sums to 1** (1.000000 for the demo).
- The **column sums** of $`M`$ are the average px0. Each $`px_1^{(k)}`$ sums to 1, so the inner sum
  in brackets drops out:

```math
\sum_i M_{ij} = \frac{1}{N}\sum_k px_0^{(k)}[j] \left(\sum_i px_1^{(k)}[i]\right) = \frac{1}{N}\sum_k px_0^{(k)}[j] = P(X_0 = j \mid \text{spike})
```

So the joint SDO already contains the **distribution of states at which the neuron fires**.

![sdo anatomy](img/03_sdo_anatomy.png)

*(a) The joint SDO $`M`$ for VE × unit 4: almost all of its mass is in the top-right corner. (b) Its
column sums, i.e. where the signal was just before the spikes (blue), compared with where it is over
all time (grey). The unit fires mostly at states 14–18 (mean 15.7), while the signal as a whole
spends most of its time around state 7–11 (mean 11.1). This is the **selection effect** of blind
spot 2, made visible. (c) and (d) are explained in Step 5.*

Panel (b) is the reason the joint SDO alone cannot be read as "the effect of the spike". Its bright
corner says at least as much about **when the neuron chooses to fire** as about **what the spike
does**.

---

### Step 5: Condition on the starting state; the differential SDO

| | |
|---|---|
| **Code** | `sdo3` (returns $`L`$ as well as $`M`$), `normsdo` (`sdo/sdo_utils.py`) |
| **MATLAB** | `SAT.compute.sdo3`, `SAT.sdoUtils.normsdo` |
| **In** | the joint SDO $`M`$ |
| **Out** | `sdos[u]` ($`L`$, the differential SDO, 20 × 20); `normsdo(L, M)` (the conditional form) |

**What happens.** `sdo3` returns, along with $`M`$,

```math
L = M - \mathrm{diag}\big(\text{column sums of } M\big)
```

This subtracts $`P(X_0 = j)`$ from each diagonal entry $`M_{jj}`$. To see what $`L`$ means, write
$`M = T \mathrm{diag}(p_0)`$, where $`T = P(x_1 \mid x_0, \text{spike})`$ is the conditional (each
column of the joint is the conditional column times how often we started there), and
$`p_0 = P(x_0 \mid \text{spike})`$. Then

```math
L = T\mathrm{diag}(p_0) - \mathrm{diag}(p_0) = (T - I)\mathrm{diag}(p_0)
```

So **$`L`$ is the change operator $`T - I`$ from [§1.4](#14-the-change-operator), with each column weighted by
how often spikes started in that state.** As expected, every column of $`L`$ sums to 0 (the largest
deviation in the demo is $`2 \times 10^{-17}`$, i.e. rounding error).

Dividing each column of $`L`$ by the column sum of $`M`$ (that is what `normsdo` does) removes the weight
and leaves the **conditional change operator**:

```math
\tilde L = \mathrm{normsdo}(L, M) = T - I = P(x_1 \mid x_0, \text{spike}) - I
```

Columns in which the unit never fired have no information. `normsdo` sets them to 0 (and the conditional
joint to the identity: "no data, assume nothing changes").

**This division is the conditioning step.** It is exactly what removes blind spot 2. After it, column
$`j`$ answers *"given that the signal was in state $`j`$ when the neuron fired, where did it go?"*, whether
the neuron fired there 3 times or 300 times. (How often it fired there affects only how *reliable*
that column is. Steps 8–10 deal with reliability.)

Back to the figure above:
- **(c)** $`T = P(x_1 \mid x_0, \text{spike})`$. Each column is a distribution and sums to 1.
- **(d)** $`\tilde L = T - I`$, drawn with the toolkit's SDO colour map: teal is negative (probability
  leaving), white is zero, red/orange is positive (probability arriving). The diagonal is teal because
  that is where probability leaves from.

**How to read the demo result (d):**
- **Starting at state 11 or above**, almost all probability moves to **states 18–20** within 10 ms (the
  orange band at the top). After a spike, the signal ends up near the top of its range whatever
  high-ish state it started in.
- **Starting at states 5–10** (rare, see panel b) the moves are small and go both ways around the
  diagonal.
- **Columns 1–4** are blank: the neuron (almost) never fired there.

**The SDO as a prediction machine.** Because $`\tilde L = T - I`$,

```math
\widehat{px_1} = px_0 + \tilde L\, px_0 = T\, px_0
```

Given the state distribution before a spike, the SDO predicts the distribution after it. Step 12 tests
exactly this prediction.

**Two normalisations you will see in plots.** `plotJointDiffSDO` draws the SDOs in two ways:
- **`'unity'`**: each matrix divided by its own column sums ($`T - I`$ above). This shows the
  per-state effect.
- **`'px0'`**: each matrix *reparameterised* to the **unit's** $`p(x_0)`$ (see Step 9). This shows the
  effect weighted by how often the neuron actually fires in each state, and puts the unit, background
  and shuffle matrices on the same footing.

Some functions call dividing by the column sum "px0 normalisation", and the plot option `'px0'` means
reparameterisation. These are different operations; check which one a figure uses.

---

### Step 6: The STIRPD (the same data, viewed in time)

| | |
|---|---|
| **Code** | `stirpd_pair`, `get_perievent_indices`, `get_stirpd` (`sdo/stirpd.py`) |
| **MATLAB** | `ppDataCell.getPerieventIndices`, `pxTools.getStirpd` |
| **In** | state signal and spike samples |
| **Out** | `stirpd[u]`: 20 states × 40 time bins |

The **spike-triggered impulse-response probability distribution** (STIRPD) uses the same 40 samples
around each spike (20 before, 20 after). Instead of pooling each window into one histogram, it makes a
separate histogram **for every time bin**, across all 444 spikes:

```math
\text{STIRPD}[i, t] = \frac{\#\{\text{spikes whose state at offset } t \text{ is } i\}}{N_{\text{spikes}}}
```

Each column sums to 1. It is the probabilistic version of the spike-triggered average: instead of one
mean curve, a full distribution at each time offset.

![stirpd](img/06_stirpd.png)

*Bright means likely. The dashed line is the mean state. Around the spikes of unit 4, VE climbs from
about state 14 to 19 over the 10 ms before the spike, and stays near the top for the next 10 ms.*

**How it relates to the SDO.** The STIRPD shows **what happens over time on average** but does not
condition on the starting state. The SDO **collapses time** into "before" and "after" and conditions on
the starting state. The two complement each other: the STIRPD tells you *when* things happen, the SDO
tells you *how the outcome depends on where you started*.

(A detail kept from MATLAB: here the window indices are clamped at the trial's `trTimeLen`, the last
spike of any unit, while the px path in Step 3 clamps at the end of the signal. This only matters for
spikes within 10 ms of those limits.)

---

### Step 7: The background SDO: what happens with no spike

| | |
|---|---|
| **Code** | `all_points_px`, `background_sdo` (`sdo/compute.py`) |
| **MATLAB** | the background block of `populateSDOArray3` |
| **In** | the state signal of one channel (no spikes) |
| **Out** | `bkgrnd_sdo`, `bkgrnd_joint_sdo` (20 × 20, one per EMG channel, shared by all units) |

**What happens.**
1. Compute px0 and px1, exactly as in Step 3, treating **every sample of the trial as if it were a
   spike** (`'all points'` mode). This gives about 120 000 columns per trial.
2. In each trial, pick **10 000 of those columns at random** (uniformly, with replacement). This keeps
   the cost down. Trials shorter than 10 000 samples use every sample.
3. Run `sdo3` on them, add up over trials, and divide by the total number of draws (30 000).

**What it means.** The background joint SDO is $`P(x_0, x_1)`$ for a **random moment** in the recording,
and its conditional form is

```math
P(x_1 \mid x_0) - I \quad\text{(no conditioning on a spike)}
```

the signal's **own dynamics** over 10 ms. Where does VE go from state $`j`$, in general? This is the
"teams that did *not* get a half-time talk" of the analogy. It answers blind spot 3: if the unit's
$`P(x_1 \mid x_0, \text{spike})`$ looks just like the background $`P(x_1 \mid x_0)`$, the spike adds nothing
beyond what the signal was going to do anyway.

Note that the background's column sums (grey bars in Step 4b) are the **time-occupancy** of each state.
They are very different from the unit's $`p(x_0)`$, which is why Step 9 is needed before comparing the
two.

---

### Step 8: Shuffled SDOs: what happens by chance

| | |
|---|---|
| **Code** | `ppdc.shuffle()` → `shuffle_pp`, `shuffle_spikes_inside_range` (`sdo/shuffle.py`); `shuffle_sdo_pair` (`sdo/compute.py`) |
| **MATLAB** | `ppDataCell.shuffle`, `shuffleSpikesInsideRange`, the shuffle block of `populateSDOArray3` |
| **In** | the spike times; the "all points" px from Step 7 |
| **Out** | `shuffles[u]`: `SDOShuff` (20 × 20 × 1000), plus its mean and std, and the same for the joint |

The background asks what happens at a random *moment*. The shuffles ask a sharper question: **what
would this analysis produce for a neuron that fires just like this one, but whose spikes have no
particular timing relationship to the muscle?**

**The ISI shuffle.** For each trial, take the unit's inter-spike intervals (ISIs: the gaps between
consecutive spikes), put them in a random order, and lay them out again from the first spike. Do this
1000 times. Every shuffled train:
- has the **same number of spikes**, the **same set of ISIs** (so the same firing rate, bursts and
  refractoriness), and starts and ends at the same times as the real train;
- **places each spike at a different moment** relative to the EMG, so any precise locking between the
  spikes and the muscle is broken.

**From fake spikes to fake SDOs.** For every shuffled train, look up the precomputed "all points"
px0/px1 at the shuffled spike samples (no windows need to be recomputed) and run `sdo3` exactly as for
the real spikes. That gives **1000 null SDOs**. The toolkit keeps all of them, plus their element-wise
mean and standard deviation (population std, `ddof = 0`).

**Why this is the right null.** A neuron that fires often will produce *some* SDO with strong-looking
entries just by chance. Its spikes land in many states, and the finite sample makes the estimate noisy.
The shuffle distribution tells you how big those chance values are **for this particular neuron's spike
count and rhythm**. An SDO entry is interesting only if it falls **outside** the spread of the shuffles.

![null comparison](img/04_null_comparison.png)

*All four panels are in conditional form, $`P(x_1 \mid x_0) - I`$. (a) The unit. (b) The background. (c)
The mean of the 1000 shuffles. (b) and (c) look almost the same: spikes placed at random times
behave like random moments. Both show the signal's own dynamics, mostly small moves around the
diagonal that drift upward at high states. (d) Unit minus shuffle mean, i.e. the part of (a) that is
**not** explained by "the signal moves like this anyway". From starting states 11–20, the real spikes
move probability **up to 18–20** (red) and **away from 10–16** (teal), where the shuffles would have
put it.*

**Kept from MATLAB (see `PORTING_NOTES.md`).** The way `populateSDOArray3` reshapes the shuffled
indices means each "shuffle page" mixes spikes from several shuffled trains rather than holding one
whole train. The **mean** is unaffected, but the shuffle **std is about 2.7× wider** than a
one-train-per-page grouping would give. That makes the significance tests **conservative**: real
effects are harder to call significant. `fix_shuffle_grouping=True` switches to the one-train-per-page
grouping, which is off by default.

---

### Step 9: Reparameterisation: compare like with like

| | |
|---|---|
| **Code** | `reparameterize_sdo` (`sdo/sdo_utils.py`), `get_unit_bkgd_shuff_matrices` (`sdo/stats.py`) |
| **MATLAB** | `SAT.sdoUtils.reparameterizeSdo`, `get_UnitBkgdShuff_Matrices` |
| **In** | any SDO pair $`(L, M)`$ (background, shuffles), plus the unit's joint SDO |
| **Out** | the same SDO, re-expressed as if it had the **unit's** starting-state distribution |

**The problem.** We now have three raw differential SDOs: unit, background and shuffles. Each is
$`(T - I)\mathrm{diag}(p_0)`$, but each has a **different $`p_0`$**:
- the unit's $`p_0`$ is concentrated at states 14–18 (where it fires);
- the background's $`p_0`$ is the overall time-occupancy, centred around 7–11;
- each shuffle's $`p_0`$ is somewhere in between and varies from shuffle to shuffle.

Compare the raw matrices directly and they will differ simply because they **start from different
places**. That is blind spot 2 again, in a new form.

**The fix.** Keep each matrix's own **dynamics** $`T - I`$, but give it the **unit's** weights:

```math
\text{reparam}(L, M;\, p_0^{\text{unit}}) = \mathrm{normsdo}(L, M)\, \mathrm{diag}\big(p_0^{\text{unit}}\big) = (T - I)\, \mathrm{diag}\big(p_0^{\text{unit}}\big)
```

This answers: **"if the background (or a shuffle) had started from the same states as the real spikes,
what would its differential SDO look like?"** Now any remaining difference between the unit and a
reparameterised shuffle comes from **different dynamics**, not from different starting points. This is
conditioning on $`x_0`$ again, written as a re-weighting.

![reparameterise](img/05_reparameterise.png)

*(a) The raw background SDO is weighted by time-occupancy, so its mass sits at states 5–12. (b) The same
background dynamics, reweighted to the unit's $`p(x_0)`$: the mass moves to states 13–19, where the
unit actually fires. (c) The unit's raw SDO. A fair comparison is (b) against (c), not (a) against
(c). In (c), from the same starting states, the probability goes much higher (18–20) than in (b).*

This is why the statistics in Step 10 (and the `'px0'` figures) compare the unit with
**reparameterised** background and shuffles.

---

### Step 10: Statistics: is the effect real?

| | |
|---|---|
| **Code** | `perform_stats`, `test_stat_sig` (`sdo/stats.py`) |
| **MATLAB** | `SAT.compute.performStats`, `SAT.compute.testStatSig` |
| **In** | unit, background and 1000 shuffle SDOs (raw and reparameterised) |
| **Out** | `stats[u]['comparisons']` (distances); `stats[u]['isSig_Unit']`, `['isSig_Bkgd']` (yes/no per test) |

**The logic is the same for every test, and needs no distributional assumptions:**

1. Choose a **distance** $`D`$ between an SDO and the **mean of the shuffles**.
2. Compute it for the unit: $`D_{\text{unit}}`$.
3. Compute it for **each shuffle**: $`D_1, \dots, D_{1000}`$. These 1000 values show how far a "chance"
   SDO typically lies from the shuffle mean, i.e. the **null distribution**.
4. Call the unit significant if $`D_{\text{unit}}`$ is larger than the $`(1 - \alpha)`$ quantile of the null
   values, with $`\alpha = 0.05`$. When a test checks $`n`$ things at once (one per state), the threshold
   becomes $`1 - 0.05/n`$ (**Bonferroni correction**: with many tries, each one must clear a stricter
   bar so the overall false-alarm rate stays near 5%).

The same is done for the background ("is the background itself unusual compared with the shuffles?",
which it normally is not).

This is a **permutation-style test**: the shuffles *are* the null hypothesis ("spike timing relative to
the muscle doesn't matter"). The p-value is simply "how often does chance produce something this
extreme?".

**`performStats`** computes distances between every pair of {Unit, Bkgd, Shuff, MeanShuff}:
- **KL divergence** $`D_{KL}(P\Vert Q) = \sum P \log_2 (P/Q)`$: how many extra bits you need to describe
  $`P`$ if you assume $`Q`$. It is 0 when the two are equal. It is computed on the whole joint table and on
  the $`p(x_0)`$ marginals.
- **Sum of squared errors** between reparameterised differential SDOs, and between reparameterised joint
  SDOs.
- **Up/down balance:** for each starting state, (probability moving up) − (probability moving down),
  i.e. the sum below the diagonal minus the sum above it. Its squared difference is computed per state
  and summed over states.

**`testStatSig`** turns six of these into significant / not-significant, and adds an **element-wise**
test: each of the 400 cells of the unit's differential SDO is compared with the null distribution of
that cell over the 1000 reparameterised shuffles, with Bonferroni $`0.05/400`$.

**Results for the demo pair (seed 0):**

| Test (name in `isSig_Unit`) | What it actually measures | Unit significant? |
|---|---|---|
| `kld_px0_raw` | KL of the full joint SDO vs. the shuffle mean (\*) | **yes** |
| `kld2_px1px0_px0Normed` | KL of the $`p(x_0)`$ marginals (\*) (\*\*) | no |
| `sse_sdoMat_px0Normed` | squared difference of reparameterised differential SDOs | **yes** |
| `sse_px1px0_px0Normed` | squared difference of reparameterised joint SDOs | **yes** |
| `se_upDown_xWise_raw` | up/down balance, per starting state (\*\*\*) | 0 of 20 |
| `sse_upDown_raw` | up/down balance, summed over states | **yes** |
| `se_pxx_px0Norm` | element-wise, per cell | **23 of 400** cells |

The background is significant on none of them. In plain words: **the spikes of unit 4 are followed by
changes in VE that are clearly different from what spikes placed at random times would produce, even
after accounting for where the neuron fires.**

Notes on MATLAB behaviour that the port keeps (all in `PORTING_NOTES.md`):
- (\*) The **names of the two KL fields are swapped** in MATLAB: `kld_px0_*` holds the 2-D (whole-table)
  KL and `kld2_px1px0_*` holds the $`p(x_0)`$ KL.
- (\*\*) For the unit, this test compares the unit's $`p(x_0)`$ with the reparameterised shuffle mean,
  whose $`p(x_0)`$ *is* the unit's by construction. The unit value is therefore about 0 (5.7e-7 here) and
  can essentially never be significant.
- (\*\*\*) A loop-variable bug in `testStatSig` means the per-state test can never come out
  significant. `fix_state_wise=True` (off by default) tests each state on its own; with it and
  `fix_shuffle_grouping=True` both on, 13 of 20 states are significant for the demo pair.

---

### Step 11: The figures

`smm.plot(6, 4)` (`SAT.plot.plotHeader`, `sdo/plot/`) draws the standard figure set for one pair.
Before plotting, each matrix is smoothed **along its diagonals** (`ffdiag`, the same Gaussian kernel).
This is a cosmetic smoothing, and it is not used for any statistics. The matrix is then nudged back to
a valid operator (`conformsdo`). The figures are:

| File | What it shows | How to read it |
|---|---|---|
| `01_jointdiff_px0` | Top: differential SDOs of unit, background and shuffle mean, all **reparameterised to the unit's $`p(x_0)`$**. Bottom: the joint SDOs | Compare the unit with the others column by column; the weighting is the same for all three |
| `02_jointdiff_unity` | The same, in **conditional form** ($`T - I`$) | The per-state effect, ignoring how often each state was visited |
| `03_split_symmetry` | The SDO split into a **drift** part (net movement in one direction) and a **diffusion** part (symmetric spreading) | Drift means the spike *pushes*; diffusion means the spike makes the next state *less certain*. (MATLAB draws the full SDO in every panel and uses the split only for the colour scaling; this is kept) |
| `04_rising_falling` | For each starting state, the net up-minus-down probability: unit (red) against the shuffle mean ± Bonferroni band (blue) | Red outside the blue band means the spike moves the signal up or down more than chance does |
| `05_array_sig` | Which cells of the SDO are significant, and where the unit's total squared deviation falls in the shuffle distribution | A map of the reliable parts of the SDO |
| `06_px0_sig` | The unit's $`p(x_0)`$ against the shuffles', and the null distribution of a KL statistic (labelled as the $`p(x_0)`$ KL, but holding the whole-table KL; see Step 10) | Shows whether the neuron fires in particular states |
| `07_quiver` | One arrow per starting state: total probability moving up (blue) and down (green), and staying (orange) | A compact picture of the direction of the effect |
| `08_shear` | The SDO sheared so the diagonal is horizontal: the row is the size of the move, the column the starting state | Shows whether moves are bigger from some starting states |
| `09_stirpd` | The STIRPD (Step 6) | The time course |

---

### Step 12: Prediction error: does the SDO beat simpler explanations?

| | |
|---|---|
| **Code** | `smm.get_prediction_error(...)` → `sdo/predict.py`; `pe.plot()` → `sdo/plot/prediction.py` |
| **MATLAB** | `sdoMultiMat.getPredictionError`, `SAT.predict.*`, `plotErrorStruct` |
| **In** | the SDOs from above, plus fresh **unsmoothed** px0/px1 for each spike |
| **Out** | per hypothesis and per spike: prediction errors; significance tests; 17 figures |

Steps 1–10 show that the SDO is *different from chance*. Step 12 asks a stricter question: **is the
SDO a better *model* than simpler explanations?** Several competing hypotheses $`H`$ are each written as a
change operator, and each one predicts every spike's px1 from its px0:

```math
\widehat{px_1} = \text{normalise}\big(px_0 + H\, px_0\big)
```

| | Name | Operator | The hypothesis in words |
|---|---|---|---|
| **H1** | `t0t1` | $`0`$ | "Nothing changes in 10 ms": $`\widehat{px_1} = px_0`$ |
| **H2** | `gauss` | a Gaussian blur ($`\sigma = 1`$ state), turned into a change operator (column sums subtracted on the diagonal) | "The state just spreads out randomly by about ±1" |
| **H3** | `STA` | $`\bar p_1 \mathbf 1^{\mathsf T} - I`$ | "After a spike the signal goes to the **average post-spike distribution**, whatever its starting state." This is the spike-triggered average and does not condition on $`x_0`$ |
| **H4** | `bck` | background $`P(x_1 \mid x_0) - I`$ | "The signal follows its **normal dynamics**; the spike adds nothing" |
| **H5** | `mkv` | $`(\text{1-sample Markov matrix})^{20} - I`$ | "The signal keeps doing what it was doing just before the spike." The sample-to-sample transitions are estimated from the pre-spike windows and run forward 20 steps (10 ms) |
| **H6** | `staBck` | background dynamics combined with the average spike-triggered shift | "Normal dynamics **plus** a fixed average kick from the spike" |
| **H7** | `SDO` | $`P(x_1 \mid x_0, \text{spike}) - I`$ | "The spike's effect **depends on the starting state**", i.e. the SDO |

Each hypothesis drops one ingredient. H3 has no conditioning on $`x_0`$, H4 has no spike, H5 has only
the pre-spike trend, and H6 has an additive effect that is the same in every state. If H7 predicts
better than all of them, the state-dependent spike effect is doing real work.

**Error measures.** These are computed per spike, with "the state" taken as the most likely state
(argmax) of a distribution:
- **L0**: is the predicted state wrong (1) or right (0)? The mean is the miss rate.
- **L1**: how many states off is the prediction? **L2**: the same, squared.
- **KLD**: KL divergence of the predicted px1 from the observed px1, in bits.
- **logLikelihood**, **DStat**: distances between the predicted and observed cumulative distributions
  (a Cramér–von Mises-type likelihood, and the Kolmogorov–Smirnov maximum gap).

The errors are also broken down **by starting state** (argmax of px0), so you can see *where* each
model fails.

**Significance** (`testSig2`): a **Kruskal–Wallis** test (a rank-based version of one-way ANOVA, which
assumes no particular distribution) asks whether the hypotheses' error distributions differ at all.
Bonferroni-corrected **pairwise comparisons** then ask which pairs differ, and **bootstrap** resampling
of the spikes gives confidence intervals for each hypothesis's total error.

**Demo pair (444 spikes, mean per spike, lower is better):**

| | H1 t0t1 | H2 gauss | H3 STA | H4 bck | H5 mkv | H6 staBck | H7 SDO |
|---|---|---|---|---|---|---|---|
| L0 (miss rate) | 0.98 | 0.98 | 0.16 | 0.94 | 0.16 | 0.94 | **0.16** |
| L1 (states off) | 4.52 | 3.87 | 0.52 | 1.24 | **0.30** | 1.31 | 0.34 |
| KLD (bits) | 10.5 | 10.0 | 2.39 | 9.16 | **2.01** | 9.28 | 4.36 |

How to read this:
- **H1, H2, H4 and H6 do badly.** The signal moves a lot in these 10 ms, and normal background dynamics
  do not move it the way it moves after these spikes.
- **H3, H5 and H7 do well, and are close.** For this pair, "go to the usual post-spike distribution"
  (H3) and "keep rising the way it was rising" (H5) predict almost as well as the full SDO. The
  rhythmic bursts are so stereotyped that the pre-spike trend already carries most of the information.
  This is a typical, honest outcome: **an SDO significantly different from shuffles (Step 10) does not
  automatically mean it is the best predictive model.**
- H7's **KLD** is worse than its L0/L1. The SDO was built from *smoothed* px (Step 3) but is compared
  with *unsmoothed* px1 here (as in MATLAB), so its predictions are spread out. KL punishes predicted
  probability that lands where the observed distribution has none.
- H7 is evaluated **on the same spikes it was estimated from**, which gives it a small built-in
  advantage. The toolkit does not cross-validate.

The 17 prediction figures (`pred01`–`pred17`) show these errors:
- by state (`error_v_state`);
- predicted against observed distributions (`px_v_x`);
- cumulated over spikes (`error_rates`, `relative_error_rates`);
- as distance distributions (`pxDistance_*`);
- as bootstrap distributions for each metric (`BootStrapEDF-*`, `BootStrapDist-*`).

---

## Part 3: what an SDO does and does not tell you

**It is a conditional, predictive relationship, not proof of causation.** $`P(x_1 \mid x_0, \text{spike})`$
describes what *follows* spikes, from a given starting state. The comparisons with background and
shuffles rule out "it would have happened anyway" and "it is what any spike train would give". They
cannot rule out a **common cause**: if the same central command drives both this neuron and the
muscle, the neuron's spikes will be followed by muscle activity without causing it. Conditioning on
$`x_0`$ controls only for what is captured by the 10 ms state just before the spike. The H5 (Markov)
result above is a reminder that the recent *trend* also carries a lot of information.

**The answers depend on choices:**
- **Number and spacing of states** (20, log): coarser states are more reliable, finer states show more
  detail.
- **Window length** (10 ms each side) and **shift**: this sets the time scale of the "effect".
- **Smoothing** (Gaussian across states for px, along diagonals for plots): this trades detail for
  stability.
- **Shuffle method** (ISI): this decides which features of the spike train the null keeps.

**Sparse columns are unreliable.** A column of the conditional SDO built from a handful of spikes is
noisy, even though `normsdo` makes it sum to 1 like a well-sampled one. Always look at $`p(x_0)`$
(Step 4b) next to a conditional SDO.

**One pair at a time.** The demo computes 143 SDOs, and each is tested separately. Across that many
pairs, some will pass at $`p < 0.05`$ by chance unless you correct for the number of pairs too.

---

## Appendix A: notation and symbols

| Symbol | Meaning |
|---|---|
| $`N`$ | number of states (20) |
| $`x_0, x_1`$ | the state before and after a spike |
| $`px_0, px_1`$ | the state distribution in the 10 ms before / after one spike (a 20-vector) |
| $`p_0 = P(x_0 \mid \text{spike})`$ | the average $`px_0`$: where the neuron fires (column sums of $`M`$) |
| $`M`$ | joint SDO, $`P(x_0, x_1 \mid \text{spike})`$ (`sdos_joint`) |
| $`T`$ | conditional / transition matrix, $`P(x_1 \mid x_0, \text{spike})`$ = `normsdo(M, M)` |
| $`L`$ | differential SDO, $`M - \mathrm{diag}(p_0) = (T - I)\mathrm{diag}(p_0)`$ (`sdos`) |
| $`\tilde L`$ | conditional differential SDO, $`T - I`$ = `normsdo(L, M)` |
| rows / columns | **rows = after ($`x_1`$), columns = before ($`x_0`$)**, everywhere |
| below / above the diagonal | moves to higher / lower states |

## Appendix B: where each step lives in the code

| Step | Python (`src/sdo/`) | MATLAB (`matlab_source/sat-master/`) |
|---|---|---|
| 1 Load | `io.py`, `classes.py` (`XtDataCell.import_`, `PpDataCell.import_`) | `xtDataCell.import`, `ppDataCell.import` |
| 2 States | `state.py` (`get_xt_signal_levels`, `discretize_xt`), `matlab.py` (`matlab_discretize`) | `+pxTools/getXtSignalLevels.m`, `xtDataCell.discretize` |
| 3 px0/px1 | `px.py` (`get_pxt_from_xt`, `get_pxt_core`, `ffxt`, `normpdfcol2unity`) | `+pxTools/getPxtFromXt.m`, `get_pxt_core.m`, `utils/ffxt.m` |
| 4–5 SDO | `compute.py` (`sdo3`, `observed_sdo_pair`), `sdo_utils.py` (`normsdo`) | `+SAT/+compute/sdo3.m`, `populateSDOArray3.m`, `+SAT/+sdoUtils/normsdo.m` |
| 6 STIRPD | `stirpd.py` | `+pxTools/getPerieventIndices.m`, `getStirpd.m` |
| 7 Background | `compute.py` (`all_points_px`, `background_sdo`) | `populateSDOArray3.m` |
| 8 Shuffles | `shuffle.py`, `compute.py` (`shuffle_sdo_pair`) | `utils/shuffleSpikesInsideRange.m`, `populateSDOArray3.m` |
| 9 Reparameterise | `sdo_utils.py` (`reparameterize_sdo`), `stats.py` | `+SAT/+sdoUtils/reparameterizeSdo.m` |
| 10 Statistics | `stats.py` (`perform_stats`, `test_stat_sig`) | `+SAT/+compute/performStats.m`, `testStatSig.m` |
| 11 Figures | `plot/header.py` and the other `plot/` modules | `+SAT/+plot/plotHeader.m` and friends |
| 12 Prediction | `predict.py`, `plot/prediction.py` | `sdoMultiMat.getPredictionError`, `+SAT/+predict/` |

For the toolkit's own description of every parameter and output field, see
`matlab_source/sat-master/documentation/SDOAnalysisToolkitSOP.pdf`. For every place where this port
deliberately keeps or changes MATLAB behaviour, see [`PORTING_NOTES.md`](../PORTING_NOTES.md).
