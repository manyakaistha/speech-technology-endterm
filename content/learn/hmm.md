After [grouping frames with Gaussians](learn-gmm.html), you can score how well a single feature vector fits each sound. That still treats every 10 ms frame as if it arrived on its own, shuffled out of order. Real speech is a sequence: frames follow each other in time, a speaker can hold one vowel for 4 frames or 15 frames, and you never directly observe which sound label belongs to each frame. A **Hidden Markov Model (HMM)** solves both problems by pairing a chain of hidden states over time with a probability model for what each state produces. This page builds from visible Markov chains up to the Forward algorithm, Viterbi decoding with backpointers, self-loop durations, HMM topologies, continuous emissions, and log-domain computation.

:::pre Before you start
- Joint, conditional, and chain-rule probability, plus multiplying independent events and taking natural logs: [Maths you need first](learn-foundations.html).
- What a frame and an MFCC feature vector look like: [Spectrograms and MFCCs](learn-features.html).
- Vector quantisation, Gaussian densities, mixtures, and the EM idea: [K-means, Gaussians and GMMs](learn-gmm.html).
- What a phoneme is and why spoken sounds vary in length: [How people make and hear speech](learn-speech.html).
:::

## Markov chains: when you can see the states

**The problem.** Suppose you want to predict how busy a campus road will be over the next three hours: **Light** ($L$), **Normal** ($N$), or **Heavy** ($H$). Predicting each hour independently throws away the strongest clue you have: what the road looks like right now. Heavy traffic rarely vanishes in one step, and light traffic usually turns normal before it turns heavy.

**The idea in plain words.** A **Markov chain** assumes the future depends only on the present, not on the full history behind it. Knowing only the current hour gives you everything you need to assign probabilities to the next hour. Think of a board game where your next roll moves you from the square you stand on right now; how you reached that square does not change the rules.

**The mechanism.** Write the state at time step $t$ as $q_t$, chosen from a set of $N$ possible states $S = \{1, \dots, N\}$. A **first-order Markov chain** applies the **Markov assumption**:

$$P(q_t \mid q_1, q_2, \dots, q_{t-1}) = P(q_t \mid q_{t-1}).$$

Three pieces define the model:
- The state set $S$.
- The **initial state probabilities** $\pi_j = P(q_1 = j)$, saying where the sequence starts.
- The **transition matrix** $A$, where entry $a_{ij} = P(q_t = j \mid q_{t-1} = i)$ is the probability of moving from state $i$ to state $j$ in one step.

Because the system must leave state $i$ and land in some state in $S$, every row of $A$ adds up to $1$:

$$\sum_{j=1}^{N} a_{ij} = 1 \quad \text{for every } i \in \{1, \dots, N\}.$$

And the starting probabilities add up to $1$: $\sum_{j=1}^{N} \pi_j = 1$.

With a visible chain, the probability of a whole path $q_0, q_1, \dots, q_T$ starting from a known state $q_0$ is the product of its step-by-step transitions:

$$P(q_1, \dots, q_T \mid q_0) = \prod_{t=1}^{T} a_{q_{t-1}, q_t}.$$

Now ask how to choose the most probable three-step forecast starting from a known state $q_0$. Two strategies compete:
- **Greedy decoding** picks the single largest transition out of the current state at each step and locks it in forever.
- **Viterbi decoding** tracks the best score $\gamma_j(t)$ of reaching *every* state $j$ at step $t$:

$$\gamma_j(t) = \max_{i \in S} \bigl[\gamma_i(t-1) \cdot a_{ij}\bigr].$$

It also saves a **backpointer** recording which previous state $i$ produced that maximum, then traces backward from the highest final score at $t = T$.

**A worked example with real numbers.** Take the campus road with states Light ($L$), Normal ($N$), Heavy ($H$). Rows are the current hour; columns are the next hour.

| Current \ Next | Light ($L$) | Normal ($N$) | Heavy ($H$) |
| :--- | :---: | :---: | :---: |
| **Light** ($L$) | $0.5$ | $0.4$ | $0.1$ |
| **Normal** ($N$) | $0.2$ | $0.2$ | $0.6$ |
| **Heavy** ($H$) | $0.1$ | $0.1$ | $0.8$ |

Check each row sum: $0.5+0.4+0.1 = 1$, $0.2+0.2+0.6 = 1$, and $0.1+0.1+0.8 = 1$. Start with **Light** known at $t = 0$, and forecast $t = 1, 2, 3$.

*Greedy forecast:*
- At $t = 1$, from $L$: $\max(0.5, 0.4, 0.1) = 0.5$, pick $L$.
- At $t = 2$, from $L$: best is again $0.5$, pick $L$.
- At $t = 3$, from $L$: best is again $0.5$, pick $L$.
- Greedy path: $L \to L \to L \to L$ with probability $0.5 \times 0.5 \times 0.5 = 0.125$.

*Viterbi forecast:* Set $\gamma_L(0) = 1$ and $\gamma_N(0) = \gamma_H(0) = 0$.

- $t = 1$ (only $L$ is nonzero at $t = 0$):
  - $\gamma_L(1) = 1 \times 0.5 = 0.5$ (bp: $L$)
  - $\gamma_N(1) = 1 \times 0.4 = 0.4$ (bp: $L$)
  - $\gamma_H(1) = 1 \times 0.1 = 0.1$ (bp: $L$)

- $t = 2$ (check all three predecessors into each state):
  - $\gamma_L(2) = \max(0.5 \times 0.5,\; 0.4 \times 0.2,\; 0.1 \times 0.1) = \max(0.25,\; 0.08,\; 0.01) = 0.25$ (bp: $L$)
  - $\gamma_N(2) = \max(0.5 \times 0.4,\; 0.4 \times 0.2,\; 0.1 \times 0.1) = \max(0.20,\; 0.08,\; 0.01) = 0.20$ (bp: $L$)
  - $\gamma_H(2) = \max(0.5 \times 0.1,\; 0.4 \times 0.6,\; 0.1 \times 0.8) = \max(0.05,\; 0.24,\; 0.08) = 0.24$ (bp: $N$)

- $t = 3$:
  - $\gamma_L(3) = \max(0.25 \times 0.5,\; 0.20 \times 0.2,\; 0.24 \times 0.1) = \max(0.125,\; 0.04,\; 0.024) = 0.125$ (bp: $L$)
  - $\gamma_N(3) = \max(0.25 \times 0.4,\; 0.20 \times 0.2,\; 0.24 \times 0.1) = \max(0.10,\; 0.04,\; 0.024) = 0.10$ (bp: $L$)
  - $\gamma_H(3) = \max(0.25 \times 0.1,\; 0.20 \times 0.6,\; 0.24 \times 0.8) = \max(0.025,\; 0.12,\; 0.192) = 0.192$ (bp: $H$)

Start backtracking at the largest score in the final column: $\gamma_H(3) = 0.192$. Follow the backpointers backward: $H$ (at 3) $\leftarrow$ $H$ (at 2) $\leftarrow$ $N$ (at 1) $\leftarrow$ $L$ (at 0).

The Viterbi path is $L \to N \to H \to H$ with probability $0.4 \times 0.6 \times 0.8 = 0.192$. That beats the greedy path ($0.125$) by more than $50\%$. Greedy got stuck in $L$ because $0.5$ looked slightly better than $0.4$ on step 1, missing the sticky $H \to H$ loop that pays off at steps 2 and 3.

:::trap Do not stitch column winners together
At $t = 1$ the top score is $L$ ($0.5$), at $t = 2$ it is $L$ ($0.25$), and at $t = 3$ it is $H$ ($0.192$). Reading the highest box in each column gives $L \to L \to H$, a path whose real probability is only $0.5 \times 0.5 \times 0.1 = 0.025$. Always pick the maximum in the final column only, then follow its backpointers home.
:::

:::check In the campus road table above, what is the probability of the path $L \to L \to N \to H$, and where does it rank against greedy ($0.125$) and Viterbi ($0.192$)?
Multiply its three transitions: $0.5 \times 0.4 \times 0.6 = 0.120$. It sits third, just behind greedy ($0.125$) and well behind Viterbi ($0.192$).
:::

{{pyq:S22Q1_6}}

## Hidden states and emissions

**The problem.** In a Markov chain, someone hands you the state sequence directly. In speech recognition, nobody hands you the phonemes. Your microphone gives you acoustic frames (MFCC vectors or energy levels), and the true underlying sound sequence is invisible. Even outside speech, if you stay inside a windowless room and only see whether people carry juice, tea, or soup, the weather outside is hidden.

**The idea in plain words.** A **Hidden Markov Model (HMM)** keeps the Markov chain underneath, then hides it behind a curtain. At each time step, the hidden state sends out one visible clue called an **observation** (or **emission**). You see the sequence of clues, and you use the model to reason about the hidden chain that produced them.

<figure><svg viewBox="0 0 700 250" role="img" aria-label="Side-by-side comparison of a Markov chain with directly observed states and a Hidden Markov Model with hidden states emitting visible observations">
<defs>
<marker id="hmm-a1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#9691a5"/></marker>
<marker id="hmm-a1h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#c4b2ff"/></marker>
<marker id="hmm-a1s" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#7fd6e0"/></marker>
</defs>
<text x="155" y="26" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="16" font-weight="600">Markov chain</text>
<text x="155" y="48" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">one layer: you see the states</text>
<rect x="26" y="106" width="58" height="44" rx="8" fill="#24222e" stroke="#7fd6e0" stroke-width="1.8"/>
<text x="55" y="133" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">q1</text>
<rect x="126" y="106" width="58" height="44" rx="8" fill="#24222e" stroke="#7fd6e0" stroke-width="1.8"/>
<text x="155" y="133" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">q2</text>
<rect x="226" y="106" width="58" height="44" rx="8" fill="#24222e" stroke="#7fd6e0" stroke-width="1.8"/>
<text x="255" y="133" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">q3</text>
<line x1="84" y1="128" x2="122" y2="128" stroke="#9691a5" stroke-width="1.8" marker-end="url(#hmm-a1)"/>
<line x1="184" y1="128" x2="222" y2="128" stroke="#9691a5" stroke-width="1.8" marker-end="url(#hmm-a1)"/>
<text x="103" y="114" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">A</text>
<text x="203" y="114" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">A</text>
<text x="155" y="192" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">visible directly</text>
<line x1="312" y1="18" x2="312" y2="232" stroke="#4b475c" stroke-width="1.2" stroke-dasharray="4 5"/>
<text x="515" y="26" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="16" font-weight="600">Hidden Markov Model</text>
<text x="515" y="48" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">two layers: hidden states emit data</text>
<rect x="378" y="74" width="60" height="44" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="1.8" stroke-dasharray="5 3"/>
<text x="408" y="101" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">q1</text>
<rect x="491" y="74" width="60" height="44" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="1.8" stroke-dasharray="5 3"/>
<text x="521" y="101" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">q2</text>
<rect x="604" y="74" width="60" height="44" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="1.8" stroke-dasharray="5 3"/>
<text x="634" y="101" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">q3</text>
<line x1="438" y1="96" x2="487" y2="96" stroke="#c4b2ff" stroke-width="1.8" marker-end="url(#hmm-a1h)"/>
<line x1="551" y1="96" x2="600" y2="96" stroke="#c4b2ff" stroke-width="1.8" marker-end="url(#hmm-a1h)"/>
<text x="462" y="84" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">A</text>
<text x="575" y="84" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">A</text>
<text x="346" y="101" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15">hid</text>
<line x1="408" y1="118" x2="408" y2="164" stroke="#7fd6e0" stroke-width="1.8" marker-end="url(#hmm-a1s)"/>
<line x1="521" y1="118" x2="521" y2="164" stroke="#7fd6e0" stroke-width="1.8" marker-end="url(#hmm-a1s)"/>
<line x1="634" y1="118" x2="634" y2="164" stroke="#7fd6e0" stroke-width="1.8" marker-end="url(#hmm-a1s)"/>
<text x="424" y="148" fill="#bebaca" font-family="inherit" font-size="15">B</text>
<text x="537" y="148" fill="#bebaca" font-family="inherit" font-size="15">B</text>
<text x="650" y="148" fill="#bebaca" font-family="inherit" font-size="15">B</text>
<rect x="378" y="168" width="60" height="44" rx="8" fill="#24222e" stroke="#7fd6e0" stroke-width="1.8"/>
<text x="408" y="195" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">o1</text>
<rect x="491" y="168" width="60" height="44" rx="8" fill="#24222e" stroke="#7fd6e0" stroke-width="1.8"/>
<text x="521" y="195" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">o2</text>
<rect x="604" y="168" width="60" height="44" rx="8" fill="#24222e" stroke="#7fd6e0" stroke-width="1.8"/>
<text x="634" y="195" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">o3</text>
<text x="346" y="195" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">obs</text>
<text x="515" y="236" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">dashed boxes are hidden; solid boxes are observed</text>
</svg><figcaption>A Markov chain has one random layer (transitions $A$ between states you see). An HMM adds a second layer (emissions $B$) that generates the observations you actually receive.</figcaption></figure>

**The mechanism.** A discrete HMM is written $\lambda = (A, B, \pi)$ for its parameters, together with a set of $N$ hidden states $S$ and a vocabulary of $M$ observation symbols $V = \{v_1, \dots, v_M\}$. The observed sequence of length $T$ is $O = (o_1, o_2, \dots, o_T)$.

An HMM makes two independence assumptions:
1. **Markov assumption on states:** $P(q_t \mid q_1, \dots, q_{t-1}) = P(q_t \mid q_{t-1}) = a_{q_{t-1}, q_t}$.
2. **Output independence:** the current observation depends *only* on the current hidden state, not on previous states or previous observations:
   $$P(o_t \mid q_1, \dots, q_t, o_1, \dots, o_{t-1}) = P(o_t \mid q_t) = b_{q_t}(o_t).$$

Under standard notation, $j \in \{1, \dots, N\}$ indexes a **hidden state** and $k \in \{1, \dots, M\}$ indexes an **observation symbol**. So $b_j(k) = P(o_t = v_k \mid q_t = j)$. Because every distribution must be non-negative and sum to $1$ over all possible outcomes, three normalisation rules hold:

$$\sum_{j=1}^{N} \pi_j = 1, \qquad \sum_{j=1}^{N} a_{ij} = 1 \;\; (\forall i), \qquad \sum_{k=1}^{M} b_j(k) = 1 \;\; (\forall j).$$

Notice the last sum runs over the $M$ **symbols** for a fixed state $j$, never over the $N$ states for a fixed symbol $k$. If both Warm and Cool days frequently serve tea, $P(\text{Tea} \mid \text{Warm}) + P(\text{Tea} \mid \text{Cool})$ can easily be $0.9$ or $1.6$; nothing forces it to equal $1$.

Here is how a Markov chain and an HMM compare side by side:

| Feature | Markov Chain | Hidden Markov Model (HMM) |
| :--- | :--- | :--- |
| State visibility | States are directly observable | States are hidden; only emissions are visible |
| Components | $(S, A, \pi)$ | $(S, V, A, B, \pi)$ |
| Random layers | One (transitions only) | Two (transitions plus emissions) |
| Scoring / decoding | Direct product of transition probabilities | Forward algorithm ($\alpha$) or Viterbi ($\gamma$) |
| Speech example | Sequence of known phoneme labels | Sequence of MFCC frames from unknown phonemes |

Notice one subtle consequence: in an HMM, the observations $o_1, o_2, \dots, o_T$ are **not** Markovian by themselves. Knowing only today's observation does not replace knowing the hidden state, because earlier observations still help narrow down which hidden state produced today's clue.

**A worked example with real numbers.** Picture a café with two hidden outside states, **Warm** ($W$) and **Cool** ($C$) ($N = 2$), and three observable drink orders, **Juice**, **Tea**, and **Soup** ($M = 3$). Initial distribution: $\pi_W = 0.6$, $\pi_C = 0.4$.

| From \ To | $W$ | $C$ |
| :--- | :---: | :---: |
| $W$ | $0.7$ | $0.3$ |
| $C$ | $0.4$ | $0.6$ |

| State \ Drink | Juice | Tea | Soup |
| :--- | :---: | :---: | :---: |
| $W$ | $0.5$ | $0.4$ | $0.1$ |
| $C$ | $0.1$ | $0.4$ | $0.5$ |

Verify every rule: $\pi_W + \pi_C = 0.6 + 0.4 = 1$. Transition rows: $0.7+0.3 = 1$ and $0.4+0.6 = 1$. Emission rows: $0.5+0.4+0.1 = 1$ and $0.1+0.4+0.5 = 1$. Now check a *column* of the emission table: for Soup, $0.1 + 0.5 = 0.6 \neq 1$. That is completely valid. Columns do not have to sum to $1$.

:::check An HMM has $N = 3$ hidden states and $M = 5$ observation symbols. How many numbers are in its emission table $B$, and how many independent rows must each sum to $1$?
There are $3 \times 5 = 15$ entries in $B$. There is one probability distribution per hidden state, so $3$ rows (each summing over the $5$ symbols to $1$).
:::

{{pyq:S22_2}}

## The three HMM questions

**The problem.** Once you write down $\lambda = (A, B, \pi)$, having the model is not yet doing speech recognition. You need to score an utterance, recover the hidden sequence of sounds, and learn the tables from training recordings.

**The idea in plain words.** Every HMM textbook (following Rabiner, 1989) divides HMM use into three distinct jobs. Knowing which algorithm belongs to which job saves easy marks on conceptual questions.

**The mechanism.** Given an observation sequence $O = (o_1, \dots, o_T)$ and model $\lambda = (A, B, \pi)$:

| Question | What you ask | Algorithm | Course symbol |
| :--- | :--- | :--- | :--- |
| **1. Evaluation (likelihood)** | How likely is the data $P(O \mid \lambda)$ across all hidden paths? | **Forward algorithm** (sum) | $\alpha_j(t)$ |
| **2. Decoding** | Which single hidden state sequence $Q^* = (q_1, \dots, q_T)$ best explains $O$? | **Viterbi algorithm** (max) | $\gamma_j(t)$ |
| **3. Learning (training)** | Which parameters $\lambda = (A, B, \pi)$ maximise $P(O \mid \lambda)$? | **Baum-Welch** (EM for HMMs) | $\alpha, \beta$ |

Why not list every possible hidden path by brute force? With $N$ states and $T$ time steps, there are $N^T$ possible state sequences, and multiplying each one takes roughly $T$ steps, giving cost $O(N^T T)$.

**A worked example with real numbers.** Take a small HMM with $N = 3$ states and just $T = 20$ frames (only $0.2$ seconds of speech at a 10 ms frame step).
- Brute force examines $3^{20} = 3{,}486{,}784{,}401$ paths, about $3.5$ billion sequences.
- Dynamic programming (Forward or Viterbi) computes $N$ cells per frame, each combining $N$ predecessors: $N^2 T = 3^2 \times 20 = 180$ transitions.

Both Forward and Viterbi exploit the Markov property: once you arrive at state $j$ at time $t$, how the future behaves depends only on $j$, so you can merge incoming paths at every cell instead of keeping them separate.

:::check You have two trained word HMMs, one for "cat" and one for "bat", and you hear an unknown recording $O$. Which of the three HMM questions compares the two models to decide which word was spoken?
Evaluation (question 1). You run the Forward algorithm on both models to compute $P(O \mid \lambda_{\text{cat}})$ and $P(O \mid \lambda_{\text{bat}})$, then pick the model with the higher likelihood.
:::

{{pyq:D23F_1}}

## The forward algorithm: summing over every path

**The problem.** Suppose you want the total probability $P(O \mid \lambda)$ of observing the drink sequence $(\text{Juice}, \text{Tea}, \text{Soup})$ under the Warm/Cool café HMM. There are $2^3 = 8$ hidden weather sequences that could have generated those three drinks. You could score all 8 and add them up, which works for $T = 3$ but collapses as soon as $T = 20$.

**The idea in plain words.** Instead of multiplying each full path separately, sweep left to right across time and keep a running sum at every state. Each cell holds the combined probability of *every* path that emits the observations seen so far and lands in that state right now.

**The mechanism.** Define the **forward variable** $\alpha_j(t)$ as the joint probability of observing the first $t$ symbols and being in state $j$ at time $t$:

$$\alpha_j(t) = P(o_1, o_2, \dots, o_t, q_t = j \mid \lambda).$$

Compute it in three steps:
1. **Initialise** ($t = 1$): for each state $j \in \{1, \dots, N\}$,
   $$\alpha_j(1) = \pi_j \cdot b_j(o_1).$$
   Start in state $j$ and emit the first observation $o_1$.
2. **Recurse** ($t = 2, \dots, T$): for each state $j$, add up all ways to arrive from any previous state $i$, then multiply by the emission probability of seeing $o_t$ in state $j$:
   $$\alpha_j(t) = \left[\sum_{i=1}^{N} \alpha_i(t-1) \cdot a_{ij}\right] b_j(o_t).$$
   The sum gathers every path ending in $j$ at time $t$; pulling $b_j(o_t)$ outside saves repeating the same multiplication $N$ times.
3. **Terminate:** add up the final column across all states:
   $$P(O \mid \lambda) = \sum_{j=1}^{N} \alpha_j(T).$$

**A worked example with real numbers.** Use the Warm ($W$) / Cool ($C$) café model from above ($\pi = [0.6, 0.4]$, $A = \begin{bmatrix}0.7 & 0.3\\0.4 & 0.6\end{bmatrix}$, $B$ rows for Juice, Tea, Soup = $[0.5, 0.4, 0.1]$ and $[0.1, 0.4, 0.5]$). Observe $O = (\text{Juice}, \text{Tea}, \text{Soup})$.

1. $t = 1$ **(Juice):**
   - $\alpha_W(1) = 0.6 \times 0.5 = 0.30$
   - $\alpha_C(1) = 0.4 \times 0.1 = 0.04$

2. $t = 2$ **(Tea):**
   - $\alpha_W(2) = (0.30 \times 0.7 + 0.04 \times 0.4) \times 0.4 = (0.21 + 0.016) \times 0.4 = 0.226 \times 0.4 = 0.0904$
   - $\alpha_C(2) = (0.30 \times 0.3 + 0.04 \times 0.6) \times 0.4 = (0.09 + 0.024) \times 0.4 = 0.114 \times 0.4 = 0.0456$

3. $t = 3$ **(Soup):**
   - $\alpha_W(3) = (0.0904 \times 0.7 + 0.0456 \times 0.4) \times 0.1 = (0.06328 + 0.01824) \times 0.1 = 0.08152 \times 0.1 = 0.008152$
   - $\alpha_C(3) = (0.0904 \times 0.3 + 0.0456 \times 0.6) \times 0.5 = (0.02712 + 0.02736) \times 0.5 = 0.05448 \times 0.5 = 0.027240$

4. **Terminate:**
   $$P(O \mid \lambda) = 0.008152 + 0.027240 = 0.035392.$$

Check by listing all $2^3 = 8$ hidden state paths explicitly:

| Path | Calculation | Probability |
| :--- | :--- | :---: |
| `W W C` | $0.6 \cdot 0.5 \cdot 0.7 \cdot 0.4 \cdot 0.3 \cdot 0.5$ | $0.012600$ |
| `W C C` | $0.6 \cdot 0.5 \cdot 0.3 \cdot 0.4 \cdot 0.6 \cdot 0.5$ | $0.010800$ |
| `W W W` | $0.6 \cdot 0.5 \cdot 0.7 \cdot 0.4 \cdot 0.7 \cdot 0.1$ | $0.005880$ |
| `C C C` | $0.4 \cdot 0.1 \cdot 0.6 \cdot 0.4 \cdot 0.6 \cdot 0.5$ | $0.002880$ |
| `W C W` | $0.6 \cdot 0.5 \cdot 0.3 \cdot 0.4 \cdot 0.4 \cdot 0.1$ | $0.001440$ |
| `C W C` | $0.4 \cdot 0.1 \cdot 0.4 \cdot 0.4 \cdot 0.3 \cdot 0.5$ | $0.000960$ |
| `C W W` | $0.4 \cdot 0.1 \cdot 0.4 \cdot 0.4 \cdot 0.7 \cdot 0.1$ | $0.000448$ |
| `C C W` | $0.4 \cdot 0.1 \cdot 0.6 \cdot 0.4 \cdot 0.4 \cdot 0.1$ | $0.000384$ |

Add them up: $0.012600 + 0.010800 + 0.005880 + 0.002880 + 0.001440 + 0.000960 + 0.000448 + 0.000384 = 0.035392$. An exact match. The forward sweep got there without listing a single path.

:::check In the table above, notice that `WWC` alone contributes $0.0126$, while the Forward total is $0.035392$. Why is the Forward result almost three times larger?
Because the Forward algorithm adds the probability of *all 8* paths consistent with $(\text{Juice}, \text{Tea}, \text{Soup})$, not just the single winning path. Another path (`WCC`, $0.0108$) is almost as likely as `WWC`.
:::

## The Viterbi algorithm: finding the single best path

**The problem.** The Forward algorithm tells you how likely the observations are overall, but it blends every path together. When you need the single most probable hidden sequence (the weather on each day, the part-of-speech tag of each word, or the phoneme sequence behind an utterance), blending hides the answer.

**The idea in plain words.** Keep the exact same grid (called a **trellis**), and make one change: replace every sum with a **maximum**. At each cell, drop all losing incoming paths immediately and keep only the single highest-scoring path into that cell, plus a sticky note (a **backpointer**) naming where it came from.

**The mechanism.** Under this course's convention, $\gamma_j(t)$ is the **Viterbi variable**: the probability of the *single best* path ending in state $j$ at time $t$ after emitting $o_1, \dots, o_t$. (Some external textbooks call this $\delta_j(t)$ and reserve $\gamma$ for something else; follow the course exams and treat $\gamma_j(t)$ as the Viterbi max score.)

1. **Initialise:**
   - If initial probabilities $\pi$ are given (with an observation at $t = 1$): $\gamma_j(1) = \pi_j \cdot b_j(o_1)$.
   - If the starting state $q_0$ is explicitly known at $t = 0$ (with no observation at $t = 0$): $\gamma_{q_0}(0) = 1$, and $\gamma_j(0) = 0$ for all other states $j \neq q_0$. Do *not* multiply $t = 0$ by an emission probability.
2. **Recurse:** for each state $j$,
   $$\gamma_j(t) = \left[\max_{i \in \{1, \dots, N\}} \gamma_i(t-1) \cdot a_{ij}\right] b_j(o_t).$$
   Store the winning predecessor in a backpointer:
   $$\psi_j(t) = \arg\max_{i \in \{1, \dots, N\}} \bigl[\gamma_i(t-1) \cdot a_{ij}\bigr].$$
   In a short single-step trellis diagram where arrow weights already bundle transition and emission together, multiply each previous $\gamma_i(t-1)$ by its incoming arrow weight and take the **max** (never the sum).
3. **Terminate and backtrack:** pick the highest score in the final column, $q_T^* = \arg\max_j \gamma_j(T)$, and follow backpointers backward: $q_{t-1}^* = \psi_{q_t^*}(t)$ down to the start.

:::key Forward vs Viterbi in one glance
Forward uses $\sum$ and adds the final column to get $P(O \mid \lambda)$. Viterbi uses $\max$, stores backpointers, and traces back from $\arg\max$ in the final column to get the single best path $Q^*$.
:::

### Worked example 1: 2-state HMM (same Warm/Cool model)

Run Viterbi on the café model for $O = (\text{Juice}, \text{Tea}, \text{Soup})$:

- $t = 1$ **(Juice):** $\gamma_W(1) = 0.6 \times 0.5 = 0.30$, $\gamma_C(1) = 0.4 \times 0.1 = 0.04$.
- $t = 2$ (Tea, $b_W = 0.4, b_C = 0.4$):
  - Into $W$: from $W$: $0.30 \times 0.7 \times 0.4 = 0.084$; from $C$: $0.04 \times 0.4 \times 0.4 = 0.0064$. Winner: $\gamma_W(2) = 0.084$ (bp: $W$).
  - Into $C$: from $W$: $0.30 \times 0.3 \times 0.4 = 0.036$; from $C$: $0.04 \times 0.6 \times 0.4 = 0.0096$. Winner: $\gamma_C(2) = 0.036$ (bp: $W$).
- $t = 3$ (Soup, $b_W = 0.1, b_C = 0.5$):
  - Into $W$: from $W$: $0.084 \times 0.7 \times 0.1 = 0.00588$; from $C$: $0.036 \times 0.4 \times 0.1 = 0.00144$. Winner: $\gamma_W(3) = 0.00588$ (bp: $W$).
  - Into $C$: from $W$: $0.084 \times 0.3 \times 0.5 = 0.0126$; from $C$: $0.036 \times 0.6 \times 0.5 = 0.0108$. Winner: $\gamma_C(3) = 0.0126$ (bp: $W$).

The largest final score is $\gamma_C(3) = 0.0126$. Backtrack: $C \leftarrow W \leftarrow W$. Check the 8-path table in the previous section: `WWC` ($0.0126$) really is the single highest path out of all 8.

**What about ties?** Two predecessors can produce the exact same maximum score. For example, if you change $A$ to $\begin{bmatrix}0.6 & 0.4\\0.4 & 0.6\end{bmatrix}$ and observe $(\text{Tea}, \text{Soup})$:
- At $t = 1$ (Tea): $\gamma_W(1) = 0.6 \times 0.4 = 0.24$, $\gamma_C(1) = 0.4 \times 0.4 = 0.16$.
- At $t = 2$ (Soup, $b_C = 0.5$), entering $C$: from $W$: $0.24 \times 0.4 \times 0.5 = 0.048$; from $C$: $0.16 \times 0.6 \times 0.5 = 0.048$.
- Entering $W$ ($b_W = 0.1$): from $W$: $0.24 \times 0.6 \times 0.1 = 0.0144$; from $C$: $0.16 \times 0.4 \times 0.1 = 0.0064$.

Both $W \to C$ and $C \to C$ tie at $0.048$. In an exam, always compute every candidate precisely and report **both** tied paths (or state clearly that there is an exact tie).

{{pyq:S22_8}}

{{pyq:J26Q1_9}}

### Worked example 2: 3-state HMM with a known starting state

Now model three hidden audio states: **Silence** (`Sil`), **Vowel** (`V`), and **Fricative** (`F`), with three observed frame energy levels: **Low**, **Mid**, **High**. At $t = 0$, the state is **known** to be `Sil`. Then you observe `Mid` at $t = 1$ and `High` at $t = 2$.

| From \ To | `Sil` | `V` | `F` |
| :--- | :---: | :---: | :---: |
| **`Sil`** | $0.5$ | $0.3$ | $0.2$ |
| **`V`** | $0.2$ | $0.6$ | $0.2$ |
| **`F`** | $0.3$ | $0.1$ | $0.6$ |

| State \ Energy | Low | Mid | High |
| :--- | :---: | :---: | :---: |
| **`Sil`** | $0.7$ | $0.2$ | $0.1$ |
| **`V`** | $0.1$ | $0.3$ | $0.6$ |
| **`F`** | $0.2$ | $0.7$ | $0.1$ |

*Greedy decoding:*
- At $t = 1$ (`Mid`), from `Sil`: `Sil` $= 0.5 \times 0.2 = 0.10$, `V` $= 0.3 \times 0.3 = 0.09$, `F` $= 0.2 \times 0.7 = 0.14$. Greedy locks into **`F`**.
- At $t = 2$ (`High`), from `F`: `Sil` $= 0.3 \times 0.1 = 0.03$, `V` $= 0.1 \times 0.6 = 0.06$, `F` $= 0.6 \times 0.1 = 0.06$. Tie between `V` and `F`, giving $\text{Sil} \to \text{F} \to \text{V}$ or $\text{Sil} \to \text{F} \to \text{F}$, each with probability $0.14 \times 0.06 = 0.0084$.

*Viterbi decoding:* Start with $\gamma_{\text{Sil}}(0) = 1$, $\gamma_{\text{V}}(0) = 0$, $\gamma_{\text{F}}(0) = 0$.

- $t = 1$ (`Mid`):
  - $\gamma_{\text{Sil}}(1) = 1 \times 0.5 \times 0.2 = 0.10$ (bp: `Sil`)
  - $\gamma_{\text{V}}(1) = 1 \times 0.3 \times 0.3 = 0.09$ (bp: `Sil`)
  - $\gamma_{\text{F}}(1) = 1 \times 0.2 \times 0.7 = 0.14$ (bp: `Sil`)

- $t = 2$ (`High`): check all three predecessors for each state:
  - **`Sil`** ($b = 0.1$):
    - from `Sil`: $0.10 \times 0.5 \times 0.1 = 0.0050$
    - from `V`: $0.09 \times 0.2 \times 0.1 = 0.0018$
    - from `F`: $0.14 \times 0.3 \times 0.1 = 0.0042$
    - Best: $\gamma_{\text{Sil}}(2) = 0.0050$ (bp: `Sil`).
  - **`V`** ($b = 0.6$):
    - from `Sil`: $0.10 \times 0.3 \times 0.6 = 0.0180$
    - from `V`: $0.09 \times 0.6 \times 0.6 = 0.0324$
    - from `F`: $0.14 \times 0.1 \times 0.6 = 0.0084$
    - Best: $\gamma_{\text{V}}(2) = 0.0324$ (bp: `V`).
  - **`F`** ($b = 0.1$):
    - from `Sil`: $0.10 \times 0.2 \times 0.1 = 0.0020$
    - from `V`: $0.09 \times 0.2 \times 0.1 = 0.0018$
    - from `F`: $0.14 \times 0.6 \times 0.1 = 0.0084$
    - Best: $\gamma_{\text{F}}(2) = 0.0084$ (bp: `F`).

The largest score at $t = 2$ is $\gamma_{\text{V}}(2) = 0.0324$. Following backpointers gives $\text{Sil} \to \text{V} \to \text{V}$. Even though `V` was in **last place** at $t = 1$ ($0.09$), keeping it alive let Viterbi find a path nearly four times more probable than greedy's $0.0084$.

<figure><svg viewBox="0 0 700 326" role="img" aria-label="Three-state Viterbi trellis for Silence, Vowel, and Fricative states across t=0 known Silence, t=1 Mid energy, and t=2 High energy, showing the optimal Viterbi path Sil to V to V at 0.0324 in purple and one tied greedy path Sil to F to V at 0.0084 in dashed cyan">
<defs>
<marker id="hmm-t-gray" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M 0 1 L 10 5 L 0 9 z" fill="#4b475c"/></marker>
<marker id="hmm-t-hi" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M 0 1 L 10 5 L 0 9 z" fill="#c4b2ff"/></marker>
<marker id="hmm-t-sec" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M 0 1 L 10 5 L 0 9 z" fill="#7fd6e0"/></marker>
</defs>
<text x="150" y="28" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15" font-weight="600">t = 0</text>
<text x="150" y="48" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">given: Sil</text>
<text x="360" y="28" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15" font-weight="600">t = 1</text>
<text x="360" y="48" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">obs: Mid</text>
<text x="570" y="28" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15" font-weight="600">t = 2</text>
<text x="570" y="48" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">obs: High</text>
<text x="48" y="102" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15" font-weight="600">Sil</text>
<text x="48" y="182" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15" font-weight="600">V</text>
<text x="48" y="262" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15" font-weight="600">F</text>
<line x1="205" y1="96" x2="303" y2="96" stroke="#4b475c" stroke-width="1.4" marker-end="url(#hmm-t-gray)"/>
<line x1="415" y1="96" x2="513" y2="96" stroke="#4b475c" stroke-width="1.4" marker-end="url(#hmm-t-gray)"/>
<line x1="415" y1="100" x2="513" y2="162" stroke="#4b475c" stroke-width="1.2" opacity="0.5"/>
<line x1="415" y1="104" x2="513" y2="246" stroke="#4b475c" stroke-width="1.2" opacity="0.5"/>
<line x1="415" y1="168" x2="513" y2="104" stroke="#4b475c" stroke-width="1.2" opacity="0.5"/>
<line x1="415" y1="184" x2="513" y2="248" stroke="#4b475c" stroke-width="1.2" opacity="0.5"/>
<line x1="415" y1="244" x2="513" y2="108" stroke="#4b475c" stroke-width="1.2" opacity="0.5"/>
<line x1="415" y1="256" x2="513" y2="256" stroke="#4b475c" stroke-width="1.4" marker-end="url(#hmm-t-gray)"/>
<line x1="205" y1="112" x2="303" y2="248" stroke="#7fd6e0" stroke-width="2.2" stroke-dasharray="6 4" marker-end="url(#hmm-t-sec)"/>
<line x1="415" y1="250" x2="513" y2="192" stroke="#7fd6e0" stroke-width="2.2" stroke-dasharray="6 4" marker-end="url(#hmm-t-sec)"/>
<line x1="205" y1="102" x2="303" y2="172" stroke="#c4b2ff" stroke-width="2.8" marker-end="url(#hmm-t-hi)"/>
<line x1="415" y1="176" x2="513" y2="176" stroke="#c4b2ff" stroke-width="2.8" marker-end="url(#hmm-t-hi)"/>
<rect x="95" y="72" width="110" height="48" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="2"/>
<text x="150" y="101" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">1.0000</text>
<rect x="95" y="152" width="110" height="48" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.4"/>
<text x="150" y="181" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">0</text>
<rect x="95" y="232" width="110" height="48" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.4"/>
<text x="150" y="261" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">0</text>
<rect x="305" y="72" width="110" height="48" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.4"/>
<text x="360" y="101" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">0.1000</text>
<rect x="305" y="152" width="110" height="48" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="2"/>
<text x="360" y="181" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">0.0900</text>
<rect x="305" y="232" width="110" height="48" rx="8" fill="#24222e" stroke="#7fd6e0" stroke-width="1.8"/>
<text x="360" y="261" text-anchor="middle" fill="#7fd6e0" font-family="inherit" font-size="15">0.1400</text>
<rect x="515" y="72" width="110" height="48" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.4"/>
<text x="570" y="101" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">0.0050</text>
<rect x="515" y="152" width="110" height="48" rx="8" fill="#24222e" stroke="#c4b2ff" stroke-width="2.4"/>
<text x="570" y="181" text-anchor="middle" fill="#c4b2ff" font-family="inherit" font-size="15" font-weight="600">0.0324</text>
<rect x="515" y="232" width="110" height="48" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.4"/>
<text x="570" y="261" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">0.0084</text>
<line x1="108" y1="306" x2="144" y2="306" stroke="#c4b2ff" stroke-width="2.8"/>
<text x="154" y="311" fill="#eeedf3" font-family="inherit" font-size="15">Viterbi: Sil &#8594; V &#8594; V (0.0324)</text>
<line x1="398" y1="306" x2="434" y2="306" stroke="#7fd6e0" stroke-width="2.2" stroke-dasharray="6 4"/>
<text x="444" y="311" fill="#7fd6e0" font-family="inherit" font-size="15">Greedy: Sil &#8594; F &#8594; V (0.0084)</text>
</svg><figcaption>At $t = 1$, $\text{F}$ has the highest score (0.1400) and $\text{V}$ has the lowest (0.0900). Viterbi keeps every state alive, so at $t = 2$ the path $\text{Sil} \to \text{V} \to \text{V}$ beats the greedy choice ($\text{Sil} \to \text{F} \to \text{V}$, tied with $\text{Sil} \to \text{F} \to \text{F}$ at 0.0084) by almost four times.</figcaption></figure>

Switch between **Viterbi** and **Forward** below and click any cell to inspect its exact arithmetic; try entering the Warm/Cool numbers (`0.6, 0.4` start; `0.7, 0.3; 0.4, 0.6` transitions; `0.5, 0.4, 0.1; 0.1, 0.4, 0.5` emissions; observations `1, 2, 3`) and compare the final column's max with its sum.

{{widget:trellis}}

:::check At $t = 1$ you have $\gamma_1(1) = 0.3$, $\gamma_2(1) = 0.5$, $\gamma_3(1) = 0.2$, and incoming arrow weights into state $1$ at $t = 2$ are $0.4$ (from state $1$), $0.3$ (from state $2$), and $0.5$ (from state $3$). What is $\gamma_1(2)$, and what would $\alpha_1(2)$ be instead?
Compute the three products: $0.3 \times 0.4 = 0.12$, $0.5 \times 0.3 = 0.15$, and $0.2 \times 0.5 = 0.10$. Under course convention, $\gamma_1(2) = \max(0.12, 0.15, 0.10) = 0.15$ (from state $2$). The forward score would be the sum: $0.12 + 0.15 + 0.10 = 0.37$.
:::

{{pyq:J23_16}}

{{pyq:M25Q1_9}}

## Self-loops, duration, and HMM topologies

**The problem.** The same vowel `/a/` might last 4 frames when someone speaks fast and 15 frames when they draw it out. A rigid sequence that spends exactly one frame per state cannot match both utterances. At the same time, speech moves forward in time: the end of a phoneme never rewinds back to its own beginning.

**The idea in plain words.** Put a **self-loop** arrow from each state back to itself so it can linger for as many frames as the speaker takes. And decide which other arrows are allowed (the **topology**): free movement in every direction for cycling systems like weather, or strictly forward movement for sounds and words.

**The mechanism.** Suppose state $i$ has self-loop probability $a_{ii}$, so the probability of leaving state $i$ on any frame is $1 - a_{ii}$. Staying in state $i$ for **exactly** $d$ frames means taking the self-loop $d - 1$ times and leaving on the $d$-th step:

$$P(d) = a_{ii}^{d-1}(1 - a_{ii}), \qquad d = 1, 2, 3, \dots$$

That is a **geometric distribution**. Its average (expected) duration is:

$$E[d] = \frac{1}{1 - a_{ii}}.$$

Higher $a_{ii}$ stretches the state; lower $a_{ii}$ shortens it.

**A worked example with real numbers.** Compare three self-loop probabilities at a 10 ms frame step:

| Self-loop $a_{ii}$ | $P(d=1)$ | $P(d=2)$ | $P(d=3)$ | $P(d=4)$ | Expected $E[d]$ | In ms |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $0.5$ | $0.5000$ | $0.2500$ | $0.1250$ | $0.0625$ | $2$ frames | $20$ ms |
| $0.75$ | $0.2500$ | $0.1875$ | $0.1406$ | $0.1055$ | $4$ frames | $40$ ms |
| $0.8$ | $0.2000$ | $0.1600$ | $0.1280$ | $0.1024$ | $5$ frames | $50$ ms |
| $0.9$ | $0.1000$ | $0.0900$ | $0.0810$ | $0.0729$ | $10$ frames | $100$ ms |

Check $a_{ii} = 0.8$: $P(d=3) = 0.8^2 \times (1 - 0.8) = 0.64 \times 0.2 = 0.1280$, and $E[d] = 1 / 0.2 = 5$ frames ($50$ ms). Notice one limitation of standard HMMs: the single most likely duration under a geometric distribution is always $d = 1$ frame, even when $a_{ii} = 0.9$.

Now look at the three classic **HMM topologies** (structural layouts of allowed transitions):

<figure><svg viewBox="0 0 700 265" role="img" aria-label="Three HMM topologies: ergodic fully connected, left-to-right Bakis, and parallel left-to-right">
<defs>
<marker id="hmm-tp" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M 0 1 L 10 5 L 0 9 z" fill="#c4b2ff"/></marker>
<marker id="hmm-tp2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M 0 1 L 10 5 L 0 9 z" fill="#7fd6e0"/></marker>
</defs>
<text x="115" y="28" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="16" font-weight="600">Ergodic</text>
<text x="115" y="50" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">every transition allowed</text>
<path d="M 102 88 C 90 58, 140 58, 128 88" fill="none" stroke="#c4b2ff" stroke-width="1.5" marker-end="url(#hmm-tp)"/>
<path d="M 46 178 C 12 162, 22 212, 52 198" fill="none" stroke="#c4b2ff" stroke-width="1.5" marker-end="url(#hmm-tp)"/>
<path d="M 184 178 C 218 162, 208 212, 178 198" fill="none" stroke="#c4b2ff" stroke-width="1.5" marker-end="url(#hmm-tp)"/>
<line x1="99" y1="120" x2="72" y2="163" stroke="#c4b2ff" stroke-width="1.5" marker-end="url(#hmm-tp)"/>
<line x1="82" y1="168" x2="109" y2="125" stroke="#c4b2ff" stroke-width="1.5" marker-end="url(#hmm-tp)"/>
<line x1="131" y1="120" x2="158" y2="163" stroke="#c4b2ff" stroke-width="1.5" marker-end="url(#hmm-tp)"/>
<line x1="148" y1="168" x2="121" y2="125" stroke="#c4b2ff" stroke-width="1.5" marker-end="url(#hmm-tp)"/>
<line x1="88" y1="178" x2="142" y2="178" stroke="#c4b2ff" stroke-width="1.5" marker-end="url(#hmm-tp)"/>
<line x1="142" y1="190" x2="88" y2="190" stroke="#c4b2ff" stroke-width="1.5" marker-end="url(#hmm-tp)"/>
<circle cx="115" cy="106" r="20" fill="#24222e" stroke="#c4b2ff" stroke-width="1.8"/>
<text x="115" y="111" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">1</text>
<circle cx="66" cy="184" r="20" fill="#24222e" stroke="#c4b2ff" stroke-width="1.8"/>
<text x="66" y="189" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">2</text>
<circle cx="164" cy="184" r="20" fill="#24222e" stroke="#c4b2ff" stroke-width="1.8"/>
<text x="164" y="189" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">3</text>
<text x="115" y="242" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">weather, noise cycles</text>
<line x1="234" y1="18" x2="234" y2="250" stroke="#4b475c" stroke-width="1.2" stroke-dasharray="4 5"/>
<text x="352" y="28" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="16" font-weight="600">Left-to-right (Bakis)</text>
<text x="352" y="50" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">no backward arrows</text>
<path d="M 272 128 C 260 92, 304 92, 292 128" fill="none" stroke="#7fd6e0" stroke-width="1.6" marker-end="url(#hmm-tp2)"/>
<path d="M 342 128 C 330 92, 374 92, 362 128" fill="none" stroke="#7fd6e0" stroke-width="1.6" marker-end="url(#hmm-tp2)"/>
<path d="M 412 128 C 400 92, 444 92, 432 128" fill="none" stroke="#7fd6e0" stroke-width="1.6" marker-end="url(#hmm-tp2)"/>
<line x1="302" y1="148" x2="329" y2="148" stroke="#c4b2ff" stroke-width="1.8" marker-end="url(#hmm-tp)"/>
<line x1="372" y1="148" x2="399" y2="148" stroke="#c4b2ff" stroke-width="1.8" marker-end="url(#hmm-tp)"/>
<path d="M 288 168 Q 352 210, 416 168" fill="none" stroke="#c4b2ff" stroke-width="1.4" stroke-dasharray="5 3" marker-end="url(#hmm-tp)"/>
<circle cx="282" cy="148" r="20" fill="#24222e" stroke="#7fd6e0" stroke-width="1.8"/>
<text x="282" y="153" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">1</text>
<circle cx="352" cy="148" r="20" fill="#24222e" stroke="#7fd6e0" stroke-width="1.8"/>
<text x="352" y="153" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">2</text>
<circle cx="422" cy="148" r="20" fill="#24222e" stroke="#7fd6e0" stroke-width="1.8"/>
<text x="422" y="153" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">3</text>
<text x="352" y="208" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">optional +2 skip</text>
<text x="352" y="242" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">phonemes and words</text>
<line x1="470" y1="18" x2="470" y2="250" stroke="#4b475c" stroke-width="1.2" stroke-dasharray="4 5"/>
<text x="586" y="28" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="16" font-weight="600">Parallel left-to-right</text>
<text x="586" y="50" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">two forward branches</text>
<line x1="523" y1="136" x2="552" y2="113" stroke="#c4b2ff" stroke-width="1.6" marker-end="url(#hmm-tp)"/>
<line x1="523" y1="160" x2="552" y2="183" stroke="#c4b2ff" stroke-width="1.6" marker-end="url(#hmm-tp)"/>
<line x1="588" y1="106" x2="613" y2="106" stroke="#c4b2ff" stroke-width="1.6" marker-end="url(#hmm-tp)"/>
<line x1="588" y1="190" x2="613" y2="190" stroke="#c4b2ff" stroke-width="1.6" marker-end="url(#hmm-tp)"/>
<line x1="646" y1="118" x2="662" y2="134" stroke="#c4b2ff" stroke-width="1.6" marker-end="url(#hmm-tp)"/>
<line x1="646" y1="178" x2="662" y2="162" stroke="#c4b2ff" stroke-width="1.6" marker-end="url(#hmm-tp)"/>
<circle cx="508" cy="148" r="18" fill="#24222e" stroke="#4b475c" stroke-width="1.6"/>
<text x="508" y="153" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">in</text>
<circle cx="570" cy="106" r="18" fill="#24222e" stroke="#7fd6e0" stroke-width="1.6"/>
<text x="570" y="111" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">a</text>
<circle cx="634" cy="106" r="18" fill="#24222e" stroke="#7fd6e0" stroke-width="1.6"/>
<text x="634" y="111" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">b</text>
<circle cx="570" cy="190" r="18" fill="#24222e" stroke="#7fd6e0" stroke-width="1.6"/>
<text x="570" y="195" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">c</text>
<circle cx="634" cy="190" r="18" fill="#24222e" stroke="#7fd6e0" stroke-width="1.6"/>
<text x="634" y="195" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">d</text>
<circle cx="674" cy="148" r="18" fill="#24222e" stroke="#4b475c" stroke-width="1.6"/>
<text x="674" y="153" text-anchor="middle" fill="#eeedf3" font-family="inherit" font-size="15">ex</text>
<text x="586" y="242" text-anchor="middle" fill="#bebaca" font-family="inherit" font-size="15">pronunciation variants</text>
</svg><figcaption>Ergodic HMMs allow jumps in any direction. Left-to-right (Bakis) HMMs force time forward for phonemes and words, using self-loops to stretch durations. Parallel branches model alternate pronunciations.</figcaption></figure>

- **Ergodic (fully connected) HMM:** every state can move to every other state ($a_{ij} > 0$ for all $i, j$). Useful for cyclic regimes with no fixed start or end, such as weather, background noise versus silence, or speaker traits.
- **Left-to-right (Bakis) HMM:** transitions never go backward ($a_{ij} = 0$ for all $j < i$), and the model starts in state $1$ ($\pi_1 = 1$). A **Bakis** variant further forbids big forward jumps ($a_{ij} = 0$ for $j > i + \Delta$, typically $\Delta = 1$ or $2$). The standard phoneme HMM uses three states: **onset**, **steady middle**, and **offset**. When isolated, the final state is absorbing ($a_{NN} = 1$); in continuous speech it links onward into the next phoneme.
- **Parallel left-to-right HMM:** runs two or more left-to-right branches between shared entry and exit states to represent alternate pronunciations or speaking styles of the same word.

Backward transitions in a left-to-right HMM are structurally fixed at zero and never learned during training.

:::check A 3-state left-to-right phoneme HMM has self-loop probabilities $a_{11} = 0.5$, $a_{22} = 0.8$, and $a_{33} = 0.5$. With no skips, what is the expected total duration of the phoneme in frames (and in ms at 10 ms per frame)?
Add the expected duration of each state: $E[d_1] = 1/0.5 = 2$, $E[d_2] = 1/0.2 = 5$, and $E[d_3] = 1/0.5 = 2$. Total expected duration is $2 + 5 + 2 = 9$ frames, or $90$ ms.
:::

{{pyq:J26Q2_2}}

## Discrete versus continuous emissions

**The problem.** Our café model had three discrete drinks. A real speech frame is a continuous vector of real numbers, typically 39 numbers (13 MFCCs plus deltas and delta-deltas from [Spectrograms and MFCCs](learn-features.html)). A discrete probability table cannot store one probability for every possible 39-dimensional point in continuous space.

**The idea in plain words.** You have two ways to bridge continuous frames and HMM states. Either round each frame to the nearest label from a finite codebook (discrete), or replace each lookup table row with a smooth bell-curve mixture density that accepts the raw vector directly (continuous).

**The mechanism.**
- **Discrete HMM:** first run **vector quantisation (VQ)** from [K-means, Gaussians and GMMs](learn-gmm.html) to build a codebook of $M$ prototype vectors. Each incoming frame $\mathbf{x}_t$ is replaced by the index $k \in \{1, \dots, M\}$ of its closest prototype, and the HMM looks up $b_j(k)$ in a table. This is simple and fast, but rounding introduces **quantisation error**, throwing away fine acoustic differences between frames that land in the same bucket.
- **Continuous HMM (GMM-HMM):** drop the codebook and set each state's emission function to a **Gaussian Mixture Model (GMM)** density:
  $$b_j(\mathbf{x}_t) = p(\mathbf{x}_t \mid q_t = j) = \sum_{m=1}^{K} w_{jm}\,\mathcal{N}(\mathbf{x}_t \mid \boldsymbol{\mu}_{jm}, \boldsymbol{\Sigma}_{jm}).$$
  Every HMM algorithm stays intact (same trellis, same $\alpha_j(t)$, same $\gamma_j(t)$, same backpointers); you only evaluate the GMM density instead of reading a table cell.

| Feature | Discrete HMM | Continuous HMM (GMM-HMM) |
| :--- | :--- | :--- |
| Emission form | Finite lookup table $b_j(k)$ | Probability density function (usually a GMM) |
| Input handling | Requires VQ rounding to symbol IDs | Uses real-valued feature vectors directly |
| Information loss | Loses fine detail via quantisation error | Preserves continuous acoustic detail |
| Typical ASR accuracy | Lower | Higher (classic standard before deep neural nets) |

Keep the distinction crisp: a continuous HMM still requires extracted acoustic features (like MFCCs) and statistical training from labelled or unlabelled data. It is not a raw-waveform neural model.

:::check In a continuous GMM-HMM, does $b_j(\mathbf{x}_t)$ have to be less than or equal to $1$?
No. It is a continuous probability *density*, not a discrete probability. Its integral over all $\mathbf{x}$ equals $1$, so a narrow Gaussian peak can easily take a density value greater than $1$ (for instance, a univariate Gaussian with $\sigma = 0.1$ peaks near $3.99$).
:::

{{pyq:J26Q2_1}}

## Training with Baum-Welch and computing in logs

**The problem.** So far we assumed someone gave us $A$, $B$, and $\pi$. In reality, we only have recordings and transcripts; nobody hand-labels which millisecond belongs to state 2 of `/a/`. Second, when a recording lasts 500 frames (5 seconds), multiplying 500 probabilities together shrinks past the smallest positive number a standard computer float can represent.

**The idea in plain words.** To train the tables without frame-level labels, run **EM for HMMs** (called **Baum-Welch**): guess the tables, softly count how often each state and transition is used across all paths, then turn those counts into better tables. To stop long products from vanishing to zero, move into **natural logarithms**, turning multiplication into addition.

**The mechanism.**

### Baum-Welch in plain words
Baum-Welch pairs the Forward variable $\alpha_j(t)$ (probability of reaching state $j$ at time $t$ from the left) with a mirror **Backward variable** $\beta_j(t)$ (probability of producing the remaining observations $o_{t+1}, \dots, o_T$ starting from state $j$ at time $t$).
- **E-step (expectation):** combine $\alpha$ and $\beta$ to compute the soft probability of being in state $j$ at time $t$, and of stepping from $i$ to $j$ between $t$ and $t+1$, given the full observation sequence $O$.
- **M-step (maximisation):** add those expected counts across time (and across utterances), then divide to re-estimate $\pi$, $A$, and $B$ (or the GMM weights, means, and covariances in a continuous HMM).

Repeat until $P(O \mid \lambda)$ stops rising. Like EM in [K-means, Gaussians and GMMs](learn-gmm.html), Baum-Welch never decreases the likelihood, and it settles at a **local maximum**, so initialisation matters.

### Computing in natural logs
In IEEE 754 double-precision arithmetic (`float64` in Python), numbers below roughly $10^{-324}$ underflow straight to `0.0`. Multiplying just 400 frame probabilities of $0.1$ gives $0.1^{400} = 10^{-400}$, which turns into `0.0` silently and destroys both Viterbi and Forward.

Because $\ln(x)$ is strictly increasing, taking natural logs preserves the exact winner of every `max`:

$$\ln\bigl(\gamma_j(t)\bigr) = \max_{i} \Bigl[\ln\gamma_i(t-1) + \ln a_{ij}\Bigr] + \ln b_j(o_t).$$

Every multiplication becomes an addition, and probabilities around $0.001$ become comfortable negative numbers like $-6.91$. Check one step from Warm/Cool ($t = 2$, entering $C$ with $\text{Tea}$, $b_C = 0.4$):
- From $W$: $\ln(0.30) + \ln(0.3) + \ln(0.4) = -1.203973 - 1.203973 - 0.916291 = -3.324236$ (which equals $\ln(0.036)$).
- From $C$: $\ln(0.04) + \ln(0.6) + \ln(0.4) = -3.218876 - 0.510826 - 0.916291 = -4.645992$ (which equals $\ln(0.0096)$).
- Winner: $-3.324236 > -4.645992$, so $W$ wins just as before.

In the Forward algorithm, you cannot add raw log values directly because $\ln(x + y) \neq \ln x + \ln y$. Instead, factor out the larger log score $m = \max(a, b)$ using the **log-sum-exp** trick:

$$\ln(e^a + e^b) = m + \ln\bigl(1 + e^{-|a-b|}\bigr).$$

With $a = -3.324236$ and $b = -4.645992$, $m = -3.324236$, $|a - b| = 1.321756$, so the result is $-3.324236 + \ln(1 + e^{-1.321756}) = -3.087847 = \ln(0.0456)$. That is $\ln(0.036 + 0.0096)$, the same $\alpha_C(2) = 0.0456$ you found with ordinary numbers, without ever leaving log space.

Here is a compact Python script that runs both Forward and Viterbi on the Warm/Cool model:

```python
pi = [0.6, 0.4]
A = [[0.7, 0.3], [0.4, 0.6]]
B = [[0.5, 0.4, 0.1], [0.1, 0.4, 0.5]]  # Juice=0, Tea=1, Soup=2
obs, states = [0, 1, 2], ["W", "C"]
alpha = [pi[j] * B[j][obs[0]] for j in range(2)]
gamma, paths = alpha[:], [[s] for s in states]
for o in obs[1:]:
    alpha = [sum(alpha[i] * A[i][j] for i in range(2)) * B[j][o] for j in range(2)]
    cand = [[gamma[i] * A[i][j] for i in range(2)] for j in range(2)]
    best = [max(range(2), key=lambda i: cand[j][i]) for j in range(2)]
    gamma = [cand[j][best[j]] * B[j][o] for j in range(2)]
    paths = [paths[best[j]] + [states[j]] for j in range(2)]
win = max(range(2), key=lambda j: gamma[j])
print(f"Forward P(O): {sum(alpha):.6f}")
print(f"Viterbi path: {' -> '.join(paths[win])}, prob: {gamma[win]:.6f}")
```

Running it prints:

```text
Forward P(O): 0.035392
Viterbi path: W -> W -> C, prob: 0.012600
```

:::check In Python, multiplying $0.1$ by itself 400 times gives `0.0`. Why does Viterbi in natural log space avoid this, and what happens to a zero transition probability $a_{ij} = 0$?
In log space, multiplying 400 copies of $0.1$ becomes $400 \times \ln(0.1) \approx -921.03$, a perfectly ordinary float. A disallowed transition $a_{ij} = 0$ maps to $-\infty$, so adding it keeps the path score at $-\infty$ and it can never win a `max`.
:::

## What gets asked

This table summarises **six end terms and seven quizzes**. It is a small sample, so treat mark totals as what has appeared rather than a forecast of future papers. Hidden Markov models were the heaviest calculation topic in the quizzes (39 marks across seven quizzes) and carried 16 of 160 marks in the four older end terms (2022 and 2023), with 0 of 50 marks in the two newer end terms (May 2025 and January 2026).

| Question pattern | Where it appeared | Marks |
| :--- | :--- | :---: |
| Weather Viterbi forecast (3 states, Day 0 given) | Jan 2023 end term (afternoon), Sep 2022 end term, Sep 2023 Quiz 2, Sep 2022 Quiz 2 | 5, 5, 7, 5 |
| Part-of-speech tagging (greedy vs Viterbi) | Jan 2026 Quiz 1, May 2025 Quiz 1 | 5, 5 |
| Two-state Viterbi decoding | Jan 2026 Quiz 1 | 3 |
| First-order Markov chain forecast (greedy vs Viterbi) | Sep 2022 Quiz 1 | 5 |
| Purpose of the Forward algorithm | Sep 2023 end term (morning) | 2 |
| HMM parameter probability sums | Jan 2023 end term (afternoon), Sep 2022 end term | 1, 1 |
| One Viterbi trellis step | Jan 2023 end term (afternoon), Sep 2022 end term | 1, 1 |
| Markov chain versus Hidden Markov Model | Sep 2023 Quiz 2, Sep 2022 Quiz 2 | 2, 2 |
| Types of HMMs (topologies and emissions) | Sep 2022 Quiz 2 | 3 |
| Continuous versus discrete HMM advantage | Jan 2026 Quiz 2 | 1 |
| Role of self-loops in a 3-state phoneme HMM | Jan 2026 Quiz 2 | 1 |

## How to write the answer

**Full Viterbi trellis calculation (3 to 7 marks)**
1. Define the state labels and write the Viterbi recurrence: $\gamma_j(t) = \max_i[\gamma_i(t-1)\,a_{ij}]\,b_j(o_t)$ (omit $b_j$ for a plain Markov chain).
2. Initialise carefully: if starting state $q_0$ is given at Day 0 / Word 1, set $\gamma_{q_0}(0) = 1$ and all others to $0$ (do *not* multiply by an emission). If $\pi$ is given, compute $\gamma_j(1) = \pi_j b_j(o_1)$ for each state.
3. For each subsequent step $t$ and *every* target state $j$, write out all incoming candidate products (one per predecessor $i$), circle or underline the maximum, multiply by $b_j(o_t)$, and explicitly record the backpointer (note any exact tie).
4. In the final column $t = T$, pick the single highest $\gamma_j(T)$ across all states.
5. Backtrack through the saved backpointers from $t = T$ down to the start, and state the final sequence (clearly separating the known initial state from the predicted steps) along with its joint probability.

**Greedy versus Viterbi comparison (5 marks)**
1. State the difference in one sentence: greedy commits to the best single state at each step without lookahead; Viterbi keeps the best path into every state at every step.
2. Compute the greedy sequence step by step, writing the candidates at each step, the locked-in choice, and the final path probability.
3. Compute the full Viterbi trellis with backpointers, then backtrack from the best score in the final column.
4. Compare both sequences and their joint probabilities in one closing line (even when they happen to match on a given input, note that greedy is not guaranteed to find the global maximum in general).

## Do not lose marks here

- **Summing instead of taking the max in Viterbi.** Wrong: adding all incoming products at a node ($\alpha_j(t)$, the Forward score). Right: under course convention, $\gamma_j(t)$ takes the **maximum** over incoming predecessors.
- **Multiplying Day 0 by an emission probability.** Wrong: multiplying a given starting state at $t = 0$ by $b_{q_0}(o_1)$. Right: set $\gamma_{q_0}(0) = 1$ and apply $o_1$ at $t = 1$.
- **Stitching column winners instead of backtracking.** Wrong: reading the highest $\gamma$ inside each column independently. Right: pick the max in the *final* column only and follow backpointers backward.
- **Missing an exact tie.** Wrong: silently picking the first predecessor when two candidates are equal. Right: check every product carefully and report both tied paths (or state that a tie occurred).
- **Forgetting emission probabilities at** $t \ge 1$. Wrong: using only transition weights $a_{ij}$ in an HMM problem. Right: multiply by $b_j(o_t)$ at every observed step.
- **Summing emission probabilities across states.** Wrong: $\sum_{j=1}^N b_j(k) = 1$. Right: emissions sum across the $M$ symbols for each fixed state $j$: $\sum_{k=1}^M b_j(k) = 1$.
- **Saying observations in an HMM are Markovian.** Wrong: claiming today's observation replaces all past history. Right: only the *hidden states* satisfy the Markov property.
- **Mixing up Forward and Viterbi jobs.** Wrong: saying Forward finds the most likely state sequence. Right: Forward computes total data likelihood $P(O \mid \lambda)$; Viterbi finds the single best path.
- **Assuming continuous HMMs need no features or training.** Wrong: treating GMM-HMMs as raw-waveform models. Right: they model real-valued features (like MFCCs) directly without VQ rounding, and still require feature extraction and training.

## Quick recap

- A **first-order Markov chain** assumes $P(q_t \mid q_1, \dots, q_{t-1}) = P(q_t \mid q_{t-1})$; its states are directly visible and each transition row sums to $1$.
- An **HMM** adds hidden states and an emission matrix $B$ where $b_j(k) = P(o_t = v_k \mid q_t = j)$ sums to $1$ across the $M$ symbols for each state $j$.
- Dynamic programming cuts the cost of summing or maximising over $N^T$ paths from $O(N^T T)$ to $O(N^2 T)$.
- The **Forward algorithm** ($\alpha_j(t)$) sums all incoming paths at each cell and sums the final column to return total likelihood $P(O \mid \lambda)$.
- The **Viterbi algorithm** ($\gamma_j(t)$) takes the max over incoming paths, saves backpointers, and traces back from the final column's max to return the single best state path.
- **Greedy decoding** locks in one state per step and can miss the globally best sequence; Viterbi keeps every state alive until the end.
- **Self-loops** ($a_{ii}$) model variable duration via a geometric distribution $P(d) = a_{ii}^{d-1}(1 - a_{ii})$ with expected duration $1 / (1 - a_{ii})$.
- **Ergodic** HMMs allow all transitions; **left-to-right (Bakis)** HMMs forbid backward jumps ($a_{ij} = 0$ for $j < i$) and fit phonemes and words; **parallel left-to-right** handles pronunciation variants.
- **Discrete HMMs** quantise frames with VQ and lose detail; **continuous HMMs** (GMM-HMMs) score real-valued feature vectors directly.
- **Baum-Welch** runs EM (via Forward and Backward) to train $\lambda$; working in **natural logs** prevents underflow, turning Viterbi into addition and Forward into log-sum-exp.

## Key terms

- **Markov assumption**: The next state depends only on the current state, not on the earlier history.
- **Transition probability**: The probability $a_{ij}$ of moving from state $i$ to state $j$ in one time step.
- **Emission probability**: The probability $b_j(k)$ (or density $b_j(\mathbf{x})$) of observing a symbol or feature vector while in hidden state $j$.
- **Hidden Markov Model**: A two-layer sequence model combining a hidden Markov chain with observed emissions from each state.
- **Output independence**: The assumption that each observation depends only on the current hidden state, not on earlier states or observations.
- **Forward variable**: The joint probability $\alpha_j(t)$ of emitting observations $o_1$ through $o_t$ and ending in state $j$ summed over all paths.
- **Viterbi variable**: Under course convention, the highest single-path probability $\gamma_j(t)$ ending in state $j$ at time $t$.
- **Backpointer**: The stored predecessor state $\psi_j(t)$ that achieved the maximum score entering cell $(j, t)$ in Viterbi decoding.
- **Trellis**: The grid of states (rows) by time steps (columns) on which Forward and Viterbi compute scores left to right.
- **Greedy decoding**: A local strategy that commits to the best-scoring state at each step without checking later steps.
- **Self-loop**: A transition $a_{ii}$ from a state back to itself, used to model variable sound durations.
- **Ergodic HMM**: A fully connected HMM topology where every state can transition to every other state.
- **Left-to-right HMM**: A topology that forbids backward transitions ($a_{ij} = 0$ for $j < i$), standard for phonemes and words.
- **Bakis HMM**: A left-to-right HMM that also limits forward jumps to small steps such as self-loops, $+1$, or $+2$.
- **Discrete HMM**: An HMM that emits symbols from a finite codebook, typically created by vector quantisation.
- **Continuous HMM**: An HMM that models real-valued feature vectors directly using a density function such as a GMM.
- **Baum-Welch algorithm**: The EM procedure using Forward and Backward passes to estimate HMM parameters from unaligned sequences.
- **Log-sum-exp**: The numerically stable identity $\ln(e^a + e^b) = m + \ln(1 + e^{-|a-b|})$ for adding probabilities in log space.
