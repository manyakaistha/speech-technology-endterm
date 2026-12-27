After [extracting features](learn-features.html), every 10 ms frame of the word "speech" is a list of numbers, such as MFCCs or log-mel energies. Think of each frame as a point in space. One problem is still open: without labels telling you which sound each frame came from, you need a way to group similar frames together and score how well a new frame fits each group. You start with hard grouping using **k-means** and the **Linde-Buzo-Gray (LBG)** algorithm to build codebooks. Then you replace hard fences with smooth probability curves: the **Gaussian**, **Gaussian Mixture Models (GMMs)**, Bayes' rule for soft sharing, and **Expectation-Maximisation (EM)**.

:::pre Before you start
- Mean, variance, summation ($\Sigma$), product ($\Pi$), natural logs, and Bayes' rule: [Maths you need first](learn-foundations.html).
- Frames, feature vectors, and MFCCs: [Spectrograms and MFCCs](learn-features.html).
- Vowels, formants, and phonemes (why sounds form clusters): [How people make and hear speech](learn-speech.html).
:::

## Grouping frames with k-means

**The problem.** Suppose you record one second of speech and cut it into 100 frames of MFCC vectors. Some frames come from silence, some from vowels, and some from sharp consonants like `/s/`. If you have no frame labels, you cannot tell the computer which points belong together, yet you want a small set of typical feature vectors that summarise the whole cloud.

**The idea.** Imagine placing $K$ pins on a map of houses. Each house walks to the nearest pin, and then each pin moves to the middle of the houses that walked to it. Repeat until no house changes pins. That two-step shuffle is **k-means**.

**The mechanism.** You are given $N$ data points $x_1, x_2, \dots, x_N$ and you choose the number of clusters $K$ before starting. Notice that $K$ is a fixed **hyperparameter**: the algorithm never splits, merges, or changes $K$ while running. You place $K$ initial **centroids** (cluster centres) $c_1, \dots, c_K$, then alternate two steps until assignments stop changing:

1. **Assignment step.** Put each point $x_i$ into the cluster $C_k$ with the smallest squared Euclidean distance $\|x_i - c_k\|^2$. In 1-D, comparing $|x_i - c_k|$ gives the exact same winner because squaring keeps non-negative numbers in the same order.
2. **Update step.** Move each centroid to the arithmetic mean of the points assigned to it:
   $$c_k^{\text{new}} = \frac{1}{|C_k|} \sum_{x_i \in C_k} x_i.$$
   Here $|C_k|$ is the number of points in cluster $C_k$.

K-means tries to shrink the **within-cluster sum of squared errors**, also called **inertia** or **distortion**:

$$J = \sum_{k=1}^{K} \sum_{x_i \in C_k} \|x_i - c_k\|^2.$$

Here is why both steps always help:
- The assignment step cannot increase $J$, because every point picks its closest centroid.
- The update step cannot increase $J$, because the mean is the unique point that minimises the sum of squared distances to a set of numbers.

Since there are only finitely many ways to partition $N$ points into $K$ groups, k-means is **guaranteed to stop**. However, $J$ is non-convex (it has valleys of different depths). Different starting centroids can drop you into a **local minimum** (better than any single-step tweak, yet worse than another partition) instead of the **global minimum** (the lowest $J$ possible).

:::note How to pick $K$ and handle empty clusters
K-means does not choose $K$ for you. In practice, people run it for several values of $K$, plot final inertia $J$ against $K$, and look for an **elbow** where adding more clusters stops giving big drops in error. If a cluster ever receives zero points during assignment, standard implementations re-initialise that centroid to a data point (for example, the point farthest from its current centroid) rather than shrinking $K$. Because starting seeds matter, people also run k-means multiple times with different random seeds and keep the run with the lowest $J$.
:::

**Worked example (1-D).** Cluster $X = \{1, 3, 4, 9, 11\}$ into $K = 2$ groups, starting at $c_1 = 3$ and $c_2 = 9$.

*Round 1 assignment:* compare $|x - 3|$ and $|x - 9|$.

| Point $x$ | $\mid x - 3\mid$ | $\mid x - 9\mid$ | Cluster | Squared error |
| :--- | :---: | :---: | :---: | :---: |
| $1$ | $2$ | $8$ | $C_1$ | $2^2 = 4$ |
| $3$ | $0$ | $6$ | $C_1$ | $0^2 = 0$ |
| $4$ | $1$ | $5$ | $C_1$ | $1^2 = 1$ |
| $9$ | $6$ | $0$ | $C_2$ | $0^2 = 0$ |
| $11$ | $8$ | $2$ | $C_2$ | $2^2 = 4$ |

Total inertia before updating is $J = 4 + 0 + 1 + 0 + 4 = 9$. The groups are $C_1 = \{1, 3, 4\}$ and $C_2 = \{9, 11\}$.

*Round 1 update:*
$$c_1^{\text{new}} = \frac{1 + 3 + 4}{3} = \frac{8}{3} \approx 2.6667, \qquad c_2^{\text{new}} = \frac{9 + 11}{2} = 10.$$

After moving the centroids, $J$ drops from $9$ to:
$$(1 - \tfrac{8}{3})^2 + (3 - \tfrac{8}{3})^2 + (4 - \tfrac{8}{3})^2 + (9 - 10)^2 + (11 - 10)^2 = \tfrac{25}{9} + \tfrac{1}{9} + \tfrac{16}{9} + 1 + 1 = \tfrac{20}{3} \approx 6.6667.$$

*Round 2 check:* the midpoint between $2.6667$ and $10$ is $6.3333$. Points $1, 3, 4$ are below it ($C_1$), and points $9, 11$ are above it ($C_2$). No point changes cluster, so the centroids stay at $8/3$ and $10$, and k-means stops.

**Worked example (2-D).** In speech, each frame has multiple features, so distance becomes squared Euclidean distance: $(x - c_x)^2 + (y - c_y)^2$. Take four 2-D points $(1, 2), (2, 1), (6, 5), (7, 6)$ with deliberately poor starting centroids $c_1 = (1, 2)$ and $c_2 = (2, 1)$, both inside the bottom-left pair.

*Round 1:*
- $(1, 2)$: $d_1^2 = 0$, $d_2^2 = 2 \to C_1$
- $(2, 1)$: $d_1^2 = 2$, $d_2^2 = 0 \to C_2$
- $(6, 5)$: $d_1^2 = 5^2 + 3^2 = 34$, $d_2^2 = 4^2 + 4^2 = 32 \to C_2$
- $(7, 6)$: $d_1^2 = 6^2 + 4^2 = 52$, $d_2^2 = 5^2 + 5^2 = 50 \to C_2$

Update: $c_1 = (1, 2)$ and $c_2 = \bigl(\frac{2+6+7}{3}, \frac{1+5+6}{3}\bigr) = (5, 4)$. Notice $c_2$ gets pulled toward the upper-right pair. Inertia after updating drops from $82$ to $0 + (9+9) + (1+1) + (4+4) = 28$.

*Round 2:*
- $(1, 2)$: $d_1^2 = 0$, $d_2^2 = 20 \to C_1$
- $(2, 1)$: $d_1^2 = 2$, $d_2^2 = 18 \to C_1$
- $(6, 5)$: $d_1^2 = 34$, $d_2^2 = 2 \to C_2$
- $(7, 6)$: $d_1^2 = 52$, $d_2^2 = 8 \to C_2$

Update: $c_1 = (1.5, 1.5)$ and $c_2 = (6.5, 5.5)$. Inertia drops from $28$ to $0.5 + 0.5 + 0.5 + 0.5 = 2.0$. A third round keeps the same groups and centroids, so it has converged.

```python
points = [(1, 2), (2, 1), (6, 5), (7, 6)]
centers = [(1.0, 2.0), (2.0, 1.0)]
for step in range(3):
    groups = [[], []]
    for x, y in points:
        dists = [(x - cx)**2 + (y - cy)**2 for cx, cy in centers]
        groups[dists.index(min(dists))].append((x, y))
    new_centers = [(sum(x for x, _ in g)/len(g), sum(y for _, y in g)/len(g)) for g in groups]
    err = sum((x - cx)**2 + (y - cy)**2 for (cx, cy), g in zip(new_centers, groups) for x, y in g)
    print(f"Round {step + 1}: centers={new_centers}, J={err}")
    centers = new_centers
```

Output:

```text
Round 1: centers=[(1.0, 2.0), (5.0, 4.0)], J=28.0
Round 2: centers=[(1.5, 1.5), (6.5, 5.5)], J=2.0
Round 3: centers=[(1.5, 1.5), (6.5, 5.5)], J=2.0
```

**Why k-means can miss the global minimum.** Place four points at the corners of a $2 \times 4$ rectangle: $(0, 0), (0, 2), (4, 0), (4, 2)$. Start with centroids at $(2, 0)$ and $(2, 2)$ (top pair vs bottom pair). Every corner is distance $2$ from its own centroid and $\sqrt{8} \approx 2.83$ from the other, so nothing moves. Inertia is $J = 4 \times 2^2 = 16$. Yet if you start at $(0, 1)$ and $(4, 1)$ (left pair vs right pair), every corner is distance $1$ from its centroid, and inertia is $J = 4 \times 1^2 = 4$. Both partitions are stable fixed points, so k-means gets stuck in the worse one depending only on where it began.

<figure><svg viewBox="0 0 700 265" role="img" aria-label="Side-by-side comparison of k-means on a 2 by 4 rectangle showing a horizontal split stuck in a local minimum with error 16 and a vertical split at the global minimum with error 4" xmlns="http://www.w3.org/2000/svg" font-family="inherit">
  <rect x="20" y="18" width="310" height="225" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="175" y="45" fill="#eeedf3" font-size="16" font-weight="600" text-anchor="middle">Horizontal split (local min)</text>
  <line x1="48" y1="130" x2="302" y2="130" stroke="#9691a5" stroke-width="1.5" stroke-dasharray="6,5"/>
  <circle cx="95" cy="90" r="8" fill="#c4b2ff"/>
  <circle cx="255" cy="90" r="8" fill="#c4b2ff"/>
  <circle cx="95" cy="170" r="8" fill="#7fd6e0"/>
  <circle cx="255" cy="170" r="8" fill="#7fd6e0"/>
  <line x1="103" y1="90" x2="166" y2="90" stroke="#c4b2ff" stroke-width="1.5" opacity="0.6"/>
  <line x1="247" y1="90" x2="184" y2="90" stroke="#c4b2ff" stroke-width="1.5" opacity="0.6"/>
  <line x1="103" y1="170" x2="166" y2="170" stroke="#7fd6e0" stroke-width="1.5" opacity="0.6"/>
  <line x1="247" y1="170" x2="184" y2="170" stroke="#7fd6e0" stroke-width="1.5" opacity="0.6"/>
  <path d="M168,83 L182,97 M182,83 L168,97" stroke="#eeedf3" stroke-width="3"/>
  <path d="M168,163 L182,177 M182,163 L168,177" stroke="#eeedf3" stroke-width="3"/>
  <text x="95" y="75" fill="#bebaca" font-size="15" text-anchor="middle">(0, 2)</text>
  <text x="255" y="75" fill="#bebaca" font-size="15" text-anchor="middle">(4, 2)</text>
  <text x="95" y="198" fill="#bebaca" font-size="15" text-anchor="middle">(0, 0)</text>
  <text x="255" y="198" fill="#bebaca" font-size="15" text-anchor="middle">(4, 0)</text>
  <text x="175" y="75" fill="#eeedf3" font-size="15" text-anchor="middle">(2, 2)</text>
  <text x="175" y="198" fill="#eeedf3" font-size="15" text-anchor="middle">(2, 0)</text>
  <text x="175" y="229" fill="#c4b2ff" font-size="15" font-weight="600" text-anchor="middle">J = 4 &times; 2&sup2; = 16</text>
  <rect x="370" y="18" width="310" height="225" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="525" y="45" fill="#eeedf3" font-size="16" font-weight="600" text-anchor="middle">Vertical split (global min)</text>
  <line x1="525" y1="64" x2="525" y2="196" stroke="#9691a5" stroke-width="1.5" stroke-dasharray="6,5"/>
  <circle cx="445" cy="90" r="8" fill="#c4b2ff"/>
  <circle cx="445" cy="170" r="8" fill="#c4b2ff"/>
  <circle cx="605" cy="90" r="8" fill="#7fd6e0"/>
  <circle cx="605" cy="170" r="8" fill="#7fd6e0"/>
  <line x1="445" y1="98" x2="445" y2="121" stroke="#c4b2ff" stroke-width="1.5" opacity="0.6"/>
  <line x1="445" y1="162" x2="445" y2="139" stroke="#c4b2ff" stroke-width="1.5" opacity="0.6"/>
  <line x1="605" y1="98" x2="605" y2="121" stroke="#7fd6e0" stroke-width="1.5" opacity="0.6"/>
  <line x1="605" y1="162" x2="605" y2="139" stroke="#7fd6e0" stroke-width="1.5" opacity="0.6"/>
  <path d="M438,123 L452,137 M452,123 L438,137" stroke="#eeedf3" stroke-width="3"/>
  <path d="M598,123 L612,137 M612,123 L598,137" stroke="#eeedf3" stroke-width="3"/>
  <text x="445" y="75" fill="#bebaca" font-size="15" text-anchor="middle">(0, 2)</text>
  <text x="605" y="75" fill="#bebaca" font-size="15" text-anchor="middle">(4, 2)</text>
  <text x="445" y="198" fill="#bebaca" font-size="15" text-anchor="middle">(0, 0)</text>
  <text x="605" y="198" fill="#bebaca" font-size="15" text-anchor="middle">(4, 0)</text>
  <text x="485" y="135" fill="#eeedf3" font-size="15" text-anchor="middle">(0, 1)</text>
  <text x="565" y="135" fill="#eeedf3" font-size="15" text-anchor="middle">(4, 1)</text>
  <text x="525" y="229" fill="#7fd6e0" font-size="15" font-weight="600" text-anchor="middle">J = 4 &times; 1&sup2; = 4</text>
</svg><figcaption>Two stable k-means solutions on the exact same four corners. Starting horizontally leaves inertia four times higher than starting vertically.</figcaption></figure>

Try stepping through the default bad starting centres `1, 1; 2, 1` below and watch the total squared error drop across rounds. Then change the starting centres to `1, 1; 7, 7` and compare how many rounds it takes to stop.

{{widget:kmeans}}

:::check On a cluster containing $\{2, 4, 6\}$, someone places the centroid at 5 instead of the mean 4. Does squared error $J$ go up or down, and by how much?
It goes up by 3. At the mean 4, squared error is $(2-4)^2 + (4-4)^2 + (6-4)^2 = 4 + 0 + 4 = 8$. At 5, it is $(2-5)^2 + (4-5)^2 + (6-5)^2 = 9 + 1 + 1 = 11$. Any shift away from the mean increases squared error by $N$ times the shift squared (here $3 \times 1^2 = 3$).
:::

{{pyq:M25Q1_6}}

{{pyq:S22Q1_3}}

## Vector quantisation and the LBG algorithm

**The problem.** Sending raw continuous MFCC vectors (for example, 13 floating-point numbers per frame) over a phone line takes hundreds of bits per frame. You want to compress each vector to a single short ID number. At the same time, if you build those IDs with k-means, random starting centroids can produce a poor layout or empty groups.

**The idea.** Think of a paint shop with millions of shades but a printed chart of only 64 standard colours. Every custom shade gets replaced by the number of the closest chart swatch. That compression step is **vector quantisation (VQ)**: the chart is the **codebook**, and each swatch is a **codevector**. (You will meet codebooks again in [Codecs, speech tokens and speech LLMs](learn-codecs.html).)

**The mechanism.** With a codebook of $K$ codevectors, identifying the closest match takes $\log_2 K$ bits per frame (for $K = 64$, only 6 bits; for $K = 1024$, only 10 bits). You measure how well the codebook represents the training vectors using average **mean squared distortion**:

$$D = \frac{1}{N} \sum_{i=1}^{N} \|x_i - c_{a(i)}\|^2,$$

where $a(i)$ is the index of the closest codevector to $x_i$.

The **Linde-Buzo-Gray (LBG)** algorithm (specifically its **binary-splitting** version) avoids random initial guesses by growing the codebook systematically from $M = 1$ up to $K$:

1. **Start at one centroid.** Set $M = 1$ and compute the global mean $\mu = \frac{1}{N} \sum_{i=1}^N x_i$.
2. **Split every centroid.** Pick a small **perturbation factor** $\epsilon$ (such as $0.01$ or $0.1$). Replace each centroid $c_i$ with two slightly nudged copies:
   $$c_i^{+} = c_i(1 + \epsilon), \qquad c_i^{-} = c_i(1 - \epsilon).$$
   This doubles the codebook size from $M$ to $2M$.
3. **Refine.** Run the exact same nearest-neighbour assignment and mean-update loop as k-means until assignments stop changing (or the drop in distortion is below a small threshold $\delta$).
4. **Repeat.** Keep doubling ($1 \to 2 \to 4 \to \dots \to K$) until you reach the target codebook size.

Note a subtle edge case: if a centroid equals $0$, multiplying by $(1 \pm \epsilon)$ gives $0$ again, so real implementations add a small vector offset $\pm \epsilon$ when a centroid sits at zero.

**Worked example.** Design a 2-codevector codebook with one iteration of LBG on $X = \{1, 3, 5, 11, 13, 15\}$ using $\epsilon = 0.1$.

1. **Global mean** ($M = 1$):
   $$\mu = \frac{1 + 3 + 5 + 11 + 13 + 15}{6} = \frac{48}{6} = 8.0.$$
   For comparison, the initial MSE distortion around $8.0$ is:
   $$D_0 = \frac{7^2 + 5^2 + 3^2 + 3^2 + 5^2 + 7^2}{6} = \frac{49 + 25 + 9 + 9 + 25 + 49}{6} = \frac{166}{6} \approx 27.6667.$$
2. **Split** ($\epsilon = 0.1$):
   $$c_1 = 8.0(1 + 0.1) = 8.8, \qquad c_2 = 8.0(1 - 0.1) = 7.2.$$
3. **Reassign to the nearest centroid:** the midpoint between $7.2$ and $8.8$ is $8.0$.

| Point $x$ | $\mid x - 8.8\mid$ | $\mid x - 7.2\mid$ | Cluster |
| :--- | :---: | :---: | :---: |
| $1$ | $7.8$ | $6.2$ | $C_2$ |
| $3$ | $5.8$ | $4.2$ | $C_2$ |
| $5$ | $3.8$ | $2.2$ | $C_2$ |
| $11$ | $2.2$ | $3.8$ | $C_1$ |
| $13$ | $4.2$ | $5.8$ | $C_1$ |
| $15$ | $6.2$ | $7.8$ | $C_1$ |

4. **Update centroids:**
   $$c_1^{\text{new}} = \frac{11 + 13 + 15}{3} = 13.0, \qquad c_2^{\text{new}} = \frac{1 + 3 + 5}{3} = 3.0.$$
   The new MSE distortion is:
   $$D_1 = \frac{(2^2 + 0^2 + 2^2) + (2^2 + 0^2 + 2^2)}{6} = \frac{16}{6} \approx 2.6667,$$
   more than ten times smaller than $D_0$. If you want $K = 4$, you split both refined centroids again into $13.0 \times 1.1 = 14.3$, $13.0 \times 0.9 = 11.7$, $3.0 \times 1.1 = 3.3$, and $3.0 \times 0.9 = 2.7$, then run assignment and update again.

<figure><svg viewBox="0 0 700 302" role="img" aria-label="Binary-splitting LBG progression on six one-dimensional points from one centroid at 8, splitting to 7.2 and 8.8, refining to 3 and 13, and splitting again to four centroids" xmlns="http://www.w3.org/2000/svg" font-family="inherit">
  <defs>
    <marker id="gmm-arr-purp" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 1 1 L 8 5 L 1 9 z" fill="#c4b2ff"/>
    </marker>
    <marker id="gmm-arr-cyan" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 1 1 L 8 5 L 1 9 z" fill="#7fd6e0"/>
    </marker>
  </defs>
  <text x="16" y="55" fill="#eeedf3" font-size="15" font-weight="600">1. M = 1 mean</text>
  <text x="16" y="123" fill="#eeedf3" font-size="15" font-weight="600">2. Split (&plusmn;10%)</text>
  <text x="16" y="191" fill="#eeedf3" font-size="15" font-weight="600">3. M = 2 refine</text>
  <text x="16" y="259" fill="#eeedf3" font-size="15" font-weight="600">4. M = 4 split</text>
  <line x1="168" y1="50" x2="672" y2="50" stroke="#9691a5" stroke-width="1.5"/>
  <circle cx="205.6" cy="50" r="5.5" fill="#bebaca"/><circle cx="266.9" cy="50" r="5.5" fill="#bebaca"/><circle cx="328.1" cy="50" r="5.5" fill="#bebaca"/><circle cx="511.9" cy="50" r="5.5" fill="#bebaca"/><circle cx="573.1" cy="50" r="5.5" fill="#bebaca"/><circle cx="634.4" cy="50" r="5.5" fill="#bebaca"/>
  <path d="M413.0,43 L427.0,57 M427.0,43 L413.0,57" stroke="#eeedf3" stroke-width="3"/>
  <text x="420.0" y="29" fill="#eeedf3" font-size="15" text-anchor="middle">&mu; = 8.0</text>
  <text x="205.6" y="78" fill="#bebaca" font-size="15" text-anchor="middle">1</text>
  <text x="266.9" y="78" fill="#bebaca" font-size="15" text-anchor="middle">3</text>
  <text x="328.1" y="78" fill="#bebaca" font-size="15" text-anchor="middle">5</text>
  <text x="511.9" y="78" fill="#bebaca" font-size="15" text-anchor="middle">11</text>
  <text x="573.1" y="78" fill="#bebaca" font-size="15" text-anchor="middle">13</text>
  <text x="634.4" y="78" fill="#bebaca" font-size="15" text-anchor="middle">15</text>
  <line x1="168" y1="118" x2="672" y2="118" stroke="#9691a5" stroke-width="1.5"/>
  <circle cx="205.6" cy="118" r="5.5" fill="#bebaca"/><circle cx="266.9" cy="118" r="5.5" fill="#bebaca"/><circle cx="328.1" cy="118" r="5.5" fill="#bebaca"/><circle cx="511.9" cy="118" r="5.5" fill="#bebaca"/><circle cx="573.1" cy="118" r="5.5" fill="#bebaca"/><circle cx="634.4" cy="118" r="5.5" fill="#bebaca"/>
  <line x1="418.0" y1="98" x2="394.0" y2="98" stroke="#7fd6e0" stroke-width="2" marker-end="url(#gmm-arr-cyan)"/>
  <line x1="422.0" y1="98" x2="446.0" y2="98" stroke="#c4b2ff" stroke-width="2" marker-end="url(#gmm-arr-purp)"/>
  <path d="M389.5,112 L401.5,124 M401.5,112 L389.5,124" stroke="#7fd6e0" stroke-width="2.5"/>
  <path d="M438.5,112 L450.5,124 M450.5,112 L438.5,124" stroke="#c4b2ff" stroke-width="2.5"/>
  <text x="391.5" y="148" fill="#7fd6e0" font-size="15" text-anchor="end">7.2</text>
  <text x="448.5" y="148" fill="#c4b2ff" font-size="15" text-anchor="start">8.8</text>
  <line x1="168" y1="186" x2="672" y2="186" stroke="#9691a5" stroke-width="1.5"/>
  <line x1="420.0" y1="162" x2="420.0" y2="210" stroke="#9691a5" stroke-width="1.5" stroke-dasharray="5,4"/>
  <circle cx="205.6" cy="186" r="5.5" fill="#7fd6e0"/><circle cx="266.9" cy="186" r="5.5" fill="#7fd6e0"/><circle cx="328.1" cy="186" r="5.5" fill="#7fd6e0"/><circle cx="511.9" cy="186" r="5.5" fill="#c4b2ff"/><circle cx="573.1" cy="186" r="5.5" fill="#c4b2ff"/><circle cx="634.4" cy="186" r="5.5" fill="#c4b2ff"/>
  <path d="M259.9,179 L273.9,193 M273.9,179 L259.9,193" stroke="#eeedf3" stroke-width="2.8"/>
  <path d="M566.1,179 L580.1,193 M580.1,179 L566.1,193" stroke="#eeedf3" stroke-width="2.8"/>
  <text x="266.9" y="216" fill="#7fd6e0" font-size="15" text-anchor="middle">c&#8322; = 3.0</text>
  <text x="573.1" y="216" fill="#c4b2ff" font-size="15" text-anchor="middle">c&#8321; = 13.0</text>
  <line x1="168" y1="254" x2="672" y2="254" stroke="#9691a5" stroke-width="1.5"/>
  <circle cx="205.6" cy="254" r="4.5" fill="#bebaca" opacity="0.55"/><circle cx="266.9" cy="254" r="4.5" fill="#bebaca" opacity="0.55"/><circle cx="328.1" cy="254" r="4.5" fill="#bebaca" opacity="0.55"/><circle cx="511.9" cy="254" r="4.5" fill="#bebaca" opacity="0.55"/><circle cx="573.1" cy="254" r="4.5" fill="#bebaca" opacity="0.55"/><circle cx="634.4" cy="254" r="4.5" fill="#bebaca" opacity="0.55"/>
  <path d="M252.7,249 L262.7,259 M262.7,249 L252.7,259" stroke="#7fd6e0" stroke-width="2.5"/>
  <path d="M271.1,249 L281.1,259 M281.1,249 L271.1,259" stroke="#7fd6e0" stroke-width="2.5"/>
  <path d="M528.3,249 L538.3,259 M538.3,249 L528.3,259" stroke="#c4b2ff" stroke-width="2.5"/>
  <path d="M607.9,249 L617.9,259 M617.9,249 L607.9,259" stroke="#c4b2ff" stroke-width="2.5"/>
  <text x="266.9" y="286" fill="#7fd6e0" font-size="15" text-anchor="middle">2.7, 3.3</text>
  <text x="573.1" y="286" fill="#c4b2ff" font-size="15" text-anchor="middle">11.7, 14.3</text>
</svg><figcaption>Binary-splitting LBG doubles the codebook cleanly from the global mean without random seeds.</figcaption></figure>

| Property | K-means | Binary-splitting LBG |
| :--- | :--- | :--- |
| Initialisation | Pick $K$ random (or chosen) centres up front | Deterministic start at the global mean |
| Codebook size | Fixed at any chosen $K$ from round 1 | Doubles ($1 \to 2 \to 4 \to \dots$) to power-of-2 $K$ |
| Reproducibility | Changes with random seeds | Same result every run for fixed $\epsilon$ |
| Empty clusters / bad starts | More likely with poor initial guesses | Mostly avoided because splits start inside data |
| Work per run | One loop at size $K$ | Several intermediate loops as $M$ grows |

Strictly speaking, LBG *without* binary splitting is the same assign-and-update loop as k-means (also known as the generalised Lloyd algorithm). In speech technology courses, comparing k-means against LBG specifically refers to **binary-splitting LBG**.

:::check A speech coder uses a codebook of $K = 256$ codevectors. How many bits per frame are needed to send one index? Also, if a centroid at 10 splits with $\epsilon = 0.1$, which copy captures the point $x = 9.5$?
8 bits per frame, because $\log_2(256) = 8$. Splitting 10 by $\pm 10\%$ gives $c_1 = 11.0$ and $c_2 = 9.0$. Since $|9.5 - 9.0| = 0.5$ is smaller than $|9.5 - 11.0| = 1.5$, the lower copy $c_2 = 9.0$ captures $x = 9.5$.
:::

{{pyq:M25Q1_7}}

{{pyq:S22Q1_7}}

## One Gaussian bell curve

**The problem.** K-means tells you which cluster centre is closest, nothing more. It cannot tell you whether a vowel cluster is tight or spread out, and it gives no probability score to compare an ordinary frame against a wild noisy outlier.

**The idea.** Place a smooth hill over the data: tall where frames occur often, fading smoothly toward zero far from the centre. That hill is a **Gaussian** (normal) **probability density function (PDF)**.

**The mechanism.** For a single continuous value $x$ (a **univariate** variable), the Gaussian PDF is written $\mathcal{N}(x; \mu, \sigma^2)$ and depends on exactly two numbers: the **mean** $\mu$ (where the hill is centred) and the **variance** $\sigma^2$ (how wide it spreads; its square root $\sigma > 0$ is the **standard deviation**):

$$\mathcal{N}(x; \mu, \sigma^2) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\!\left(-\frac{(x - \mu)^2}{2\sigma^2}\right).$$

Every piece of this formula has a clear job:
- $(x - \mu)^2$ measures squared distance from the centre. Because squaring erases the sign, $\mu + d$ and $\mu - d$ always give the exact same height. That is why every Gaussian is **symmetric about its mean** $\mu$, never automatically about $0$.
- Dividing by $2\sigma^2$ scales distance by the spread. When variance $\sigma^2$ is large, moving away from $\mu$ hurts less, so the hill is wide and flat.
- Putting a minus sign inside $\exp(\cdot)$ makes the curve peak at $x = \mu$ (where $e^0 = 1$) and fall smoothly toward zero in both tails, without ever touching zero.
- Multiplying by $\frac{1}{\sqrt{2\pi\sigma^2}}$ scales the peak so the **total area under the curve equals 1**:
  $$\int_{-\infty}^{\infty} \mathcal{N}(x; \mu, \sigma^2)\,dx = 1.$$

Two common confusions are worth clearing up immediately:
- **Density is not probability.** For a continuous variable, the probability of hitting any exact value is zero; probability is the *area* over an interval $[a, b]$. So the density height $p(x)$ is allowed to be **greater than 1** when the bell is narrow enough to squeeze area $1$ into a tiny width.
- **Univariate vs multivariate.** A single-number (1-D) Gaussian is completely defined by two scalars: mean $\mu$ and variance $\sigma^2$. A multi-number ($d$-D) Gaussian, such as one over 13 MFCCs, uses a mean vector $\boldsymbol{\mu}$ and a **covariance matrix** $\Sigma$ that records both per-feature spread and how features tilt together. (On an exam, the wording "probability distribution function" is sometimes printed loosely where the notation $f_X(x)$ and integral $\int_{-\infty}^{\infty} f_X(x)\,dx = 1$ clearly mean the probability **density** function.)

**Worked example.** Evaluate $\mathcal{N}(x; 5, 4)$ (mean $\mu = 5$, variance $\sigma^2 = 4$, standard deviation $\sigma = 2$) at $x = 5$, $x = 7$, and $x = 3$.

First compute the front factor once:
$$\frac{1}{\sqrt{2\pi \times 4}} = \frac{1}{\sqrt{8\pi}} \approx \frac{1}{5.013257} \approx 0.199471.$$

- At $x = 5$: exponent is $-\frac{(5 - 5)^2}{8} = 0$, so $e^0 = 1$. Thus $\mathcal{N}(5; 5, 4) \approx 0.199471$.
- At $x = 7$: exponent is $-\frac{(7 - 5)^2}{8} = -\frac{4}{8} = -0.5$, and $e^{-0.5} \approx 0.606531$. Thus $\mathcal{N}(7; 5, 4) \approx 0.199471 \times 0.606531 \approx 0.120985$.
- At $x = 3$: exponent is $-\frac{(3 - 5)^2}{8} = -0.5$, giving the exact same value $0.120985$. The curve is symmetric about $\mu = 5$.

Now shrink the variance to $\sigma^2 = 0.04$ ($\sigma = 0.2$) at the peak $x = \mu = 0$:
$$\mathcal{N}(0; 0, 0.04) = \frac{1}{\sqrt{2\pi \times 0.04}} \cdot e^0 \approx \frac{1}{0.501326} \approx 1.994711.$$

The peak is nearly $2$, confirming that a density value can exceed $1$ while the total area remains $1$.

:::check For the Gaussian $\mathcal{N}(x; 4, 9)$, compare $p(1)$ and $p(7)$ without a calculator. Also, what is the line of symmetry, and can $p(4)$ ever exceed 1 if you shrink $\sigma^2$?
$p(1)$ and $p(7)$ are equal, because both sit 3 units from the mean $\mu = 4$, and the Gaussian is symmetric about $\mu = 4$ (not 0). Yes, $p(4) = 1/\sqrt{2\pi\sigma^2}$ grows without bound as $\sigma^2$ shrinks toward 0, so it easily exceeds 1 once $\sigma^2 < 1/(2\pi) \approx 0.159$.
:::

## Mixing Gaussians into a GMM

**The problem.** Real speech frames rarely form one clean bell. A single phoneme like `/a/` sounds slightly different across speakers, speaking speeds, and neighbouring consonants, so its MFCCs pile up into two or more bumps with different widths. One Gaussian can only put a single wide hill over the gap in the middle.

**The idea.** Place several bell curves side by side, give each a share of the budget so the shares add up to $1$, and add their heights at every $x$. That blended curve is a **Gaussian Mixture Model (GMM)**.

**The mechanism.** A $K$-component 1-D GMM has three parameters per component $k$: mean $\mu_k$, variance $\sigma_k^2$, and **mixture weight** (prior probability) $\pi_k$ (also written $w_k$ in some quiz papers). The weights must satisfy $\pi_k \ge 0$ and $\sum_{k=1}^{K} \pi_k = 1$, which guarantees that the total area under the mixture is still $1$:

$$p(x) = \sum_{k=1}^{K} \pi_k\,\mathcal{N}(x; \mu_k, \sigma_k^2).$$

You can picture generating a random frame in two steps: first flip a weighted coin (with probabilities $\pi_1, \dots, \pi_K$) to pick a hidden component label $z \in \{1, \dots, K\}$, then draw $x$ from that component's Gaussian $\mathcal{N}(\mu_z, \sigma_z^2)$.

### Bayes' rule and responsibility

To ask the reverse question, "Given an observed frame $x$, what is the chance it came from component $k$?", you need **Bayes' rule** (also reviewed in [Maths you need first](learn-foundations.html)). From conditional probability:

$$P(A \mid B) = \frac{P(A \cap B)}{P(B)} = \frac{P(B \mid A)P(A)}{P(B)}.$$

Notice the anchor rule: always divide by the probability of the event *after* the vertical bar (the conditioning event $B$). Dividing by $P(A)$ flips the question around to $P(B \mid A)$.

Here is a tiny speech example before putting Gaussians in. Suppose `/s/` occurs with prior probability $P(\text{s}) = 0.6$ and `/t/` with $P(\text{t}) = 0.4$. A high-energy frame happens with $P(\text{high} \mid \text{s}) = 0.8$ and $P(\text{high} \mid \text{t}) = 0.3$. You hear a high-energy frame:
- Total probability of hearing high energy: $P(\text{high}) = 0.6(0.8) + 0.4(0.3) = 0.48 + 0.12 = 0.60$.
- Posterior for `/s/`: $P(\text{s} \mid \text{high}) = \frac{0.48}{0.60} = 0.80$.
- Posterior for `/t/`: $P(\text{t} \mid \text{high}) = \frac{0.12}{0.60} = 0.20$.

Apply the exact same rule to a GMM. The **responsibility** (posterior probability) $r_k$ that component $k$ generated $x$ is that component's weighted density divided by the total mixture density $p(x)$:

$$r_k = P(z = k \mid x) = \frac{\pi_k\,\mathcal{N}(x; \mu_k, \sigma_k^2)}{\sum_{m=1}^{K} \pi_m\,\mathcal{N}(x; \mu_m, \sigma_m^2)} = \frac{\pi_k\,\mathcal{N}(x; \mu_k, \sigma_k^2)}{p(x)}.$$

Because the numerator terms add up to the denominator, the responsibilities always sum to $1$.

**Worked example (unequal weights and unequal variances).** Take a 2-component GMM:
- Component 1: $\mu_1 = 2$, $\sigma_1^2 = 1$, $\pi_1 = 0.7$ (narrow and common).
- Component 2: $\mu_2 = 6$, $\sigma_2^2 = 4$, $\pi_2 = 0.3$ (wide and rarer).

Evaluate $p(x)$ and both responsibilities at $x = 4$, which sits **exactly halfway** between $\mu_1 = 2$ and $\mu_2 = 6$.

1. *Each raw Gaussian density:*
   - Component 1: $\frac{1}{\sqrt{2\pi(1)}} \exp\!\left(-\frac{(4 - 2)^2}{2(1)}\right) = \frac{e^{-2}}{\sqrt{2\pi}} \approx 0.398942 \times 0.135335 \approx 0.053991$.
   - Component 2: $\frac{1}{\sqrt{2\pi(4)}} \exp\!\left(-\frac{(4 - 6)^2}{2(4)}\right) = \frac{e^{-0.5}}{\sqrt{8\pi}} \approx 0.199471 \times 0.606531 \approx 0.120985$.
2. *Weighted terms:*
   - Component 1: $\pi_1 \mathcal{N}_1 = 0.7 \times 0.053991 \approx 0.037794$.
   - Component 2: $\pi_2 \mathcal{N}_2 = 0.3 \times 0.120985 \approx 0.036296$.
3. *Mixture density:*
   $$p(4) = 0.037794 + 0.036296 \approx 0.074089.$$
4. *Responsibilities:*
   $$r_1 = \frac{0.037794}{0.074089} \approx 0.5101, \qquad r_2 = \frac{0.036296}{0.074089} \approx 0.4899.$$

Look at what happened. Component 1 has more than double the weight ($0.7$ vs $0.3$), yet because component 2 is wider ($\sigma_2^2 = 4$ vs $1$), its tail reaches $x = 4$ much more strongly ($0.121$ vs $0.054$). Both weight and variance push the final split to nearly $51\% / 49\%$.

<figure><svg viewBox="0 0 700 286" role="img" aria-label="Two weighted Gaussian bell curves and their sum forming a two-peak mixture density, with a vertical probe at x equal to 4 showing nearly equal contributions from both components" xmlns="http://www.w3.org/2000/svg" font-family="inherit">
  <line x1="62" y1="238" x2="664" y2="238" stroke="#9691a5" stroke-width="1.5"/>
  <line x1="62" y1="28" x2="62" y2="238" stroke="#9691a5" stroke-width="1.5"/>
  <text x="54" y="242" fill="#bebaca" font-size="15" text-anchor="end">0</text>
  <line x1="56" y1="174.2" x2="62" y2="174.2" stroke="#9691a5" stroke-width="1.5"/>
  <text x="54" y="179.2" fill="#bebaca" font-size="15" text-anchor="end">0.1</text>
  <line x1="56" y1="110.5" x2="62" y2="110.5" stroke="#9691a5" stroke-width="1.5"/>
  <text x="54" y="115.5" fill="#bebaca" font-size="15" text-anchor="end">0.2</text>
  <line x1="56" y1="46.8" x2="62" y2="46.8" stroke="#9691a5" stroke-width="1.5"/>
  <text x="54" y="51.8" fill="#bebaca" font-size="15" text-anchor="end">0.3</text>
  <line x1="89.3" y1="238" x2="89.3" y2="244" stroke="#9691a5" stroke-width="1.5"/><text x="89.3" y="264" fill="#bebaca" font-size="15" text-anchor="middle">0</text><line x1="198.4" y1="238" x2="198.4" y2="244" stroke="#9691a5" stroke-width="1.5"/><text x="198.4" y="264" fill="#bebaca" font-size="15" text-anchor="middle">2</text><line x1="307.5" y1="238" x2="307.5" y2="244" stroke="#9691a5" stroke-width="1.5"/><text x="307.5" y="264" fill="#bebaca" font-size="15" text-anchor="middle">4</text><line x1="416.5" y1="238" x2="416.5" y2="244" stroke="#9691a5" stroke-width="1.5"/><text x="416.5" y="264" fill="#bebaca" font-size="15" text-anchor="middle">6</text><line x1="525.6" y1="238" x2="525.6" y2="244" stroke="#9691a5" stroke-width="1.5"/><text x="525.6" y="264" fill="#bebaca" font-size="15" text-anchor="middle">8</text><line x1="634.7" y1="238" x2="634.7" y2="244" stroke="#9691a5" stroke-width="1.5"/><text x="634.7" y="264" fill="#bebaca" font-size="15" text-anchor="middle">10</text>
  <text x="668" y="264" fill="#eeedf3" font-size="15" text-anchor="start">x</text>
  <polyline fill="none" stroke="#c4b2ff" stroke-width="2.2" stroke-dasharray="7,5" points="62.0,230.2 67.5,228.0 72.9,225.4 78.4,222.2 83.8,218.4 89.3,213.9 94.7,208.7 100.2,202.8 105.6,196.0 111.1,188.5 116.5,180.2 122.0,171.2 127.5,161.5 132.9,151.3 138.4,140.8 143.8,130.0 149.3,119.3 154.7,108.7 160.2,98.7 165.6,89.3 171.1,80.9 176.5,73.7 182.0,67.8 187.5,63.5 192.9,60.9 198.4,60.0 203.8,60.9 209.3,63.5 214.7,67.8 220.2,73.7 225.6,80.9 231.1,89.3 236.5,98.7 242.0,108.7 247.5,119.3 252.9,130.0 258.4,140.8 263.8,151.3 269.3,161.5 274.7,171.2 280.2,180.2 285.6,188.5 291.1,196.0 296.5,202.8 302.0,208.7 307.5,213.9 312.9,218.4 318.4,222.2 323.8,225.4 329.3,228.0 334.7,230.2 340.2,231.9 345.6,233.3 351.1,234.5 356.5,235.3 362.0,236.0 367.5,236.5 372.9,236.9 378.4,237.2 383.8,237.5 389.3,237.6 394.7,237.7 400.2,237.8 405.6,237.9 411.1,237.9 416.5,237.9 422.0,238.0 427.5,238.0 432.9,238.0 438.4,238.0 443.8,238.0 449.3,238.0 454.7,238.0 460.2,238.0 465.6,238.0 471.1,238.0 476.5,238.0 482.0,238.0 487.5,238.0 492.9,238.0 498.4,238.0 503.8,238.0 509.3,238.0 514.7,238.0 520.2,238.0 525.6,238.0 531.1,238.0 536.5,238.0 542.0,238.0 547.5,238.0 552.9,238.0 558.4,238.0 563.8,238.0 569.3,238.0 574.7,238.0 580.2,238.0 585.6,238.0 591.1,238.0 596.5,238.0 602.0,238.0 607.5,238.0 612.9,238.0 618.4,238.0 623.8,238.0 629.3,238.0 634.7,238.0 640.2,238.0 645.6,238.0 651.1,238.0 656.5,238.0 662.0,238.0"/>
  <polyline fill="none" stroke="#7fd6e0" stroke-width="2.2" stroke-dasharray="7,5" points="62.0,237.8 67.5,237.8 72.9,237.7 78.4,237.7 83.8,237.6 89.3,237.6 94.7,237.5 100.2,237.4 105.6,237.3 111.1,237.2 116.5,237.1 122.0,237.0 127.5,236.9 132.9,236.7 138.4,236.5 143.8,236.3 149.3,236.1 154.7,235.9 160.2,235.6 165.6,235.3 171.1,235.0 176.5,234.6 182.0,234.2 187.5,233.8 192.9,233.3 198.4,232.8 203.8,232.3 209.3,231.7 214.7,231.1 220.2,230.5 225.6,229.7 231.1,229.0 236.5,228.2 242.0,227.4 247.5,226.5 252.9,225.6 258.4,224.7 263.8,223.7 269.3,222.7 274.7,221.6 280.2,220.5 285.6,219.4 291.1,218.3 296.5,217.2 302.0,216.0 307.5,214.9 312.9,213.7 318.4,212.6 323.8,211.4 329.3,210.3 334.7,209.2 340.2,208.1 345.6,207.1 351.1,206.1 356.5,205.2 362.0,204.3 367.5,203.5 372.9,202.8 378.4,202.1 383.8,201.5 389.3,201.0 394.7,200.6 400.2,200.3 405.6,200.0 411.1,199.9 416.5,199.9 422.0,199.9 427.5,200.0 432.9,200.3 438.4,200.6 443.8,201.0 449.3,201.5 454.7,202.1 460.2,202.8 465.6,203.5 471.1,204.3 476.5,205.2 482.0,206.1 487.5,207.1 492.9,208.1 498.4,209.2 503.8,210.3 509.3,211.4 514.7,212.6 520.2,213.7 525.6,214.9 531.1,216.0 536.5,217.2 542.0,218.3 547.5,219.4 552.9,220.5 558.4,221.6 563.8,222.7 569.3,223.7 574.7,224.7 580.2,225.6 585.6,226.5 591.1,227.4 596.5,228.2 602.0,229.0 607.5,229.7 612.9,230.5 618.4,231.1 623.8,231.7 629.3,232.3 634.7,232.8 640.2,233.3 645.6,233.8 651.1,234.2 656.5,234.6 662.0,235.0"/>
  <polyline fill="none" stroke="#eeedf3" stroke-width="2.8" points="62.0,230.0 67.5,227.8 72.9,225.1 78.4,221.9 83.8,218.0 89.3,213.5 94.7,208.2 100.2,202.2 105.6,195.4 111.1,187.7 116.5,179.3 122.0,170.2 127.5,160.4 132.9,150.0 138.4,139.3 143.8,128.3 149.3,117.4 154.7,106.6 160.2,96.2 165.6,86.6 171.1,77.9 176.5,70.3 182.0,64.0 187.5,59.3 192.9,56.2 198.4,54.8 203.8,55.2 209.3,57.2 214.7,60.9 220.2,66.1 225.6,72.6 231.1,80.3 236.5,88.9 242.0,98.1 247.5,107.8 252.9,117.6 258.4,127.5 263.8,137.0 269.3,146.2 274.7,154.8 280.2,162.7 285.6,169.9 291.1,176.3 296.5,181.9 302.0,186.7 307.5,190.8 312.9,194.1 318.4,196.7 323.8,198.8 329.3,200.3 334.7,201.4 340.2,202.1 345.6,202.5 351.1,202.6 356.5,202.5 362.0,202.4 367.5,202.1 372.9,201.7 378.4,201.3 383.8,201.0 389.3,200.6 394.7,200.3 400.2,200.1 405.6,199.9 411.1,199.8 416.5,199.8 422.0,199.9 427.5,200.0 432.9,200.3 438.4,200.6 443.8,201.0 449.3,201.5 454.7,202.1 460.2,202.8 465.6,203.5 471.1,204.3 476.5,205.2 482.0,206.1 487.5,207.1 492.9,208.1 498.4,209.2 503.8,210.3 509.3,211.4 514.7,212.6 520.2,213.7 525.6,214.9 531.1,216.0 536.5,217.2 542.0,218.3 547.5,219.4 552.9,220.5 558.4,221.6 563.8,222.7 569.3,223.7 574.7,224.7 580.2,225.6 585.6,226.5 591.1,227.4 596.5,228.2 602.0,229.0 607.5,229.7 612.9,230.5 618.4,231.1 623.8,231.7 629.3,232.3 634.7,232.8 640.2,233.3 645.6,233.8 651.1,234.2 656.5,234.6 662.0,235.0"/>
  <line x1="307.5" y1="112" x2="307.5" y2="238" stroke="#9691a5" stroke-width="1.5" stroke-dasharray="4,4"/>
  <circle cx="307.5" cy="190.8" r="5.5" fill="#eeedf3"/>
  <circle cx="307.5" cy="213.9" r="6.5" fill="none" stroke="#c4b2ff" stroke-width="2.2"/>
  <circle cx="307.5" cy="214.9" r="3.8" fill="#7fd6e0"/>
  <text x="311.5" y="102" fill="#eeedf3" font-size="15" font-weight="600" text-anchor="start">p(4) = 0.074</text>
  <text x="325.5" y="160" fill="#bebaca" font-size="15" text-anchor="start">0.038 + 0.036</text>
  <line x1="323.5" y1="164" x2="312.5" y2="186.8" stroke="#9691a5" stroke-width="1.2"/>
  <rect x="405" y="24" width="265" height="92" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <line x1="420" y1="47" x2="452" y2="47" stroke="#eeedf3" stroke-width="2.8"/>
  <text x="462" y="52" fill="#eeedf3" font-size="15">Mixture p(x)</text>
  <line x1="420" y1="73" x2="452" y2="73" stroke="#c4b2ff" stroke-width="2.2" stroke-dasharray="7,5"/>
  <text x="462" y="78" fill="#c4b2ff" font-size="15">0.7 &middot; N(2, 1) narrow</text>
  <line x1="420" y1="99" x2="452" y2="99" stroke="#7fd6e0" stroke-width="2.2" stroke-dasharray="7,5"/>
  <text x="462" y="104" fill="#7fd6e0" font-size="15">0.3 &middot; N(6, 4) wide</text>
</svg><figcaption>At $x = 4$, the wider tail of component 2 nearly balances the larger weight of component 1, so both share $x$ almost equally.</figcaption></figure>

Enter the worked example numbers below (`x = 4`, weight `0.7`, mean 1 `2`, variance 1 `1`, mean 2 `6`, variance 2 `4`) and confirm the shares match $0.510$ and $0.490$. Then slowly raise variance 2 to `9` and watch the wider curve take over far from its peak.

{{widget:gmm}}

:::check A point sits halfway between $\mu_1 = 3$ and $\mu_2 = 7$. Both components have variance 2, while $\pi_1 = 0.25$ and $\pi_2 = 0.75$. What is the responsibility of component 1?
It is 0.25. Because the point is equally far from both means and both variances match, $\mathcal{N}(5; 3, 2)$ and $\mathcal{N}(5; 7, 2)$ are equal and cancel out of Bayes' rule, leaving $\pi_1 / (\pi_1 + \pi_2) = 0.25 / 1 = 0.25$.
:::

{{pyq:S22_7}}

{{pyq:M25Q1_8}}

## Likelihood and log-likelihood of a dataset

**The problem.** Now suppose you have an entire dataset of $N$ frames, $X = \{x_1, x_2, \dots, x_N\}$, and two candidate GMMs. You need one number that says how well a whole GMM explains all $N$ frames at once.

**The idea.** If the points are independent draws, their joint score is the product of the individual scores. Because multiplying hundreds of small numbers like $0.05$ shrinks rapidly toward zero (computer **underflow**), you take the logarithm to turn that product into a manageable sum.

**The mechanism.** Assuming the $N$ points are **independent and identically distributed (i.i.d.)**, the **likelihood** of a $k$-component GMM is:

$$L = \prod_{j=1}^{N} p(x_j) = \prod_{j=1}^{N} \sum_{i=1}^{k} \pi_i\,\mathcal{N}(x_j; \mu_i, \sigma_i^2).$$

Taking the logarithm (natural log, as in the rest of this site) gives the **log-likelihood**. Because $\log(ab) = \log a + \log b$, two equivalent ways of writing it are identical:

$$\log L = \log\!\left(\prod_{j=1}^{N} \sum_{i=1}^{k} \pi_i\,\mathcal{N}(x_j; \mu_i, \sigma_i^2)\right) = \sum_{j=1}^{N} \log\!\left(\sum_{i=1}^{k} \pi_i\,\mathcal{N}(x_j; \mu_i, \sigma_i^2)\right).$$

Stop and notice the boundary that log cannot cross:
- The log splits the **outer product** over data points $j$ into a sum over $j$.
- The log **cannot** move inside the **inner sum** over components $i$, because $\log(a + b) \ne \log a + \log b$.

**Worked example.** Score two points $X = \{3, 4\}$ under the GMM from the previous section ($\mu_1 = 2, \sigma_1^2 = 1, \pi_1 = 0.7$ and $\mu_2 = 6, \sigma_2^2 = 4, \pi_2 = 0.3$).

- At $x_1 = 3$:
  $$\mathcal{N}(3; 2, 1) = \frac{e^{-0.5}}{\sqrt{2\pi}} \approx 0.241971, \qquad \mathcal{N}(3; 6, 4) = \frac{e^{-9/8}}{\sqrt{8\pi}} \approx 0.064759.$$
  $$p(3) = 0.7(0.241971) + 0.3(0.064759) = 0.169380 + 0.019428 = 0.188807.$$
- At $x_2 = 4$: we already computed $p(4) = 0.074089$.

Now compute $\log L$ both ways:
- *Log of product:* $L = 0.188807 \times 0.074089 \approx 0.013989$, so $\ln(0.013989) \approx -4.2695$.
- *Sum of logs:* $\ln(0.188807) + \ln(0.074089) \approx -1.6670 + (-2.6025) = -4.2695$.

Both match. If you wrongly pushed $\ln$ inside the inner sum, you would get $\ln(0.169380) + \ln(0.019428) + \ln(0.037794) + \ln(0.036296) \approx -12.3083$, completely wrong.

:::check Model A gives a log-likelihood of $-12.4$ on your speech frames and Model B gives $-8.1$. Which model fits better, and why are both numbers negative?
Model B fits better because $-8.1 > -12.4$ (the higher, less negative log-likelihood means a larger likelihood $L$). Both are negative whenever the individual densities $p(x)$ are below 1, since $\ln(p) < 0$ for $0 < p < 1$.
:::

{{pyq:S22_1}}

## Training a GMM with EM

**The problem.** Because $\log L$ has a logarithm wrapped around a sum, taking its derivative and setting it to zero gives no simple closed-form formula for $\mu_k$, $\sigma_k^2$, and $\pi_k$. You face a chicken-and-egg loop: to estimate each bell curve you need to know which points belong to it, yet to assign points you need to know the bell curves.

**The idea.** **Expectation-Maximisation (EM)** solves this like soft k-means. Instead of giving each point a $0$-or-$1$ label, it gives every point fractional **responsibilities** (the **E-step**), then refits each bell curve as a weighted average using those responsibilities (the **M-step**).

**The mechanism.** Start with initial guesses for $(\pi_k, \mu_k, \sigma_k^2)$ for every component $k = 1, \dots, K$, then repeat:

1. **E-step (Expectation).** Using the current parameters, compute the responsibility $r_{ik}$ that component $k$ takes for each point $x_i$:
   $$r_{ik} = \frac{\pi_k\,\mathcal{N}(x_i; \mu_k, \sigma_k^2)}{\sum_{m=1}^{K} \pi_m\,\mathcal{N}(x_i; \mu_m, \sigma_m^2)}.$$
2. **Effective count.** Add up the responsibilities belonging to component $k$:
   $$N_k = \sum_{i=1}^{N} r_{ik}.$$
   Because each point's responsibilities sum to $1$, the counts always add up to the dataset size: $\sum_{k=1}^{K} N_k = N$.
3. **M-step (Maximisation).** Re-estimate each component's parameters using $r_{ik}$ as weights:
   $$\mu_k^{\text{new}} = \frac{1}{N_k} \sum_{i=1}^{N} r_{ik}\,x_i, \qquad (\sigma_k^2)^{\text{new}} = \frac{1}{N_k} \sum_{i=1}^{N} r_{ik}\,(x_i - \mu_k^{\text{new}})^2, \qquad \pi_k^{\text{new}} = \frac{N_k}{N}.$$

Each EM iteration is guaranteed **never to decrease** the log-likelihood $\log L$ (it climbs uphill until it levels off at a local optimum). Watch out for one theoretical trap: if a free-variance Gaussian shrinks onto a single data point ($\sigma_k^2 \to 0$), its peak height shoots to $\infty$ (a **singularity**), so real implementations add a small variance floor.

**Worked example (one full EM step by hand).** Fit a 2-component GMM to $X = \{1, 2, 7, 8\}$ starting from $\mu_1 = 2, \mu_2 = 6$, equal variances $\sigma_1^2 = \sigma_2^2 = 4$, and equal weights $\pi_1 = \pi_2 = 0.5$. The common front factor is $\frac{1}{\sqrt{8\pi}} \approx 0.199471$.

*Initial log-likelihood* (from the $p(x_i)$ column below):
$$\ln(0.092398) + \ln(0.113233) + \ln(0.092398) + \ln(0.061601) \approx -9.7287.$$

*E-step:* compute $0.5\,\mathcal{N}(x_i; 2, 4)$ and $0.5\,\mathcal{N}(x_i; 6, 4)$, then divide by their sum $p(x_i)$. (Notice the factor $0.5 / \sqrt{8\pi}$ cancels in $r_{i1}$, though we keep $p(x_i)$ to check $\log L$.)

| Point $x_i$ | $0.5\,\mathcal{N}_1$ | $0.5\,\mathcal{N}_2$ | $p(x_i)$ | $r_{i1}$ | $r_{i2}$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| $1$ | $0.088016$ | $0.004382$ | $0.092398$ | $0.9526$ | $0.0474$ |
| $2$ | $0.099736$ | $0.013498$ | $0.113233$ | $0.8808$ | $0.1192$ |
| $7$ | $0.004382$ | $0.088016$ | $0.092398$ | $0.0474$ | $0.9526$ |
| $8$ | $0.001108$ | $0.060493$ | $0.061601$ | $0.0180$ | $0.9820$ |

*M-step (full precision kept behind the scenes):*
- Effective counts:
  $$N_1 = 0.9526 + 0.8808 + 0.0474 + 0.0180 = 1.8988, \qquad N_2 = 4 - 1.8988 = 2.1012.$$
- New weights:
  $$\pi_1^{\text{new}} = \frac{1.8988}{4} \approx 0.4747, \qquad \pi_2^{\text{new}} = \frac{2.1012}{4} \approx 0.5253.$$
- New means:
  $$\mu_1^{\text{new}} = \frac{0.9526(1) + 0.8808(2) + 0.0474(7) + 0.0180(8)}{1.8988} = \frac{3.1900}{1.8988} \approx 1.6800,$$
  $$\mu_2^{\text{new}} = \frac{0.0474(1) + 0.1192(2) + 0.9526(7) + 0.9820(8)}{2.1012} = \frac{14.8100}{2.1012} \approx 7.0483.$$
- New variances (using the *new* means):
  $$(\sigma_1^2)^{\text{new}} = \frac{0.9526(1-1.68)^2 + 0.8808(2-1.68)^2 + 0.0474(7-1.68)^2 + 0.0180(8-1.68)^2}{1.8988} \approx 1.3647,$$
  $$(\sigma_2^2)^{\text{new}} \approx 2.6958.$$

Notice how the two components pull cleanly toward $\{1, 2\}$ and $\{7, 8\}$ while shrinking their variances from $4$. Re-evaluating the log-likelihood confirms it rose from $-9.7287$ to $-8.1232$. Running two more steps in Python settles right onto the exact cluster centres $1.5$ and $7.5$:

```python
import math
def gauss(x, mu, var):
    return (1 / math.sqrt(2 * math.pi * var)) * math.exp(-((x - mu) ** 2) / (2 * var))
data, mu, var, w = [1.0, 2.0, 7.0, 8.0], [2.0, 6.0], [4.0, 4.0], [0.5, 0.5]
for it in range(3):
    rows = [[w[k] * gauss(x, mu[k], var[k]) for k in (0, 1)] for x in data]
    resp = [[r[k] / sum(r) for k in (0, 1)] for r in rows]
    for k in (0, 1):
        nk = sum(r[k] for r in resp)
        mu[k] = sum(r[k] * x for r, x in zip(resp, data)) / nk
        var[k] = sum(r[k] * (x - mu[k]) ** 2 for r, x in zip(resp, data)) / nk
        w[k] = nk / len(data)
    ll = sum(math.log(sum(w[k] * gauss(x, mu[k], var[k]) for k in (0, 1))) for x in data)
    print(f"Step {it+1}: mu={[round(v,3) for v in mu]}, var={[round(v,3) for v in var]}, ll={ll:.3f}")
```

Output:

```text
Step 1: mu=[1.68, 7.048], var=[1.365, 2.696], ll=-8.123
Step 2: mu=[1.499, 7.477], var=[0.251, 0.379], ll=-5.753
Step 3: mu=[1.5, 7.5], var=[0.25, 0.25], ll=-5.676
```

**Reading an EM step on a plot.** Exam questions sometimes show a scatter plot with two starting means $\mu_0$ and $\mu_1$ and ask where they move without giving numbers. Follow three quick checks (and state your assumptions if $\pi_0$ or $\sigma$ are missing):
1. With equal starting weights ($\pi_0 = 0.5$) and equal moderate spreads, points closer to $\mu_0$ give most of their responsibility to component $0$; points closer to $\mu_1$ go to component $1$.
2. Each mean moves toward the weighted centre of the points that strongly favour it.
3. $\pi_0^{\text{new}} = \frac{1}{N}\sum_i r_{i0}$ is the average responsibility for component $0$, so it increases if more than half the points lie closer to $\mu_0$ and decreases if fewer than half do.

:::check In a 6-point dataset, 5 points sit near $\mu_0$ and 1 point sits far away near $\mu_1$. Starting at $\pi_0 = 0.5$ with equal moderate variances, will $\pi_0$ increase or decrease on the next M-step, and roughly toward what value?
It will increase, moving from 0.5 toward roughly $5/6 \approx 0.833$. Five of the six points give most of their responsibility to component 0, so the average responsibility $\pi_0^{\text{new}} = (1/6) \sum r_{i0}$ rises well above 0.5.
:::

{{pyq:S22Q1_5}}

## Hard versus soft clustering: k-means against GMM

**The problem.** On paper, a diagram often shows two clean blobs of dots and asks whether k-means and a GMM trained with EM will find the *exact same* cluster centres. Calling them "the same whenever blobs are separated" loses marks.

**The idea.** K-means only measures distance to a pin and draws a sharp fence halfway between pins (**hard assignment**). A GMM fits full weighted bell curves (**soft assignment**), so every point belongs slightly to every cluster and each cluster learns both its share ($\pi_k$) and its spread ($\sigma_k^2$ or $\Sigma_k$).

<figure><svg viewBox="0 0 700 272" role="img" aria-label="Side-by-side comparison of k-means and a GMM on an asymmetric dataset with four spread-out points on the left and two tight points on the right, showing k-means using a straight midpoint cut and GMM fitting unequal soft ellipses" xmlns="http://www.w3.org/2000/svg" font-family="inherit">
  <rect x="20" y="18" width="310" height="232" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="175" y="45" fill="#eeedf3" font-size="16" font-weight="600" text-anchor="middle">K-means (hard boundary)</text>
  <line x1="184" y1="64" x2="184" y2="196" stroke="#9691a5" stroke-width="1.8" stroke-dasharray="6,5"/>
  <circle cx="72" cy="96" r="6.5" fill="#c4b2ff"/>
  <circle cx="132" cy="92" r="6.5" fill="#c4b2ff"/>
  <circle cx="78" cy="166" r="6.5" fill="#c4b2ff"/>
  <circle cx="126" cy="164" r="6.5" fill="#c4b2ff"/>
  <circle cx="254" cy="117" r="6" fill="#7fd6e0"/>
  <circle cx="278" cy="143" r="6" fill="#7fd6e0"/>
  <path d="M96,124 L108,136 M108,124 L96,136" stroke="#eeedf3" stroke-width="2.8"/>
  <path d="M261,125 L271,135 M271,125 L261,135" stroke="#eeedf3" stroke-width="2.5"/>
  <text x="102" y="211" fill="#c4b2ff" font-size="15" text-anchor="middle">4 wide points</text>
  <text x="264" y="211" fill="#7fd6e0" font-size="15" text-anchor="middle">2 tight</text>
  <text x="175" y="236" fill="#bebaca" font-size="15" text-anchor="middle">Exact midpoint cut</text>
  <rect x="370" y="18" width="310" height="232" rx="8" fill="#24222e" stroke="#4b475c" stroke-width="1.5"/>
  <text x="525" y="45" fill="#eeedf3" font-size="16" font-weight="600" text-anchor="middle">GMM with EM (soft ellipses)</text>
  <ellipse cx="452" cy="130" rx="68" ry="60" fill="#c4b2ff" fill-opacity="0.08" stroke="#c4b2ff" stroke-width="1.5" stroke-dasharray="5,4"/>
  <ellipse cx="452" cy="130" rx="44" ry="40" fill="#c4b2ff" fill-opacity="0.12" stroke="#c4b2ff" stroke-width="1.5"/>
  <ellipse cx="616" cy="130" rx="30" ry="30" fill="#7fd6e0" fill-opacity="0.10" stroke="#7fd6e0" stroke-width="1.5" stroke-dasharray="5,4"/>
  <ellipse cx="616" cy="130" rx="19" ry="19" fill="#7fd6e0" fill-opacity="0.14" stroke="#7fd6e0" stroke-width="1.5"/>
  <path d="M 556 64 Q 576 130 556 196" fill="none" stroke="#9691a5" stroke-width="1.8" stroke-dasharray="6,5"/>
  <circle cx="422" cy="96" r="6.5" fill="#c4b2ff"/>
  <circle cx="482" cy="92" r="6.5" fill="#c4b2ff"/>
  <circle cx="428" cy="166" r="6.5" fill="#c4b2ff"/>
  <circle cx="476" cy="164" r="6.5" fill="#c4b2ff"/>
  <circle cx="604" cy="117" r="6" fill="#7fd6e0"/>
  <circle cx="628" cy="143" r="6" fill="#7fd6e0"/>
  <path d="M446,124 L458,136 M458,124 L446,136" stroke="#eeedf3" stroke-width="2.8"/>
  <path d="M611,125 L621,135 M621,125 L611,135" stroke="#eeedf3" stroke-width="2.5"/>
  <text x="452" y="211" fill="#c4b2ff" font-size="15" text-anchor="middle">&pi;&#8321; &approx; 2/3</text>
  <text x="616" y="211" fill="#7fd6e0" font-size="15" text-anchor="middle">&pi;&#8322; &approx; 1/3</text>
  <text x="525" y="236" fill="#bebaca" font-size="15" text-anchor="middle">Weights + spreads shift cut</text>
</svg><figcaption>K-means ignores cluster size and spread, cutting straight halfway. A GMM adapts its weights and ellipses, shifting the boundary toward the smaller tight group.</figcaption></figure>

| Feature | K-means | GMM trained with EM |
| :--- | :--- | :--- |
| Assignment | **Hard**: $0$ or $1$ to the nearest centroid | **Soft**: responsibility $r_{ik} \in (0, 1)$ |
| Parameters learned | Only centroid $c_k$ | Mean $\mu_k$, variance $\sigma_k^2$ (or $\Sigma_k$), weight $\pi_k$ |
| Cluster shape | Equal-sized spheres (Voronoi cells) | Different sizes, radii, or tilted ellipses |
| Prior cluster size | Ignored | Captured directly by $\pi_k$ |
| Objective | Minimise inertia $J$ | Maximise log-likelihood $\log L$ |
| Convergence | Local minimum, depends on seed | Local maximum, depends on seed |

Notice the bridge between the two: **k-means is a special limiting case of GMM-EM.** If every component keeps equal weights ($\pi_k = 1/K$) and the same spherical variance ($\Sigma_k = \sigma^2 I$), and you shrink $\sigma \to 0$, the Gaussian tails collapse so the nearest centroid receives responsibility $1$ and all others receive $0$. Away from that limit, Gaussian tails are never strictly zero, so points in one group always pull the other group's mean slightly. On well-separated blobs, the two sets of centres end up **close, not strictly identical**.

:::extra Where GMMs live in speech systems
In classic speech recognition, every state inside a [Hidden Markov models](learn-hmm.html) holds a multi-dimensional GMM that scores how likely that state is to emit the current MFCC frame. Because computing full $13 \times 13$ covariance matrices is expensive and needs lots of data, speech systems usually use **diagonal covariance** (assuming MFCC dimensions are uncorrelated, which the DCT step in [Spectrograms and MFCCs](learn-features.html) roughly encourages). GMMs also powered classic **GMM-UBM** speaker verification, which returns in [Who is speaking?](learn-speaker.html).
:::

:::check A dataset has 10 spread-out points on the left and 2 tight points on the right, far apart. Will k-means and GMM-EM produce strictly identical cluster centres? Give two reasons.
No (they will be very close, not strictly equal). First, Gaussian tails never hit zero, so every point contributes a small non-zero responsibility to the other component's mean. Second, GMM learns unequal weights (roughly 10/12 vs 2/12) and unequal variances, whereas k-means ignores both size and spread.
:::

{{pyq:S22Q1_4}}

## What gets asked

This table covers six end terms and seven quizzes. In the two recent end terms (May 2025 and January 2026), this topic accounted for 0 of 50 marks; in the four older end terms (2022 and 2023), 6 of 160 marks; and in the seven quizzes, 32 marks. Because that is a small sample of papers, treat the counts as history rather than a forecast.

| Question pattern | Where it appeared | Marks |
| :--- | :--- | :---: |
| GMM density and posterior by hand | January 2026 Quiz 1; May 2025 Quiz 1 | 5; 5 |
| One iteration of LBG splitting | May 2025 Quiz 1 | 5 |
| One round of k-means by hand | May 2025 Quiz 1 | 3 |
| Bayes' rule formula | September 2023 end term (afternoon); January 2023 end term (afternoon); September 2022 end term | 2; 1; 1 |
| GMM log-likelihood formula | January 2023 end term (afternoon); September 2022 end term | 1; 1 |
| Univariate Gaussian facts (parameters, area 1, symmetry) | September 2022 Quiz 1 (three questions) | 1 each |
| Comparing k-means and GMM centres | September 2022 Quiz 1 | 3 |
| Direction of means and weight in an EM step | September 2022 Quiz 1 | 3 |
| Comparing k-means and LBG for vector quantisation | September 2022 Quiz 1 | 3 |
| K-means facts (fixed $K$, local vs global minimum) | September 2022 Quiz 1 (two questions) | 1 each |

## How to write the answer

**Skeleton 1: GMM density** $p(x)$ **and component posterior by hand (5 marks)**
1. List the given values clearly: $x$, and for each component $k$, write $\mu_k$, $\sigma_k^2$ (careful not to confuse variance $\sigma^2$ with standard deviation $\sigma$), and weight $w_k$ (or $\pi_k$). Check that $\sum w_k = 1$.
2. Evaluate each raw Gaussian separately using $\mathcal{N}(x; \mu_k, \sigma_k^2) = \frac{1}{\sqrt{2\pi\sigma_k^2}}\exp\!\left(-\frac{(x-\mu_k)^2}{2\sigma_k^2}\right)$, showing the fraction inside the exponent before plugging in numbers.
3. Multiply each density by its own weight: $w_k \mathcal{N}(x; \mu_k, \sigma_k^2)$.
4. Sum the weighted terms to report part (a): $p(x) = \sum_k w_k \mathcal{N}(x; \mu_k, \sigma_k^2)$.
5. Compute part (b) with Bayes' rule: $P(z = k \mid x) = \frac{w_k \mathcal{N}(x; \mu_k, \sigma_k^2)}{p(x)}$. Sanity-check that the value lies in $[0, 1]$ and that all posteriors add to $1$.

**Skeleton 2: One iteration of LBG or k-means by hand (3 to 5 marks)**
1. For LBG, compute the global mean $\mu = \frac{1}{N}\sum x_i$, then apply the split formula $c_1 = \mu(1 + \epsilon)$ and $c_2 = \mu(1 - \epsilon)$. Keep labels straight: $c_1$ is the larger copy. For k-means, write down the given initial centroids instead.
2. Build an assignment table with one row per data point, a distance column for each centroid ($|x - c_k|$ in 1-D, squared distance in 2-D), and the winning cluster column.
3. List the resulting sets $C_1, C_2, \dots$ explicitly.
4. Update each centroid as the arithmetic mean of its assigned points (show both the exact fraction and the decimal).
5. State the final clusters and updated centroids clearly in one closing line; if asked, check convergence or report the new distortion $D$ (or inertia $J$).

## Do not lose marks here

- **Forgetting weights in Bayes' rule.** Wrong: $P(z = 1 \mid x) = \frac{\mathcal{N}_1}{\mathcal{N}_1 + \mathcal{N}_2}$. Right: multiply by $w_k$ (or $\pi_k$) in both numerator and denominator: $\frac{w_1 \mathcal{N}_1}{\sum_m w_m \mathcal{N}_m}$.
- **Confusing variance and standard deviation.** Wrong: plugging $\sigma$ into $\frac{1}{\sqrt{2\pi\sigma^2}}$ as if it were $\sigma^2$, or squaring $\sigma^2$ a second time. Right: if the question gives $\sigma^2 = 4$, then $2\sigma^2 = 8$ and $\sqrt{2\pi\sigma^2} = \sqrt{8\pi}$.
- **Flipping Bayes' rule denominator.** Wrong: $P(A \mid B) = \frac{P(A \cap B)}{P(A)}$. Right: always divide by the event *after* the bar, $P(B)$.
- **Pushing log inside the GMM sum.** Wrong: $\log(\sum_i \pi_i \mathcal{N}_i) = \sum_i \log(\pi_i \mathcal{N}_i)$. Right: log only splits the outer product over data points $j$ into $\sum_j \log(\sum_i \pi_i \mathcal{N}_i)$.
- **Saying k-means finds the global minimum.** Wrong: "K-means always reaches the global optimum." Right: it always converges to a *local* minimum (which depends on initialisation); $K$ also stays fixed during training.
- **Confusing the LBG split labels.** Wrong: assigning $\{1, 2, 3\}$ to $c_1 = \mu(1 + \epsilon)$ because it is "cluster 1". Right: $c_1 = \mu(1 + \epsilon)$ is the *larger* centroid, so it captures the larger values.
- **Saying a Gaussian is symmetric about 0.** Wrong: symmetry axis is $0$ (confusing it with $\mathcal{N}(0, 1)$). Right: every Gaussian is symmetric about its mean $\mu$.
- **Unstated assumptions in qualitative EM questions.** Wrong: saying "$\mu_0$ moves left and $\pi_0$ goes up" without mentioning starting weights or spreads. Right: state that you assume $\pi_0 = 0.5$ and equal, moderate variances when the prompt omits them.
- **Claiming k-means and GMM give identical centres on clean blobs.** Wrong: "Clearly separated clusters give the exact same means." Right: non-zero Gaussian tails, unequal weights $\pi_k$, and unequal variances make them close, not strictly equal.

## Quick recap

- K-means minimises inertia $J$ by repeating nearest-centroid assignment and mean update; $K$ stays fixed, and it always converges, but only to a local minimum.
- Vector quantisation compresses feature vectors to codebook indices taking $\log_2 K$ bits per frame.
- Binary-splitting LBG starts at the global mean, splits every centroid into $c_i(1 \pm \epsilon)$, refines with k-means, and doubles $1 \to 2 \to 4 \to \dots \to K$ deterministically.
- A univariate Gaussian $\mathcal{N}(x; \mu, \sigma^2)$ is completely defined by its mean $\mu$ and variance $\sigma^2$, is symmetric about $\mu$, integrates to area $1$, and can have peak density above $1$.
- A GMM is a weighted sum $p(x) = \sum_k \pi_k \mathcal{N}(x; \mu_k, \sigma_k^2)$ with $\pi_k \ge 0$ and $\sum_k \pi_k = 1$.
- Responsibility $r_{ik} = \frac{\pi_k \mathcal{N}(x_i; \mu_k, \sigma_k^2)}{p(x_i)}$ applies Bayes' rule to split ownership of $x_i$ softly across components.
- Dataset log-likelihood is $\log\bigl(\prod_j \sum_i \pi_i \mathcal{N}\bigr) = \sum_j \log\bigl(\sum_i \pi_i \mathcal{N}\bigr)$; never push the log inside the inner sum.
- EM alternates the E-step (compute responsibilities) and M-step (weighted mean, weighted variance, average responsibility for $\pi_k$); $\log L$ never decreases.
- K-means is the zero-variance, equal-weight, spherical limit of GMM-EM; in general, GMM accounts for cluster size, spread, and soft tails.

## Key terms

- **Centroid**: The arithmetic mean of all points currently assigned to a cluster in k-means or LBG.
- **Inertia**: The within-cluster sum of squared distances from every point to its assigned centroid, minimised by k-means.
- **Local minimum**: A stable solution whose error is lower than nearby single-step changes, though worse than the overall best solution.
- **Global minimum**: The lowest possible objective value over every possible partition of the data.
- **Vector quantisation (VQ)**: Compressing continuous vectors by replacing each one with the nearest representative vector from a finite table.
- **Codebook**: The finite list of representative vectors (codevectors) learned by vector quantisation.
- **LBG algorithm**: The Linde-Buzo-Gray method that grows a codebook deterministically by starting at the global mean, splitting by a small factor, and refining with k-means.
- **Gaussian distribution**: A symmetric bell-shaped continuous probability density completely defined by its mean and variance, with total area equal to 1.
- **Probability density function (PDF)**: A function whose area over an interval gives probability; its height at a single point can exceed 1.
- **Covariance matrix**: The multivariate extension of variance that records each feature's spread and how pairs of features vary together.
- **Gaussian Mixture Model (GMM)**: A weighted sum of Gaussian bell curves whose non-negative weights add up to 1.
- **Mixture weight**: The prior probability $\pi_k$ (or $w_k$) assigned to component $k$ in a GMM.
- **Responsibility**: The posterior probability from Bayes' rule that a given GMM component generated a given data point.
- **Likelihood**: The joint probability density of an entire dataset under a model, formed by multiplying point densities under the i.i.d. assumption.
- **Log-likelihood**: The natural logarithm of the likelihood, turning the outer product over data points into a numerically safe sum.
- **Expectation-Maximisation (EM)**: An iterative loop that alternates computing soft responsibilities (E-step) and updating GMM parameters from weighted averages (M-step) to raise log-likelihood.
