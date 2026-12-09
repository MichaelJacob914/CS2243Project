# The reachable set, not just its width

**Conventions.** One edit per draw, unit normal seed z, deterministic unclipped DDIM, perfect score, bounded closed command box. Native replacement substitutes a chosen noise coordinate; it does not add a kick to the incumbent noise. The training schedule has 100 cosine levels, sampled at indices 95,90,…,0 (k=0,…,19), then a final hop to clean. Let aᵢ be the cumulative signal coefficient and a₂₀=1. All probabilities below average over seeds unless stated otherwise.

### 1. Gaussian suffix and prefix

For clean X ∼ N(0,1), the forward marginal is always N(0,1), score −x, posterior clean mean √a x and noise estimate √(1−a)x. A deterministic hop from aᵢ to aᵢ₊₁ multiplies x by

dᵢ = √(aᵢ aᵢ₊₁) + √((1−aᵢ)(1−aᵢ₊₁)).

Write Pₖ=∏ᵢ<ₖ dᵢ and Sₖ=∏ᵢ≥ₖ dᵢ. The unedited output is S₀z. For k>0 the retained input is √aₖ times the **previous step’s** posterior clean mean, not the current unedited input. After replacing the noise and decoding the suffix:

X′ = Mₖ z + Bₖ w,   Mₖ = Sₖ √(aₖ aₖ₋₁) Pₖ₋₁,   Bₖ = Sₖ √(1−aₖ).

At k=0 the implementation directly replaces z: M₀=0, B₀=S₀. Thus for |w|≤W the closed interval is [Mₖz−h, Mₖz+h], h=BₖW. The dot in the interval drawings is the edited box center, **not** necessarily the unedited output.

### 2. Changing a threshold decision

For the binary decision X>0, the unsteered sign is sign(z). Almost surely an opposite sign is reachable iff Mₖ|z|<h. Requiring the flipped output to clear distance t≥0 from zero strengthens this to Mₖ|z|<h−t. For Mₖ>0 the probability is max(0,2Φ((h−t)/Mₖ)−1); at k=0 it is the indicator h>t. This is an existence probability, not the chance a random command succeeds. The same conditional rate applies if one restricts to negative base seeds and requests a positive output above t, by symmetry. For a general fixed threshold T, compare S₀z>T with both interval endpoints: below-threshold seeds need upper>T; above-threshold seeds need lower≤T. Merely straddling T is not necessary when the native box excludes the base.

### 3. Hitting a band

A target [L,U] intersects the box iff L−h ≤ Mₖz ≤ U+h. For positive Mₖ integrate the standard normal between those divided bounds; at zero center use the deterministic intersection test. For landing position E/4 with tolerance δ use L=4(g−δ), U=4(g+δ). At a positive target initially outside the command box, setting Mₖ=0 while keeping h unchanged loses the benefit whenever h<L. For a common physical landing displacement H around the unedited position y=S₀z/4, the *pure* output-space actuator reaches [y−H,y+H] at every k by definition. The stricter native-plus-cap comparison intersects that interval with the native landing interval before testing the target band.

**Exact-flow control.** The Gaussian probability-flow transport is identity between standardized Gaussian marginals. Each finite DDIM multiplier is the cosine of the difference in noise angles (write √a=cos θ); its product tends to one as the *whole* grid including the clean hop is refined. At fixed interior noise level a the retained center tends to az, radius √(1−a)W; direct initial replacement has center zero and radius W. We compare at the same a as finite k6, not step number 6 on progressively finer grids. This is a clean-flow reference, not a finite sampler with its last hop held fixed.

### 4. From coefficients to joint success

The target law is an equal mixture R∼½N(−√.75,.25)+½N(+√.75,.25), independent E∼N(0,1) (second argument variance). At signal level a, R has component means ±√(.75a), within-component variance v=1−.75a and score (√(.75a)tanh(√(.75a)x/v)−x)/v. Use this score’s posterior clean mean in each deterministic DDIM hop. The two suffixes are separate and monotone for the nominal unclipped model; the output image of an axis-aligned command box is the Cartesian product of its two endpoint intervals. Exact mixture density contours illustrate the *target law*, not a claim that finite DDIM samples that law exactly.

The path constructor fixes x=2s−1 at s=i/8. Over the obstacle slab |x|≤.25 the landing basis is zero and the minimum signed route height on the correct side is .8(.75)DR. Strict clearance gives DR>7/12. At x=1 the route basis vanishes, leaving E/4. Thus the original joint reward is exactly the indicator of DR>7/12 and |E/4−g|≤δ. A sign-only classification would **not** be equivalent. For the altered half-width d=.375 the minimum tent amplitude becomes .8(1−d); the altered half-height b=.4 changes the threshold to b/[.8(1−d)]. The landing basis still vanishes on that slab. This reduction preserves rewards, reachable sets and scores of the original actors; it does not imply that retraining a new controller on a different observation would reproduce them.
