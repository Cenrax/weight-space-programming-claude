DIAGNOSIS: The net acts as a hover-holder. Main-engine logits respond to vy but barely to height y, so it holds vy≈0 and creeps down at ~-0.02. Weak x-feedback lets it drift to x≈0.3–0.57, off the pad. It never lands and times out at y≈0.66.

**Why it fails**

- **Height is not used to command a descent.** The input weights from y (W1 row 1) are small (mostly |w| < 0.2). The weights from vy (W1 row 3, many around ±0.4–0.7) dominate. The output side then fires main (logit 2) whenever the lander starts to sink and does nothing or uses the side engines otherwise.
  - The result is a velocity-hold loop around vy ≈ 0. Main is used 58% of steps, which is roughly the duty cycle that cancels gravity with the 20%-weaker engine.
  - In the trace, vy stays in about [-0.06, +0.03] from step 50 to step 999. The lander loses only 0.47 in y over 950 steps.
- **Position feedback is weak.** The weights from x (W1 row 0) are also small. The x-correction is overwhelmed by the vx/angle terms.
  - The initial vx = +0.58 carries the lander to x ≈ 0.57.
  - It then drifts back only to x ≈ 0.30, still outside the pad (|x| ≤ 0.2).
- **Outcome:** no leg contact, the episode is truncated at 1000 steps, and the return is -43.6.

**The fix: replace the policy with a hand-built PD controller, modelled on gymnasium's heuristic lander**

Layer 1 has six active units; all others are zeroed (W1 columns 0, b1 0):
- u0 = tanh(2.5x + 2.5vx). This gives a clipped angle target, at = 0.4·u0, i.e. the target angle is ≈ x + vx limited to ±0.4.
- u1 = tanh(1 + 2x) and u2 = tanh(1 − 2x). Together they give an even function g = 2tanh(1) − u1 − u2, which grows roughly with |x|.
  - The hover target is ht = 0.8·g, so the lander stays up while it is far from the pad.
- u3 ≈ 0.1·(−0.5·angle − angvel), a small-gain linear unit.
- u4 ≈ 0.1·(−0.25y − 0.5vy), a small-gain linear unit.
- u5 = tanh(5·(legL + legR)), a leg-contact detector.

Layer 2 has three active units; b2 is 0, so all other units output 0:
- **h0 = tanh(A)**, where A = 0.5(at − angle) − angvel.
- **h1 = tanh(Hh)**, where Hh = 0.25·ht − 0.25y − 0.5vy + 0.02.
  - Hh > 0.05 exactly when vy < −0.5(y − ht) − 0.06.
  - The descent target is therefore an exponential glide, vy ≈ −0.5y. At height 1.4 this needs only about 3 m/s² of braking, within the weakened engine's about 4.4 m/s² net.
  - Touchdown happens at about −0.06 (≈0.45 m/s).
- **h2 = tanh(3·u5)**, the legs flag.

Output logits:
- L0 = tanh(0.05) + 2·h2. A threshold, plus a large bonus once a leg touches so the lander cuts all engines and goes to sleep.
- L1 = h0, L2 = h1, L3 = −h0.

Because every compared quantity passes through the same monotone tanh, the argmax exactly reproduces the heuristic's rule: main if Hh exceeds both |A| and 0.05; otherwise right if A < −0.05, left if A > 0.05, else nothing.

The horizontal loop (target angle ≈ x + vx) is roughly critically damped, with about a 1 s time constant. The hover-target term holds altitude until x is near 0, so the lander should settle onto the pad.

EDITS:
W1 row 0  2.5 2.0 -2.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0 -0.025 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0 0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 5.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 5.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 1.0 1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  0 -0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  0 -0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  10.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  0 10.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  0 0 3.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  0 0.32464 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 1.0 0 -1.0
W3 row 1  0 0 1.0 0
W3 row 2  2.0 0 0 0
b3  0.04996 0 0 0
END_EDITS