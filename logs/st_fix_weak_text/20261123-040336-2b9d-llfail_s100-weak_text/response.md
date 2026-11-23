DIAGNOSIS: Main-engine logit dominates whenever vy is near 0, so the lander hovers with vy≈-0.03 and drifts instead of descending. With the 20% weaker engine it never commits to a landing: after 1000 steps it is still at y=0.64 and is truncated.

## Why it fails

**What the trace shows.** The policy fires the main engine on 578 of 1000 steps. From step ~40 onward it pins vertical speed near zero (vy ≈ −0.01 to −0.05) at every altitude.
- Altitude falls only from y≈1.1 to y≈0.64 over 950 steps.
- It drifted out to x≈0.5 early and only slowly crept back.
- The legs never touch the ground, so it never gets the landing bonus or the sleep termination. It is truncated at −42.6.

**Weights that drive it.** The network has a strong bias toward the main engine:
- b3[2]=+0.083 versus b3[0]=−0.078.
- Many hidden-2 units feed logit 2 with large positive weights, for example W3[21,2]=.352, W3[32,2]=.311, W3[11,2]=.244 and W3[30,2]=.243.
- Those units are fed by strong vy weights in W1 row 3 (0.56, 0.54, 0.69, …).

**Why that becomes a hover.** As soon as vy goes slightly negative, logit 2 wins at any height. The policy effectively regulates "vy ≈ 0" rather than "descend on a glide path".

**Why the weaker engine makes it worse.** The weaker engine (thrust/weight ≈ 1.4 instead of 1.75) means more main firing is needed per unit of braking. This pushes the learned duty-cycle balance into a stall. The side-engine chatter (1/3 alternating) also wastes steps.

## Fix: hard-code the classic heuristic lander in the weights

The controller is Gymnasium's heuristic, which has a safe braking margin even with a 4 m/s² net deceleration. It is a P-controller on a glide line vy ≈ −(y+0.1), ending with touchdown at about 0.7 m/s.

The heuristic computes:
- angle_targ = clip(0.5x + vx, ±0.4)
- A = 0.5(angle_targ − angle) − angvel
- H = 0.5(0.55|x| − y) − 0.5·vy
- The action is: main (2) if H > |A| and H > 0.05; otherwise 3 if A < −0.05; otherwise 1 if A > 0.05; otherwise 0.

This is exactly the argmax of the logits L0 = 0.05, L1 = A, L2 = H, L3 = −A.

**Layer 1** (only units 0–5 are used; all others are set to exactly 0):
- h0 = tanh(1.25x + 2.5vx), so angle_targ ≈ 0.4·h0. The tanh provides the soft ±0.4 clip.
- h1 ≈ 0.2·(−0.5·angle − angvel).
- h2 ≈ 0.2·(−0.5y − 0.5vy).
- h3 = tanh(3x − 0.9) and h4 = tanh(3x + 0.9). The combination 0.4·(h3 − h4 + 1.433) ≈ 0.55|x|, which gives the hover target.
- h5 = tanh(2·(legL + legR)) detects leg contact.

**Layer 2** (near-linear, gain 0.5):
- u0 = tanh(0.5A)
- u1 = tanh(0.5H)
- u2 = tanh(h5) for contact

**Output layer:**
- L1 = 2u0
- L3 = −2u0
- L2 = 2u1
- L0 = 0.05 + 3u2

On leg contact L0 ≈ 2.3, which exceeds every other logit. The lander then does nothing, settles and falls asleep.

**Sign checks:**
- Action 1 produces counter-clockwise torque, so it increases the angle.
- A positive angle tilts the main-engine thrust toward −x.

Both match the heuristic's conventions.

EDITS:
W1 row 0  1.25 0 0 3 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 -0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 -0.9 0.9 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  0 2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  0 0.1433 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 2 0 -2
W3 row 1  0 0 2 0
W3 row 2  3 0 0 0
b3  0.05 0 0 0
END_EDITS