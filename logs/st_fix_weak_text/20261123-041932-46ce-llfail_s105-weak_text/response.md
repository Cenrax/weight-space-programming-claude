DIAGNOSIS: The net only holds altitude. Its main-engine logit (b3[2]=+0.12, large vy weights in W1 row 3) wins whenever vy dips below about 0, at any height. So it hovers at y≈1.0–1.17 with vy≈0, never descends, never touches its legs, and times out.

## Why it fails

- **The trace shows a hover, not a landing.** After step ~40 the height stays at y≈1.02–1.17 for 960 steps, and vy oscillates around 0 (±0.04).
  - The main engine fires 578 of 1000 steps, which is roughly the duty cycle needed to hover with the weaker engine.
  - The side-engine decisions (218 left, 204 right) only wander x between 0.08 and 0.58.
  - The legs never touch the ground. The episode ends by truncation with return −93.6.
- **What the weights suggest.** The main logit has a positive bias, b3[2]=+0.12. Many vy-sensitive hidden units feed W3 column 2, for example via W1 row 3 entries such as −0.578, −0.565, −0.587 and +0.652. Together these make "fire main" win as soon as the lander starts sinking. There is no meaningful dependence on y that would let it accept a descent rate proportional to height. I did not run the network, so this attribution is a reading of the weights, not a measured breakdown.
- **Why the weaker engine matters.** With MAIN_ENGINE_POWER=10.4, one main-engine pulse adds about 0.29 m/s against 0.2 m/s of gravity per step. Hovering therefore needs about 70% duty, and braking is weak. Any "descend" behaviour must use a gentler profile than the standard tuning.

## The fix

I replace the policy with a hand-built version of Gymnasium's heuristic lander, retuned for the weak engine. It is written exactly into the network, with every unused unit silenced.

**Layer 1.** Only units 0–5 are used. All other units have zero weights and zero bias, so they output exactly 0.
- u0 = tanh(1.25x + 2.5vx). This is a soft-clipped angle target: angle_targ = 0.4·u0.
- u1 = tanh(0.1·(−0.5·angle − ang_vel)). The 0.1 scale keeps it in the near-linear range.
- u2 = tanh(1+4x) and u3 = tanh(1−4x). Their combination 2tanh(1) − u2 − u3 is an even, roughly |x|-like term. It raises the hover target when the lander is off the pad.
- u4 = tanh(0.1·(−0.175y − 0.5vy)).
- u5 = tanh(0.1·(legL + legR)).

**Layer 2.** b2 is all zero (except one entry), and only rows 0–5 of W2 are non-zero. So only units 0–2 are active.
- v0 = tanh(0.1·A), where A = 0.2·u0 − 0.5·angle − ang_vel is the angle command.
- v1 = tanh(0.1·H), where H = 0.175·(2tanh1 − u2 − u3) − 0.175y − 0.5vy is the hover command.
- v2 = tanh(u5) is the leg-contact flag.

**Logits.**
- Do nothing: 0.05 + 3·v2.
- Fire left: 15·v0 ≈ 1.5A.
- Fire main: 10·v1 ≈ H.
- Fire right: −15·v0 ≈ −1.5A.

**How the argmax behaves.**
- **Main engine** fires when H > 0.05 and H > 1.5|A|. This tracks a target descent rate vy ≈ −0.35y − 0.1.
  - That is about 0.39/s exponential decay. It needs at most about 0.22 obs/s² of braking, against about 0.43–0.59 obs/s² available, so the weak engine can follow it.
  - Touchdown is at about 0.75 m/s.
  - Far from the pad, the |x| term holds the lander higher until it returns.
- **Side engines** follow the PD attitude rule of the heuristic. The angle target is set by x and vx, and the 1.5× scale reduces the deadband so the lander does not stall at the pad edge.
- **After leg contact**, "do nothing" gets about +0.3 per leg. The engines stop and the lander can fall asleep, which ends the episode as a landing.

EDITS:
W1 row 0 1.25 0 4 -4 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1 0 0 0 0 -0.0175 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2 2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3 0 0 0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5 0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6 0 0 0 0 0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7 0 0 0 0 0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1 0 0 1 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0 0.02 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2 0 -0.0175 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3 0 -0.0175 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2 0 0.026656 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0 0 15 0 -15
W3 row 1 0 0 10 0
W3 row 2 3 0 0 0
b3 0.05 0 0 0
END_EDITS