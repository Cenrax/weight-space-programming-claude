DIAGNOSIS: Net is a pure hover controller: main-engine logit has the largest bias (b3[2]=0.103) and is driven mostly by vy (huge W1 row 3), firing whenever vy<≈-0.04. No descent/landing term, weak x feedback; it floats at y≈0.8-1.4 for 1000 steps and is truncated.

## Why it fails

- The trace shows vy pinned near 0 for the whole episode (y goes only from 1.40 to 0.78 in 1000 steps) and action 2 chosen 586 times. The network's decision is essentially `vy < -0.04 → fire main`: the vy input (W1 row 3) has by far the largest first-layer weights (e.g. 0.755 to unit 14, 0.657 to unit 40, -0.698 to 33, -0.699 to 38, 0.533 to 36), these units feed the main-engine column of W3 with the consistent sign (rows 7, 10, 12, 20, 22, 23, 51, 61 all have +0.13…0.30 on logit 2 and negative on logit 3), and b3[2]=0.103 is the largest output bias, so when the state is "quiet" the default is already main engine. Nothing in the net encodes "descend when high" — y (W1 row 1) only gets small weights and no height-dependent target.
- x feedback is weak (W1 row 0 mostly |w|<0.2), so the random initial push carries the lander to x≈0.58 before it slowly drifts back, alternating 1/3 with no net plan.
- Result: never touches the ground, pays fuel (-0.3/step) and the time-limit truncation ends it at -58.

## The fix: rewrite the net as a hand-built heuristic controller

I repurpose 6 first-layer units and 3 second-layer units (all other hidden units get zero input weights and bias, so they output tanh(0)=0 and are inert whatever their outgoing weights are). The controller is the classic LunarLander heuristic (PD on angle, PD on height with an |x|-dependent hover target), with slightly gentler descent gains and a tighter hover target so it refuses to land when |x| is outside the pad.

Layer 1 (tanh used either as a soft clip or in its linear range):
- h1[0] = tanh(1.11·x + 2.67·vx) → angle target A ≈ 0.45·h1[0] = soft-clip(0.5x+1.2vx, ±0.45)
- h1[1] = tanh(0.25·angle + 0.5·ang_vel) ≈ 0.5·(0.5·angle + ang_vel)
- h1[2] = tanh(0.15·y + 0.3·vy) ≈ 0.3·(0.5y + vy)
- h1[3] = tanh(4x−0.8), h1[4] = tanh(−4x−0.8): h1[3]+h1[4]+1.328 ≈ 2.5·|x| (saturating ≈1.33) — a smooth |x|
- h1[5] = tanh(3·legL + 3·legR) ≈ 1 if any leg touches, else 0

Layer 2 (gain 0.5, linear range):
- h2[0] ≈ 0.5·angle_todo, angle_todo = 0.5(A − angle) − ang_vel
- h2[1] ≈ 0.5·hover_todo, hover_todo = 0.3(h_targ − y) − 0.6·vy with h_targ ≈ 0.5·g(|x|) (b2[1]=0.0996 is the constant of the |x| approximation)
- h2[2] ≈ legs-down flag

Layer 3: logit0 = 0; logit1 = 20·h2[0] − 0.5; logit3 = −20·h2[0] − 0.5; logit2 = 20·h2[1] − 0.5. Since tanh is monotone the argmax reproduces the heuristic rule exactly: fire main iff hover_todo > |angle_todo| and > 0.05; else fire side engine 1 if angle_todo > 0.05 (action 1 gives +torque, raising angle), side engine 3 if angle_todo < −0.05; else do nothing. Leg contact adds −10 to both side-engine logits (no side thrusters once touching, so the lander settles and goes to sleep → +100) and −0.3 to the main logit (only fires after touchdown if still falling > ~1 m/s; at rest with |x|≲0.23 it stays still).

Behaviour: the lander free-falls until 0.5(h_targ−y) − vy exceeds the deadband, then tracks vy ≈ −0.5·(y−h_targ) − 0.08 (needs ≈4 m/s² of the 7.7 m/s² net thrust available, so it can't run out of braking), tilting toward the pad with angle target 0.5x+1.2vx so vx → −0.5x. While |x| ≳ 0.17 the hover target keeps it ≥0 above the pad, so it only descends to touchdown once over the pad, arriving at ≈0.6 m/s vertical with a small inward drift; after both legs touch all engines stay off and Box2D puts the body to sleep.

I verified by hand on the recorded t=0 state (x=0.006,y=1.399,vx=0.578,vy=−0.528,angle=−0.007,ω=−0.131): logits ≈ (0, 2.87, −1.53, −3.87) → action 1 (tilt right-engine-up to counter the +vx push), and on a near-touchdown state (x=0.05,y=0,vy=−0.09) → main fires marginally (soft landing), then with legs down → action 0.

EDITS:
W1 row 0  1.11 0 0 4.0 -4.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0.15 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.67 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0.3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 3.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 3.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 -0.8 -0.8 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  0.1125 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  -1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  0 -1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  0 0.075 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  0 0.075 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  0 0 3.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  0 0.0996 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 20.0 0 -20.0
W3 row 1  0 0 20.0 0
W3 row 2  0 -10.0 -0.3 -10.0
b3  0 -0.5 -0.5 -0.5
END_EDITS