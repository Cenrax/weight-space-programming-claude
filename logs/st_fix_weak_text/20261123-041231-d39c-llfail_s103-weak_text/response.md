DIAGNOSIS: The net never picks "do nothing". It fires main about 58% of the time and side engines about 42%, which with the 20%-weaker engine just cancels gravity. Altitude barely affects the logits, so it hovers at y≈0.75–1.1 off-pad (x≈0.3–0.6) until the time limit.

## Why it fails

- **The trace shows a hover, not a descent.** After the initial transient, vy stays near 0 (about ±0.03) for about 950 steps. y creeps down only from 1.12 to 0.735, and the legs never touch.
- **x is never brought back.** The lander drifts out to x≈0.63 and only crawls back to x≈0.28, which is still outside the pad (|x| ≤ 0.2).
- **Action 0 (do nothing) is never chosen** (counts 0 / 213 / 579 / 208).
  - The output bias already favours main: b3[2]=+0.107 versus b3[0]=−0.103.
  - The hidden features almost always rank main or a side engine above no-op.
- **Main and side firing roughly cancel gravity.** With MAIN_ENGINE_POWER=10.4, one main pulse gives about 0.28 m/s of upward velocity change against 0.2 m/s of gravity per step. So "main about 60–70% of steps, sides otherwise" is roughly a hover.
- **Altitude is nearly invisible to the net.** The y-input weights (W1 row 1) are all ≤0.42, so nothing pushes the policy to commit to a descent. It earns small shaping rewards hovering and is truncated at −47.

## The fix: a hand-built landing controller inside the MLP

I zero all unused layer-1 units, so they output tanh(0)=0. I then build the classic LunarLander heuristic out of a few units, adapted to the weak engine.

**Layer 1**

| Unit | Computes | Role |
|---|---|---|
| u0 | tanh((0.5x+vx)/0.4) | Smoothly clipped angle target, θt = 0.4·u0 |
| u1 | ≈0.1·(−0.5·angle − angvel) | Linear attitude term |
| u2 | ≈−0.1·vy | Linear vertical-speed term |
| u3 | ≈0.1·y | Linear altitude term |
| u4, u5 | tanh(±4x − 1) | Their sum is an even, |x|-like bump; gives hover height hov(x) ≈ 0.28·(u4+u5+1.523) |
| u6 | tanh(2·(legL+legR)) | Contact indicator |

**Layer 2**

| Unit | Computes |
|---|---|
| v0 | tanh(0.1·A), where A = 0.5(θt − angle) − angvel |
| v1 | ≈−0.1·vy |
| v2 | tanh((y − hov)/0.525) |
| v3 | Contact flag |

**Logits**

| Action | Logit |
|---|---|
| no-op | 0.05 + 0.3·contact |
| left (1) | A |
| right (3) | −A |
| main (2) | H = −0.467·v2 − vy |

With argmax, these logits reproduce the heuristic exactly:
- **Main** fires if H > |A| and H > 0.05.
- **Otherwise**, a side engine fires if |A| > 0.05.
- **Otherwise** the lander coasts.

**Weak-engine adaptations**

- **Descent speed is bounded.** The target vertical speed is a tanh profile: it caps descent at about 3.5 m/s and becomes linear (about 1/s gain) near the ground. The braking it requires (about 1.4 m/s² at most) is well within the reduced net thrust of about 4 m/s².
- **Main gets priority.** H is on a doubled scale relative to A, so attitude corrections cannot starve the main engine for long.
- **It centres before descending.** The lander holds at about hov(x) − 0.056 above the pad, so it only goes down once |x| ≲ 0.15.
- **It goes quiet after touchdown.** On leg contact the no-op logit gets +0.3, so it shuts the engines off and the body can fall asleep, which counts as a successful landing.

EDITS:
W1 row 0  1.25 0 0 0 4 -4 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 0 -1 -1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2[0,0] = 0.02
W2[1,0] = 1.0
W2[2,0] = 0
W2[3,0] = 0
W2[4,0] = 0
W2[5,0] = 0
W2[6,0] = 0
W2[0,1] = 0
W2[1,1] = 0
W2[2,1] = 1.0
W2[3,1] = 0
W2[4,1] = 0
W2[5,1] = 0
W2[6,1] = 0
W2[0,2] = 0
W2[1,2] = 0
W2[2,2] = 0
W2[3,2] = 19.05
W2[4,2] = -0.5333
W2[5,2] = -0.5333
W2[6,2] = 0
W2[0,3] = 0
W2[1,3] = 0
W2[2,3] = 0
W2[3,3] = 0
W2[4,3] = 0
W2[5,3] = 0
W2[6,3] = 3.0
b2[0] = 0
b2[1] = 0
b2[2] = -0.8124
b2[3] = 0
W3 row 0  0 10 0 -10
W3 row 1  0 0 10 0
W3 row 2  0 0 -0.467 0
W3 row 3  0.3 0 0 0
W3 row 4  0 0 0 0
W3 row 5  0 0 0 0
W3 row 6  0 0 0 0
W3 row 7  0 0 0 0
W3 row 8  0 0 0 0
W3 row 9  0 0 0 0
W3 row 10  0 0 0 0
W3 row 11  0 0 0 0
W3 row 12  0 0 0 0
W3 row 13  0 0 0 0
W3 row 14  0 0 0 0
W3 row 15  0 0 0 0
W3 row 16  0 0 0 0
W3 row 17  0 0 0 0
W3 row 18  0 0 0 0
W3 row 19  0 0 0 0
W3 row 20  0 0 0 0
W3 row 21  0 0 0 0
W3 row 22  0 0 0 0
W3 row 23  0 0 0 0
W3 row 24  0 0 0 0
W3 row 25  0 0 0 0
W3 row 26  0 0 0 0
W3 row 27  0 0 0 0
W3 row 28  0 0 0 0
W3 row 29  0 0 0 0
W3 row 30  0 0 0 0
W3 row 31  0 0 0 0
W3 row 32  0 0 0 0
W3 row 33  0 0 0 0
W3 row 34  0 0 0 0
W3 row 35  0 0 0 0
W3 row 36  0 0 0 0
W3 row 37  0 0 0 0
W3 row 38  0 0 0 0
W3 row 39  0 0 0 0
W3 row 40  0 0 0 0
W3 row 41  0 0 0 0
W3 row 42  0 0 0 0
W3 row 43  0 0 0 0
W3 row 44  0 0 0 0
W3 row 45  0 0 0 0
W3 row 46  0 0 0 0
W3 row 47  0 0 0 0
W3 row 48  0 0 0 0
W3 row 49  0 0 0 0
W3 row 50  0 0 0 0
W3 row 51  0 0 0 0
W3 row 52  0 0 0 0
W3 row 53  0 0 0 0
W3 row 54  0 0 0 0
W3 row 55  0 0 0 0
W3 row 56  0 0 0 0
W3 row 57  0 0 0 0
W3 row 58  0 0 0 0
W3 row 59  0 0 0 0
W3 row 60  0 0 0 0
W3 row 61  0 0 0 0
W3 row 62  0 0 0 0
W3 row 63  0 0 0 0
b3  0.05 0 0 0
END_EDITS