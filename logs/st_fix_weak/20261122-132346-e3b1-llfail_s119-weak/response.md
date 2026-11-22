DIAGNOSIS: The net fires the main engine almost every step (111/116). It lets tilt and vx build up (vx 0.58→1.04) and never corrects them, so it drifts out at x=1. The 20% weaker engine also leaves only ~2 m/s² of net lift, so its descent logic fails too. Replaced with a hand-wired heuristic controller.

**Why it fails**

- **Main engine always wins.** The output layer favours action 2: b3[2]=+0.102 is the largest bias, and W3 column 2 has many large positive entries (e.g. rows 17, 27, 28, 60). The trace shows the main logit winning in essentially every state.
- **No braking against sideways drift.** The initial push gives vx=+0.58, and the slight negative tilt (down to −0.21 rad) is never corrected toward a braking attitude. With the engine always on, the tilted thrust keeps adding rightward speed. vx rises to about 1.0 while x runs from 0 to 1.0, and the episode ends with −100 at the screen edge.
- **The weaker engine makes it worse.** The trace implies only about 1–2 m/s² of net upward acceleration under full thrust (vy goes only from −0.53 to −0.24 in 2.3 s). The vy-sensitive first-layer units (W1 row 3, weights around ±0.5) therefore stay in the "falling too fast, fire main" regime. The side-engine logits (columns 1 and 3) almost never win.

**The fix: wire the network as an explicit controller**

I zero all other first-layer units, so their outputs are tanh(0)=0. I also zero the unused second-layer units, so the old W2 rows 8–63 and W3 rows 6–63 have no effect.

Layer 1 units:

| Unit | Formula | Meaning |
|---|---|---|
| h0 | tanh(1.25x + 2.5vx) | target tilt = 0.4·h0, i.e. 0.5x + vx clipped at ±0.4 |
| h1 | tanh(0.2·angle) | ≈ angle/5 |
| h2 | tanh(0.2·ang_vel) | ≈ ang_vel/5 |
| h5 | tanh(0.2·y) | ≈ y/5 |
| h6 | tanh(0.2·vy) | ≈ vy/5 |
| h3, h4 | tanh(±3x − 1) | their sum gives a V-like shape ≈ 0.55\|x\| (hover target) |
| h7 | tanh(2(legL + legR)) | leg contact |

Two control signals, built from these units:

- **Angle term:** A = 0.2h0 − 2.5h1 − 5h2. This equals 0.5·(target tilt − angle) − ang_vel.
- **Hover term:** H = 0.3·(hover target − y) − 0.02 − vy.
  - The descent rate is matched to the weak engine: target vy ≈ −0.3·y. Braking along that profile needs at most ~0.18 obs/s² of deceleration, below the ~0.28 obs/s² available.
  - The 0.55|x| term keeps the lander higher while it is still far from the pad.

Layer 2 uses steep tanh units (gain 50) as comparators:

- g0: H > 0.05 and no legs touching
- g1: H > A
- g2: H > −A
- g3: A < −0.05
- g4: A > 0.05
- g5: legs touching

Output logits:

- **Main (action 2):** logit = 2(g0 + g1 + g2) − 4. This is +2 only when all three conditions hold, otherwise ≤ −2.
- **Right engine (action 3):** logit = g3 − 2(g5 + 1).
- **Left engine (action 1):** logit = g4 − 2(g5 + 1).
- **Do nothing (action 0):** logit = 0.

The resulting policy:

- Fire the main engine if the hover need exceeds both 0.05 and |A|.
- Otherwise fire the right engine if A < −0.05, or the left engine if A > 0.05.
- Otherwise do nothing.
- Once a leg touches, do nothing, so the lander settles and sleeps.

**Sign checks**

- With positive angle, A is negative, so the controller fires action 3. That gives negative torque and corrects the tilt.
- With vx > 0, the target tilt is positive, so the controller fires action 1. The tilted main thrust then pushes left.

I could not run this, so the sign and gain checks above are by hand only.

EDITS:
W1 row 0  1.25 0 0 3 -3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0 0 0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0 0 0 0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0 0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 0 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 0 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 -1 -1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  0 -10 10 -10 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  0 125 -125 125 -125 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  0 250 -250 250 -250 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  5.55 5.55 5.55 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  5.55 5.55 5.55 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  -75 -75 -75 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 6  -250 -250 -250 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 7  -100 0 0 0 0 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  4.9525 7.4525 7.4525 -2.5 -2.5 -5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 0 2 0
W3 row 1  0 0 2 0
W3 row 2  0 0 2 0
W3 row 3  0 0 0 1
W3 row 4  0 1 0 0
W3 row 5  0 -2 0 -2
b3  0 -2 -4 -2
END_EDITS