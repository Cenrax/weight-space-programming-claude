DIAGNOSIS: The policy fires the main engine on almost every step (107/111). It lets the lander tilt to about -0.2 rad while drifting right, so the tilted thrust keeps pushing it right. vx grows to 1.1 and it leaves the screen at x>1. It is not a working stabiliser, so I replace it with a gated heuristic controller.

## Why it fails

**What the trace shows:**
- The initial push gives vx = +0.58.
- The correct response is to tilt to a positive angle so the main engine pushes left. Instead, the angle drifts to about -0.2 rad by t=30–40.
- With a negative angle, the main-engine impulse (−sin(angle)·…) has a positive x component, so the main engine keeps adding rightward speed. vx rises 0.58 → 0.83 → 1.10.
- Action 2 is chosen 107 times. Only 4 corrective left-engine pulses are fired.
- At t=110, x reaches 1.0 and the episode ends with -100.

**Where it comes from in the weights:**
- The output layer favours "main engine" almost everywhere. b3[2]=+0.105 is the largest output bias.
- Many hidden-layer-2 units with positive W3[·,2] (e.g. rows 16, 20, 21, 29, 37) are driven by the vy input of W1, row 3. That row has large weights of mixed sign.
- The angle/angular-velocity pathways into the side-engine logits (W3 columns 1 and 3) are too weak to win the argmax while the lander is falling.
- So the net acts as "always thrust" plus weak attitude control.
- With the 20% weaker main engine, the lander spends even more time thrusting. The badly controlled tilt then turns that thrust into a sideways run to the screen edge.

## The fix: a hand-built controller inside the same MLP

I zero out the old network and build the classic LunarLander heuristic, with a stronger velocity gain for the weak engine. The target behaviour is:

- angle_targ = clip(0.5x + vx, ±0.4)
- hover_targ ≈ 0.55|x|
- A = 0.5(angle_targ − angle) − angvel
- H = 0.5(hover_targ − y) − 1.0·vy
  - The velocity gain is 1.0 instead of 0.5. This keeps the descent slow enough for a main engine giving only about 4 m/s² net lift.
- With a leg on the ground: A = 0 and H = −0.5·vy.

**Layer 1** (units 0–6; every other unit has zero weights and bias, so it outputs exactly 0):

| Unit | Formula | Role |
|---|---|---|
| U0 | tanh(1.25x + 2.5vx) | angle target ≈ 0.4·U0 |
| U1 | tanh(3x − 0.9) | used with U2 to build ≈|x| for the hover target |
| U2 | tanh(3x + 0.9) | used with U1 to build ≈|x| for the hover target |
| U3 | tanh(−0.125·angle − 0.25·angvel) | linear part of A ≈ 4·U3 |
| U4 | tanh(−0.125·y − 0.25·vy) | linear part of H ≈ 4·U4 |
| U5 | tanh(5·legL + 5·legR − 2.5) | leg-contact switch |
| U6 | tanh(−0.25·vy) | ground value of H ≈ 2·U6 |

**Layer 2** uses pairs of units to switch terms on or off with leg contact:
- Let G = 5·U5 + 4.93307. G is 0 in the air and about 9.87 with a leg down.
- tanh(A+G) + tanh(A−G) is about 2·tanh(A) in the air and about 0 on the ground. The same pair trick is used for H.
- A reversed pair passes −0.5·vy through only when on the ground.

**Output logits:**
- logit1 = 10·f(A), logit3 = −10·f(A), logit2 = 10·f(H), logit0 = 10·f(0.05).
- f is the same odd, increasing function for all four logits.
- So the argmax gives exactly the heuristic rule: main engine if H > |A| and H > 0.05; otherwise left/right engine if |A| > 0.05; otherwise do nothing.
- Once landed, side engines are disabled and the main engine fires only for a hard downward speed, so the lander can come to rest.

I could not run this, so it is untested; the reasoning above is the only check.

EDITS:
W1 row 0  1.25 3 3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0 -0.125 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0 -0.25 0 -0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 0 0 -0.125 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0 0 -0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 -0.9 0.9 0 0 -2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  0.2 0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  0 0 0.15 0.15 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  0 0 -0.15 -0.15 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  4 4 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  0 0 4 4 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  5 -5 5 -5 5 -5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 6  0 0 0 0 2 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2[0] = 4.93307
b2[1] = -4.93307
b2[2] = 5.14796
b2[3] = -4.71818
b2[4] = -4.93307
b2[5] = 4.93307
W3 row 0  0 10 0 -10
W3 row 1  0 10 0 -10
W3 row 2  0 0 10 0
W3 row 3  0 0 10 0
W3 row 4  0 0 10 0
W3 row 5  0 0 10 0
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
b3  0.99917 0 0 0
END_EDITS