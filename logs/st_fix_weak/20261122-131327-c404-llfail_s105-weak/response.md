DIAGNOSIS: The net only holds vy≈0. It hovers at y≈0.9–1.0 and fires main 72% of the time, which is about the hover duty cycle for the weakened engine. Height and x barely affect its output, so it drifts off-pad, never descends, and times out at −124.

## Why it fails

**What the trace shows**
- After about step 100 the lander sits at y≈0.87–1.02 with vy≈0 for 900 steps.
- It fires main 722 of 1000 steps. At MAIN_ENGINE_POWER=10.4, one main-engine step adds about 0.28 m/s of upward velocity, and gravity removes 0.2 m/s per step. Hovering therefore needs a duty cycle of about 0.2/0.28 ≈ 71%. That matches the 72%, so the policy is acting as a pure "vy → 0" regulator.
- x drifts out to +0.67 and wanders back only to +0.35, still off the pad.
- It never commits to a descent, so the legs never touch and the fuel cost bleeds reward.

**What the weights show**
- The vy input (W1 row 3) has the largest first-layer weights: for example W1[3,28]=0.65, W1[3,1]=0.56, W1[3,14]=−0.59, W1[3,13]=−0.57.
- The y input (W1 row 1, |w|≤0.36) and the x input (W1 row 0) are weak by comparison, so height and horizontal offset hardly move the main-engine logit.
- That logit (W3 column 2, plus bias b3[2]=+0.12) mainly encodes "thrust when falling, stop when rising". The result is a balance at vy≈0 wherever it happens to be, rather than a descent profile toward the pad.
- The weaker engine changes the duty cycle this vy-balancing needs (≈71% here), but nothing in the learned mapping ties thrust to height.

## The fix: a hand-built landing controller encoded in the MLP

I replaced the policy with a version of Gymnasium's own heuristic lander, retuned for the weaker engine. I can't run it, so this is reasoned, not tested.

**Control law**
- Target angle: angle_targ = clip(0.5·x + vx, ±0.4).
- Target hover height: hover_targ ≈ 0.55·|x|.
- Attitude signal: A = 0.5(angle_targ − angle) − ang_vel.
- Thrust signal: H = 0.5(hover_targ − y) − 1.0·vy.
  - The vy gain is doubled from 0.5 to 1.0. This halves the commanded descent speed.
  - The original profile would need about 9 m/s² of braking, but the weak engine gives only about 4 m/s². With the new gain the need is under 3 m/s², and touchdown is about 0.4 m/s.
- After leg contact: A = 0 and H = −vy, so the lander can come to rest and fall asleep.

**Logits**
- The logits are [0.05, A, H, −A], and argmax over them reproduces the heuristic exactly:
  - Main fires if H > |A| and H > 0.05.
  - Otherwise the right engine fires if A < −0.05, and the left engine fires if A > 0.05.
  - Otherwise do nothing.

**Layer 1** (all other units are zeroed, so they output exactly 0)
- u0 = tanh(1.25x + 2.5vx), giving angle_targ ≈ 0.4·u0 (a smooth version of the clip).
- u1 ≈ 0.1(−0.5·angle − ang_vel), approximately linear.
- u2 ≈ −0.1·vy.
- u6 ≈ −0.05·y.
- u3 = tanh(3x + 0.5) and u4 = tanh(−3x + 0.5). Together they give an even "bump", so 0.37(0.924 − u3 − u4) ≈ 0.55|x|.
- u5 = tanh(10(legL + legR) − 5) is the leg-contact flag.

**Layer 2** (all approximately linear with scale c = 0.2)
- Gating uses pairs: tanh(c·X + 6g) + tanh(c·X − 6g) ≈ 2c·X when there is no contact, and ≈ 0 when g = 1.
- v0 and v1 give A, gated by leg contact.
- v2 and v3 give the height part of H, gated by leg contact.
- v4 gives −vy, ungated.

**Output layer**
- W3 scales back: A = 2.5(v0 + v1) and H = 2.5(v2 + v3) + 5·v4.
- b3[0] = 0.05 sets the do-nothing threshold.
- All other W3 rows are zero.

EDITS:
W1 row 0  1.25 0 0 3 -3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0 0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 0.5 0.5 -5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  0.04 0.04 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  2 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  0 0 0 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  0 0 -0.037 -0.037 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  0 0 -0.037 -0.037 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  3 -3 3 -3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 6  0 0 2 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  3 -3 3.0342 -2.9658 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 2.5 0 -2.5
W3 row 1  0 2.5 0 -2.5
W3 row 2  0 0 2.5 0
W3 row 3  0 0 2.5 0
W3 row 4  0 0 5 0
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