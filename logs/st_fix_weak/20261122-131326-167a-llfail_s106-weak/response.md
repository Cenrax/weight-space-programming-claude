DIAGNOSIS: The policy has no working descend-and-land behaviour. It fires main on about 73% of steps, so vy stays near 0 and it hovers at y≈0.7–0.95. It never cancels the initial drift (x reaches 0.68) and never steers back to the pad, so it times out after 1000 steps without touching down.

## Why it fails

**What the trace shows.**
- The lander starts with vx=+0.58.
- For the first 90 steps the policy chooses action 2 (main engine) almost exclusively. It tilts only slowly, and x runs out to about 0.68.
- After that it hovers: vy≈0, legs never touch, and y creeps down by only about 0.0003 per step, from 0.95 to 0.70 over 900 steps.
- Throughout, it dithers between main and the side engines (733 main, 137 left, 130 right).
- It never pulls x back toward 0 with any real authority, and it never commits to a descent.

**Why the weights produce this.**
- The main-engine logit is biased upward relative to "do nothing": b3[2]=+0.10 versus b3[0]=−0.10.
- Many hidden units feed main with strong vy weights, for example W1[3,10]=0.87, W1[3,25]=−0.90 and W1[3,9]=0.58, routed through W3 column 2.
- The effect is that main wins whenever vy ≲ 0 at almost any height. The net behaves like a vy≈0 regulator.
- It has no altitude term pulling it toward the ground, and only a weak x/vx-to-angle pathway.

**Why the weaker engine matters.** With MAIN_ENGINE_POWER cut to 10.4, the net upward acceleration under thrust is only about 4 m/s² instead of about 7.5 m/s². This is my reading of why the trained balance breaks: the policy has to fire main nearly continuously just to hold altitude, and the residual learned behaviour turns into an endless hover.

## The fix: hard-code a tuned version of the classic heuristic

I zero the old network out and implement the standard heuristic controller:

- angle_todo:
  `A = 0.5·(clip(0.5x + vx, ±0.4) − angle) − angvel`
- hover_todo:
  `H = 0.2·(0.55|x| − y) − 0.5·vy − leg_penalty`

The altitude gain is lowered from 0.5 to 0.2. Rough kinematics for the weaker engine, starting at about 9 m height with up to 4 m/s downward:
- The original profile (gain 0.5) would demand more deceleration than about 4 m/s², so the lander would arrive at roughly 2.6 m/s.
- The new profile demands at most about 2.2 m/s² and still descends at least about 0.75 m/s near the ground.
- Descent takes roughly 200–400 steps.

The 0.55|x| target makes the lander hold altitude until it is above the pad.

**Logits.** I set L0=0.05, L1=A, L2=H and L3=−A. Taking the argmax then reproduces the heuristic exactly: main fires if H>|A| and H>0.05; otherwise right if A<−0.05; otherwise left if A>0.05.

**Layer 1.** All unused units are zeroed, so they output 0.
- n0 = tanh(0.1·(−0.5·angle − angvel)), which is linear in this range.
- n1 = tanh(2.5·(0.5x + vx)). Multiplied by 0.4, this gives a soft clip of the angle target.
- n2 = tanh(0.1·(−0.2y − 0.5vy)), which is linear in this range.
- n3 and n4 = tanh(±3x − 1). Their sum plus 1.523 approximates |x|; times 0.3 it gives about 0.55|x|.
- n5 = tanh(legL + legR).

**Layer 2.** These units work in their near-linear region.
- m0 = tanh(0.1·A).
- m1 = tanh(0.1·H). The leg penalty of about 0.05 per leg ensures the lander stops firing once it rests on the pad, so it can fall asleep.
- m2 = tanh(2·n5), the leg flag.

**Layer 3.** W3 scales m0 and m1 back up by 10. On any leg contact, m2 subtracts about 4.5 from both side-engine logits, which matches the heuristic's "angle_todo = 0 on contact".

I could not run this; the gain choices rest on the hand calculations above.

EDITS:
W1 row 0  0 1.25 0 3 -3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 -0.02 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  0 2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 -1 -1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  0.02 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  0 1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  0 0.006 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  0 0.006 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  0 -0.006 2.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  0 0.00914 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 10 0 -10
W3 row 1  0 0 10 0
W3 row 2  0 -5 0 -5
W3 row 3  0 0 0 0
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