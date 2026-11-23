DIAGNOSIS: The policy never commits to descending. It hovers and slowly climbs (vy≈+0.02…+0.06, y rises 1.10→1.72), firing main 58% of the time, and drifts to x≈0.6 off the pad. It never touches down and is truncated at 1000 steps.

## Why it fails

The trace shows the failure directly:

- **Overshoot and drift (steps 0–100).** The policy fires main almost continuously, from step 0 at vy=-0.53. It kills the descent by about step 40 (vy=-0.085). Meanwhile the initial push carries the lander out to x≈0.56. The horizontal correction comes late and weak.
- **No descent (steps 100–999).** vy never goes clearly negative again; it stays between about -0.01 and +0.08. The policy keeps choosing action 2 whenever it gets near hover, then dithers between 1 and 3. Altitude creeps up from 1.10 to 1.72. Return bleeds away through engine costs and shaping, ending at -151.8.

I can only partly tie this to specific weights. b3[2]=0.112 is the largest output bias, so main wins ties near the hover state. The main logit's effective dependence on y and vy (W1 row 3, the strongly weighted vy input, feeding through W2 into the W3 column 2 weights) sets a vertical-velocity target of about 0 rather than a negative one. The network has learned to "hover safely", not to land. There is also no |x|-dependent behaviour that brings it back to the pad.

The weaker engine (10.4 instead of 13) makes this worse. My estimate is that hovering now needs roughly 70% main duty rather than about 57%, so the learned firing pattern is mis-calibrated.

## The fix: a hand-built controller inside the network

I rewrite the network to implement a version of Gymnasium's own heuristic lander. Its descent profile is tuned for the weaker engine.

**Angle control.** Let A = 0.2·tanh(1.25x + 2.5vx) − 0.5·angle − angvel. This is the heuristic's soft-clipped angle target, which leans the lander toward the pad and against its horizontal velocity.

**Vertical control.** Let H' = 0.75·(−vy − target) + 0.05, with target = 0.5y + 0.07 − T(x).
- The descent rate is about half the heuristic's. That keeps the deceleration needed (≈0.28y obs/s²) within the weak engine's margin.
- Touchdown speed is about 0.06 obs, roughly 0.45 m/s.
- T(x) is built from smooth tanh "step" pairs at |x|≈0.15 and |x|≈0.35. Off the pad, the lander therefore holds altitude, higher further out, until x converges, instead of landing outside the flags.

**Leg contact.**
- Each touching leg lowers H' by 0.06, so main fires only on a hard impact.
- Side engines are suppressed entirely, so the lander can come to rest and sleep.

**Layer 1 (units 0–8; all other units zeroed so they output 0):**
- u0 = tanh(1.25x + 2.5vx)
- u1 ≈ 0.1(−0.5·angle − angvel)
- u2 ≈ 0.1(−0.75vy − 0.375y)
- u3, u4 = tanh(±10x − 1.5) and u7, u8 = tanh(±10x − 3.5): the |x| steps
- u5 ≈ 0.1·(number of legs touching)
- u6 = tanh(2·legs)

**Layer 2 (gain k=2):**
- g_H = tanh(2H')
- g_A1 = tanh(2A − 10·u6)
- g_A3 = tanh(−2A − 10·u6)

**Output:** logits are [0.0997, g_A1, g_H, g_A3], where 0.0997 = tanh(2·0.05). Because tanh is monotone, the argmax reproduces the heuristic's decision rule exactly:
- main if H' > |A| and H' > 0.05;
- otherwise right (action 3) if A < −0.05;
- otherwise left (action 1) if A > 0.05;
- otherwise do nothing.

All other layer-2 units get zero output weights.

I could not run this, so it is untested; the edits below are my best reasoned fix.

EDITS:
W1 row 0  1.25 0 0 10 -10 0 0 10 -10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 -0.0375 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 -0.075 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 0.1 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 0.1 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 -1.5 -1.5 0 0 -3.5 -3.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2[0,0] = 0
W2[1,0] = 0
W2[2,0] = 20
W2[3,0] = 0.0825
W2[4,0] = 0.0825
W2[5,0] = -1.2
W2[6,0] = 0
W2[7,0] = 0.12
W2[8,0] = 0.12
W2[0,1] = 0.4
W2[1,1] = 20
W2[2,1] = 0
W2[3,1] = 0
W2[4,1] = 0
W2[5,1] = 0
W2[6,1] = -10
W2[7,1] = 0
W2[8,1] = 0
W2[0,2] = -0.4
W2[1,2] = -20
W2[2,2] = 0
W2[3,2] = 0
W2[4,2] = 0
W2[5,2] = 0
W2[6,2] = -10
W2[7,2] = 0
W2[8,2] = 0
b2[0] = 0.4
b2[1] = 0
b2[2] = 0
W3 row 0  0 0 1 0
W3 row 1  0 1 0 0
W3 row 2  0 0 0 1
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
b3  0.0997 0 0 0
END_EDITS