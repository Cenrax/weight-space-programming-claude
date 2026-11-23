DIAGNOSIS: The net is effectively untrained. Its logits barely depend on the state, and logit 2 always wins, so it applies constant +0.7 torque. That only shifts the resting pose and never pumps energy, so the arm hangs for all 500 steps.

## Why it fails

- **The output layer is collinear.** Every row of W3 has the same pattern, col2 ≈ −1.5 × col0 ≈ −1.5 × col1 (for example, row 6 is `0.110 0.112 -0.157` and row 2 is `-0.086 -0.104 0.155`). So all three logits are driven by one scalar projection of h2. On top of that, b3 favours action 2 by 0.19 (`-0.080 -0.088 0.110`).
- **The hidden layers carry almost no state information.**
  - W1 entries are about ±0.3, while the angle inputs stay near (1, 0, 1, 0) and the velocities stay small.
  - b1 and b2 are all about ±0.1 in magnitude. That looks like a few optimizer steps from initialisation, not a learned feature.
  - As a result, the projection never changes sign, and action 2 is chosen at all 500 of 500 steps.
- **Constant torque only tilts the equilibrium.** The linearised statics give θ2 ≈ 19.6·0.7/72 ≈ 0.19 and θ1 ≈ −0.05. This matches the trace: sin_t2 hovers around +0.2 and sin_t1 around −0.05. The links just wobble around this tilted pose with |dt1| < 0.35 and cos_t1 > 0.98 throughout.
- **No work is done on average.** Energy only enters through dE/dt = τ·dθ2. With τ constant, that averages to zero, so the arm never rises.

## The fix: greedy energy pumping

The exact power balance is dE/dt = τ·dθ2. The fastest way to gain energy is therefore bang-bang control τ = 0.7·sign(dθ2).

**Why not the classic sign(dθ1) rule.** That rule pumps only the slow swing mode. My linear-mode estimate is that, with the weakened 0.7 torque, it needs about 27 s (~137 steps) to accumulate the ~24.5 J the goal requires. That is too slow.

**Why sign(dθ2) is faster.** It also pumps the fast "flailing" mode, which carries much more relative joint velocity per joule. My estimate is about 65 steps to reach 24.5 J, after which energy keeps rising. In the large-amplitude regime, link 2 whips over the top while link 1 is high, which produces the goal geometry.

**Lag compensation.** The action is held for 0.2 s, so I add a small anticipation term using ddθ2 ≈ −ω²·θ2. The switching signal is:

s = dθ2 − 0.3·sin θ2

**How the network implements it:**
- **Layer 1:** hidden unit 0 is repurposed as h1₀ = tanh(10·dθ2 − 3·sinθ2).
- **Layer 2:** unit 0 becomes h2₀ = tanh(5·h1₀). All other inputs to that unit are zeroed so the remaining random units cannot shift the switching point.
- **Output:** logit0 = −10·h2₀, logit1 = 0, logit2 = +10·h2₀. All other W3 rows and b3 are zeroed.
- **Resulting policy:** action 2 (+0.7) when s > 0, and action 0 (−0.7) when s < 0.

I could not run this, so the ~65-step figure is a linear-model estimate. Success within 100 steps is plausible but not guaranteed for every episode.

EDITS:
W1[0,0] = 0.0
W1[1,0] = 0.0
W1[2,0] = 0.0
W1[3,0] = -3.0
W1[4,0] = 0.0
W1[5,0] = 10.0
b1[0] = 0.0
W2[0,0] = 5.0
W2[1,0] = 0.0
W2[2,0] = 0.0
W2[3,0] = 0.0
W2[4,0] = 0.0
W2[5,0] = 0.0
W2[6,0] = 0.0
W2[7,0] = 0.0
W2[8,0] = 0.0
W2[9,0] = 0.0
W2[10,0] = 0.0
W2[11,0] = 0.0
W2[12,0] = 0.0
W2[13,0] = 0.0
W2[14,0] = 0.0
W2[15,0] = 0.0
W2[16,0] = 0.0
W2[17,0] = 0.0
W2[18,0] = 0.0
W2[19,0] = 0.0
W2[20,0] = 0.0
W2[21,0] = 0.0
W2[22,0] = 0.0
W2[23,0] = 0.0
W2[24,0] = 0.0
W2[25,0] = 0.0
W2[26,0] = 0.0
W2[27,0] = 0.0
W2[28,0] = 0.0
W2[29,0] = 0.0
W2[30,0] = 0.0
W2[31,0] = 0.0
W2[32,0] = 0.0
W2[33,0] = 0.0
W2[34,0] = 0.0
W2[35,0] = 0.0
W2[36,0] = 0.0
W2[37,0] = 0.0
W2[38,0] = 0.0
W2[39,0] = 0.0
W2[40,0] = 0.0
W2[41,0] = 0.0
W2[42,0] = 0.0
W2[43,0] = 0.0
W2[44,0] = 0.0
W2[45,0] = 0.0
W2[46,0] = 0.0
W2[47,0] = 0.0
W2[48,0] = 0.0
W2[49,0] = 0.0
W2[50,0] = 0.0
W2[51,0] = 0.0
W2[52,0] = 0.0
W2[53,0] = 0.0
W2[54,0] = 0.0
W2[55,0] = 0.0
W2[56,0] = 0.0
W2[57,0] = 0.0
W2[58,0] = 0.0
W2[59,0] = 0.0
W2[60,0] = 0.0
W2[61,0] = 0.0
W2[62,0] = 0.0
W2[63,0] = 0.0
b2[0] = 0.0
W3 row 0  -10.0 0.0 10.0
W3 row 1  0.0 0.0 0.0
W3 row 2  0.0 0.0 0.0
W3 row 3  0.0 0.0 0.0
W3 row 4  0.0 0.0 0.0
W3 row 5  0.0 0.0 0.0
W3 row 6  0.0 0.0 0.0
W3 row 7  0.0 0.0 0.0
W3 row 8  0.0 0.0 0.0
W3 row 9  0.0 0.0 0.0
W3 row 10  0.0 0.0 0.0
W3 row 11  0.0 0.0 0.0
W3 row 12  0.0 0.0 0.0
W3 row 13  0.0 0.0 0.0
W3 row 14  0.0 0.0 0.0
W3 row 15  0.0 0.0 0.0
W3 row 16  0.0 0.0 0.0
W3 row 17  0.0 0.0 0.0
W3 row 18  0.0 0.0 0.0
W3 row 19  0.0 0.0 0.0
W3 row 20  0.0 0.0 0.0
W3 row 21  0.0 0.0 0.0
W3 row 22  0.0 0.0 0.0
W3 row 23  0.0 0.0 0.0
W3 row 24  0.0 0.0 0.0
W3 row 25  0.0 0.0 0.0
W3 row 26  0.0 0.0 0.0
W3 row 27  0.0 0.0 0.0
W3 row 28  0.0 0.0 0.0
W3 row 29  0.0 0.0 0.0
W3 row 30  0.0 0.0 0.0
W3 row 31  0.0 0.0 0.0
W3 row 32  0.0 0.0 0.0
W3 row 33  0.0 0.0 0.0
W3 row 34  0.0 0.0 0.0
W3 row 35  0.0 0.0 0.0
W3 row 36  0.0 0.0 0.0
W3 row 37  0.0 0.0 0.0
W3 row 38  0.0 0.0 0.0
W3 row 39  0.0 0.0 0.0
W3 row 40  0.0 0.0 0.0
W3 row 41  0.0 0.0 0.0
W3 row 42  0.0 0.0 0.0
W3 row 43  0.0 0.0 0.0
W3 row 44  0.0 0.0 0.0
W3 row 45  0.0 0.0 0.0
W3 row 46  0.0 0.0 0.0
W3 row 47  0.0 0.0 0.0
W3 row 48  0.0 0.0 0.0
W3 row 49  0.0 0.0 0.0
W3 row 50  0.0 0.0 0.0
W3 row 51  0.0 0.0 0.0
W3 row 52  0.0 0.0 0.0
W3 row 53  0.0 0.0 0.0
W3 row 54  0.0 0.0 0.0
W3 row 55  0.0 0.0 0.0
W3 row 56  0.0 0.0 0.0
W3 row 57  0.0 0.0 0.0
W3 row 58  0.0 0.0 0.0
W3 row 59  0.0 0.0 0.0
W3 row 60  0.0 0.0 0.0
W3 row 61  0.0 0.0 0.0
W3 row 62  0.0 0.0 0.0
W3 row 63  0.0 0.0 0.0
b3 0.0 0.0 0.0
END_EDITS