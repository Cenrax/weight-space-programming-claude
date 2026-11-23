DIAGNOSIS: The net outputs action 2 (+1 torque) on every step. A constant torque only shifts the equilibrium bend of link 2 and injects no net energy, because dE/dt = τ·dθ2 integrates to τ·Δθ2, which stays bounded. The swing never grows and the tip never rises.

## Why it fails

**The output layer forces a constant action.** Column 2 of W3 is almost exactly the negative of columns 0 and 1:
- W3[:,2] ≈ −1.35·W3[:,0], and W3[:,1] ≈ W3[:,0].
- So logit2 − logit0 ≈ −2.35·(h2·W3[:,0]) + 0.18. The 0.18 comes from b3[2] = +0.103 versus b3[0] = −0.080.
- Action 2 therefore wins whenever h2·W3[:,0] is below about 0.08.
- Over the states the policy visits, that is always the case. The action counts are 500/500 for action 2.

**What the trace shows.** Under a constant +1 torque:
- Link 2 settles around a bent offset: sin_t2 stays positive at about +0.1 to +0.55.
- cos_t1 never drops below about 0.97, so link 1 stays within roughly ±13°.
- The velocities stay small (|dt1| < 0.42, |dt2| < 0.82) and show no growth from step 0 to step 499.

**The energy argument.** The power delivered by the actuator is τ·dθ2. With τ constant, the net work over time is τ·(θ2_end − θ2_start), which is bounded. No energy accumulates, so the free end stays near −2 instead of rising above +1.

## The fix: energy pumping, τ = sign(dθ2)

Since dE/dt = τ·dθ2, choosing τ = sign(dθ2) makes the energy injection |dθ2| at every step. That is the greedy maximum.

I hand-simulated the dynamics with a crude Euler scheme. It contains errors, so treat the numbers as approximate:
- Link 1 amplitude grew roughly 0.3 → 0.5 → 0.8 → 1.0 → 1.2 → 1.45 rad within about 50 steps.
- Link 2 began whipping with |dθ2| of 3–6 rad/s.
- The energy reached about 14 J of the roughly 25–28 J needed by step 50, which suggests a finish around step 70–100.

That is close to the −100 threshold, so I expect most episodes to succeed but not all.

**Pumps I rejected:**
- **sign(dθ1):** the direct reaction torque on link 1 (−0.68 per unit torque) makes it chatter near rest.
- **sign(dθ1 + dθ2):** in simulation it pumps far more slowly.

## How the network implements it

- **Layer 1, unit 0:** h1_0 = tanh(20·dθ2). It reads only input 5 and has zero bias.
- **Layer 2, unit 0:** h2_0 = tanh(5·h1_0). All other inputs to this unit are zeroed and its bias is 0, so its sign equals sign(dθ2).
- **Output layer:**
  - W3 row 0 is set to (−1, 0, +1). Every other W3 row is zeroed.
  - b3 = (0, −1, 0), so the zero-torque action never wins.
  - When dθ2 > 0 the policy picks action 2 (+1). When dθ2 < 0 it picks action 0 (−1).

EDITS:
W1[0,0] = 0
W1[1,0] = 0
W1[2,0] = 0
W1[3,0] = 0
W1[4,0] = 0
W1[5,0] = 20
b1[0] = 0
W2[0,0] = 5
W2[1,0] = 0
W2[2,0] = 0
W2[3,0] = 0
W2[4,0] = 0
W2[5,0] = 0
W2[6,0] = 0
W2[7,0] = 0
W2[8,0] = 0
W2[9,0] = 0
W2[10,0] = 0
W2[11,0] = 0
W2[12,0] = 0
W2[13,0] = 0
W2[14,0] = 0
W2[15,0] = 0
W2[16,0] = 0
W2[17,0] = 0
W2[18,0] = 0
W2[19,0] = 0
W2[20,0] = 0
W2[21,0] = 0
W2[22,0] = 0
W2[23,0] = 0
W2[24,0] = 0
W2[25,0] = 0
W2[26,0] = 0
W2[27,0] = 0
W2[28,0] = 0
W2[29,0] = 0
W2[30,0] = 0
W2[31,0] = 0
W2[32,0] = 0
W2[33,0] = 0
W2[34,0] = 0
W2[35,0] = 0
W2[36,0] = 0
W2[37,0] = 0
W2[38,0] = 0
W2[39,0] = 0
W2[40,0] = 0
W2[41,0] = 0
W2[42,0] = 0
W2[43,0] = 0
W2[44,0] = 0
W2[45,0] = 0
W2[46,0] = 0
W2[47,0] = 0
W2[48,0] = 0
W2[49,0] = 0
W2[50,0] = 0
W2[51,0] = 0
W2[52,0] = 0
W2[53,0] = 0
W2[54,0] = 0
W2[55,0] = 0
W2[56,0] = 0
W2[57,0] = 0
W2[58,0] = 0
W2[59,0] = 0
W2[60,0] = 0
W2[61,0] = 0
W2[62,0] = 0
W2[63,0] = 0
b2[0] = 0
W3 row 0  -1 0 1
W3 row 1  0 0 0
W3 row 2  0 0 0
W3 row 3  0 0 0
W3 row 4  0 0 0
W3 row 5  0 0 0
W3 row 6  0 0 0
W3 row 7  0 0 0
W3 row 8  0 0 0
W3 row 9  0 0 0
W3 row 10  0 0 0
W3 row 11  0 0 0
W3 row 12  0 0 0
W3 row 13  0 0 0
W3 row 14  0 0 0
W3 row 15  0 0 0
W3 row 16  0 0 0
W3 row 17  0 0 0
W3 row 18  0 0 0
W3 row 19  0 0 0
W3 row 20  0 0 0
W3 row 21  0 0 0
W3 row 22  0 0 0
W3 row 23  0 0 0
W3 row 24  0 0 0
W3 row 25  0 0 0
W3 row 26  0 0 0
W3 row 27  0 0 0
W3 row 28  0 0 0
W3 row 29  0 0 0
W3 row 30  0 0 0
W3 row 31  0 0 0
W3 row 32  0 0 0
W3 row 33  0 0 0
W3 row 34  0 0 0
W3 row 35  0 0 0
W3 row 36  0 0 0
W3 row 37  0 0 0
W3 row 38  0 0 0
W3 row 39  0 0 0
W3 row 40  0 0 0
W3 row 41  0 0 0
W3 row 42  0 0 0
W3 row 43  0 0 0
W3 row 44  0 0 0
W3 row 45  0 0 0
W3 row 46  0 0 0
W3 row 47  0 0 0
W3 row 48  0 0 0
W3 row 49  0 0 0
W3 row 50  0 0 0
W3 row 51  0 0 0
W3 row 52  0 0 0
W3 row 53  0 0 0
W3 row 54  0 0 0
W3 row 55  0 0 0
W3 row 56  0 0 0
W3 row 57  0 0 0
W3 row 58  0 0 0
W3 row 59  0 0 0
W3 row 60  0 0 0
W3 row 61  0 0 0
W3 row 62  0 0 0
W3 row 63  0 0 0
b3 0 -1 0
END_EDITS