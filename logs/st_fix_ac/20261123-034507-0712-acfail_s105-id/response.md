DIAGNOSIS: The output ignores the state, so logit2 > logit0 always and it applies +1 torque at every step. Constant torque only shifts the equilibrium, and its work τ·Δθ2 is bounded, so no energy is pumped and the links just wobble near the bottom.

## Why it fails

**The trace shows a constant-torque response.** The policy chose action 2 on all 500 steps. Under a constant torque of +1, the linearised Acrobot has a new static equilibrium:
- θ1 ≈ −0.07 and θ2 ≈ +0.27.
- The trace oscillates around exactly this point: sin_t2 stays between 0 and 0.56, centred near 0.27, and sin_t1 stays between −0.23 and +0.08, centred near −0.07.
- The amplitude never grows.

**Why no energy is added.** The power the actuator puts in is τ·dθ2. With τ fixed, the work done equals τ·(θ2 − θ2₀), which stays bounded. So the system never gains energy. Reaching the target takes about 25 J above the hanging position.

**What the weights show.**
- **No real state dependence.** Every unit in W3 has columns 0 and 1 with one sign and column 2 with the opposite sign. So the decision reduces to sign(Σ_j c_j·h2_j), and the state-dependent part never changes that sign.
- **Constant bias toward action 2.**
  - b2 is aligned with the column-2 sign of W3. For example, unit 0 has b2 = +0.110 and W3 = (−.106, −.119, +.158). Unit 2 has b2 = −0.097 and W3 = (+.086, +.108, −.145).
  - b3 favours action 2 (+0.113 versus −0.080 and −0.084).
- **Weak velocity inputs.** The velocity rows W1 rows 4 and 5 are small, around 0.1–0.3. With velocities of at most about 0.8, they never move the logits enough to flip the decision.

## The fix: greedy energy pumping

Total mechanical energy changes as dE/dt = τ·dθ2. The fastest way to add energy is therefore to push in the direction of dθ2. This is the classic energy-greedy or passivity swing-up. To my recollection, it is close to minimum-time for Sutton's acrobot; I have not checked this in simulation.

The torque itself pushes dθ2 in its own direction. This gives positive feedback, so the policy holds the torque through each half-swing instead of chattering. The energy gained per half-swing is about the full θ2 excursion, so the swing amplitude grows on every cycle.

Because the environment uses 0.2 s steps, I add a half-step look-ahead from the linearised free θ2 acceleration (ddθ2 ≈ 4.8·θ1 − 5.3·θ2). The one-step-greedy rule then becomes:

**torque = sign( dθ2 + 0.5·sin θ1 − 0.5·sin θ2 )**

The −sin θ2 term is a mild restoring term that discourages runaway folding of the second link.

## Implementation

1. **Layer 1, unit 0** computes tanh(10·s), where s = dθ2 + 0.5·sin θ1 − 0.5·sin θ2. Its other input weights and its bias are set to zero.
2. **Layer 2, unit 0** computes tanh(10·h1_0). All other inputs to it and its bias are zeroed.
3. **Output.**
   - Only unit 0 feeds the logits, with weights (−1, 0, +1).
   - All other W3 rows are zeroed.
   - b3 = (0, −1, 0), so action 1 is never chosen.
   - The result is action 2 when s > 0 and action 0 otherwise.

EDITS:
W1[0,0] = 0.0
W1[1,0] = 5.0
W1[2,0] = 0.0
W1[3,0] = -5.0
W1[4,0] = 0.0
W1[5,0] = 10.0
b1[0] = 0.0
W2[0,0] = 10.0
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
W3 row 0  -1.0 0.0 1.0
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
b3  0.0 -1.0 0.0
END_EDITS