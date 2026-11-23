DIAGNOSIS: Logit 2 always wins (b3[2]=+0.107 and W3 col 2 ≈ −col 0/1 for every unit), so the policy outputs a constant +torque. Constant torque does no net work per swing (∮τ·dθ2=0), so the acrobot just wobbles near the bottom for 500 steps.

## Why it fails

**The output layer cannot make a decision.** For every hidden unit j, W3[j,2] is roughly the negative of W3[j,0] and W3[j,1]. Examples:
- row 7: (0.115, 0.132, −0.179)
- row 27: (−0.098, −0.131, 0.174)

The bias b3 = (−0.070, −0.092, +0.107) also favours action 2. Near the hanging state, the layer-2 activations do not change sign as the swing reverses. So the logits never flip, and the trace shows action 2 on all 500 steps.

**A constant torque cannot add energy.** The work done by the actuated joint is dE/dt = τ·dθ2. With τ fixed at +0.7, the work over one oscillation is ∮τ dθ2 = 0. A constant torque only shifts the equilibrium. Linearising the dynamics, τ = +0.7 moves the equilibrium to θ2 ≈ +0.19 rad. That matches the trace: sin_t2 hovers around +0.1 to +0.4, |θ1| stays below about 0.17, and the velocities stay below about 0.6. The system just oscillates at the bottom until it is truncated.

## The fix: energy pumping (Spong-style swing-up)

Since dE/dt = τ·dθ2, the choice that adds the most energy at every instant is τ = +0.7·sign(dθ2): action 2 if dθ2 > 0, otherwise action 0.

From the linearised analysis near the bottom:
- The motion has a slow mode (≈1.9 rad/s, θ2 ≈ 2.8·θ1) and a fast "anti-phase" mode (≈2.8 rad/s, θ2 ≈ −1.8·θ1).
- This rule pumps both modes, and the fast mode grows quickest.
- The fast mode's θ2 amplitude grows by about 0.5 rad per cycle of roughly 11 steps.
- For a given energy, the fast mode also gives the largest swing of link 1.

The goal needs about 24.5 J above the hanging state. At the weakened torque this arrives in roughly 70–90 steps, after which the high-energy motion reaches the target height.

## How the edit implements it

1. **Layer-1 unit 0:** h1[0] = tanh(20·dθ2). All other inputs to it and its bias are set to 0.
2. **Layer-2 unit 0:** h2[0] = tanh(5·h1[0]). All other incoming weights and its bias are set to 0. This unit is effectively ≈ sign(dθ2).
3. **Output layer:** W3 row 0 = (−10, 0, +10), every other W3 row is zeroed, and b3 = 0. This gives:
   - logit2 − logit0 = 20·h2[0];
   - action 2 when dθ2 > 0 and action 0 when dθ2 < 0;
   - action 1 is never chosen except at an exact tie.

All other units are left in place but no longer affect the output.

EDITS:
W1[0,0] = 0.0
W1[1,0] = 0.0
W1[2,0] = 0.0
W1[3,0] = 0.0
W1[4,0] = 0.0
W1[5,0] = 20.0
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
b3  0.0 0.0 0.0
END_EDITS