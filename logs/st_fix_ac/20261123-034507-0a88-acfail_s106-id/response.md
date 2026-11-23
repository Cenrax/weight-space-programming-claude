DIAGNOSIS: The net outputs action 2 (+1 torque) on all 500 steps, whatever the state. A constant torque only shifts the rest pose and does no net work over a cycle, so no energy builds up. The links just wobble near the bottom.

## Why it fails

- **The trace.** Action 2 is chosen 500 out of 500 times. Throughout the episode cos_t1 stays above 0.97, so link 1 never swings more than about 13°. Meanwhile sin_t2 sits at a positive offset (about +0.1 to +0.5), which is just the shifted rest angle that a constant +1 torque produces.
- **Why constant torque can't help.** The motor's power input is τ·dθ2. With τ fixed at +1, the energy injected over time is just τ·Δθ2. Because θ2 only oscillates, that sum stays bounded and averages to zero. No swing-up is possible.
- **The weights.** The output layer is the problem:
  - b3 already favours action 2 (+0.088 versus −0.075 for action 0).
  - Every W3 row has the same pattern: the action-2 column has the opposite sign to the action-0 and action-1 columns, with roughly the same magnitude.
  - So the action-2 logit is essentially the action-0 logit flipped, plus a constant offset. The layer-2 activations, which barely change across these states, keep landing on the action-2 side.
  - The input velocities dθ1 and dθ2 are never turned into a sign-switching torque.

## The fix: energy-pumping bang-bang control

The policy becomes τ = sign(dθ2), meaning action 2 when dθ2 > 0 and action 0 otherwise.

- **It is the greedy energy-maximising rule.** Power equals τ·dθ2, so this choice makes the energy increase rate equal to |dθ2| at every step.
- **Why not sign(dθ1)?** I linearised the dynamics around the hanging position. There are two modes:
  - a slow in-phase mode (ω ≈ 1.88 rad/s, θ2 ≈ 2.8·θ1);
  - a fast out-of-phase mode (ω ≈ 2.82 rad/s, θ2 ≈ −1.79·θ1).
  
  sign(dθ1) would pump only the slow mode, and it would damp the fast one. The slow mode grows only about 0.04 rad/s of amplitude per second, which is far too slow for 100 steps. sign(dθ2) pumps both modes, and the fast mode builds |dθ2| about 4× faster.
- **Expected time.** By this estimate, the roughly 25 J needed should be reached in about 50 steps. Once the energy is that high, the chaotic swinging should carry the tip above the line well within 100 steps. I could not run the environment, so this is a reasoned estimate, not a tested result.

## How the network implements it

- **Layer 1, unit 0:** h1₀ = tanh(10·dθ2). All other inputs to it are set to zero, as is its bias.
- **Layer 2, unit 0:** h2₀ = tanh(5·h1₀). Every other incoming weight to it is zeroed, and its bias is zeroed.
- **Output layer:**
  - W3 row 0 is set to [−1, 0, 1].
  - All other W3 rows are set to zero, and b3 is set to zero.
  - So the logits are (−h2₀, 0, h2₀): action 2 is chosen when dθ2 > 0 and action 0 when dθ2 < 0.

EDITS:
W1[0,0] = 0.0
W1[1,0] = 0.0
W1[2,0] = 0.0
W1[3,0] = 0.0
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
W3 row 0  -1.0 0.0 1.0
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