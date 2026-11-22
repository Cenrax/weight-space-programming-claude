DIAGNOSIS: The policy always picks action 2 (push right), whatever the velocity. Constant right thrust can't beat gravity on the right slope, so the car just swings between about −0.47 and −0.30 and never builds energy. Fix: push in the direction of the velocity.

## Why it fails

**What the trace shows.** All 200 actions are action 2. The car settles into a fixed oscillation:
- It peaks near x ≈ −0.297, at t = 40, 115 and 190.
- It bottoms out near x ≈ −0.47, at t = 0, 75 and 150.
- The speed never exceeds about 0.0073.

Constant right thrust only shifts the car's equilibrium point to the right. It cannot add energy. Mountain Car needs energy pumping: push right when moving right, push left when moving left.

**What the weights show.** The output layer W3 is nearly rank-1. Every row has the form ≈ c·[1, 0.53, −1.3], with c ≈ ±0.1. So the logit gap (logit2 − logit0) is about −2.3 × the projection of h2 onto a single direction. The bias b3 also favours action 2 (0.125 vs −0.095).

The inputs barely feed that direction:
- Velocity is about 0.007 at most, and its first-layer weights W1 row 1 are only ~0.1–0.4.
- So the velocity term in the first-layer pre-activations is about 0.003 or less.
- Position spans only −0.47 to −0.30 and its weights are also ~0.1–0.4, so its contribution varies by only ~0.05.
- The resulting h2 projection never flips sign, and argmax stays at 2 everywhere along the trajectory.

The network effectively ignores velocity, which is the one signal the task needs.

## The fix

I implement the classic policy: action = 2 if v > 0, else 0. I build it as a clean one-unit pathway through the network.

1. **Hidden layer 1, unit 0.** Set W1[0,0] = 0, W1[1,0] = 10000 and b1[0] = 0. Then h1₀ = tanh(10000·v), which is approximately sign(v) for |v| > 1e-4.
2. **Hidden layer 2, unit 0.**
   - Zero every weight W2[i,0] for i ≠ 0.
   - Set W2[0,0] = 100 and b2[0] = −0.5.
   - Then h2₀ = tanh(100·h1₀ − 0.5), which is ±1 according to the sign of v.
   - At exactly v = 0 (the episode start, or after a wall hit), h2₀ = tanh(−0.5) < 0, so the car pushes left.
3. **Output layer.**
   - Set W3 row 0 = [−100, 0, 100] and zero all other W3 rows.
   - Set b3 = 0.
   - Then logits = h2₀·[−100, 0, 100], giving action 2 when v > 0 and action 0 when v ≤ 0.

I reasoned this through rather than testing it, but the policy is well understood. Pushing with the velocity pumps energy every half-swing and normally reaches the flag in roughly 85–125 steps from any start in [−0.6, −0.4].

Starting with a left push is safe. At the left wall (x = −1.2, v = 0), a left push still yields v ≈ +0.0012, because gravity outweighs the thrust there. So the policy switches to pushing right on the next step and cannot get stuck.

EDITS:
W1[0,0] = 0.0
W1[1,0] = 10000.0
b1[0] = 0.0
W2[0,0] = 100.0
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
W2[64,0] = 0.0
W2[65,0] = 0.0
W2[66,0] = 0.0
W2[67,0] = 0.0
W2[68,0] = 0.0
W2[69,0] = 0.0
W2[70,0] = 0.0
W2[71,0] = 0.0
b2[0] = -0.5
W3 row 0 -100.0 0.0 100.0
W3 row 1 0 0 0
W3 row 2 0 0 0
W3 row 3 0 0 0
W3 row 4 0 0 0
W3 row 5 0 0 0
W3 row 6 0 0 0
W3 row 7 0 0 0
W3 row 8 0 0 0
W3 row 9 0 0 0
W3 row 10 0 0 0
W3 row 11 0 0 0
W3 row 12 0 0 0
W3 row 13 0 0 0
W3 row 14 0 0 0
W3 row 15 0 0 0
W3 row 16 0 0 0
W3 row 17 0 0 0
W3 row 18 0 0 0
W3 row 19 0 0 0
W3 row 20 0 0 0
W3 row 21 0 0 0
W3 row 22 0 0 0
W3 row 23 0 0 0
W3 row 24 0 0 0
W3 row 25 0 0 0
W3 row 26 0 0 0
W3 row 27 0 0 0
W3 row 28 0 0 0
W3 row 29 0 0 0
W3 row 30 0 0 0
W3 row 31 0 0 0
W3 row 32 0 0 0
W3 row 33 0 0 0
W3 row 34 0 0 0
W3 row 35 0 0 0
W3 row 36 0 0 0
W3 row 37 0 0 0
W3 row 38 0 0 0
W3 row 39 0 0 0
W3 row 40 0 0 0
W3 row 41 0 0 0
W3 row 42 0 0 0
W3 row 43 0 0 0
W3 row 44 0 0 0
W3 row 45 0 0 0
W3 row 46 0 0 0
W3 row 47 0 0 0
W3 row 48 0 0 0
W3 row 49 0 0 0
W3 row 50 0 0 0
W3 row 51 0 0 0
W3 row 52 0 0 0
W3 row 53 0 0 0
W3 row 54 0 0 0
W3 row 55 0 0 0
W3 row 56 0 0 0
W3 row 57 0 0 0
W3 row 58 0 0 0
W3 row 59 0 0 0
W3 row 60 0 0 0
W3 row 61 0 0 0
W3 row 62 0 0 0
W3 row 63 0 0 0
W3 row 64 0 0 0
W3 row 65 0 0 0
W3 row 66 0 0 0
W3 row 67 0 0 0
W3 row 68 0 0 0
W3 row 69 0 0 0
W3 row 70 0 0 0
W3 row 71 0 0 0
b3 0 0 0
END_EDITS