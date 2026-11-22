DIAGNOSIS: The net hovers instead of landing. It fires main 73% of steps, holding vy≈0 at y≈0.6–0.95, and it under-corrects vx, so it drifts to x≈0.9. It never descends to the pad and times out at 1000 steps (−88). I replace it with a hand-built, weak-engine-safe heuristic.

**Why it fails**

- **It holds altitude instead of descending.** From about t=60 onward vy stays in roughly [−0.05, +0.03], and the policy still picks action 2 (727 of 1000 steps). Examples: t=80 (vy=−0.006), t=420 (vy=−0.003), t=900 (vy=−0.015).
- **Where this behaviour comes from in the weights.** The main-engine logit gets a positive bias, b3[2]=+0.105. The vy input row W1 row 3 has large weights (about ±0.45–0.68) into many units, for example units 2, 4, 10, 24, 39 and 48. Through W3 column 2 this produces "fire whenever vy is even slightly negative", which amounts to a descent-velocity setpoint near zero. With the 20% weaker engine (thrust-to-weight ≈1.4), the main engine's average thrust at that duty roughly balances gravity, so the lander floats with almost no descent.
- **Horizontal control is too weak.** The initial vx=+0.58 is braked only slowly; the tilt peaks at 0.25 rad around t=90, so the lander drifts to x≈0.9. It then creeps back at |vx|≲0.15.
- **Result.** There is no ground contact, no "not awake" termination, and the episode hits the time limit.

**The fix: rebuild the net as the Gymnasium heuristic, retuned for the weak engine**

The controller I encode:

- Target tilt: angle_targ = clip(0.5·x + vx, ±0.4). This is implemented as 0.4·tanh(1.25x + 2.5vx).
- Side-engine signal: A = 0.5·(angle_targ − angle) − angvel.
- Main-engine signal: H = 0.2·(0.55|x| − y) − 0.5·vy − 0.04·contact. The y gain is 0.2 rather than the heuristic's 0.5, chosen by estimate rather than test. It sets a sink-rate curve of v ≈ −0.45h − 0.75 (world units). By my estimate, that needs at most about 2.2 u/s² of braking. The weak engine gives only about 4 u/s² net (less when tilted), and the original gain would hit the ground at about 4 u/s.
- Action rule:
  - Logits are L0 = 0, L1 = A − 0.05, L2 = H − 0.05, L3 = −A − 0.05.
  - This reproduces the heuristic's choice: fire main if H > max(|A|, 0.05), otherwise fire the side engine indicated by the sign of A.
  - When any leg touches the ground, a gate subtracts 3 from L1 and L3, so the side engines switch off and the lander can come to rest and sleep.

**Implementation**

- **Layer 1 (units 16–63 are zeroed, so they output exactly 0):**
  - U0 = tanh(1.25x + 2.5vx): the clipped target tilt.
  - U1–U4 = tanh of 0.3·angle, 0.3·angvel, 0.2·y, 0.2·vy: kept small so tanh stays close to linear.
  - U5–U14: five pairs tanh(10x ∓ 10b) with b ∈ {0.1, 0.3, 0.5, 0.7, 0.9}. Their soft steps add up to |x| ≈ 1 + 0.1·Σ(U_a − U_b).
  - U15 = tanh(legL + legR): leg contact.
- **Layer 2:** V0 = tanh(0.5·A), V1 = tanh(0.5·H), V2 = tanh(4·U15) as the contact gate.
- **Output:** the logits are 2V0, 2V1 and −2V0 minus 0.05, and the gate subtracts 3 from the side-engine logits. Because tanh is monotone and odd, the comparison between H and |A| is not distorted by the squashing.

EDITS:
W1 row 0  1.25 0 0 0 0 10 10 10 10 10 10 10 10 10 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0 0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 0.3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0 0.3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 0 0 -1 1 -3 3 -5 5 -7 7 -9 9 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2[0,0] = 0.1
W2[1,0] = -0.83333
W2[2,0] = -1.66667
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
W2[0,1] = 0
W2[1,1] = 0
W2[2,1] = 0
W2[3,1] = -0.5
W2[4,1] = -1.25
W2[5,1] = 0.0055
W2[6,1] = -0.0055
W2[7,1] = 0.0055
W2[8,1] = -0.0055
W2[9,1] = 0.0055
W2[10,1] = -0.0055
W2[11,1] = 0.0055
W2[12,1] = -0.0055
W2[13,1] = 0.0055
W2[14,1] = -0.0055
W2[15,1] = -0.02
W2[0,2] = 0
W2[1,2] = 0
W2[2,2] = 0
W2[3,2] = 0
W2[4,2] = 0
W2[5,2] = 0
W2[6,2] = 0
W2[7,2] = 0
W2[8,2] = 0
W2[9,2] = 0
W2[10,2] = 0
W2[11,2] = 0
W2[12,2] = 0
W2[13,2] = 0
W2[14,2] = 0
W2[15,2] = 4
b2[0] = 0
b2[1] = 0.055
b2[2] = 0
W3 row 0  0 2 0 -2
W3 row 1  0 0 2 0
W3 row 2  0 -3 0 -3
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
b3  0 -0.05 -0.05 -0.05
END_EDITS