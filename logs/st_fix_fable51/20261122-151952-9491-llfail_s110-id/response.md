DIAGNOSIS: Net is an altitude-hold/velocity-damper, not a lander: main-engine logit (b3[2]=0.114, largest bias; vy row W1[3,:] has the biggest weights) fires whenever vy<0, so it hovers at y≈1 for 1000 steps (584 main-engine steps), never descends, drifts to x=0.67, times out.

## Why it fails

Look at the trace: the lander drops from y=1.40 to y≈1.1 in the first 70 steps and then just sits there — y goes 1.09 → 0.94 over the remaining 930 steps while vy oscillates around 0 (±0.04). Legs never touch, the episode ends by truncation with −71.7. This is a hover policy.

In the weights this shows up as:

* The vy input row `W1 row 3` carries by far the largest first-layer weights (0.803, 0.701, −0.745, −0.618, 0.597, …), so most hidden units are essentially "am I falling?" detectors. The y input row (`W1 row 1`) is small (|w| ≲ 0.3) and the x row is even smaller, so altitude and horizontal position barely influence the decision.
* The output bias `b3[2] = 0.114` is the largest output bias, and many layer-2 units feed the main-engine column positively (e.g. `W3[5,2]=0.398`, `W3[29,2]=0.331`, `W3[52,2]=0.367`, `W3[47,2]=0.313`), so the default decision is "fire main engine" and only a small positive vy turns it off (actions at t=130, 150, 200, 320 are 0 exactly when vy ≥ 0).
* The side-engine logits are driven by near-random mixtures of angle/ang-vel units (`W3[7,:]`, `W3[22,:]`, `W3[58,:]` have large ±0.4 entries with no consistent x/vx dependence), so the x-drift from the initial impulse (vx=+0.58) is only corrected very slowly: x reaches 0.676 at t≈190 and is still 0.10 at t=999.

Net effect: it learned "don't crash" (keep vy≈0) but never "descend and land", and never gets near the pad.

## The fix: hand-built landing controller in the same network

I repurpose the network to implement the classic LunarLander heuristic controller:

```
angle_targ = clip(0.5*x + vx, -0.4, 0.4)
hover_targ = 0.55*|x|
angle_todo = 0.5*(angle_targ - angle) - ang_vel
hover_todo = 0.5*(hover_targ - y) - 0.5*vy
if a leg touches: angle_todo = 0, hover_todo = -0.5*vy
a = 2 if hover_todo > |angle_todo| and hover_todo > 0.05
    else 3 if angle_todo < -0.05, else 1 if angle_todo > 0.05, else 0
```

(action 1 = left engine gives positive torque / pushes left; main thrust with positive angle pushes left — consistent with this logic.)

**Layer 1 (units 0–7, all others zeroed so they output tanh(0)=0):**
L = legL + legR, gate G = 8·L (saturates tanh ⇒ gating).
* u0 = tanh(1.5x + 3vx + G) → soft clip, angle_targ ≈ 0.4·u0
* u1 = tanh(4x − 1 + G), u2 = tanh(−4x − 1 + G), u6 = tanh(−1 + G) → u1+u2−2u6 ≈ 2|x| (soft abs, exactly 0 at x=0)
* u3 = tanh(−0.1·angle − 0.2·ang_vel + G) ≈ 0.2·(−0.5·angle − ang_vel)
* u4 = tanh(−0.1y + G) ≈ −0.1y
* u5 = tanh(G) → reference for the gated units: (uk − u5) equals the linear feature when L=0 and ≈0 (≤1e‑5) when any leg touches, which implements the "legs override".
* u7 = tanh(−0.1vy) ≈ −0.1vy (not gated).

**Layer 2:**
* unit 0: A = tanh(5·angle_todo) = tanh(u0 + 25u3 − 26u5)
* unit 1: H = tanh(5·hover_todo) = tanh(0.6875u1 + 0.6875u2 − 1.375u6 + 25u4 − 25u5 + 25u7)

Since both pass through the same monotone odd tanh, `H > |A|` ⇔ `hover_todo > |angle_todo|`, and the 0.05 thresholds become tanh(0.25)=0.2449.

**Layer 3:** logit0 = 0.2449 (bias), logit1 = A, logit2 = H, logit3 = −A; all other W3 rows zero. Argmax then reproduces the heuristic's decision rule exactly. After touchdown both A and H go to ≈0 (H = tanh(−5vy) only), so once vy≈0 the policy outputs action 0, the body stops and Box2D puts it to sleep ⇒ successful termination.

EDITS:
W1 row 0  1.5 4 -4 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0 0 0 0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 0 0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0 0 -0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  8 8 8 8 8 8 8 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  8 8 8 8 8 8 8 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 -1 -1 0 0 0 -1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2[0,0] = 1
W2[1,0] = 0
W2[2,0] = 0
W2[3,0] = 25
W2[4,0] = 0
W2[5,0] = -26
W2[6,0] = 0
W2[7,0] = 0
W2[0,1] = 0
W2[1,1] = 0.6875
W2[2,1] = 0.6875
W2[3,1] = 0
W2[4,1] = 25
W2[5,1] = -25
W2[6,1] = -1.375
W2[7,1] = 25
b2[0] = 0
b2[1] = 0
W3 row 0  0 1 0 -1
W3 row 1  0 0 1 0
W3 row 2  0 0 0 0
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
b3  0.2449 0 0 0
END_EDITS