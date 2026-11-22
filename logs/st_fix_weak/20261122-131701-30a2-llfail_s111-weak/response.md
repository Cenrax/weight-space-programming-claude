DIAGNOSIS: The net acts as a vy≈0 hover regulator. Main fires 73% of steps to hold y≈0.8–0.95, with no altitude-error drive to descend and too little x/vx authority to re-center (x drifts to 0.76). It hovers off-pad until the 1000-step timeout.

## Why it fails

**What the trace shows.** In the first 80 steps the lander drifts right (vx≈+0.6 to +0.8) to x≈0.56. By then its descent has already been arrested at y≈0.97. After that, vy stays within ±0.03 for the rest of the episode. Altitude creeps from 0.95 to 0.80 over 900 steps. The lander never comes near the ground, and x wanders between 0.3 and 0.76. The action counts are 727 main burns against about 270 side burns. The episode ends by truncation, and the shaping penalty for distance and fuel adds up to −103.

**Which weights produce this.** The main-engine logit is effectively a reflex on vy:
- The strongest first-layer weights are on input 3, vy. Examples are W1[3,62]=0.90, W1[3,40]=0.73, W1[3,30]=0.66, W1[3,61]=0.64 and W1[3,47]=0.61.
- In contrast, the y-input weights (row 1) are all small, at most about 0.39.
- b3[2]=+0.101 further biases the output toward main.

So the network fires main whenever vy dips slightly below zero, wherever the lander is. It has no term saying "you are high above the pad, so go down", and the x/vx path is too weak to steer it back. With the 20% weaker engine, holding altitude takes about 73% main duty, which reinforces the endless hover.

## The fix: hard-code a retuned version of Gymnasium's heuristic lander

I zero every first-layer unit except units 0–7, so units 8–63 output exactly tanh(0)=0. Units 0–7 compute these features:

| Unit | Formula | Approximates |
|---|---|---|
| u0 | tanh(1.25x + 2.5vx) | angle target = 0.4·u0, a smooth clip of 0.5x+vx to ±0.4 |
| u1 | tanh(0.5·angle) | angle ≈ 2·u1 |
| u2 | tanh(0.5·ang_vel) | ang_vel ≈ 2·u2 |
| u3 | tanh(0.5y) | y ≈ 2·u3 |
| u4 | tanh(0.5vy) | vy ≈ 2·u4 |
| u5 + u6 | tanh(3x−1.5) + tanh(−3x−1.5), an even "bump" | a hover target that grows with \|x\| |
| u7 | tanh(3·(legL+legR)) | leg contact |

Three second-layer units carry the control signals:
- **Angle unit, h2[0]** = tanh(4·at), where at = 0.5·(angle target − angle) − ang_vel.
- **Hover unit, h2[1]** = tanh(4·ht), where ht = 0.25·(target + 0.1 − y) − 0.5·vy.
  - The y gain is halved from the heuristic's 0.5. That makes the commanded descent speed about −0.5·y.
  - The weaker engine gives only about 4 m/s² of net deceleration, and this gain keeps the required deceleration within that limit. The original gain would crash.
  - The +0.1 offset keeps a slow final descent of about 0.4 m/s near y=0.
- **Leg unit, h2[2]** = tanh(3·u7).

The logits are set as follows, with c = tanh(0.2):
- L0 = 0
- L1 = T_a − c − 5·leg
- L2 = T_h − c − 5·leg
- L3 = −T_a − c − 5·leg

Because tanh is monotonic and odd, the argmax reproduces the heuristic's decision rule:
- Fire main if ht > |at| and ht > 0.05.
- Otherwise fire right if at < −0.05, or left if at > 0.05.
- Otherwise do nothing.

Any leg contact shuts off all engines, so the lander can settle and go to sleep. The lander tilts toward the pad, brakes its lateral speed, hovers higher while |x| is large, and descends gently once centered. I have not been able to run this; the behaviour above is reasoned from the dynamics.

EDITS:
W1 row 0  1.25 0 0 0 0 3.0 -3.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 0 0 3.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 0 0 3.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 0 0 -1.5 -1.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2[0,0] = 0.8
W2[1,0] = -4.0
W2[2,0] = -8.0
W2[3,0] = 0
W2[4,0] = 0
W2[5,0] = 0
W2[6,0] = 0
W2[7,0] = 0
W2[0,1] = 0
W2[1,1] = 0
W2[2,1] = 0
W2[3,1] = -2.0
W2[4,1] = -4.0
W2[5,1] = 0.5
W2[6,1] = 0.5
W2[7,1] = 0
W2[0,2] = 0
W2[1,2] = 0
W2[2,2] = 0
W2[3,2] = 0
W2[4,2] = 0
W2[5,2] = 0
W2[6,2] = 0
W2[7,2] = 3.0
b2[0] = 0
b2[1] = 1.005
b2[2] = 0
W3 row 0  0 1.0 0 -1.0
W3 row 1  0 0 1.0 0
W3 row 2  0 -5.0 -5.0 -5.0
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
b3  0 -0.1974 -0.1974 -0.1974
END_EDITS