**DIAGNOSIS:** Vertical channel is a vy≈0 velocity-hold, not an altitude controller: b3[2]=0.102 is the largest output bias and vy-driven units (W1[3,8]=-0.752, W1[3,54]=-0.652, W1[3,62]=0.663) raise the main-engine logit whenever vy<≈-0.05, so it hovers (y 1.4→0.58 in 1000 steps, never lands).

## 1. Why the current network fails

- **It never descends.** In the trace, from t≈40 on, vy never goes below about -0.09: as soon as vy ≤ -0.05 the greedy action flips to 2 (t=160–180, 210–230, 260–280, …) and as soon as vy ≈ 0 it flips to the side engines (t=190–200, 240–250, 430–460). The lander loses only ~0.0008 of y per step and is still at y=0.58 when the 1000-step limit truncates the episode (return −40, legs never touch).
- **Where that comes from.** The main-engine logit has the largest output bias (b3[2]=+0.102 vs −0.095, −0.016, −0.007) and is fed by many first-layer units with large negative vy weights (W1 row 3: −0.752 to unit 8, −0.652 to unit 54, −0.586 to 41, …) routed through hidden-2 units such as 32, 34, 47 (W3[·,2] = 0.293, 0.261, 0.273). The y input (W1 row 1) is small everywhere (|w|≤0.36) and essentially does not reach the main-engine logit, so the network implements "keep vy ≈ 0" with no notion of altitude or of a landing target. There is also no useful leg-contact logic (rows 6/7 of W1 are small and random) since the policy never reaches the ground.
- **Horizontal control is weak and slow.** With vx=+0.58 at t=0 the lander drifts to x=0.64 (t=180) and takes ~700 steps to crawl back; the angle target it chooses is only ~0.2 rad and the side engines fire 418 times in a chattering pattern. Even if it descended, it would likely touch down far from the pad.

## 2. The fix: re-wire the net into a hand-designed lander controller

I repurpose 7 hidden units in layer 1 and 4 in layer 2 (all other units are silenced: their W1 columns/biases are 0, so they output exactly 0, and the unused layer-2 units have zero W3 rows). The controller is the classic LunarLander heuristic (target angle from x and vx, target altitude from |x|, bang-bang via argmax), with slightly retuned gains and a soft descent.

**Layer 1 (features):**
- u0 = tanh(2x + 2.5vx) → soft-clipped angle target (0.45·u0 ≈ clip(0.8x + vx, ±0.45))
- u1 = tanh(0.25θ + 0.25ω) → angle/rate term (4·u1 ≈ θ + ω)
- u2 = tanh(0.25y + 0.5vy) → altitude/descent term (2·u2 ≈ 0.5y + vy)
- u3 = tanh(3x − 0.7), u4 = tanh(−3x − 0.7) → an even "bowl": 0.6(u3+u4)+0.725 ≈ 0.5·h(x), the altitude target h(x) ≈ 0 for |x|<0.1, 0.3 at |x|=0.2, 1.1 at |x|=0.5
- u5 = tanh(4·legL + 4·legR) → "any leg touching" (≈1 or 0)
- u6 = tanh(vy) → vy for the contact gate

**Layer 2:**
- v0 = tanh(0.45u0 − 4u1) ≈ tanh(A), A = (angle_target − θ) − ω
- v1 = tanh(0.6u3 + 0.6u4 + 0.725 − 2u2) ≈ tanh(H), H = 0.5(h(x) − y) − vy
- v2 = tanh(4u5) ≈ leg indicator
- v3 = tanh(80u5 − 40u6 − 84) → +1 only if a leg touches AND vy < −0.11, else −1

**Output logits:** L0 = 0.05 (idle), L1 = v0 − 3v2 (left engine, raises angle), L2 = v1 − 1.5v2 + v3 + 1 (main), L3 = −v0 − 3v2 (right engine, lowers angle).

Because tanh is monotone, argmax over {0.05, tanh(A), tanh(H), tanh(−A)} is exactly the heuristic's rule: fire the main engine if H is the largest and > 0.05, otherwise fix the angle if |A| > 0.05, otherwise do nothing. Signs were checked against the physics: action 1 applies a CCW torque (angle increases), positive angle makes the main engine push toward −x, and angle_target = 0.8x + vx therefore steers back to x=0. The vertical rule H>0.05 makes the lander follow vy ≈ −0.5(y − h) − 0.05: it brakes within ~8 steps of the start, descends exponentially (≈90-step time constant), hovers at y ≈ h(x) − 0.1 while |x| is large (so it cannot touch down outside |x|≈0.11), and touches the pad at |vy| ≈ 0.02–0.05 with near-zero tilt. On leg contact v2≈1 kills both side-engine logits (−3) and the main-engine logit (−0.5 net) so the lander simply settles and Box2D puts it to sleep (+100); v3 re-enables one or two main-engine pulses only if it is still falling faster than −0.11, as the heuristic does. Verified by hand on the t=0 state of the trace (x=0.006, vx=0.578, vy=−0.528): logits ≈ (0.05, 0.32, −0.40, −0.32) → action 1 (tilt to brake the rightward drift), and on a resting state (legs 1,1, vy=0): logits ≈ (0.05, −2.98, −1.49, −3.02) → action 0.

EDITS:
W1 row 0  2.0 0 0 3.0 -3.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0.5 0 0 0 1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0