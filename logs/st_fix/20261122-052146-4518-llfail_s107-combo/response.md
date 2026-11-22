DIAGNOSIS: The net learned to hover, not land. Its main-engine logit mostly regulates vertical speed toward zero and ignores altitude, so the lander sits at y≈0.6 firing main 58% of the time until the 1000-step timeout.

## Why it fails

**What the trace shows**
- y falls from 1.40 to only 0.58 over 1000 steps.
- vy stays near zero the whole time (about −0.01 to −0.06).
- The legs never touch, so the +100 landing bonus is never earned.
- The action mix is 582 main, 215 left, 203 right. The policy keeps braking (main) and wiggling (side engines) at constant height and slowly drifts sideways. The return of −40 is just the accumulated fuel cost and shaping noise.

**What the weights show**
- **Altitude is nearly invisible.** Altitude enters through W1 row 1 (y), and those weights are all small (|w| ≤ 0.36).
- **Vertical speed dominates.** vy (W1 row 3) has much larger weights, up to 0.75, spread over many units (e.g. units 10, 11, 19, 30, 38, 45).
- **The main logit is a vy-regulator.** The main-engine column of W3 (column 2, e.g. rows 1, 2, 7, 14, 18, 23, 66, 67), plus the bias b3[2] = +0.10, turns the network into a vy ≈ 0 controller.
- **No term asks for a descent rate tied to height.** Nothing makes the policy want to go down faster when it is high and slower when it is low, which is what landing requires. So it settles into a hover equilibrium wherever it happens to be.

## The fix

I repurpose a few hidden units to implement the classic Gymnasium heuristic lander almost exactly, and zero out every other unit. Unused layer-1 units get zero weights and zero bias, so they output exactly 0. With b2 = 0, all unused layer-2 units are also exactly 0.

**Layer 1**
- **u0 = tanh(1.25x + 2.5vx).** This gives the angle target 0.4·u0, which is a smooth version of clip(0.5x + vx, ±0.4).
- **u1 = tanh(0.1·(−0.5·angle − angvel)).** Small weights keep this in the linear range.
- **u2 = tanh(0.1·(−0.5y − 0.5vy)).** Also linear.
- **u3 = tanh(2x − 0.5) and u4 = tanh(2x + 0.5).** Their difference gives an even function F(x) = u3 − u4 + 2·tanh(0.5), which approximates |x|. I use hover_targ ≈ 0.6·F.
- **u5 = tanh(5·(legL + legR)).** This is a leg-contact flag.

**Layer 2** (shared scale β = 0.2, linear regime)
- **v0 = tanh(0.2·angle_todo),** where angle_todo = 0.2·u0 + 10·u1.
- **v1 = tanh(0.2·hover_todo),** where hover_todo = 10·u2 + 0.3·(u3 − u4) + 0.277.
- **v2 = tanh(2·u5).**

**Logits**
- Do nothing: 0.01 + v2. Here 0.01 = tanh(0.2 × 0.05) reproduces the heuristic's 0.05 threshold.
- Left engine: v0.
- Main engine: v1.
- Right engine: −v0.

Because tanh is monotone and odd, and all three control logits share the same β, the argmax reproduces the heuristic's decisions:
- Main fires when hover_todo > |angle_todo| and hover_todo > 0.05.
- Otherwise the right engine fires if angle_todo < −0.05, and the left engine if angle_todo > 0.05.
- On leg contact, the do-nothing logit jumps to about 0.97 and dominates, so the lander settles and goes to sleep.

The resulting controller descends at a speed proportional to height, steers toward x = 0, stays higher when off-centre, and lands on the pad.

EDITS:
W1 row 0  1.25 0 0 2 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 -0.1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 -0.5 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  0.04 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  0 0.06 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  0 -0.06 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  0 0 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  0 0.05545 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 1 0 -1
W3 row 1  0 0 1 0
W3 row 2  1 0 0 0
b3  0.01 0 0 0
END_EDITS