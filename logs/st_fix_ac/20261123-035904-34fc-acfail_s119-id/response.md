DIAGNOSIS: The output layer makes the +1-torque logit win in every state, so the policy always picks action 2. A constant torque only bends link 2 to a fixed offset and puts no net energy into the swing, so the tip never gets near the goal height.

## Why it fails

**The output layer is effectively a constant.**
- In every row of W3, columns 0 and 1 are nearly equal and column 2 has the opposite sign and a slightly larger magnitude. Examples: row 0 is (−0.099, −0.100, +0.138) and row 1 is (+0.126, +0.124, −0.160).
- So, roughly, logit2 ≈ −1.3·logit0 and logit0 ≈ logit1. The network only ever compares "torque 0 or −1" against "torque +1" through one shared direction in h2.
- The bias b3 = (−0.081, −0.085, +0.101) adds about a 0.18 head start to action 2.
- For the states this policy visits, the h2 pattern keeps that shared projection on the action-2 side. The action counts confirm it: action 2 was chosen in all 500 of 500 steps.

**Constant torque cannot pump energy.**
- The power the actuator delivers to the system is dE/dt = τ·θ̇2.
- With τ ≡ +1, this integrates to roughly zero over each oscillation. The torque just holds link 2 bent at a static offset.
- The trace shows exactly that: sin_t2 hovers around +0.1 to +0.5 (a permanent bend). Link 1 never swings beyond |sin_t1| ≈ 0.23, and |dt1| stays below 0.42.
- The amplitude never grows, so the episode always ends by truncation at −500.

## The fix: an energy-pumping controller

The fix is bang-bang energy pumping: τ = sign(θ̇2). Because dE/dt = τ·θ̇2, this choice maximises the instantaneous energy input and never removes energy.

**Small-oscillation check.** I linearised the system around the hanging position and computed its two normal modes:
- Mode 1: θ2 ≈ 2.8·θ1, with a period of about 17 steps.
- Mode 2: θ2 ≈ −1.8·θ1, the "whip" mode, with a period of about 11 steps.

Rule τ = sign(θ̇2) pumps both modes. By that linear estimate, it accumulates the required ~2g of energy in roughly 40 steps. A controller that pumps only the first link's swing would take about 85 steps. Once the energy exceeds the threshold, the motion becomes large and the tip crosses the goal height.

**Why it does not chatter or run away.**
- The torque reinforces θ̇2 (positive feedback), so the action does not flip back and forth every step.
- Gravity's maximum torque on link 2 (0.5g ≈ 4.9) far exceeds the actuator torque of 1, so link 2 cannot simply spin out of control near the bottom.

## Implementation

1. **Hidden unit 0 of layer 1 becomes a sign detector.** I set h1[0] = tanh(50·dt2): all its other input weights and its bias are zeroed.
2. **Hidden unit 0 of layer 2 copies it.** W2[0,0] = 30 dominates the other incoming contributions (at most a few units), so h2[0] ≈ sign(dt2).
3. **The output reads only that unit.**
   - W3 row 0 is set to (−20, 0, +20).
   - b3[1] is set to −30, so "no torque" never wins.
   - The leftover contributions from other units are at most about ±8. That is far smaller than the ±20 margin, so the result is action 2 when dt2 > 0 and action 0 when dt2 < 0.

I could not run the edited network, so this is untested. The step counts are estimates from the linearised model, not measurements.

EDITS:
W1[0,0] = 0.0
W1[1,0] = 0.0
W1[2,0] = 0.0
W1[3,0] = 0.0
W1[4,0] = 0.0
W1[5,0] = 50.0
b1[0] = 0.0
W2[0,0] = 30.0
b2[0] = 0.0
W3 row 0  -20.0 0.0 20.0
b3[0] = 0.0
b3[1] = -30.0
b3[2] = 0.0
END_EDITS