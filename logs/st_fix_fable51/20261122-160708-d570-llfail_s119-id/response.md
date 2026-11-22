DIAGNOSIS: Policy is a hover-regulator: it fires main engine whenever vy dips slightly below 0 (vy-dominated layer 1, b3[2]=+0.10 favours action 2), so it never descends (y 1.15→0.83 in 900 steps), and x-gain is too weak (drifts to x=0.65); times out at 1000 steps.

## Why the current network fails

The trace shows the classic "hovering" local optimum:

- From t≈40 onward vy stays in roughly [-0.05, +0.04] for 950 steps; y only creeps from 1.15 to 0.83. The lander never reaches the ground, so it never gets the +100 landing bonus and the episode is truncated at 1000 steps (return −63.8).
- The main engine is used 578/1000 steps. Whenever vy goes a little negative (e.g. t=160–200, vy≈−0.03…−0.05) the action is 2, and as soon as vy≥0 it switches to side thrusters (t=50, 90, 120–140, 180…). That is a vy→0 regulator, not a descent controller.
- Structurally: the vy input row (W1 row 3) carries by far the largest first-layer weights (|w| up to 0.84, e.g. W1[3,54]=0.837, W1[3,42]=0.687, W1[3,11]=−0.573, W1[3,1]=−0.543), so the hidden representation is dominated by vy; the output bias b3[2]=+0.102 is the largest and positive (do-nothing b3[0]=−0.079), tilting ties toward the main engine. The x row (W1 row 0) has only small weights (≤0.45), so the lateral loop is weak: with initial vx=+0.58 the lander drifts out to x=0.65 (t=180) and needs ~800 steps to drift back to 0.19. Nothing in the network lowers the vy set-point as y decreases, and nothing cuts the engines on leg contact.

## The fix: rewrite the network as an explicit PD landing controller

I repurpose 7 units in layer 1, 3 units in layer 2, zero every other path (all of W1/b1 so unused layer-1 units output exactly tanh(0)=0, all of W3 so unused layer-2 units are ignored), and build the following controller (the structure of the gymnasium heuristic, with gentler gains):

Layer 1 (u_j = tanh(·)):
- u0 = tanh(3.0·x + 3.6·vx) → soft-clipped target angle θ* = 0.35·u0 (tilt toward the pad / against vx; max ±0.35 rad)
- u1 = tanh(0.8·θ + ω̂) (angle PD term, near-linear)
- u2 = tanh(5x−1), u3 = tanh(5x+1) → f(x)=1.523+u2−u3 ≈ smooth |x| (0 at x=0, ≈1.4 at |x|≥0.5); gives a hover-height set-point h = 0.3·f(x) so the lander waits at altitude until it is over the pad (lands only when |x|≲0.12)
- u4 = tanh(0.5·y) ≈ 0.5y, u5 = tanh(0.5·vy) ≈ 0.5vy
- u6 = tanh(10·legL + 10·legR − 5) = −1 in flight, +1 on leg contact

Layer 2:
- H1 = tanh(0.056·u0 − 0.2·u1) ≈ 0.2·[0.8(θ*−θ) − ω̂] (angle_todo)
- H2 = tanh(0.3u2 − 0.3u3 − 1.0u4 − 2.0u5 + 0.397) ≈ h(x) − 0.5y − vy − 0.06 (hover_todo: fire main when vy is below the descent profile −(0.5y+0.06)+h(x); touchdown speed ≈ −0.06…−0.09 obs ≈ 0.5 m/s)
- HL = tanh(3·u6) = ∓0.995 (leg gate)

Output (argmax; L0 ≡ 0):
- L1 = 10·H1 − 0.1 − 6·HL − 5.970 → fire left engine (raises θ) when angle_todo > 0.05
- L3 = −10·H1 − 0.1 − 6·HL − 5.970 → fire right engine when angle_todo < −0.05
- L2 = 10·H2 − 0.05 − 6·HL − 5.970 → main engine when hover_todo > 0 and larger than |angle term| (main gets priority unless the angle is badly off)
- In flight −6·HL−5.970 = 0; on leg contact it is ≈ −12, so all engines cut and the lander settles and goes to sleep (+100).

Sign conventions were checked against the source: action 1 applies −x force above the CoM → CCW torque (θ increases); main thrust at θ>0 pushes toward −x; x>0 ⇒ θ*>0 ⇒ action 1 ⇒ thrust pushes left toward the pad. The lateral loop is overdamped (τ≈120 steps), the angle loop settles in ~25 steps, the descent from y=1.4 takes ~230 steps, so landing comfortably precedes the 1000-step limit. Checked on the trace's first state (vx=+0.58): the new net outputs action 1 (tilt to brake the rightward drift) and does not fire main until vy < ≈−0.7 at that altitude.

EDITS:
W1 row 0  3.0 0 5.0 5.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 0 0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  3.6 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 0 0 0 0.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 0.8 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 0 0 0 10.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 0 0 0 10.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 -1.0 1.0 0 0 -5.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0  0.056 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1  -0.2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2  0 0.3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3  0 -0.3 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 4  0 -1.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 5  0 -2.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 6  0 0 3.0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2  0 0.397 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W3 row 0  0 10.0 0 -10.0
W3 row 1  0 0 10.0 0
W3 row 2  0 -6.0 -6.0 -6.0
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
b3  0 -6.0703 -6.0203 -6.0703
END_EDITS