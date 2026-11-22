DIAGNOSIS: The net never commits to descending. It brakes on any small downward vy (main fired on 585 of 1000 steps) and has no real altitude or pad target. So it hovers near y≈1.0 and drifts until the 1000-step limit (return -67.7).

## Why it fails

The trace shows the problem directly:

- **Descent stalls almost immediately.** From about t=40 onward, vy sits within about ±0.04. Meanwhile y falls only from 1.14 to 0.91 over 960 steps.
- **It fires the main engine whenever it sinks.** Main is used on 58% of steps, and those steps cost 0.3 each. The side engines chatter at about 20% each.
- **It drifts toward the pad but never lands.** x wanders from 0.63 to 0.17. Neither leg ever touches the ground.

The weights point the same way:

- **Main is favoured by default.** b3[2]=+0.101 is the largest output bias.
- **vy drives the main logit hard.** The vy input (W1 row 3) is the largest input row, with weights up to 0.90 on unit 62, 0.73 on unit 40 and 0.66 on unit 30. These feed h2 units with large W3[:,2] weights.
- **Altitude barely matters.** The y input (W1 row 1) has only weak weights, at most about 0.39.

So the policy acts as a "kill vertical speed" hover controller with no altitude setpoint. It sits in the local optimum that avoids the -100 crash penalty and never lands.

## Fix: hard-code the Gymnasium heuristic lander into the network

I rewrite the network to compute the standard heuristic:

- angle_targ = clip(0.5x + vx, ±0.4)
- angle_todo = 0.5(angle_targ − angle) − ang_vel
- hover_todo = 0.5(0.55|x| − y) − 0.5vy

The output logits are:

- L0 = 0.05
- L1 = angle_todo
- L2 = hover_todo
- L3 = −angle_todo

Taking the argmax over these reproduces the heuristic's decision rule exactly: main if hover_todo > max(|angle_todo|, 0.05), otherwise a side engine past ±0.05, otherwise do nothing.

**Layer 1** (all other units are zeroed, so they output tanh(0)=0):

- u0 = tanh(1.25x + 2.5vx). Then 0.4·u0 is a soft version of the clipped angle target.
- u1 = tanh(−0.125·angle − 0.25·ang_vel). This is a linear-regime unit.
- u2 = tanh(−0.05y − 0.05vy). Also linear-regime.
- u3 = tanh(10·legL + 10·legR − 5). This is a contact detector.
- Units 4–19 approximate |x| as a staircase. Each pair is tanh(20(x−d)) − tanh(20(x+d)), with d = 0.05, 0.15, …, 0.75, giving steps of 0.1.

**Layer 2** (scaled by 0.1 so tanh stays nearly linear):

- h2_0 ≈ 0.1·angle_todo.
- h2_1 ≈ 0.1·hover_todo. Its bias of 0.022 is the constant part of the |x| staircase.
- h2_2 = tanh(5·u3), which is about ±1 for contact or no contact.

**Output layer:**

- W3 rescales h2_0 and h2_1 by 10.
- All other W3 rows are zeroed.
- On leg contact, the side-engine logits are pushed down by 10. The main logit is reduced by 0.06, so main only fires to brake a real fall; otherwise the policy does nothing.
- Without contact, these penalties are essentially zero.

The expected result is that the lander falls, then brakes. It tilts toward the pad while staying high in proportion to |x|. It descends gently onto the pad, then idles so the body can go to sleep.

EDITS:
W1 row 0  1.25 0 0 0 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 20 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1  0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2  2.5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3  0 0 -0.05 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4  0 -0.125 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5  0 -0.25 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6  0 0 0 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7  0 0 0 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b1  0 0 0 -5 -1 -3 -5 -7 -9 -11 -13 -15 1 3 5 7 9 11 13 15 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2[0,0] = 0.02
W2[0,1] = 0
W2[0,2] = 0
W2[1,0] = 0.4
W2[1,1] = 0
W2[1,2] = 0
W2[2,0] = 0
W2[2,1] = 1.0
W2[2,2] = 0
W2[3,0] = 0
W2[3,1] = 0
W2[3,2] = 5.0
W2[4,0] = 0
W2[4,1] = 0.001375
W2[4,2] = 0
W2[5,0] = 0
W2[5,1] = 0.001375
W2[5,2] = 0
W2[6,0] = 0
W2[6,1] = 0.001375
W2[6,2] = 0
W2[7,0] = 0
W2[7,1] = 0.001375
W2[7,2] = 0
W2[8,0] = 0
W2[8,1] = 0.001375
W2[8,2] = 0
W2[9,0] = 0
W2[9,1] = 0.001375
W2[9,2] = 0
W2[10,0] = 0
W2[10,1] = 0.001375
W2[10,2] = 0
W2[11,0] = 0
W2[11,1] = 0.001375
W2[11,2] = 0
W2[12,0] = 0
W2[12,1] = -0.001375
W2[12,2] = 0
W2[13,0] = 0
W2[13,1] = -0.001375
W2[13,2] = 0
W2[14,0] = 0
W2[14,1] = -0.001375
W2[14,2] = 0
W2[15,0] = 0
W2[15,1] = -0.001375
W2[15,2] = 0
W2[16,0] = 0
W2[16,1] = -0.001375
W2[16,2] = 0
W2[17,0] = 0
W2[17,1] = -0.001375
W2[17,2] = 0
W2[18,0] = 0
W2[18,1] = -0.001375
W2[18,2] = 0
W2[19,0] = 0
W2[19,1] = -0.001375
W2[19,2] = 0
b2[0] = 0
b2[1] = 0.022
b2[2] = 0
W3 row 0  0 10 0 -10
W3 row 1  0 0 10 0
W3 row 2  0 -5 -0.03 -5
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
b3  0.05 -5 -0.03 -5
END_EDITS