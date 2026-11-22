DIAGNOSIS: The net outputs action 2 (push right) in every state; b3[2]=+0.115 and W3's right-favouring rows dominate. A constant push only shifts the oscillation, so the car rocks between about -0.47 and -0.30 and never builds the energy to climb.

## Why it fails

MountainCar can only be solved by pumping energy: push in the direction you are already moving, swinging back and forth until the car can climb the right hill.

This network does not do that. Its output layer gives the same answer everywhere:
- **Output bias:** b3 = [-0.080, -0.040, +0.115] favours action 2 from the start.
- **W3 structure:** every W3 row has the form (+a, +a/2, −1.3a) or (−a, −a/2, +1.3a). The logit gap between actions 0 and 2 is therefore one fixed linear readout of h2.
- **Result:** on the visited states this readout plus b3[2] always favours action 2.

The trace confirms it:
- All 200 actions are 2, even while velocity is negative (for example steps 40–75 and 115–150).
- A constant push of +0.001 just moves the equilibrium point slightly right of the valley bottom. The car swings with a fixed amplitude between about −0.47 and −0.30, with a period of about 75 steps.
- The amplitude never grows, so the car never reaches 0.5 and the episode is truncated at −200.

## The fix

I rewire the network to the classic energy-pumping controller: action = 2 if velocity > 0, otherwise action 0.

1. **Velocity detector (layer 1).** Set W1[0,0]=0, W1[1,0]=1000 and b1[0]=0, so h1_0 = tanh(1000·v), which is close to sign(v).
2. **Isolated path (layer 2).** Zero column 0 of W2 except W2[0,0]=10, and set b2[0]=0. Then h2_0 = tanh(10·h1_0), which has the sign of v and depends on nothing else.
3. **Readout (output layer).**
   - Set every W3 row to 0 except row 0, which becomes [−1, 0, +1].
   - Set b3 = [0.001, −1, 0].
   - For v > 0 action 2 wins, and for v < 0 action 0 wins.
   - At v = 0 (the start, or after hitting the left wall), action 0 wins by a small margin, so the car first swings left.

This push-along-velocity policy should reach the flag from any start in [−0.6, −0.4], typically in roughly 85–125 steps, well within 200. I could not run it to confirm this.

EDITS:
W1[0,0] = 0.0
W1[1,0] = 1000.0
b1[0] = 0.0
W2[0,0] = 10.0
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
W3 row 0 -1.0 0.0 1.0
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
b3 0.001 -1.0 0.0
END_EDITS