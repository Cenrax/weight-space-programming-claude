DIAGNOSIS: The policy hovers and times out: trace y only falls 1.4→0.64 in 1000 steps, action 2 is chosen 578 times. It lacks a vertical-speed threshold and leg-contact stop, so it never descends to land.

The original network has no clean control logic: it fires the main engine very often, keeping vertical speed near zero, and never uses leg-contact information to stop. I replaced the effective policy with a small bang-bang controller using four hidden units:

- angle error `angle + 0.3*vx + 0.3*x` too high → fire left
- angle error too low → fire right
- vertical speed `vy < -0.12` → fire main
- leg contact → do nothing

The final layer is zeroed and rewritten so these conditions dominate with the correct priority: leg contact > vertical descent > angle correction > default do-nothing.

EDITS:
W1[0,0] = 6.0
W1[1,0] = 0.0
W1[2,0] = 6.0
W1[3,0] = 0.0
W1[4,0] = 20.0
W1[5,0] = 0.0
W1[6,0] = 0.0
W1[7,0] = 0.0
b1[0] = -2.0
W1[0,1] = -6.0
W1[1,1] = 0.0
W1[2,1] = -6.0
W1[3,1] = 0.0
W1[4,1] = -20.0
W1[5,1] = 0.0
W1[6,1] = 0.0
W1[7,1] = 0.0
b1[1] = -2.0
W1[0,2] = 0.0
W1[1,2] = 0.0
W1[2,2] = 0.0
W1[3,2] = -20.0
W1[4,2] = 0.0
W1[5,2] = 0.0
W1[6,2] = 0.0
W1[7,2] = 0.0
b1[2] = -2.4
W1[0,3] = 0.0
W1[1,3] = 0.0
W1[2,3] = 0.0
W1[3,3] = 0.0
W1[4,3] = 0.0
W1[5,3] = 0.0
W1[6,3] = 20.0
W1[7,3] = 20.0
b1[3] = -10.0
W2 row 0 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 1 0 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 2 0 0 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 3 0 0 0 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
b2[0] = 0.0
b2[1] = 0.0
b2[2] = 0.0
b2[3] = 0.0
W3 row 0 0 10 0 0
W3 row 1 0 0 0 10
W3 row 2 0 0 12 0
W3 row 3 20 -30 -30 -30
W3 row 4 0 0 0 0
W3 row 5 0 0 0 0
W3 row 6 0 0 0 0
W3 row 7 0 0 0 0
W3 row 8 0 0 0 0
W3 row 9 0 0 0 0
W3 row 10 0 0 0 0
W3 row 11 0 0 0 0
W3 row 12 0 0 0 0
W3 row 13 0 0 0 0
W3 row 14 0 0 0 0
W3 row 15 0 0 0 0
W3 row 16 0 0 0 0
W3 row 17 0 0 0 0
W3 row 18 0 0 0 0
W3 row 19 0 0 0 0
W3 row 20 0 0 0 0
W3 row 21 0 0 0 0
W3 row 22 0 0 0 0
W3 row 23 0 0 0 0
W3 row 24 0 0 0 0
W3 row 25 0 0 0 0
W3 row 26 0 0 0 0
W3 row 27 0 0 0 0
W3 row 28 0 0 0 0
W3 row 29 0 0 0 0
W3 row 30 0 0 0 0
W3 row 31 0 0 0 0
W3 row 32 0 0 0 0
W3 row 33 0 0 0 0
W3 row 34 0 0 0 0
W3 row 35 0 0 0 0
W3 row 36 0 0 0 0
W3 row 37 0 0 0 0
W3 row 38 0 0 0 0
W3 row 39 0 0 0 0
W3 row 40 0 0 0 0
W3 row 41 0 0 0 0
W3 row 42 0 0 0 0
W3 row 43 0 0 0 0
W3 row 44 0 0 0 0
W3 row 45 0 0 0 0
W3 row 46 0 0 0 0
W3 row 47 0 0 0 0
W3 row 48 0 0 0 0
W3 row 49 0 0 0 0
W3 row 50 0 0 0 0
W3 row 51 0 0 0 0
W3 row 52 0 0 0 0
W3 row 53 0 0 0 0
W3 row 54 0 0 0 0
W3 row 55 0 0 0 0
W3 row 56 0 0 0 0
W3 row 57 0 0 0 0
W3 row 58 0 0 0 0
W3 row 59 0 0 0 0
W3 row 60 0 0 0 0
W3 row 61 0 0 0 0
W3 row 62 0 0 0 0
W3 row 63 0 0 0 0
b3 0.5 -2.0 -2.0 -2.0
END_EDITS