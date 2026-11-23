DIAGNOSIS: Network’s output is dominated by a large bias and many hidden‑to‑action weights for action 2, so it fires the main engine almost constantly and never learns to stop and land.

The fix creates a single decisive hidden pathway that:
* computes a strong positive signal only when altitude (y) is high and vertical speed (vy) is downward,
* maps this signal exclusively to action 2 (main thrust),
* otherwise yields a neutral bias so the policy chooses action 0 (do nothing).

By zeroing all other influence on the logits the lander fires the main engine just enough to slow its descent and then coasts to a safe landing.

EDITS:
W1[0,0] = 0.0
W1[1,0] = 5.0
W1[2,0] = 0.0
W1[3,0] = -5.0
W1[4,0] = 0.0
W1[5,0] = 0.0
W1[6,0] = 0.0
W1[7,0] = 0.0
b1[0] = -2.5
W2[0,0] = 5.0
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
b2[0] = -2.5
W3 row 0 0.0 0.0 5.0 0.0
W3 row 1 0.0 0.0 0.0 0.0
W3 row 2 0.0 0.0 0.0 0.0
W3 row 3 0.0 0.0 0.0 0.0
W3 row 4 0.0 0.0 0.0 0.0
W3 row 5 0.0 0.0 0.0 0.0
W3 row 6 0.0 0.0 0.0 0.0
W3 row 7 0.0 0.0 0.0 0.0
W3 row 8 0.0 0.0 0.0 0.0
W3 row 9 0.0 0.0 0.0 0.0
W3 row 10 0.0 0.0 0.0 0.0
W3 row 11 0.0 0.0 0.0 0.0
W3 row 12 0.0 0.0 0.0 0.0
W3 row 13 0.0 0.0 0.0 0.0
W3 row 14 0.0 0.0 0.0 0.0
W3 row 15 0.0 0.0 0.0 0.0
W3 row 16 0.0 0.0 0.0 0.0
W3 row 17 0.0 0.0 0.0 0.0
W3 row 18 0.0 0.0 0.0 0.0
W3 row 19 0.0 0.0 0.0 0.0
W3 row 20 0.0 0.0 0.0 0.0
W3 row 21 0.0 0.0 0.0 0.0
W3 row 22 0.0 0.0 0.0 0.0
W3 row 23 0.0 0.0 0.0 0.0
W3 row 24 0.0 0.0 0.0 0.0
W3 row 25 0.0 0.0 0.0 0.0
W3 row 26 0.0 0.0 0.0 0.0
W3 row 27 0.0 0.0 0.0 0.0
W3 row 28 0.0 0.0 0.0 0.0
W3 row 29 0.0 0.0 0.0 0.0
W3 row 30 0.0 0.0 0.0 0.0
W3 row 31 0.0 0.0 0.0 0.0
W3 row 32 0.0 0.0 0.0 0.0
W3 row 33 0.0 0.0 0.0 0.0
W3 row 34 0.0 0.0 0.0 0.0
W3 row 35 0.0 0.0 0.0 0.0
W3 row 36 0.0 0.0 0.0 0.0
W3 row 37 0.0 0.0 0.0 0.0
W3 row 38 0.0 0.0 0.0 0.0
W3 row 39 0.0 0.0 0.0 0.0
W3 row 40 0.0 0.0 0.0 0.0
W3 row 41 0.0 0.0 0.0 0.0
W3 row 42 0.0 0.0 0.0 0.0
W3 row 43 0.0 0.0 0.0 0.0
W3 row 44 0.0 0.0 0.0 0.0
W3 row 45 0.0 0.0 0.0 0.0
W3 row 46 0.0 0.0 0.0 0.0
W3 row 47 0.0 0.0 0.0 0.0
W3 row 48 0.0 0.0 0.0 0.0
W3 row 49 0.0 0.0 0.0 0.0
W3 row 50 0.0 0.0 0.0 0.0
W3 row 51 0.0 0.0 0.0 0.0
W3 row 52 0.0 0.0 0.0 0.0
W3 row 53 0.0 0.0 0.0 0.0
W3 row 54 0.0 0.0 0.0 0.0
W3 row 55 0.0 0.0 0.0 0.0
W3 row 56 0.0 0.0 0.0 0.0
W3 row 57 0.0 0.0 0.0 0.0
W3 row 58 0.0 0.0 0.0 0.0
W3 row 59 0.0 0.0 0.0 0.0
W3 row 60 0.0 0.0 0.0 0.0
W3 row 61 0.0 0.0 0.0 0.0
W3 row 62 0.0 0.0 0.0 0.0
W3 row 63 0.0 0.0 0.0 0.0
b3 -5.0 -5.0 -5.0 -5.0
END_EDITS