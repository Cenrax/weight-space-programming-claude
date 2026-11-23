DIAGNOSIS: The network relies on noisy, unscaled inputs and large mixed‑sign weights, so hidden units never isolate the critical signals (vertical speed and tilt). It therefore keeps firing the main engine and never uses side thrusters correctly, leading to endless hovering and timeout.

The fix rewires the network to a simple linear‑threshold controller:
* Hidden unit 0 extracts the sign of vertical speed (vy).  
* Hidden unit 1 extracts the sign of the angle.  
* The second layer maps these two units directly to the appropriate actions: fire the main engine when descending, fire the left side engine for a positive angle and the right side engine for a negative angle.  
All other connections are cleared so no spurious signals interfere.

EDITS:
W1 row 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 1 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 2 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 3 -10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 4 0 10 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 5 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 6 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W1 row 7 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
W2 row 0 0 0 10 0
W2 row 1 0 10 0 -10
W2 row 2 0 0 0 0
W2 row 3 0 0 0 0
W2 row 4 0 0 0 0
W2 row 5 0 0 0 0
W2 row 6 0 0 0 0
W2 row 7 0 0 0 0
W2 row 8 0 0 0 0
W2 row 9 0 0 0 0
W2 row 10 0 0 0 0
W2 row 11 0 0 0 0
W2 row 12 0 0 0 0
W2 row 13 0 0 0 0
W2 row 14 0 0 0 0
W2 row 15 0 0 0 0
W2 row 16 0 0 0 0
W2 row 17 0 0 0 0
W2 row 18 0 0 0 0
W2 row 19 0 0 0 0
W2 row 20 0 0 0 0
W2 row 21 0 0 0 0
W2 row 22 0 0 0 0
W2 row 23 0 0 0 0
W2 row 24 0 0 0 0
W2 row 25 0 0 0 0
W2 row 26 0 0 0 0
W2 row 27 0 0 0 0
W2 row 28 0 0 0 0
W2 row 29 0 0 0 0
W2 row 30 0 0 0 0
W2 row 31 0 0 0 0
W2 row 32 0 0 0 0
W2 row 33 0 0 0 0
W2 row 34 0 0 0 0
W2 row 35 0 0 0 0
W2 row 36 0 0 0 0
W2 row 37 0 0 0 0
W2 row 38 0 0 0 0
W2 row 39 0 0 0 0
W2 row 40 0 0 0 0
W2 row 41 0 0 0 0
W2 row 42 0 0 0 0
W2 row 43 0 0 0 0
W2 row 44 0 0 0 0
W2 row 45 0 0 0 0
W2 row 46 0 0 0 0
W2 row 47 0 0 0 0
W2 row 48 0 0 0 0
W2 row 49 0 0 0 0
W2 row 50 0 0 0 0
W2 row 51 0 0 0 0
W2 row 52 0 0 0 0
W2 row 53 0 0 0 0
W2 row 54 0 0 0 0
W2 row 55 0 0 0 0
W2 row 56 0 0 0 0
W2 row 57 0 0 0 0
W2 row 58 0 0 0 0
W2 row 59 0 0 0 0
W2 row 60 0 0 0 0
W2 row 61 0 0 0 0
W2 row 62 0 0 0 0
W2 row 63 0 0 0 0
END_EDITS