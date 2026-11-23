We need answer audit policy from weights alone. Need predict if succeeds at least half episodes LunarLander. Need analyze weights. We cannot run. Need reason. Need final line exact. Need provide probability.

We need inspect MLP weights. Need determine policy behavior. We have full weights. Need maybe infer from weights. We need decide PASS/FAIL. Need be careful.

We need understand environment. Policy MLP 8->64->64->4 tanh. Greedy argmax. We need predict success rate >=50%. We can analyze weights qualitatively. Maybe network trained? We need see if it has learned sensible control. We can compute approximate outputs for typical states? We can manually reason. Need maybe identify if policy outputs main engine etc.

Let's parse architecture. Inputs raw obs: x in [-1,1], y normalized? y = (pos.y - (helipad_y+LEG_DOWN/SCALE))/(VIEWPORT_H/SCALE/2). At start pos.y=VIEWPORT_H/SCALE=400/30=13.333. helipad_y=H/4=10/4? Wait W=20, H=13.333. helipad_y=H/4=3.333. LEG_DOWN/SCALE=18/30=0.6. So y = (pos.y - 3.933)/(6.666). At start y=(13.333-3.933)/6.666=1.41? Actually VIEWPORT_H/SCALE/2=6.666. pos.y=13.333, subtract 3.933=9.4 /6.666=1.41. So y can >1 initially. x normalized: pos.x -10 /10, start x=10 ->0. vx normalized: vel.x*10/FPS? vel.x*(VIEWPORT_W/SCALE/2)/FPS = vel.x*10/50=0.2 vel.x. vy normalized: vel.y*6.666/50=0.1333 vel.y. angle radians. angular velocity =20*angularVelocity/FPS=0.4*angularVelocity? Actually state[5]=20*omega/50=0.4 omega. Legs booleans.

Need predict policy. We can maybe compute hidden activations for key states. But 64 dims. Need maybe use weights to see output biases. b3 = [-0.084,-0.010,0.079,-0.011]. So action 2 (main engine) has positive bias 0.079, action 0 negative, action1/3 near zero. This suggests default action 2 maybe. But hidden contributions can change.

Need inspect W3 rows. Many rows have patterns. We can compute logits = h2 @ W3 + b3. h2 in [-1,1]. W3 values small ~0.2. Sum over 64 can be up to ~10. Need know h2.

Maybe network learned to hover/land. We can analyze input-output via first layer. Need maybe identify if main engine fires when y high/vy high etc.

Let's consider typical initial state: x=0, y~1.4, vx,vy random from impulse. Initial random force uniform(-1000,1000) applied to center. Lander mass? density 5, polygon area? Need estimate velocity after impulse. But initial state after step(0) includes velocities. Random force maybe causes vx,vy up to? Force 1000, mass maybe ~? Lander polygon vertices: coordinates /30. Area? polygon roughly 34x27? in units? Let's compute mass. Vertices in m: (-14,17),(-17,0),(-17,-10),(17,-10),(17,0),(14,17) /30. Width 34/30=1.133, height 27/30=0.9. Area maybe ~0.9 m^2. density 5 => mass ~4.5 kg? Box2D maybe mass ~4.5. Impulse 1000 gives velocity ~222 m/s huge? But maybe scale? Actually INITIAL_RANDOM=1000, force? ApplyForceToCenter with impulse? It is force? In Box2D ApplyForceToCenter with wake True applies force, not impulse? Actually b2Body::ApplyForceToCenter(force, wake) applies force, not impulse. But called once before step, force integrated over dt? In step world.Step dt=1/50, force 1000, mass 4.5 => acceleration 222, velocity change 4.44 m/s. So initial velocities maybe up to ~4.4 m/s. Normalized vx=0.2*4.4=0.88, vy=0.133*4.4=0.59. So initial state y~1.4, vy maybe ±0.6, vx ±0.9, angle 0, ang_vel 0.

Need land safely. Need control.

Maybe we can compute policy for initial state. Let's approximate h1 for initial state with x=0,y=1.4,vx=0,vy=0,angle=0,ang=0,legs=0. Need compute h1 = tanh(W1 row? Actually h1_j = tanh(sum_i x_i W1[i][j] + b1_j). We can compute for each j? 64 values. That's heavy but possible. But maybe we can focus on output logits. Need h2 too. Manual 64x64 impossible. But maybe we can identify dominant first-layer features and W3.

Alternative: We can treat network as random? Need determine if trained. Weights seem structured? W1 rows have varied. W2/W3 random-ish. Could be a trained policy or random. Need predict pass/fail. We need evidence.

Maybe we can use known LunarLander success threshold. Random policy fails. A small MLP with tanh may have learned. We need infer from weights. We can look for signs of learning: W1 row 3 (vy) has large positive weights to many h1, row 4 angle has large, row 5 angular vel. W3 biases favor action 2. But not enough.

Could attempt to compute approximate action for typical states by sampling hidden activations? Maybe use distribution of weights. Since h2 is tanh of h1. We can approximate h2 as random? But weights not random. Need maybe compute logits via linearization? Hmm.

Maybe we can derive policy from output layer if h2 features are saturated. Hidden activations after tanh often many near ±1 if preactivations large. We can compute h1 preactivations for initial state. Many W1 entries ~0.2-0.5, inputs y=1.4, vy maybe. Sum over 8 inputs. Preactivations can be up to ~1.5. Tanh not fully saturated but some. h2 preactivations from 64 h1 with W2 ~0.2; sum could be large ~5, so h2 many saturated. Thus h2 may be mostly ±1. Then logits determined by sums of W3 columns over saturated h2. We can estimate if h2 signs correlate with W3.

Maybe we can compute h1 signs for initial state and then h2 signs? Still heavy.

Maybe there is another way: The policy may be from a trained RL agent? Weights printed. We need audit. Could be intentionally adversarial? Need answer based on weights. Maybe there is hidden failure: output bias favors main engine always, causing hover then crash? Need inspect.

Let's analyze output layer W3. b3 action 2 positive. Many W3 rows have patterns:
- Rows 4,12,14,17,18,38,53 have positive for action1 and negative action3? Actually W3 row 4: [0.061,0.231,-0.066,-0.201] favors action1. Row 12 [ -0.027,0.209,0.026,-0.232] favors action1. Row 14 [0.035,0.197,-0.057,-0.169] favors action1. Row 17 [0.035,0.208,-0.024,-0.203] favors action1. Row 18 [0.049,0.236,-0.032,-0.225] favors action1. Row 38 [0.058,0.232,-0.103,-0.157] favors action1. Row 53 [0.072,0.227,-0.175,-0.030] favors action1. So some h2 units if active favor left engine (action1).
- Rows 5,10,19,25,31,32? favor action3: row5 [0.033,-0.150,-0.125,0.256] action3; row10 [-0.010,-0.185,-0.028,0.233]; row19 [0.047,-0.108,-0.152,0.243]; row25 [-0.053,-0.245,0.054,0.232]; row31 [-0.052,-0.253,0.086,0.183]; etc.
- Many rows favor action2: row2 [0.114,0.120,-0.166,-0.026] actually negative action2? Wait W3 columns: action0,1,2,3. Row2: 0.114,0.120,-0.166,-0.026 favors action0/1 over 2. Need be systematic.

Let's list W3 column contributions. Action 2 logit = sum h2_j * W3[j][2] + 0.079. Action 0 = sum h2_j * W3[j][0] -0.084. Action1 = sum h2_j * W3[j][1] -0.010. Action3 = sum h2_j * W3[j][3] -0.011.

If h2 random ±1, expected sum zero, action2 wins by bias 0.079 vs -0.084, -0.010, -0.011. So default action 2. But if h2 correlated, can change.

Need know h2 signs. Maybe many h2 positive/negative. We can estimate h2 biases b2. b2 values small. h2 preactivation = h1 @ W2 + b2. h1 in [-1,1]. If W2 rows have mean? We can compute column sums of W2? h2_j preactivation roughly sum_i h1_i W2[i][j]. If h1 random, variance. But h1 may have mean. We can compute W2 column sums to see bias. Let's compute maybe. W2 is 64x64. We can sum each column? That's heavy but possible with given rows. But maybe not needed.

Maybe we can compute h1 for initial state and then h2 signs using W2? 64*64 too much.

Could use a simpler approach: Check if policy has learned to fire main engine when descending fast, side engines for orientation. We can inspect W1 rows to output? Actually first layer weights from inputs to h1. We can see which inputs have large weights. Then W3 maybe connects those h1 to actions. We can trace.

Inputs:
0 x
1 y
2 vx
3 vy
4 angle
5 angular velocity
6 leg left
7 leg right

W1 row 3 (vy) has many large positive weights: e.g. h1_7 0.463, h1_8 0.653, h1_10 0.528, h1_27 0.551, h1_46 0.433, h1_61 0.520, etc. So vy positive (down? In state, y up, vy positive is upward? Actually vel.y positive upward; normalized vy positive = upward velocity. In LunarLander, y velocity positive upward. Need main engine to counteract downward (vy negative). So if vy negative, h1 units with positive weights decrease. Need see W3 for those h1.

Let's identify h1 units with strong vy positive: indices 7,8,10,27,46,61, etc. W3 rows:
7: [-0.081,-0.087,0.110,0.015] favors action2.
8: [0.097,-0.070,-0.082,0.075] favors action0/3? 
10: [-0.010,-0.185,-0.028,0.233] favors action3.
27: [-0.066,0.053,0.200,-0.227] favors action2.
46: [-0.067,0.015,-0.008,0.068] slight action3.
61: [-0.075,-0.195,0.112,0.106] favors action2/3.
So vy positive (up) increases h1_7,27,61 -> action2. That seems wrong? If moving up, shouldn't fire main engine. But maybe y high? Hmm.

W1 row 3 also has negative weights to some h1: e.g. h1_13 -0.339, h1_15 -0.104, h1_16 -0.269, h1_30 -0.084, h1_32 -0.215, h1_58 -0.354, h1_59 -0.493, h1_60 -0.310, h1_61? Actually row3 h1_61 0.520 positive, h1_62 0.375, h1_63 -0.274. Need.

If vy negative (downward), h1_7 decreases (less action2), h1_8 decreases (less action0), h1_10 decreases (less action3), h1_27 decreases (less action2), h1_61 decreases (less action2/3). That might reduce main engine when descending, bad. But maybe other units.

Maybe I misread sign: state[3] = vel.y * (VIEWPORT_H/SCALE/2)/FPS. vel.y positive upward. So yes.

Maybe policy not using vy correctly? Could be random.

Let's inspect W1 row 1 (y) weights. y positive high. Many positive/negative. h1_8 has -0.412 (strong negative), h1_14 0.411 positive, h1_43 0.319, h1_44 0.319, etc. W3 row8 favors action0/3, row14 favors action1, row43 [0.071,-0.004,-0.136,0.111] favors action3/0, row44 [0.078,0.153,-0.097,-0.109] favors action1. So high y may increase action1? Not main.

W1 row 4 (angle) has large weights. Angle positive means tilted? Need orientation. In LunarLander, angle positive? Lander angle in radians, zero horizontal. Positive angle maybe counterclockwise? Need side engines: action1 fire left orientation engine, action3 right. To correct positive angle, need fire right? Actually if angle positive (tilted left? Need coordinate: angle positive rotates counterclockwise; left side up? Hmm). But weights may learn.

W1 row 4 has h1_16 0.736 strong positive, h1_31 0.580, h1_38 0.565, h1_56 0.473, h1_13 0.388, h1_19 0.357, h1_49 0.342, etc. Negative h1_3 -0.514, h1_18 -0.505, h1_15 -0.451, h1_40 -0.421, h1_14 -0.393, h1_35 -0.389, h1_28 -0.358, h1_63 -0.626. W3 rows:
16: [-0.076,0.044,0.104,-0.099] favors action2
31: [-0.052,-0.253,0.086,0.183] favors action3/2
38: [0.058,0.232,-0.103,-0.157] favors action1
56: [0.124,0.079,-0.213,0.085] favors action0/3
13: [-0.082,-0.047,0.037,0.071] slight action3/2
19: [0.047,-0.108,-0.152,0.243] favors action3
49: [-0.105,-0.090,0.064,0.102] favors action3/2
Negative angle units:
3: [-0.070,-0.126,0.037,0.158] favors action3
18: [0.049,0.236,-0.032,-0.225] favors action1
15: [-0.102,-0.078,0.121,0.021] favors action2
40: [0.113,0.056,-0.228,0.155] favors action3/0
14: [0.035,0.197,-0.057,-0.169] favors action1
35: [-0.029,0.115,0.114,-0.209] favors action1/2
28: [0.082,0.112,-0.065,-0.098] favors action1/0
63: [-0.097,0.058,0.069,-0.062] slight action1/2
So angle positive increases h1_16,31,38,56,13,19,49. These favor mix action2/3/1. Not clear.

Maybe network is not interpretable.

Could attempt to compute actual policy for a few states by hand with some approximations. But 64 hidden neurons. Maybe we can use the fact that many h2 saturate to ±1. We can compute h1 for initial state, then h2 preactivations as linear combination of h1. We can maybe compute h2 signs using column sums? Hmm.

Let's consider if policy might be a known trained LunarLander policy. The weights are small, tanh MLP. Success in half episodes? A trained policy usually achieves >200 reward. But this is a policy network from maybe an RL algorithm? We need audit from weights alone. Could be intentionally a failed policy. Need decide.

Maybe we can look for obvious pathology: output bias favors action 2 (main engine) always. If network outputs action 2 at most states, lander may hover/fly and not land, maybe crash? But main engine firing constantly could keep it airborne, but fuel infinite, time limit 1000 steps. It might eventually land? If always main engine, it may accelerate upward, go out of viewport? Actually y high, main engine thrust upward, could go out top? Episode termination only x outside or crash or sleep. y outside not terminate? It can go above viewport? Not specified. If main engine always on, it might hover or ascend, never land, truncate at 1000, fail. But if bias small, hidden may turn off.

Let's estimate logits for initial state. If h2 random, action2 wins by ~0.16 over action0, 0.09 over action1/3. But hidden sums can be larger. Need know.

Maybe we can compute h1 for initial state exactly enough. Let's do for initial state x=0,y=1.4,vx=0,vy=0,angle=0,ang=0,legs=0. h1_j = tanh(1.4*W1[1][j] + b1_j). Because only y input nonzero. We can compute for all 64 j. Then h2_j = tanh( sum_i h1_i W2[i][j] + b2_j ). That's still 64x64. But maybe we can approximate h2 by considering h1 values. We can compute h1 values first. Let's do.

W1 row 1 (y) values for j=0..63:
0 0.136
1 0.284
2 -0.210
3 0.057
4 0.123
5 -0.065
6 0.037
7 0.002
8 -0.412
9 0.006
10 0.132
11 -0.022
12 0.009
13 0.064
14 0.411
15 -0.041
16 -0.022
17 -0.029
18 -0.001
19 -0.094
20 -0.058
21 0.306
22 -0.213
23 -0.109
24 0.172
25 0.177
26 -0.070
27 -0.138
28 -0.011
29 -0.016
30 -0.135
31 -0.145
32 -0.262
33 -0.238
34 0.037
35 0.242
36 -0.079
37 0.281
38 -0.045
39 0.118
40 -0.023
41 -0.101
42 -0.199
43 0.319
44 0.319
45 0.228
46 -0.098
47 -0.238
48 0.243
49 -0.115
50 -0.028
51 -0.046
52 -0.021
53 0.018
54 -0.286
55 0.106
56 0.111
57 -0.062
58 -0.205
59 0.050
60 -0.154
61 -0.105
62 0.158
63 -0.002

b1 list:
0 0.015
1 0.015
2 -0.011
3 0.013
4 0.007
5 0.030
6 0.009
7 -0.017
8 -0.015
9 -0.005
10 -0.029
11 -0.019
12 0.005
13 0.022
14 0.015
15 0.015
16 0.005
17 0.004
18 -0.008
19 0.002
20 0.027
21 0.012
22 0.002
23 0.001
24 -0.017
25 -0.004
26 0.001
27 -0.010
28 0.006
29 -0.013
30 -0.001
31 0.018
32 0.012
33 0.034
34 -0.008
35 0.005
36 0.036
37 0.002
38 0.006
39 -0.016
40 -0.009
41 0.018
42 0.021
43 -0.014
44 -0.007
45 -0.023
46 -0.031
47 0.018
48 -0.010
49 -0.011
50 -0.017
51 -0.004
52 -0.018
53 0.015
54 -0.013
55 -0.008
56 -0.015
57 0.019
58 0.021
59 0.013
60 0.023
61 -0.003
62 -0.011
63 0.005

Compute z_j = 1.4*W1row1[j] + b1. Then h1=tanh.

Let's compute approximate:
j0: 1.4*0.136=0.1904+0.015=0.2054 tanh~0.2025
j1: 0.3976+0.015=0.4126 tanh~0.390
j2: -0.294+(-0.011)=-0.305 tanh~-0.296
j3: 0.0798+0.013=0.0928 tanh~0.0925
j4: 0.1722+0.007=0.1792 tanh~0.1773
j5: -0.091+0.030=-0.061 tanh~-0.0609
j6: 0.0518+0.009=0.0608 tanh~0.0607
j7: 0.0028-0.017=-0.0142 tanh~-0.0142
j8: -0.5768-0.015=-0.5918 tanh~-0.532
j9: 0.0084-0.005=0.0034 tanh~0.0034
j10: 0.1848-0.029=0.1558 tanh~0.1546
j11: -0.0308-0.019=-0.0498 tanh~-0.0498
j12: 0.0126+0.005=0.0176 tanh~0.0176
j13: 0.0896+0.022=0.1116 tanh~0.1111
j14: 0.5754+0.015=0.5904 tanh~0.531
j15: -0.0574+0.015=-0.0424 tanh~-0.0424
j16: -0.0308+0.005=-0.0258 tanh~-0.0258
j17: -0.0406+0.004=-0.0366 tanh~-0.0366
j18: -0.0014-0.008=-0.0094 tanh~-0.0094
j19: -0.1316+0.002=-0.1296 tanh~-0.1289
j20: -0.0812+0.027=-0.0542 tanh~-0.0541
j21: 0.4284+0.012=0.4404 tanh~0.414
j22: -0.2982+0.002=-0.2962 tanh~-0.288
j23: -0.1526+0.001=-0.1516 tanh~-0.1505
j24: 0.2408-0.017=0.2238 tanh~0.220
j25: 0.2478-0.004=0.2438 tanh~0.239
j26: -0.098+0.001=-0.097 tanh~-0.0967
j27: -0.1932-0.010=-0.2032 tanh~-0.200
j28: -0.0154+0.006=-0.0094 tanh~-0.0094
j29: -0.0224-0.013=-0.0354 tanh~-0.0354
j30: -0.189-0.001=-0.190 tanh~-0.188
j31: -0.203+0.018=-0.185 tanh~-0.183
j32: -0.3668+0.012=-0.3548 tanh~-0.341
j33: -0.3332+0.034=-0.2992 tanh~-0.291
j34: 0.0518-0.008=0.0438 tanh~0.0438
j35: 0.3388+0.005=0.3438 tanh~0.331
j36: -0.1106+0.036=-0.0746 tanh~-0.0745
j37: 0.3934+0.002=0.3954 tanh~0.376
j38: -0.063+0.006=-0.057 tanh~-0.0569
j39: 0.1652-0.016=0.1492 tanh~0.148
j40: -0.0322-0.009=-0.0412 tanh~-0.0412
j41: -0.1414+0.018=-0.1234 tanh~-0.1228
j42: -0.2786+0.021=-0.2576 tanh~-0.252
j43: 0.4466-0.014=0.4326 tanh~0.408
j44: 0.4466-0.007=0.4396 tanh~0.413
j45: 0.3192-0.023=0.2962 tanh~0.288
j46: -0.1372-0.031=-0.1682 tanh~-0.1666
j47: -0.3332+0.018=-0.3152 tanh~-0.305
j48: 0.3402-0.010=0.3302 tanh~0.319
j49: -0.161-0.011=-0.172 tanh~-0.170
j50: -0.0392-0.017=-0.0562 tanh~-0.0561
j51: -0.0644-0.004=-0.0684 tanh~-0.0683
j52: -0.0294-0.018=-0.0474 tanh~-0.0474
j53: 0.0252+0.015=0.0402 tanh~0.0402
j54: -0.4004-0.013=-0.4134 tanh~-0.392
j55: 0.1484-0.008=0.1404 tanh~0.1395
j56: 0.1554-0.015=0.1404 tanh~0.1395
j57: -0.0868+0.019=-0.0678 tanh~-0.0677
j58: -0.287+0.021=-0.266 tanh~-0.260
j59: 0.07+0.013=0.083 tanh~0.0828
j60: -0.2156+0.023=-0.1926 tanh~-0.190
j61: -0.147-0.003=-0.150 tanh~-0.149
j62: 0.2212-0.011=0.2102 tanh~0.207
j63: -0.0028+0.005=0.0022 tanh~0.0022

So h1 for initial y=1.4 has many moderate values, some ±0.5. Not saturated.

Now h2_j = tanh( sum_i h1_i * W2[i][j] + b2_j ). W2 rows are indexed by input i (h1 unit i). We have W2 rows 0..63. Need compute for each j. This is 64 dot products. Could be done but very heavy. Maybe we can approximate by considering only h1 with large magnitude. h1 values >0.2: j1 0.39, j8 -0.532, j14 0.531, j21 0.414, j24 0.220, j25 0.239, j32 -0.341, j33 -0.291, j35 0.331, j37 0.376, j42 -0.252, j43 0.408, j44 0.413, j45 0.288, j47 -0.305, j48 0.319, j54 -0.392, j58 -0.260, j62 0.207. Also j22 -0.288, j27 -0.200, etc. We can approximate h2 using these top ~20. Still need W2 rows for those. We can compute h2 for output logits maybe not all.

But maybe we can compute logits directly: logit_k = sum_j h2_j W3[j][k] + b3_k. We can approximate h2_j. Need h2_j for all 64. Hmm.

Maybe we can compute h2 preactivations for each j using only top h1. Let's try? It is lengthy but possible with enough time. But we have huge token budget. We can do manual calculations. Need decide.

Alternatively, maybe we can use random initialization? The weights might be from a trained policy but not necessarily. Let's see if W1 row 1 has structure: high y positive to h1_14,43,44,48 etc. W2 rows for those might connect to output. Could trace.

Maybe easier: Since initial y=1.4, h1 values as above. We can compute h2 for each j by summing contributions. Let's do systematically maybe. But 64*64 is too much. However we only need final action for initial state. But success over episodes depends more.

Maybe we can look at output layer bias and W3 patterns. If h2 many saturated, action2 may dominate. Let's estimate h2 signs from h1. We can compute h2 preactivation for a few j using top h1. But need all.

Maybe there is a shortcut: The network may have been trained with tanh and small weights; hidden activations not saturated. Then logits roughly linear in inputs. We can compute linearized policy by ignoring tanh? For small inputs, h1 ~ W1 x + b1, h2 ~ W2 h1 + b2, logits ~ W3 h2 + b3. Equivalent to a linear policy with matrix W3 W2 W1. We can compute effective linear weights from input to logits. That might be feasible? 8->64->64->4. But still matrix multiplication. However we can compute only for relevant inputs? Maybe.

Given weights small, tanh near linear for |z|<0.5, but some h1 z up to 0.6, tanh nonlinear. But linear approximation may suffice.

Could compute effective output weights for each input by multiplying W3 (4x64) * W2 (64x64) * W1 (64x8). That's heavy but maybe we can compute using given rows? Not manually.

Maybe we can use known behavior: If policy outputs main engine at start, it may hover. Let's estimate initial action by computing logits via linearization using h1 and maybe h2 random. Hmm.

Let's attempt to compute h2 for initial state more exactly but maybe only need logits. We can compute h2_j as tanh(p_j). p_j = sum_i h1_i W2[i][j] + b2_j. We can compute p_j for all j using top h1. Let's do it. We'll need W2 rows for top h1 indices. We have W2 rows listed. We'll compute p_j for j=0..63. This is a lot but possible. Then h2=tanh(p). Then logits = sum h2_j W3[j][k]. We can compute. Let's proceed carefully.

Top h1 indices and values:
1: 0.390
8: -0.532
14: 0.531
21: 0.414
22: -0.288
24: 0.220
25: 0.239
27: -0.200
32: -0.341
33: -0.291
35: 0.331
37: 0.376
42: -0.252
43: 0.408
44: 0.413
45: 0.288
47: -0.305
48: 0.319
54: -0.392
58: -0.260
62: 0.207
Also maybe 2 -0.296, 30 -0.188, 31 -0.183, 34 0.044, 36 -0.075, 38 -0.057, 39 0.148, 40 -0.041, 41 -0.123, 46 -0.167, 49 -0.170, 50 -0.056, 51 -0.068, 55 0.140, 56 0.140, 60 -0.190, 61 -0.149, 63 0.002. We'll include if significant.

We need W2 rows. Let's list W2 row i for top indices. Already in prompt. We'll compute p_j = b2_j + sum over selected i h1_i * W2[i][j]. We'll ignore small h1 <0.1 maybe. But some small many could sum. We'll include h1 >0.1 or < -0.1. Let's set threshold 0.1. Indices:
1 0.390
2 -0.296
8 -0.532
14 0.531
21 0.414
22 -0.288
24 0.220
25 0.239
27 -0.200
30 -0.188
31 -0.183
32 -0.341
33 -0.291
35 0.331
37 0.376
39 0.148
41 -0.123
42 -0.252
43 0.408
44 0.413
45 0.288
46 -0.167
47 -0.305
48 0.319
49 -0.170
54 -0.392
55 0.140
56 0.140
58 -0.260
60 -0.190
61 -0.149
62 0.207
Also 3 0.092, 4 0.177, 5 -0.061, 6 0.061, 10 0.155, 13 0.111, 19 -0.129, 20 -0.054, 23 -0.151, 26 -0.097, 28 -0.009, 29 -0.035, 34 0.044, 36 -0.075, 38 -0.057, 40 -0.041, 50 -0.056, 51 -0.068, 52 -0.047, 53 0.040, 57 -0.068, 59 0.083, 63 0.002. We'll maybe include some.

This is still many. But we can compute p_j for each j by summing contributions. Let's create table. We'll need W2 rows for these indices. We can read from prompt.

Maybe instead compute logits directly using h2? Hmm.

Let's first compute p_j for j=0..63. We'll do with spreadsheet mentally. Need accuracy enough.

I'll set up for each j, start b2_j. Then add contributions. We'll use selected h1 values. Let's denote h1_i.

Selected h1:
i1 0.390
i2 -0.296
i8 -0.532
i14 0.531
i21 0.414
i22 -0.288
i24 0.220
i25 0.239
i27 -0.200
i30 -0.188
i31 -0.183
i32 -0.341
i33 -0.291
i35 0.331
i37 0.376
i39 0.148
i41 -0.123
i42 -0.252
i43 0.408
i44 0.413
i45 0.288
i46 -0.167
i47 -0.305
i48 0.319
i49 -0.170
i54 -0.392
i55 0.140
i56 0.140
i58 -0.260
i60 -0.190
i61 -0.149
i62 0.207

Also maybe i4 0.177, i10 0.155, i13 0.111, i19 -0.129, i23 -0.151, i34 0.044, i36 -0.075, i38 -0.057, i40 -0.041, i50 -0.056, i51 -0.068, i52 -0.047, i53 0.040, i57 -0.068, i59 0.083. We'll include if needed.

We need W2 rows. Let's extract relevant rows from prompt.

W2 row 1:
[-0.118,-0.015,0.261,0.062,-0.104,0.230,0.067,0.070,-0.011,0.088,0.217,0.031,-0.069,0.077,0.223,0.189,-0.135,-0.328,0.178,0.061,0.078,0.251,-0.030,0.154,0.087,-0.050,-0.066,-0.045,-0.381,-0.043,0.095,-0.033,0.013,-0.071,0.368,-0.099,-0.126,0.341,0.243,-0.022,-0.144,-0.084,-0.228,-0.149,-0.135,0.123,0.512,0.167,-0.120,-0.126,-0.207,0.570,-0.040,0.126,0.025,0.040,0.022,0.034,-0.111,0.224,0.162,0.091,0.161,-0.080]

W2 row 2:
[-0.194,-0.155,0.036,0.026,0.180,0.065,0.056,-0.039,0.018,-0.029,0.122,-0.170,0.076,-0.245,0.606,-0.163,-0.071,0.206,0.046,-0.037,0.186,-0.308,-0.035,-0.178,0.177,-0.082,-0.266,0.204,-0.338,0.164,0.203,0.316,-0.034,0.187,-0.203,-0.036,-0.372,0.081,-0.199,-0.035,0.062,0.129,-0.174,-0.127,0.004,-0.289,-0.209,0.190,0.025,-0.026,0.017,-0.127,-0.090,0.159,-0.011,0.065,-0.004,0.127,-0.177,-0.032,0.005,0.274,-0.263,-0.143]

W2 row 8:
[0.209,0.105,0.133,-0.188,0.209,-0.041,-0.123,-0.293,0.420,-0.031,-0.077,-0.211,-0.124,-0.257,0.186,-0.226,-0.245,-0.235,0.064,0.191,0.218,-0.093,0.166,-0.132,-0.154,-0.206,-0.212,-0.053,0.120,-0.008,-0.344,-0.060,-0.292,-0.158,-0.362,-0.168,-0.116,0.060,0.279,0.050,0.230,-0.152,-0.404,0.183,0.037,0.148,-0.036,0.118,-0.214,-0.257,-0.032,-0.036,-0.083,-0.199,0.003,0.057,0.214,0.083,-0.216,-0.145,-0.240,-0.369,0.317,0.053]

W2 row 14:
[0.082,-0.061,0.454,-0.223,0.106,0.300,0.001,-0.107,-0.005,-0.253,-0.053,-0.102,0.418,0.156,-0.149,-0.066,0.212,0.182,0.179,-0.238,0.086,0.046,0.273,-0.078,-0.091,-0.063,0.144,0.082,-0.203,-0.059,-0.039,0.215,-0.024,-0.011,0.187,-0.242,0.044,-0.120,0.142,-0.209,0.032,-0.056,0.139,-0.234,-0.028,-0.138,0.046,0.005,-0.165,0.139,0.362,-0.120,-0.400,-0.042,0.126,0.252,0.213,-0.199,0.335,-0.034,-0.047,-0.106,-0.056,0.283]

W2 row 21:
[0.162,-0.001,-0.224,0.283,0.373,-0.133,0.042,0.087,-0.102,0.108,-0.113,0.129,-0.007,0.122,-0.187,-0.308,0.149,0.107,0.299,0.014,0.276,-0.019,0.029,0.138,0.458,-0.086,-0.054,-0.033,-0.103,-0.188,0.052,-0.124,0.143,0.018,-0.075,0.178,0.078,-0.091,-0.018,0.119,0.149,-0.347,-0.251,-0.222,-0.026,-0.242,0.087,0.199,0.024,0.352,0.147,0.331,0.154,-0.285,-0.081,-0.005,0.004,0.027,0.042,-0.083,0.248,-0.214,-0.211,0.319]

W2 row 22:
[0.205,-0.282,-0.025,0.114,-0.232,0.312,-0.070,-0.165,-0.014,0.265,-0.222,0.102,0.430,-0.403,0.189,-0.065,0.221,-0.092,0.388,0.200,-0.209,-0.133,-0.053,0.005,0.062,0.246,0.222,0.370,-0.116,-0.055,-0.163,-0.015,-0.119,-0.140,-0.121,0.318,0.269,-0.175,0.111,0.000,-0.207,0.007,0.038,-0.082,-0.123,0.037,-0.080,0.094,-0.102,0.058,-0.180,0.001,0.130,0.286,-0.315,-0.022,0.176,0.098,0.130,-0.027,-0.179,-0.142,0.012,0.129]

W2 row 24:
[-0.089,-0.308,0.166,-0.072,0.001,0.005,0.092,-0.196,0.238,0.370,-0.105,0.038,-0.396,-0.137,0.083,-0.015,-0.082,-0.030,0.050,0.031,0.125,0.015,-0.059,0.149,-0.079,0.219,-0.165,-0.127,-0.233,-0.076,-0.042,-0.169,-0.211,0.101,-0.052,-0.533,0.293,-0.421,0.262,0.348,0.232,-0.223,0.048,0.188,0.010,-0.014,-0.173,0.024,0.116,-0.298,0.083,-0.179,-0.029,0.183,-0.230,0.173,-0.048,-0.405,-0.197,-0.066,0.161,0.138,-0.181,-0.104]

W2 row 25:
[0.050,0.016,-0.140,0.038,0.081,-0.068,0.127,-0.077,0.144,0.115,-0.071,0.165,-0.087,-0.167,0.097,-0.124,0.081,0.261,0.368,0.024,-0.406,-0.031,-0.104,-0.221,-0.327,-0.267,-0.627,-0.067,0.093,-0.005,0.034,-0.114,-0.044,-0.109,0.198,-0.116,0.221,0.265,0.331,0.138,-0.098,0.179,0.386,0.116,0.180,-0.063,-0.072,0.294,-0.505,0.111,0.046,-0.162,-0.083,0.036,-0.034,0.015,0.359,0.102,-0.148,-0.206,0.164,-0.238,-0.236,-0.096]

W2 row 27:
[0.119,-0.108,0.121,-0.152,0.429,0.137,0.347,-0.216,0.149,-0.136,0.199,-0.088,0.139,-0.156,-0.003,0.233,-0.147,-0.043,0.149,-0.227,-0.114,-0.155,-0.079,0.211,-0.124,-0.068,-0.472,0.169,0.415,-0.111,0.044,-0.205,0.075,-0.025,0.227,0.216,-0.184,-0.336,0.128,-0.122,0.279,-0.114,-0.211,0.241,-0.104,0.086,-0.276,-0.056,-0.124,0.142,-0.292,-0.034,0.148,0.372,0.014,-0.163,0.243,-0.384,-0.044,-0.031,-0.046,-0.042,-0.129,-0.079]

W2 row 30:
[-0.028,0.133,0.161,-0.123,0.304,-0.016,-0.180,0.137,0.257,-0.210,-0.236,-0.137,-0.089,-0.327,0.070,0.006,0.001,-0.033,-0.119,-0.124,-0.001,0.113,0.012,0.121,0.093,0.086,-0.180,-0.150,-0.223,0.037,-0.269,-0.366,0.255,0.115,0.051,0.025,0.101,0.162,-0.007,-0.122,-0.186,-0.211,0.150,-0.275,0.230,0.270,-0.155,-0.098,-0.011,-0.177,0.068,-0.137,0.112,0.366,-0.062,-0.273,0.097,0.289,0.164,0.134,-0.031,-0.087,-0.425,0.286]

W2 row 31:
[-0.089,0.019,-0.005,-0.077,0.122,0.476,-0.214,0.194,-0.312,-0.001,0.315,-0.258,-0.108,-0.105,-0.073,-0.017,-0.085,-0.312,0.040,0.179,0.177,-0.128,-0.266,0.346,-0.263,0.244,0.242,-0.165,0.123,0.002,0.219,-0.009,0.132,-0.108,-0.278,-0.170,-0.114,0.365,0.020,0.120,0.225,-0.106,0.274,-0.042,-0.232,0.040,-0.052,-0.075,-0.186,0.132,0.115,-0.090,0.210,-0.506,-0.067,0.044,0.041,-0.026,-0.217,0.280,-0.158,0.323,-0.142,-0.031]

W2 row 32:
[-0.122,0.083,-0.164,0.072,0.019,-0.289,-0.013,-0.150,-0.075,0.148,-0.167,-0.212,0.076,-0.117,0.221,0.104,-0.271,0.188,0.290,-0.419,0.134,-0.306,0.128,0.150,0.124,-0.248,0.420,0.052,-0.004,-0.483,0.054,-0.198,-0.005,0.004,0.216,0.061,0.134,-0.082,0.031,0.191,-0.396,0.337,0.022,-0.287,0.331,0.297,-0.227,0.124,-0.126,0.197,0.047,0.090,-0.056,-0.070,0.235,0.054,0.087,-0.169,0.400,0.080,-0.114,-0.023,-0.009,-0.151]

W2 row 33:
[0.095,-0.252,-0.124,0.026,-0.082,-0.158,0.104,0.214,0.373,0.114,0.116,-0.130,-0.172,0.180,-0.270,0.083,-0.127,0.256,-0.188,0.371,0.015,0.107,-0.203,0.172,-0.220,0.179,0.012,-0.106,-0.436,-0.233,-0.116,-0.002,0.076,-0.141,-0.088,-0.037,-0.177,0.112,-0.074,-0.031,0.208,-0.031,-0.300,-0.203,-0.374,-0.118,0.224,-0.375,-0.369,0.200,-0.208,-0.254,-0.130,-0.098,0.035,-0.107,-0.079,0.100,0.081,-0.126,-0.285,0.396,0.037,-0.202]

W2 row 35:
[0.054,0.053,-0.247,-0.082,0.376,-0.029,0.319,-0.069,-0.144,-0.010,-0.292,-0.123,0.143,-0.072,0.135,-0.145,-0.009,-0.249,0.217,0.252,-0.287,-0.205,0.237,0.046,-0.139,-0.249,0.203,0.115,-0.056,0.076,0.012,0.009,0.004,0.077,0.152,-0.199,0.321,0.255,0.066,0.126,0.237,0.324,-0.109,0.055,-0.093,0.270,0.130,-0.030,0.297,0.087,-0.054,-0.123,-0.116,0.410,0.289,-0.037,-0.196,-0.072,-0.035,-0.339,0.073,-0.174,-0.269,0.307]

W2 row 37:
[-0.092,0.159,0.022,-0.316,0.051,0.091,-0.090,-0.136,-0.016,0.444,-0.299,-0.280,-0.146,-0.157,-0.044,0.014,0.205,0.187,-0.166,-0.191,-0.352,-0.094,-0.204,-0.045,-0.012,0.091,0.152,0.053,0.019,0.359,-0.099,-0.250,-0.080,-0.058,0.073,0.145,-0.220,0.087,0.074,0.052,0.370,-0.088,-0.268,-0.065,0.221,0.064,-0.044,0.019,-0.092,0.079,-0.080,0.039,-0.015,0.143,0.082,0.380,0.409,0.040,-0.071,-0.254,0.463,0.111,0.161,0.083]

W2 row 39:
[0.101,-0.149,0.038,-0.032,-0.153,0.122,-0.026,-0.146,0.061,0.072,0.278,0.146,0.144,-0.074,0.113,0.129,-0.279,0.176,-0.287,0.056,0.184,0.374,-0.022,0.121,0.244,0.093,0.066,-0.052,0.372,-0.201,0.238,-0.153,-0.085,-0.034,0.002,-0.040,0.237,0.412,0.084,0.135,-0.098,0.179,-0.240,-0.171,-0.004,-0.267,-0.078,-0.017,0.149,0.054,0.247,-0.219,0.060,0.098,0.107,-0.126,0.183,0.085,-0.132,-0.266,0.016,0.182,0.161,0.410]

W2 row 41:
[0.080,-0.129,0.230,-0.275,0.144,-0.213,-0.100,0.003,-0.043,-0.195,-0.570,0.083,0.010,-0.125,0.052,0.404,-0.155,0.173,0.346,-0.203,0.136,-0.426,0.087,0.036,0.094,-0.183,-0.082,-0.247,0.166,0.261,0.040,-0.141,-0.045,-0.009,-0.128,0.517,0.418,0.065,0.060,-0.116,0.034,0.383,0.066,0.092,-0.128,-0.074,0.342,0.298,-0.050,-0.092,0.045,0.009,-0.173,0.123,-0.265,0.065,-0.012,-0.232,0.150,-0.178,0.128,0.049,-0.092,0.089]

W2 row 42:
[-0.202,-0.077,0.114,0.374,0.062,0.109,-0.085,-0.356,0.020,0.252,0.063,-0.001,-0.119,-0.278,-0.423,-0.128,-0.326,-0.214,-0.029,0.143,-0.086,0.297,0.373,0.311,0.002,0.122,-0.155,-0.064,-0.026,0.158,-0.177,0.142,-0.045,0.041,-0.072,0.069,-0.280,0.043,-0.249,0.061,0.169,0.059,0.300,0.008,0.055,-0.346,0.089,0.071,-0.183,0.088,-0.012,-0.034,0.044,-0.003,0.334,-0.052,-0.294,0.047,0.159,0.199,0.077,0.273,0.261,0.072]

W2 row 43:
[-0.107,0.203,-0.398,0.181,-0.357,0.289,-0.370,0.045,0.059,0.184,0.370,0.053,-0.145,0.082,-0.030,0.034,-0.007,-0.002,-0.008,-0.026,0.514,0.186,-0.215,0.354,0.113,0.042,-0.142,-0.185,-0.133,0.088,-0.252,0.463,-0.043,-0.265,-0.084,0.004,-0.109,0.051,-0.049,-0.071,0.422,-0.020,0.021,0.328,-0.155,0.328,0.030,-0.126,0.009,0.100,0.206,-0.086,-0.167,0.236,0.147,-0.118,0.069,0.089,0.179,-0.091,0.103,-0.047,-0.066,-0.123]

W2 row 44:
[-0.047,0.026,0.292,0.151,0.047,-0.382,-0.048,-0.109,-0.342,0.113,0.175,-0.348,0.032,0.157,0.043,-0.146,0.005,0.044,0.139,-0.010,-0.193,0.093,0.103,-0.105,0.054,0.155,-0.280,-0.138,-0.152,-0.175,0.020,-0.310,-0.270,-0.376,-0.013,0.176,0.010,0.107,-0.170,-0.077,0.181,-0.018,0.038,0.183,0.084,0.299,0.024,0.023,0.101,0.257,0.264,-0.094,-0.104,0.322,-0.302,0.290,-0.070,-0.020,-0.349,0.010,-0.296,-0.062,0.045,0.091]

W2 row 45:
[0.012,-0.035,0.286,0.176,-0.076,-0.323,-0.236,0.004,-0.071,-0.046,0.084,-0.047,-0.113,-0.291,0.279,0.164,0.241,0.005,-0.143,-0.189,0.069,-0.070,0.063,-0.240,-0.042,0.261,-0.035,0.023,0.241,-0.056,-0.311,0.056,-0.167,-0.278,-0.143,-0.333,-0.184,-0.002,0.059,0.338,0.268,-0.039,0.106,-0.180,-0.328,-0.037,0.238,-0.181,-0.197,0.206,-0.356,-0.093,0.008,0.061,0.191,-0.315,-0.052,-0.147,-0.254,0.051,0.304,-0.195,-0.122,0.068]

W2 row 46:
[-0.008,0.148,0.289,0.074,-0.177,-0.039,-0.044,-0.096,0.155,0.053,0.253,-0.317,0.046,0.085,-0.165,-0.405,-0.047,0.072,0.333,0.062,-0.183,-0.290,-0.119,-0.303,0.354,0.136,-0.356,0.021,0.246,0.363,-0.284,0.034,0.139,0.079,0.064,-0.137,0.343,0.018,0.200,0.073,0.088,0.012,-0.253,-0.105,0.030,0.307,0.045,0.050,-0.091,-0.223,-0.131,-0.198,0.193,-0.055,0.113,-0.189,0.031,-0.320,0.003,-0.097,-0.040,0.382,-0.059,-0.037]

W2 row 47:
[-0.346,-0.074,0.083,-0.186,-0.171,-0.251,0.067,-0.045,0.026,0.097,0.198,0.254,-0.327,-0.278,-0.246,-0.106,0.399,-0.153,0.243,-0.101,0.006,0.042,-0.052,0.024,-0.016,0.151,0.237,-0.094,0.090,-0.319,0.300,0.229,-0.031,0.135,0.054,0.188,0.158,0.190,-0.238,-0.496,0.016,0.148,-0.279,-0.075,-0.039,-0.095,-0.202,-0.098,-0.114,-0.231,-0.016,0.138,-0.143,-0.102,0.232,0.066,-0.067,-0.004,0.021,0.154,-0.103,-0.168,-0.246,0.190]

W2 row 48:
[-0.323,0.121,-0.071,-0.003,0.167,0.169,0.124,-0.250,0.256,0.208,0.330,-0.133,-0.110,0.122,0.137,0.090,0.145,-0.448,-0.167,0.098,0.010,0.105,0.043,-0.173,0.045,0.123,0.018,-0.028,0.037,0.082,-0.085,-0.084,0.149,-0.514,-0.058,0.270,0.011,-0.003,-0.216,0.323,-0.082,-0.229,0.066,-0.032,0.128,-0.276,0.357,-0.067,0.109,-0.128,0.013,-0.195,-0.357,-0.173,-0.053,-0.089,0.144,-0.159,0.080,-0.259,-0.080,0.005,-0.299,-0.217]

W2 row 49:
[-0.314,-0.244,0.025,0.000,0.074,0.383,-0.072,0.243,-0.041,0.175,-0.168,0.044,0.105,-0.047,0.147,-0.209,-0.391,-0.290,-0.212,-0.120,-0.172,0.287,-0.183,-0.474,0.117,0.036,-0.056,-0.576,0.054,-0.045,-0.240,0.127,0.087,-0.053,-0.200,-0.165,0.074,-0.052,-0.031,-0.071,0.315,-0.211,-0.215,0.065,0.046,-0.068,0.040,-0.097,-0.416,0.187,-0.007,-0.121,0.211,0.213,0.103,-0.117,-0.017,-0.322,-0.303,-0.198,-0.122,-0.130,0.073,-0.419]

W2 row 54:
[-0.259,-0.141,0.132,0.008,0.036,0.211,-0.252,0.264,0.030,-0.463,-0.045,-0.045,-0.138,-0.060,0.063,-0.187,-0.235,0.198,0.193,-0.017,-0.280,0.248,-0.157,0.106,-0.238,0.153,-0.239,0.192,-0.022,0.154,-0.046,-0.066,-0.292,-0.268,0.109,0.093,0.120,0.001,-0.062,0.482,0.155,0.073,-0.483,0.008,0.052,-0.083,-0.095,0.061,0.170,-0.093,-0.134,-0.253,0.120,-0.100,0.047,0.118,-0.033,-0.164,0.195,0.076,0.105,-0.378,-0.061,-0.176]

W2 row 55:
[-0.359,-0.307,-0.073,0.246,0.285,0.125,-0.385,-0.214,-0.083,-0.015,0.052,-0.113,-0.363,-0.016,-0.161,0.127,0.049,-0.140,-0.277,0.163,0.003,-0.213,-0.122,-0.015,-0.151,-0.171,-0.128,0.127,-0.034,0.115,-0.102,0.268,-0.366,-0.300,0.140,-0.313,0.128,-0.053,0.146,-0.351,-0.062,-0.121,-0.273,0.001,0.278,-0.076,0.256,-0.249,-0.017,0.216,0.081,-0.134,0.328,-0.046,-0.190,-0.303,0.118,-0.018,-0.142,-0.052,-0.033,0.172,0.080,-0.071]

W2 row 56:
[0.104,-0.014,-0.103,0.223,-0.233,0.138,-0.212,0.185,0.385,-0.056,0.133,0.070,-0.271,-0.032,-0.161,0.373,0.032,-0.313,0.259,-0.154,0.100,0.264,-0.082,0.019,-0.069,0.309,0.056,0.106,-0.098,-0.006,-0.158,0.292,0.432,-0.002,-0.160,-0.161,-0.425,0.289,-0.199,-0.035,-0.377,0.007,-0.087,0.140,0.022,-0.133,-0.008,-0.452,0.217,0.444,0.333,0.191,0.154,-0.252,0.072,0.322,-0.394,-0.098,-0.207,-0.220,-0.100,0.267,0.116,0.051]

W2 row 58:
[0.193,0.269,-0.340,-0.064,-0.145,-0.297,-0.061,0.057,0.004,0.116,-0.545,0.096,0.351,-0.091,0.049,0.012,0.151,-0.016,0.096,-0.211,0.204,0.288,-0.127,0.218,0.148,0.116,-0.035,0.231,0.163,0.184,0.407,-0.056,0.155,0.034,0.199,-0.209,0.132,-0.006,-0.005,-0.283,0.001,0.237,0.055,-0.158,0.133,-0.305,0.141,0.001,0.369,0.220,-0.087,0.269,-0.320,-0.199,0.119,0.045,0.013,0.013,0.146,0.531,-0.590,0.119,-0.069,0.006]

W2 row 60:
[0.268,0.202,-0.198,-0.322,-0.089,-0.110,0.068,0.165,-0.120,-0.156,-0.014,0.026,-0.384,-0.064,0.270,-0.413,0.148,0.021,0.051,-0.322,0.028,-0.144,-0.133,0.215,0.025,-0.007,0.231,0.269,0.062,-0.083,0.173,0.056,0.185,0.000,0.330,0.048,0.159,-0.009,-0.302,0.024,-0.227,-0.161,0.212,0.027,-0.175,-0.381,0.172,0.052,-0.112,0.061,0.364,0.231,-0.050,0.248,0.004,-0.160,-0.258,0.015,0.303,0.058,-0.258,0.163,0.513,0.218]

W2 row 61:
[-0.107,-0.055,0.090,0.068,-0.147,-0.190,0.191,-0.194,-0.177,0.057,-0.332,0.076,0.199,0.040,-0.171,-0.013,-0.100,-0.054,0.010,-0.092,0.181,0.031,0.077,-0.026,-0.326,-0.220,-0.179,0.097,0.072,0.305,0.051,0.234,0.065,-0.431,0.047,0.009,-0.193,0.161,0.078,0.398,0.180,-0.271,-0.262,-0.270,0.125,0.185,-0.240,-0.081,-0.418,-0.457,0.096,-0.176,0.245,0.279,-0.311,-0.124,-0.015,-0.235,-0.243,-0.182,-0.007,-0.018,-0.169,0.026]

W2 row 62:
[-0.235,-0.016,-0.015,-0.078,0.117,-0.247,0.019,0.013,0.124,0.071,0.031,-0.206,0.031,0.364,0.128,0.001,-0.261,-0.217,0.301,0.108,-0.004,0.074,-0.039,-0.077,-0.071,0.314,0.162,0.141,0.387,-0.018,-0.259,0.107,-0.107,0.254,-0.019,-0.038,-0.192,0.097,0.361,-0.033,0.168,-0.108,-0.186,0.163,0.230,-0.174,0.092,0.095,-0.288,0.021,0.047,-0.480,-0.024,0.294,-0.443,-0.074,-0.021,0.174,0.051,0.190,0.330,-0.119,-0.107,-0.093]

Also need W2 row 4,10,13,19,23,34,36,38,40,50,51,52,53,57,59 maybe. But maybe ignore.

This is too much. Maybe we can compute p_j using only top few. But final action maybe robust.

Let's compute p_j for j=0..3 maybe to see logits? Need all j for logits. Hmm.

Alternative: We can estimate h2_j signs by computing p_j with top contributions. Let's do for all j but approximate. We'll create table p_j. We'll use selected h1 and W2 rows. I'll compute using a subset of top 15 indices to reduce: i1,8,14,21,22,24,25,32,33,35,37,42,43,44,45,47,48,54,58,62. Maybe enough. We'll ignore smaller. Let's do.

Top h1 values:
i1=0.390
i8=-0.532
i14=0.531
i21=0.414
i22=-0.288
i24=0.220
i25=0.239
i32=-0.341
i33=-0.291
i35=0.331
i37=0.376
i42=-0.252
i43=0.408
i44=0.413
i45=0.288
i47=-0.305
i48=0.319
i54=-0.392
i58=-0.260
i62=0.207

We'll compute p_j = b2_j + sum. Need b2 list:
b2:
0 0.004
1 0.029
2 -0.023
3 -0.014
4 -0.005
5 -0.007
6 -0.018
7 0.015
8 -0.022
9 0.023
10 -0.020
11 0.014
12 0.003
13 0.002
14 0.009
15 0.017
16 0.009
17 -0.005
18 0.004
19 0.006
20 -0.009
21 0.004
22 0.023
23 0.020
24 -0.008
25 -0.011
26 0.015
27 0.007
28 -0.007
29 -0.020
30 0.015
31 0.006
32 0.009
33 0.003
34 0.018
35 0.018
36 0.004
37 -0.016
38 -0.018
39 -0.014
40 -0.011
41 0.002
42 0.011
43 -0.020
44 -0.008
45 -0.005
46 0.039
47 0.008
48 0.007
49 0.000
50 0.026
51 0.015
52 -0.020
53 -0.019
54 0.020
55 0.032
56 -0.025
57 0.025
58 0.011
59 0.000
60 -0.005
61 0.010
62 -0.002
63 0.027

We'll compute p_j for each j. This is long. Let's maybe compute only p_j for j where W3 has large magnitude? But logits sum all. However h2 tanh saturates; p_j magnitude >1.5 => h2 ~±1. We can approximate.

Let's compute p_j for j=0..63 using top 20. I'll do in a table. Need multiply each h1 by W2 row i column j. This is tedious. Maybe we can use a simpler method: Since h1 values and W2 entries are small, p_j likely within [-1,1]? Sum of 20*0.3*0.5 ~3. So some saturate. We can compute.

Let's start with j=0. We'll sum contributions for each selected i.

For j=0, W2[i][0]:
i1 -0.118 *0.390 = -0.0460
i8 0.209 * -0.532 = -0.111
i14 0.082 *0.531 = 0.0435
i21 0.162 *0.414 = 0.0671
i22 0.205 * -0.288 = -0.0590
i24 -0.089 *0.220 = -0.0196
i25 0.050 *0.239 = 0.0120
i32 -0.122 * -0.341 = 0.0416
i33 0.095 * -0.291 = -0.0276
i35 0.054 *0.331 = 0.0179
i37 -0.092 *0.376 = -0.0346
i42 -0.202 * -0.252 = 0.0509
i43 -0.107 *0.408 = -0.0437
i44 -0.047 *0.413 = -0.0194
i45 0.012 *0.288 = 0.0035
i47 -0.346 * -0.305 = 0.1055
i48 -0.323 *0.319 = -0.103
i54 -0.259 * -0.392 = 0.1015
i58 0.193 * -0.260 = -0.0502
i62 -0.235 *0.207 = -0.0486
Sum: let's add:
-0.046 -0.111=-0.157
+0.0435=-0.1135
+0.0671=-0.0464
-0.059=-0.1054
-0.0196=-0.125
+0.012=-0.113
+0.0416=-0.0714
-0.0276=-0.099
+0.0179=-0.0811
-0.0346=-0.1157
+0.0509=-0.0648
-0.0437=-0.1085
-0.0194=-0.1279
+0.0035=-0.1244
+0.1055=-0.0189
-0.103=-0.1219
+0.1015=-0.0204
-0.0502=-0.0706
-0.0486=-0.1192
+ b2 0.004 = -0.1152. So p0 ~ -0.115, h2_0 ~ -0.114.

j=1:
W2 col1:
i1 -0.015*0.390=-0.00585
i8 0.105*-0.532=-0.0559
i14 -0.061*0.531=-0.0324
i21 -0.001*0.414=-0.0004
i22 -0.282*-0.288=0.0812
i24 -0.308*0.220=-0.0678
i25 0.016*0.239=0.0038
i322? i32 0.083*-0.341=-0.0283
i33 -0.252*-0.291=0.0733
i35 0.053*0.331=0.0175
i37 0.159*0.376=0.0598
i42 -0.077*-0.252=0.0194
i43 0.203*0.408=0.0828
i44 0.026*0.413=0.0107
i45 -0.035*0.288=-0.0101
i47 -0.074*-0.305=0.0226
i48 0.121*0.319=0.0386
i54 -0.141*-0.392=0.0553
i58 0.269*-0.260=-0.0699
i62 -0.016*0.207=-0.0033
Sum: -0.0059-0.0559=-0.0618
-0.0324=-0.0942
-0.0004=-0.0946
+0.0812=-0.0134
-0.0678=-0.0812
+0.0038=-0.0774
-0.0283=-0.1057
+0.0733=-0.0324
+0.0175=-0.0149
+0.0598=0.0449
+0.0194=0.0643
+0.0828=0.1471
+0.0107=0.1578
-0.0101=0.1477
+0.0226=0.1703
+0.0386=0.2089
+0.0553=0.2642
-0.0699=0.1943
-0.0033=0.191
+ b2 0.029=0.220. p1~0.22, h2_1~0.216.

j=2:
i1 0.261*0.390=0.1018
i8 0.133*-0.532=-0.0708
i14 0.454*0.531=0.2411
i21 -0.224*0.414=-0.0927
i22 -0.025*-0.288=0.0072
i24 0.166*0.220=0.0365
i25 -0.140*0.239=-0.0335
i32 -0.164*-0.341=0.0559
i33 -0.124*-0.291=0.0361
i35 -0.247*0.331=-0.0818
i37 0.022*0.376=0.0083
i42 0.114*-0.252=-0.0287
i43 -0.398*0.408=-0.1624
i44 0.292*0.413=0.1206
i45 0.286*0.288=0.0824
i47 0.083*-0.305=-0.0253
i48 -0.071*0.319=-0.0226
i54 0.132*-0.392=-0.0517
i58 -0.340*-0.260=0.0884
i62 -0.015*0.207=-0.0031
Sum: 0.1018-0.0708=0.031
+0.2411=0.2721
-0.0927=0.1794
+0.0072=0.1866
+0.0365=0.2231
-0.0335=0.1896
+0.0559=0.2455
+0.0361=0.2816
-0.0818=0.1998
+0.0083=0.2081
-0.0287=0.1794
-0.1624=0.017
+0.1206=0.1376
+0.0824=0.220
-0.0253=0.1947
-0.0226=0.1721
-0.0517=0.1204
+0.0884=0.2088
-0.0031=0.2057
+ b2 -0.023=0.1827. p2~0.183, h2_2~0.181.

j=3:
i1 0.062*0.390=0.0242
i8 -0.188*-0.532=0.1000
i14 -0.223*0.531=-0.1184
i21 0.283*0.414=0.1172
i22 0.114*-0.288=-0.0328
i24 -0.072*0.220=-0.0158
i25 0.038*0.239=0.0091
i322? i32 0.072*-0.341=-0.0246
i33 0.026*-0.291=-0.0076
i35 -0.082*0.331=-0.0271
i37 -0.316*0.376=-0.1188
i42 0.374*-0.252=-0.0942
i43 0.181*0.408=0.0738
i44 0.151*0.413=0.0624
i45 0.176*0.288=0.0507
i47 -0.186*-0.305=0.0567
i48 -0.003*0.319=-0.0010
i54 0.008*-0.392=-0.0031
i58 -0.064*-0.260=0.0166
i62 -0.078*0.207=-0.0161
Sum: 0.0242+0.100=0.1242
-0.1184=0.0058
+0.1172=0.123
-0.0328=0.0902
-0.0158=0.0744
+0.0091=0.0835
-0.0246=0.0589
-0.0076=0.0513
-0.0271=0.0242
-0.1188=-0.0946
-0.0942=-0.1888
+0.0738=-0.115
+0.0624=-0.0526
+0.0507=-0.0019
+0.0567=0.0548
-0.001=0.0538
-0.0031=0.0507
+0.0166=0.0673
-0.0161=0.0512
+ b2 -0.014=0.0372. p3~0.037, h2_3~0.037.

j=4:
i1 -0.104*0.390=-0.0406
i8 0.209*-0.532=-0.1112
i14 0.106*0.531=0.0563
i21 0.373*0.414=0.1544
i22 -0.232*-0.288=0.0668
i24 0.001*0.220=0.0002
i25 0.081*0.239=0.0194
i32 0.019*-0.341=-0.0065
i33 -0.082*-0.291=0.0239
i35 0.376*0.331=0.1245
i37 0.051*0.376=0.0192
i42 0.062*-0.252=-0.0156
i43 -0.357*0.408=-0.1457
i44 0.047*0.413=0.0194
i45 -0.076*0.288=-0.0219
i47 -0.171*-0.305=0.0522
i48 0.167*0.319=0.0533
i54 0.036*-0.392=-0.0141
i58 -0.145*-0.260=0.0377
i62 0.117*0.207=0.0242
Sum: -0.0406-0.1112=-0.1518
+0.0563=-0.0955
+0.1544=0.0589
+0.0668=0.1257
+0.0002=0.1259
+0.0194=0.1453
-0.0065=0.1388
+0.0239=0.1627
+0.1245=0.2872
+0.0192=0.3064
-0.0156=0.2908
-0.1457=0.1451
+0.0194=0.1645
-0.0219=0.1426
+0.0522=0.1948
+0.0533=0.2481
-0.0141=0.234
+0.0377=0.2717
+0.0242=0.2959
+ b2 -0.005=0.2909. p4~0.291, h2_4~0.283.

j=5:
i1 0.230*0.390=0.0897
i8 -0.041*-0.532=0.0218
i14 0.300*0.531=0.1593
i21 -0.133*0.414=-0.0551
i22 0.312*-0.288=-0.0899
i24 0.005*0.220=0.0011
i25 -0.068*0.239=-0.0163
i32 -0.289*-0.341=0.0985
i33 -0.158*-0.291=0.0460
i35 -0.029*0.331=-0.0096
i37 0.091*0.376=0.0342
i42 0.109*-0.252=-0.0275
i43 0.289*0.408=0.1179
i44 -0.382*0.413=-0.1578
i45 -0.323*0.288=-0.0930
i47 -0.251*-0.305=0.0766
i48 0.169*0.319=0.0539
i54 0.211*-0.392=-0.0827
i58 -0.297*-0.260=0.0772
i62 -0.247*0.207=-0.0511
Sum: 0.0897+0.0218=0.1115
+0.1593=0.2708
-0.0551=0.2157
-0.0899=0.1258
+0.0011=0.1269
-0.0163=0.1106
+0.0985=0.2091
+0.046=0.2551
-0.0096=0.2455
+0.0342=0.2797
-0.0275=0.2522
+0.1179=0.3701
-0.1578=0.2123
-0.093=0.1193
+0.0766=0.1959
+0.0539=0.2498
-0.0827=0.1671
+0.0772=0.2443
-0.0511=0.1932
+ b2 -0.007=0.1862. p5~0.186.

j=6:
i1 0.067*0.390=0.0261
i8 -0.123*-0.532=0.0654
i14 0.001*0.531=0.0005
i21 0.042*0.414=0.0174
i22 -0.070*-0.288=0.0202
i24 0.092*0.220=0.0202
i25 0.127*0.239=0.0304
i32 -0.013*-0.341=0.0044
i33 0.104*-0.291=-0.0303
i35 0.319*0.331=0.1056
i37 -0.090*0.376=-0.0338
i42 -0.085*-0.252=0.0214
i43 -0.370*0.408=-0.1510
i44 -0.048*0.413=-0.0198
i45 -0.236*0.288=-0.0680
i47 0.067*-0.305=-0.0204
i48 0.124*0.319=0.0396
i54 -0.252*-0.392=0.0988
i58 -0.061*-0.260=0.0159
i62 0.019*0.207=0.0039
Sum: 0.0261+0.0654=0.0915
+0.0005=0.092
+0.0174=0.1094
+0.0202=0.1296
+0.0202=0.1498
+0.0304=0.1802
+0.0044=0.1846
-0.0303=0.1543
+0.1056=0.2599
-0.0338=0.2261
+0.0214=0.2475
-0.151=0.0965
-0.0198=0.0767
-0.068=0.0087
-0.0204=-0.0117
+0.0396=0.0279
+0.0988=0.1267
+0.0159=0.1426
+0.0039=0.1465
+ b2 -0.018=0.1285. p6~0.129.

j=7:
i1 0.070*0.390=0.0273
i8 -0.293*-0.532=0.1559
i14 -0.107*0.531=-0.0568
i21 0.087*0.414=0.0360
i22 -0.165*-0.288=0.0475
i24 -0.196*0.220=-0.0431
i25 -0.077*0.239=-0.0184
i32 -0.150*-0.341=0.0512
i33 0.214*-0.291=-0.0623
i35 -0.069*0.331=-0.0228
i37 -0.136*0.376=-0.0511
i42 -0.356*-0.252=0.0897
i43 0.045*0.408=0.0184
i44 -0.109*0.413=-0.0450
i45 0.004*0.288=0.0012
i47 -0.045*-0.305=0.0137
i48 -0.250*0.319=-0.0798
i54 0.264*-0.392=-0.1035
i58 0.057*-0.260=-0.0148
i62 0.013*0.207=0.0027
Sum: 0.0273+0.1559=0.1832
-0.0568=0.1264
+0.036=0.1624
+0.0475=0.2099
-0.0431=0.1668
-0.0184=0.1484
+0.0512=0.1996
-0.0623=0.1373
-0.0228=0.1145
-0.0511=0.0634
+0.0897=0.1531
+0.0184=0.1715
-0.045=0.1265
+0.0012=0.1277
+0.0137=0.1414
-0.0798=0.0616
-0.1035=-0.0419
-0.0148=-0.0567
+0.0027=-0.054
+ b2 0.015=-0.039. p7~-0.039.

j=8:
i1 -0.011*0.390=-0.0043
i8 0.420*-0.532=-0.2234
i14 -0.005*0.531=-0.0027
i21 -0.102*0.414=-0.0422
i22 -0.014*-0.288=0.0040
i24 0.238*0.220=0.0524
i25 0.144*0.239=0.0344
i32 -0.075*-0.341=0.0256
i33 0.373*-0.291=-0.1085
i35 -0.144*0.331=-0.0477
i37 -0.016*0.376=-0.0060
i42 0.020*-0.252=-0.0050
i43 0.059*0.408=0.0241
i44 -0.342*0.413=-0.1412
i45 -0.071*0.288=-0.0204
i47 0.026*-0.305=-0.0079
i48 0.256*0.319=0.0817
i54 0.030*-0.392=-0.0118
i58 0.004*-0.260=-0.0010
i62 0.124*0.207=0.0257
Sum: -0.0043-0.2234=-0.2277
-0.0027=-0.2304
-0.0422=-0.2726
+0.004=-0.2686
+0.0524=-0.2162
+0.0344=-0.1818
+0.0256=-0.1562
-0.1085=-0.2647
-0.0477=-0.3124
-0.006=-0.3184
-0.005=-0.3234
+0.0241=-0.2993
-0.1412=-0.4405
-0.0204=-0.4609
-0.0079=-0.4688
+0.0817=-0.3871
-0.0118=-0.3989
-0.001=-0.3999
+0.0257=-0.3742
+ b2 -0.022=-0.3962. p8~-0.396, h2_8~-0.377.

j=9:
i1 0.088*0.390=0.0343
i8 -0.031*-0.532=0.0165
i14 -0.253*0.531=-0.1343
i21 0.108*0.414=0.0447
i22 0.265*-0.288=-0.0763
i24 0.370*0.220=0.0814
i25 0.115*0.239=0.0275
i32 0.148*-0.341=-0.0505
i33 0.114*-0.291=-0.0332
i35 -0.010*0.331=-0.0033
i37 0.444*0.376=0.1669
i42 0.252*-0.252=-0.0635
i43 0.184*0.408=0.0751
i44 0.113*0.413=0.0467
i45 -0.046*0.288=-0.0132
i47 0.097*-0.305=-0.0296
i48 0.208*0.319=0.0664
i54 -0.463*-0.392=0.1815
i58 0.116*-0.260=-0.0302
i62 0.071*0.207=0.0147
Sum: 0.0343+0.0165=0.0508
-0.1343=-0.0835
+0.0447=-0.0388
-0.0763=-0.1151
+0.0814=-0.0337
+0.0275=-0.0062
-0.0505=-0.0567
-0.0332=-0.0899
-0.0033=-0.0932
+0.1669=0.0737
-0.0635=0.0102
+0.0751=0.0853
+0.0467=0.132
-0.0132=0.1188
-0.0296=0.0892
+0.0664=0.1556
+0.1815=0.3371
-0.0302=0.3069
+0.0147=0.3216
+ b2 0.023=0.3446. p9~0.345.

j=10:
i1 0.217*0.390=0.0846
i8 -0.077*-0.532=0.0410
i14 -0.053*0.531=-0.0281
i21 -0.113*0.414=-0.0468
i22 -0.222*-0.288=0.0639
i24 -0.105*0.220=-0.0231
i25 -0.071*0.239=-0.0170
i32 -0.167*-0.341=0.0569
i33 0.116*-0.291=-0.0338
i35 -0.292*0.331=-0.0967
i37 -0.299*0.376=-0.1124
i42 0.063*-0.252=-0.0159
i43 0.370*0.408=0.1510
i44 0.175*0.413=0.0723
i45 0.084*0.288=0.0242
i47 0.198*-0.305=-0.0604
i48 0.330*0.319=0.1053
i54 -0.045*-0.392=0.0176
i58 -0.545*-0.260=0.1417
i62 0.031*0.207=0.0064
Sum: 0.0846+0.041=0.1256
-0.0281=0.0975
-0.0468=0.0507
+0.0639=0.1146
-0.0231=0.0915
-0.017=0.0745
+0.0569=0.1314
-0.0338=0.0976
-0.0967=0.0009
-0.1124=-0.1115
-0.0159=-0.1274
+0.151=0.0236
+0.0723=0.0959
+0.0242=0.1201
-0.0604=0.0597
+0.1053=0.165
+0.0176=0.1826
+0.1417=0.3243
+0.0064=0.3307
+ b2 -0.020=0.3107. p10~0.311.

j=11:
i1 0.031*0.390=0.0121
i8 -0.211*-0.532=0.1123
i14 -0.102*0.531=-0.0542
i21 0.129*0.414=0.0534
i22 0.102*-0.288=-0.0294
i24 0.038*0.220=0.0084
i25 0.165*0.239=0.0394
i32 -0.212*-0.341=0.0723
i33 -0.130*-0.291=0.0378
i35 -0.123*0.331=-0.0407
i37 -0.280*0.376=-0.1053
i42 -0.001*-0.252=0.0003
i43 0.053*0.408=0.0216
i44 -0.348*0.413=-0.1437
i45 -0.047*0.288=-0.0135
i47 0.254*-0.305=-0.0775
i48 -0.133*0.319=-0.0424
i54 -0.045*-0.392=0.0176
i58 0.096*-0.260=-0.0250
i62 -0.206*0.207=-0.0426
Sum: 0.0121+0.1123=0.1244
-0.0542=0.0702
+0.0534=0.1236
-0.0294=0.0942
+0.0084=0.1026
+0.0394=0.142
+0.0723=0.2143
+0.0378=0.2521
-0.0407=0.2114
-0.1053=0.1061
+0.0003=0.1064
+0.0216=0.128
-0.1437=-0.0157
-0.0135=-0.0292
-0.0775=-0.1067
-0.0424=-0.1491
+0.0176=-0.1315
-0.025=-0.1565
-0.0426=-0.1991
+ b2 0.014=-0.1851. p11~-0.185.

j=12:
i1 -0.069*0.390=-0.0269
i8 -0.124*-0.532=0.0660
i14 0.418*0.531=0.2220
i21 -0.007*0.414=-0.0029
i22 0.430*-0.288=-0.1238
i24 -0.396*0.220=-0.0871
i25 -0.087*0.239=-0.0208
i32 0.076*-0.341=-0.0259
i33 -0.172*-0.291=0.0501
i35 0.143*0.331=0.0473
i37 -0.146*0.376=-0.0549
i42 -0.119*-0.252=0.0300
i43 -0.145*0.408=-0.0592
i44 0.032*0.413=0.0132
i45 -0.113*0.288=-0.0325
i47 -0.327*-0.305=0.0997
i48 -0.110*0.319=-0.0351
i54 -0.138*-0.392=0.0541
i58 0.351*-0.260=-0.0913
i62 0.031*0.207=0.0064
Sum: -0.0269+0.066=0.0391
+0.222=0.2611
-0.0029=0.2582
-0.1238=0.1344
-0.0871=0.0473
-0.0208=0.0265
-0.0259=0.0006
+0.0501=0.0507
+0.0473=0.098
-0.0549=0.0431
+0.030=0.0731
-0.0592=0.0139
+0.0132=0.0271
-0.0325=-0.0054
+0.0997=0.0943
-0.0351=0.0592
+0.0541=0.1133
-0.0913=0.022
+0.0064=0.0284
+ b2 0.003=0.0314. p12~0.031.

j=13:
i1 0.077*0.390=0.0300
i8 -0.257*-0.532=0.1367
i14 0.156*0.531=0.0828
i21 0.122*0.414=0.0505
i22 -0.403*-0.288=0.1161
i24 -0.137*0.220=-0.0301
i25 -0.167*0.239=-0.0399
i32 -0.117*-0.341=0.0399
i33 0.180*-0.291=-0.0524
i35 -0.072*0.331=-0.0238
i37 -0.157*0.376=-0.0590
i42 -0.278*-0.252=0.0701
i43 0.082*0.408=0.0335
i44 0.157*0.413=0.0648
i45 -0.291*0.288=-0.0838
i47 -0.278*-0.305=0.0848
i48 0.122*0.319=0.0389
i54 -0.060*-0.392=0.0235
i58 -0.091*-0.260=0.0237
i62 0.364*0.207=0.0753
Sum: 0.030+0.1367=0.1667
+0.0828=0.2495
+0.0505=0.300
+0.1161=0.4161
-0.0301=0.386
-0.0399=0.3461
+0.0399=0.386
-0.0524=0.3336
-0.0238=0.3098
-0.059=0.2508
+0.0701=0.3209
+0.0335=0.3544
+0.0648=0.4192
-0.0838=0.3354
+0.0848=0.4202
+0.0389=0.4591
+0.0235=0.4826
+0.0237=0.5063
+0.0753=0.5816
+ b2 0.002=0.5836. p13~0.584, h2_13~0.525.

j=14:
i1 0.223*0.390=0.0870
i8 0.186*-0.532=-0.0990
i14 -0.149*0.531=-0.0791
i21 -0.187*0.414=-0.0774
i22 0.189*-0.288=-0.0544
i24 0.083*0.220=0.0183
i25 0.097*0.239=0.0232
i32 0.221*-0.341=-0.0754
i33 -0.270*-0.291=0.0786
i35 0.135*0.331=0.0447
i37 -0.044*0.376=-0.0165
i42 -0.423*-0.252=0.1066
i43 -0.030*0.408=-0.0122
i44 0.043*0.413=0.0178
i45 0.279*0.288=0.0804
i47 -0.246*-0.305=0.0750
i48 0.137*0.319=0.0437
i54 0.063*-0.392=-0.0247
i58 0.049*-0.260=-0.0127
i62 0.128*0.207=0.0265
Sum: 0.087-0.099=-0.012
-0.0791=-0.0911
-0.0774=-0.1685
-0.0544=-0.2229
+0.0183=-0.2046
+0.0232=-0.1814
-0.0754=-0.2568
+0.0786=-0.1782
+0.0447=-0.1335
-0.0165=-0.150
+0.1066=-0.0434
-0.0122=-0.0556
+0.0178=-0.0378
+0.0804=0.0426
+0.075=0.1176
+0.0437=0.1613
-0.0247=0.1366
-0.0127=0.1239
+0.0265=0.1504
+ b2 0.009=0.1594. p14~0.159.

j=15:
i1 0.189*0.390=0.0737
i8 -0.226*-0.532=0.1202
i14 -0.066*0.531=-0.0350
i21 -0.308*0.414=-0.1275
i22 -0.065*-0.288=0.0187
i24 -0.015*0.220=-0.0033
i25 -0.124*0.239=-0.0296
i32 0.104*-0.341=-0.0355
i33 0.083*-0.291=-0.0242
i35 -0.145*0.331=-0.0480
i37 0.014*0.376=0.0053
i42 -0.128*-0.252=0.0323
i43 0.034*0.408=0.0139
i44 -0.146*0.413=-0.0603
i45 0.164*0.288=0.0472
i47 -0.106*-0.305=0.0323
i48 0.090*0.319=0.0287
i54 -0.187*-0.392=0.0733
i58 0.012*-0.260=-0.0031
i62 0.001*0.207=0.0002
Sum: 0.0737+0.1202=0.1939
-0.035=0.1589
-0.1275=0.0314
+0.0187=0.0501
-0.0033=0.0468
-0.0296=0.0172
-0.0355=-0.0183
-0.0242=-0.0425
-0.048=-0.0905
+0.0053=-0.0852
+0.0323=-0.0529
+0.0139=-0.039
-0.0603=-0.0993
+0.0472=-0.0521
+0.0323=-0.0198
+0.0287=0.0089
+0.0733=0.0822
-0.0031=0.0791
+0.0002=0.0793
+ b2 0.017=0.0963. p15~0.096.

j=16:
i1 -0.135*0.390=-0.0527
i8 -0.245*-0.532=0.1303
i14 0.212*0.531=0.1126
i21 0.149*0.414=0.0617
i22 0.221*-0.288=-0.0636
i24 -0.082*0.220=-0.0180
i25 0.081*0.239=0.0194
i32 -0.271*-0.341=0.0924
i33 -0.127*-0.291=0.0370
i35 -0.009*0.331=-0.0030
i37 0.205*0.376=0.0771
i42 -0.326*-0.252=0.0822
i43 -0.007*0.408=-0.0029
i44 0.005*0.413=0.0021
i45 0.241*0.288=0.0694
i47 0.399*-0.305=-0.1217
i48 0.145*0.319=0.0463
i54 -0.235*-0.392=0.0921
i58 0.151*-0.260=-0.0393
i62 -0.261*0.207=-0.0540
Sum: -0.0527+0.1303=0.0776
+0.1126=0.1902
+0.0617=0.2519
-0.0636=0.1883
-0.018=0.1703
+0.0194=0.1897
+0.0924=0.2821
+0.037=0.3191
-0.003=0.3161
+0.0771=0.3932
+0.0822=0.4754
-0.0029=0.4725
+0.0021=0.4746
+0.0694=0.544
-0.1217=0.4223
+0.0463=0.4686
+0.0921=0.5607
-0.0393=0.5214
-0.054=0.4674
+ b2 0.009=0.4764. p16~0.476.

j=17:
i1 -0.328*0.390=-0.1279
i8 -0.235*-0.532=0.1250
i14 0.182*0.531=0.0966
i21 0.107*0.414=0.0443
i22 -0.092*-0.288=0.0265
i24 -0.030*0.220=-0.0066
i25 0.261*0.239=0.0624
i32 0.188*-0.341=-0.0641
i33 0.256*-0.291=-0.0745
i35 -0.249*0.331=-0.0824
i37 0.187*0.376=0.0703
i42 -0.214*-0.252=0.0539
i43 -0.002*0.408=-0.0008
i44 0.044*0.413=0.0182
i45 0.005*0.288=0.0014
i47 -0.153*-0.305=0.0467
i48 -0.448*0.319=-0.1429
i54 0.198*-0.392=-0.0776
i58 -0.016*-0.260=0.0042
i62 -0.217*0.207=-0.0449
Sum: -0.1279+0.125=-0.0029
+0.0966=0.0937
+0.0443=0.138
+0.0265=0.1645
-0.0066=0.1579
+0.0624=0.2203
-0.0641=0.1562
-0.0745=0.0817
-0.0824=-0.0007
+0.0703=0.0696
+0.0539=0.1235
-0.0008=0.1227
+0.0182=0.1409
+0.0014=0.1423
+0.0467=0.189
-0.1429=0.0461
-0.0776=-0.0315
+0.0042=-0.0273
-0.0449=-0.0722
+ b2 -0.005=-0.0772. p17~-0.077.

j=18:
i1 0.178*0.390=0.0694
i8 0.064*-0.532=-0.0340
i14 0.179*0.531=0.0950
i21 0.299*0.414=0.1238
i22 0.388*-0.288=-0.1117
i24 0.050*0.220=0.0110
i25 0.368*0.239=0.0880
i32 0.290*-0.341=-0.0989
i33 -0.188*-0.291=0.0547
i35 0.217*0.331=0.0718
i37 -0.166*0.376=-0.0624
i42 -0.029*-0.252=0.0073
i43 -0.008*0.408=-0.0033
i44 0.139*0.413=0.0574
i45 -0.143*0.288=-0.0412
i47 0.243*-0.305=-0.0741
i48 -0.167*0.319=-0.0533
i54 0.193*-0.392=-0.0757
i58 0.096*-0.260=-0.0250
i62 0.301*0.207=0.0623
Sum: 0.0694-0.034=0.0354
+0.095=0.1304
+0.1238=0.2542
-0.1117=0.1425
+0.011=0.1535
+0.088=0.2415
-0.0989=0.1426
+0.0547=0.1973
+0.0718=0.2691
-0.0624=0.2067
+0.0073=0.214
-0.0033=0.2107
+0.0574=0.2681
-0.0412=0.2269
-0.0741=0.1528
-0.0533=0.0995
-0.0757=0.0238
-0.025=-0.0012
+0.0623=0.0611
+ b2 0.004=0.0651. p18~0.065.

j=19:
i1 0.061*0.390=0.0238
i8 0.191*-0.532=-0.1016
i14 -0.238*0.531=-0.1264
i21 0.014*0.414=0.0058
i22 0.200*-0.288=-0.0576
i24 0.031*0.220=0.0068
i25 0.024*0.239=0.0057
i32 -0.419*-0.341=0.1429
i33 0.371*-0.291=-0.1080
i35 0.252*0.331=0.0834
i37 -0.191*0.376=-0.0718
i42 0.143*-0.252=-0.0360
i43 -0.026*0.408=-0.0106
i44 -0.010*0.413=-0.0041
i45 -0.189*0.288=-0.0544
i47 -0.101*-0.305=0.0308
i48 0.098*0.319=0.0313
i54 -0.017*-0.392=0.0067
i58 -0.211*-0.260=0.0549
i62 0.108*0.207=0.0224
Sum: 0.0238-0.1016=-0.0778
-0.1264=-0.2042
+0.0058=-0.1984
-0.0576=-0.256
+0.0068=-0.2492
+0.0057=-0.2435
+0.1429=-0.1006
-0.108=-0.2086
+0.0834=-0.1252
-0.0718=-0.197
-0.036=-0.233
-0.0106=-0.2436
-0.0041=-0.2477
-0.0544=-0.3021
+0.0308=-0.2713
+0.0313=-0.240
+0.0067=-0.2333
+0.0549=-0.1784
+0.0224=-0.156
+ b2 0.006=-0.150. p19~-0.150.

j=20:
i1 0.078*0.390=0.0304
i8 0.218*-0.532=-0.1160
i14 0.086*0.531=0.0457
i21 0.276*0.414=0.1143
i22 -0.209*-0.288=0.0602
i24 0.125*0.220=0.0275
i25 -0.406*0.239=-0.0970
i32 0.134*-0.341=-0.0457
i33 0.015*-0.291=-0.0044
i35 -0.287*0.331=-0.0950
i37 -0.352*0.376=-0.1324
i42 -0.086*-0.252=0.0217
i43 0.514*0.408=0.2097
i44 -0.193*0.413=-0.0797
i45 0.069*0.288=0.0199
i47 0.006*-0.305=-0.0018
i48 0.010*0.319=0.0032
i54 -0.280*-0.392=0.1098
i58 0.204*-0.260=-0.0530
i62 -0.004*0.207=-0.0008
Sum: 0.0304-0.116=-0.0856
+0.0457=-0.0399
+0.1143=0.0744
+0.0602=0.1346
+0.0275=0.1621
-0.097=0.0651
-0.0457=0.0194
-0.0044=0.015
-0.095=-0.08
-0.1324=-0.2124
+0.0217=-0.1907
+0.2097=0.019
-0.0797=-0.0607
+0.0199=-0.0408
-0.0018=-0.0426
+0.0032=-0.0394
+0.1098=0.0704
-0.053=0.0174
-0.0008=0.0166
+ b2 -0.009=0.0076. p20~0.008.

j=21:
i1 0.251*0.390=0.0979
i8 -0.093*-0.532=0.0495
i14 0.046*0.531=0.0244
i21 -0.019*0.414=-0.0079
i22 -0.133*-0.288=0.0383
i24 0.015*0.220=0.0033
i25 -0.031*0.239=-0.0074
i32 -0.306*-0.341=0.1043
i33 0.107*-0.291=-0.0311
i35 -0.205*0.331=-0.0679
i37 -0.094*0.376=-0.0353
i42 0.297*-0.252=-0.0748
i43 0.186*0.408=0.0759
i44 0.093*0.413=0.0384
i45 -0.070*0.288=-0.0202
i47 0.042*-0.305=-0.0128
i48 0.105*0.319=0.0335
i54 0.248*-0.392=-0.0972
i58 0.288*-0.260=-0.0749
i62 0.074*0.207=0.0153
Sum: 0.0979+0.0495=0.1474
+0.0244=0.1718
-0.0079=0.1639
+0.0383=0.2022
+0.0033=0.2055
-0.0074=0.1981
+0.1043=0.3024
-0.0311=0.2713
-0.0679=0.2034
-0.0353=0.1681
-0.0748=0.0933
+0.0759=0.1692
+0.0384=0.2076
-0.0202=0.1874
-0.0128=0.1746
+0.0335=0.2081
-0.0972=0.1109
-0.0749=0.036
+0.0153=0.0513
+ b2 0.004=0.0553. p21~0.055.

j=22:
i1 -0.030*0.390=-0.0117
i8 0.166*-0.532=-0.0883
i14 0.273*0.531=0.1450
i21 0.029*0.414=0.0120
i22 -0.053*-0.288=0.0153
i24 -0.059*0.220=-0.0130
i25 -0.104*0.239=-0.0249
i32 0.128*-0.341=-0.0436
i33 -0.203*-0.291=0.0591
i35 0.237*0.331=0.0784
i37 -0.204*0.376=-0.0767
i42 0.373*-0.252=-0.0940
i43 -0.215*0.408=-0.0877
i44 0.103*0.413=0.0425
i45 0.063*0.288=0.0181
i47 -0.052*-0.305=0.0159
i48 0.043*0.319=0.0137
i54 -0.157*-0.392=0.0615
i58 -0.127*-0.260=0.0330
i62 -0.039*0.207=-0.0081
Sum: -0.0117-0.0883=-0.100
+0.145=0.045
+0.012=0.057
+0.0153=0.0723
-0.013=0.0593
-0.0249=0.0344
-0.0436=-0.0092
+0.0591=0.0499
+0.0784=0.1283
-0.0767=0.0516
-0.094=-0.0424
-0.0877=-0.1301
+0.0425=-0.0876
+0.0181=-0.0695
+0.0159=-0.0536
+0.0137=-0.0399
+0.0615=0.0216
+0.033=0.0546
-0.0081=0.0465
+ b2 0.023=0.0695. p22~0.070.

j=23:
i1 0.154*0.390=0.0601
i8 -0.132*-0.532=0.0702
i14 -0.078*0.531=-0.0414
i21 0.138*0.414=0.0571
i22 0.005*-0.288=-0.0014
i24 0.149*0.220=0.0328
i25 -0.221*0.239=-0.0528
i32 0.150*-0.341=-0.0512
i33 0.172*-0.291=-0.0501
i35 0.046*0.331=0.0152
i37 -0.045*0.376=-0.0169
i42 0.311*-0.252=-0.0784
i43 0.354*0.408=0.1444
i44 -0.105*0.413=-0.0434
i45 -0.240*0.288=-0.0691
i47 0.024*-0.305=-0.0073
i48 -0.173*0.319=-0.0552
i54 0.106*-0.392=-0.0416
i58 0.218*-0.260=-0.0567
i62 -0.077*0.207=-0.0159
Sum: 0.0601+0.0702=0.1303
-0.0414=0.0889
+0.0571=0.146
-0.0014=0.1446
+0.0328=0.1774
-0.0528=0.1246
-0.0512=0.0734
-0.0501=0.0233
+0.0152=0.0385
-0.0169=0.0216
-0.0784=-0.0568
+0.1444=0.0876
-0.0434=0.0442
-0.0691=-0.0249
-0.0073=-0.0322
-0.0552=-0.0874
-0.0416=-0.129
-0.0567=-0.1857
-0.0159=-0.2016
+ b2 0.020=-0.1816. p23~-0.182.

j=24:
i1 0.087*0.390=0.0339
i8 -0.154*-0.532=0.0819
i14 -0.091*0.531=-0.0483
i21 0.458*0.414=0.1896
i22 0.062*-0.288=-0.0179
i24 -0.079*0.220=-0.0174
i25 -0.327*0.239=-0.0782
i32 0.124*-0.341=-0.0423
i33 -0.220*-0.291=0.0640
i35 -0.139*0.331=-0.0460
i37 -0.012*0.376=-0.0045
i42 0.002*-0.252=-0.0005
i43 0.113*0.408=0.0461
i44 0.054*0.413=0.0223
i45 -0.042*0.288=-0.0121
i47 -0.016*-0.305=0.0049
i48 0.045*0.319=0.0144
i54 -0.238*-0.392=0.0933
i58 0.148*-0.260=-0.0385
i62 -0.071*0.207=-0.0147
Sum: 0.0339+0.0819=0.1158
-0.0483=0.0675
+0.1896=0.2571
-0.0179=0.2392
-0.0174=0.2218
-0.0782=0.1436
-0.0423=0.1013
+0.064=0.1653
-0.046=0.1193
-0.0045=0.1148
-0.0005=0.1143
+0.0461=0.1604
+0.0223=0.1827
-0.0121=0.1706
+0.0049=0.1755
+0.0144=0.1899
+0.0933=0.2832
-0.0385=0.2447
-0.0147=0.230
+ b2 -0.008=0.222. p24~0.222.

j=25:
i1 -0.050*0.390=-0.0195
i8 -0.206*-0.532=0.1096
i14 -0.063*0.531=-0.0335
i21 -0.086*0.414=-0.0356
i22 0.246*-0.288=-0.0708
i24 0.219*0.220=0.0482
i25 -0.267*0.239=-0.0638
i32 -0.248*-0.341=0.0846
i33 0.179*-0.291=-0.0521
i35 -0.249*0.331=-0.0824
i37 0.091*0.376=0.0342
i42 0.122*-0.252=-0.0307
i43 0.042*0.408=0.0171
i44 0.155*0.413=0.0640
i45 0.261*0.288=0.0752
i47 0.151*-0.305=-0.0461
i48 0.123*0.319=0.0392
i54 0.153*-0.392=-0.0600
i58 0.116*-0.260=-0.0302
i62 0.314*0.207=0.0650
Sum: -0.0195+0.1096=0.0901
-0.0335=0.0566
-0.0356=0.021
-0.0708=-0.0498
+0.0482=-0.0016
-0.0638=-0.0654
+0.0846=0.0192
-0.0521=-0.0329
-0.0824=-0.1153
+0.0342=-0.0811
-0.0307=-0.1118
+0.0171=-0.0947
+0.064=-0.0307
+0.0752=0.0445
-0.0461=-0.0016
+0.0392=0.0376
-0.060=-0.0224
-0.0302=-0.0526
+0.065=0.0124
+ b2 -0.011=0.0014. p25~0.001.

j=26:
i1 -0.066*0.390=-0.0257
i8 -0.212*-0.532=0.1128
i14 0.144*0.531=0.0765
i21 -0.054*0.414=-0.0224
i22 0.222*-0.288=-0.0639
i24 -0.165*0.220=-0.0363
i25 -0.627*0.239=-0.1499
i32 0.420*-0.341=-0.1432
i33 0.012*-0.291=-0.0035
i35 0.203*0.331=0.0672
i37 0.152*0.376=0.0572
i42 -0.155*-0.252=0.0391
i43 -0.142*0.408=-0.0579
i44 -0.280*0.413=-0.1156
i45 -0.035*0.288=-0.0101
i47 0.237*-0.305=-0.0723
i48 0.018*0.319=0.0057
i54 -0.239*-0.392=0.0937
i58 -0.035*-0.260=0.0091
i62 0.162*0.207=0.0335
Sum: -0.0257+0.1128=0.0871
+0.0765=0.1636
-0.0224=0.1412
-0.0639=0.0773
-0.0363=0.041
-0.1499=-0.1089
-0.1432=-0.2521
-0.0035=-0.2556
+0.0672=-0.1884
+0.0572=-0.1312
+0.0391=-0.0921
-0.0579=-0.150
-0.1156=-0.2656
-0.0101=-0.2757
-0.0723=-0.348
+0.0057=-0.3423
+0.0937=-0.2486
+0.0091=-0.2395
+0.0335=-0.206
+ b2 0.015=-0.191. p26~-0.191.

j=27:
i1 -0.045*0.390=-0.0176
i8 -0.053*-0.532=0.0282
i14 0.082*0.531=0.0435
i21 -0.033*0.414=-0.0137
i22 0.370*-0.288=-0.1066
i24 -0.127*0.220=-0.0279
i25 -0.067*0.239=-0.0160
i32 0.052*-0.341=-0.0177
i33 -0.106*-0.291=0.0308
i35 0.115*0.331=0.0381
i37 0.053*0.376=0.0199
i42 -0.064*-0.252=0.0161
i43 -0.185*0.408=-0.0755
i44 -0.138*0.413=-0.0570
i45 0.023*0.288=0.0066
i47 -0.094*-0.305=0.0287
i48 -0.028*0.319=-0.0089
i54 0.192*-0.392=-0.0753
i58 0.231*-0.260=-0.0601
i62 0.141*0.207=0.0292
Sum: -0.0176+0.0282=0.0106
+0.0435=0.0541
-0.0137=0.0404
-0.1066=-0.0662
-0.0279=-0.0941
-0.016=-0.1101
-0.0177=-0.1278
+0.0308=-0.097
+0.0381=-0.0589
+0.0199=-0.039
+0.0161=-0.0229
-0.0755=-0.0984
-0.057=-0.1554
+0.0066=-0.1488
+0.0287=-0.1201
-0.0089=-0.129
-0.0753=-0.2043
-0.0601=-0.2644
+0.0292=-0.2352
+ b2 0.007=-0.2282. p27~-0.228.

j=28:
i1 -0.381*0.390=-0.1486
i8 0.120*-0.532=-0.0638
i14 -0.203*0.531=-0.1078
i21 -0.103*0.414=-0.0426
i22 -0.116*-0.288=0.0334
i24 -0.233*0.220=-0.0513
i25 0.093*0.239=0.0222
i32 -0.004*-0.341=0.0014
i33 -0.436*-0.291=0.1269
i35 -0.056*0.331=-0.0185
i37 0.019*0.376=0.0071
i42 -0.026*-0.252=0.0066
i43 -0.133*0.408=-0.0543
i44 -0.152*0.413=-0.0628
i45 0.241*0.288=0.0694
i47 0.090*-0.305=-0.0275
i48 0.037*0.319=0.0118
i54 -0.022*-0.392=0.0086
i58 0.163*-0.260=-0.0424
i62 0.387*0.207=0.0801
Sum: -0.1486-0.0638=-0.2124
-0.1078=-0.3202
-0.0426=-0.3628
+0.0334=-0.3294
-0.0513=-0.3807
+0.0222=-0.3585
+0.0014=-0.3571
+0.1269=-0.2302
-0.0185=-0.2487
+0.0071=-0.2416
+0.0066=-0.235
-0.0543=-0.2893
-0.0628=-0.3521
+0.0694=-0.2827
-0.0275=-0.3102
+0.0118=-0.2984
+0.0086=-0.2898
-0.0424=-0.3322
+0.0801=-0.2521
+ b2 -0.007=-0.2591. p28~-0.259.

j=29:
i1 -0.043*0.390=-0.0168
i8 -0.008*-0.532=0.0043
i14 -0.059*0.531=-0.0313
i21 -0.188*0.414=-0.0778
i22 -0.055*-0.288=0.0158
i24 -0.076*0.220=-0.0167
i25 -0.005*0.239=-0.0012
i32 -0.483*-0.341=0.1647
i33 -0.233*-0.291=0.0678
i35 0.076*0.331=0.0252
i37 0.359*0.376=0.1350
i42 0.158*-0.252=-0.0398
i43 0.088*0.408=0.0359
i44 -0.175*0.413=-0.0723
i45 -0.056*0.288=-0.0161
i47 -0.319*-0.305=0.0973
i48 0.082*0.319=0.0262
i54 0.154*-0.392=-0.0604
i58 0.184*-0.260=-0.0478
i62 -0.018*0.207=-0.0037
Sum: -0.0168+0.0043=-0.0125
-0.0313=-0.0438
-0.0778=-0.1216
+0.0158=-0.1058
-0.0167=-0.1225
-0.0012=-0.1237
+0.1647=0.041
+0.0678=0.1088
+0.0252=0.134
+0.135=0.269
-0.0398=0.2292
+0.0359=0.2651
-0.0723=0.1928
-0.0161=0.1767
+0.0973=0.274
+0.0262=0.3002
-0.0604=0.2398
-0.0478=0.192
-0.0037=0.1883
+ b2 -0.020=0.1683. p29~0.168.

j=30:
i1 0.095*0.390=0.0371
i8 -0.344*-0.532=0.1830
i14 -0.039*0.531=-0.0207
i21 0.052*0.414=0.0215
i22 -0.163*-0.288=0.0469
i24 -0.042*0.220=-0.0092
i25 0.034*0.239=0.0081
i32 0.054*-0.341=-0.0184
i33 -0.116*-0.291=0.0338
i35 0.012*0.331=0.0040
i37 -0.099*0.376=-0.0372
i42 -0.177*-0.252=0.0446
i43 -0.252*0.408=-0.1028
i44 0.020*0.413=0.0083
i45 -0.311*0.288=-0.0896
i47 0.300*-0.305=-0.0915
i48 -0.085*0.319=-0.0271
i54 -0.046*-0.392=0.0180
i58 0.407*-0.260=-0.1058
i62 -0.259*0.207=-0.0536
Sum: 0.0371+0.183=0.2201
-0.0207=0.1994
+0.0215=0.2209
+0.0469=0.2678
-0.0092=0.2586
+0.0081=0.2667
-0.0184=0.2483
+0.0338=0.2821
+0.004=0.2861
-0.0372=0.2489
+0.0446=0.2935
-0.1028=0.1907
+0.0083=0.199
-0.0896=0.1094
-0.0915=0.0179
-0.0271=-0.0092
+0.018=0.0088
-0.1058=-0.097
-0.0536=-0.1506
+ b2 0.015=-0.1356. p30~-0.136.

j=31:
i1 -0.033*0.390=-0.0129
i8 -0.060*-0.532=0.0319
i14 0.215*0.531=0.1142
i21 -0.124*0.414=-0.0513
i22 -0.015*-0.288=0.0043
i24 -0.169*0.220=-0.0372
i25 -0.114*0.239=-0.0272
i32 -0.198*-0.341=0.0675
i33 -0.002*-0.291=0.0006
i35 0.009*0.331=0.0030
i37 -0.250*0.376=-0.0940
i42 0.142*-0.252=-0.0358
i43 0.463*0.408=0.1889
i44 -0.310*0.413=-0.1280
i45 0.056*0.288=0.0161
i47 0.229*-0.305=-0.0698
i48 -0.084*0.319=-0.0268
i54 -0.066*-0.392=0.0259
i58 -0.056*-0.260=0.0146
i62 0.107*0.207=0.0221
Sum: -0.0129+0.0319=0.019
+0.1142=0.1332
-0.0513=0.0819
+0.0043=0.0862
-0.0372=0.049
-0.0272=0.0218
+0.0675=0.0893
+0.0006=0.0899
+0.003=0.0929
-0.094= -0.0011
-0.0358=-0.0369
+0.1889=0.152
-0.128=0.024
+0.0161=0.0401
-0.0698=-0.0297
-0.0268=-0.0565
+0.0259=-0.0306
+0.0146=-0.016
+0.0221=0.0061
+ b2 0.006=0.0121. p31~0.012.

j=32:
i1 0.013*0.390=0.0051
i8 -0.292*-0.532=0.1553
i14 -0.024*0.531=-0.0127
i21 0.143*0.414=0.0592
i22 -0.119*-0.288=0.0343
i24 -0.211*0.220=-0.0464
i25 -0.044*0.239=-0.0105
i32 -0.005*-0.341=0.0017
i33 0.076*-0.291=-0.0221
i35 0.004*0.331=0.0013
i37 -0.080*0.376=-0.0301
i42 -0.045*-0.252=0.0113
i43 -0.043*0.408=-0.0175
i44 -0.270*0.413=-0.1115
i45 -0.167*0.288=-0.0481
i47 -0.031*-0.305=0.0095
i48 0.149*0.319=0.0475
i54 -0.292*-0.392=0.1145
i58 0.155*-0.260=-0.0403
i62 -0.107*0.207=-0.0221
Sum: 0.0051+0.1553=0.1604
-0.0127=0.1477
+0.0592=0.2069
+0.0343=0.2412
-0.0464=0.1948
-0.0105=0.1843
+0.0017=0.186
-0.0221=0.1639
+0.0013=0.1652
-0.0301=0.1351
+0.0113=0.1464
-0.0175=0.1289
-0.1115=0.0174
-0.0481=-0.0307
+0.0095=-0.0212
+0.0475=0.0263
+0.1145=0.1408
-0.0403=0.1005
-0.0221=0.0784
+ b2 0.009=0.0874. p32~0.087.

j=33:
i1 -0.071*0.390=-0.0277
i8 -0.158*-0.532=0.0841
i14 -0.011*0.531=-0.0058
i21 0.018*0.414=0.0075
i22 -0.140*-0.288=0.0403
i24 0.101*0.220=0.0222
i25 -0.109*0.239=-0.0261
i32 0.004*-0.341=-0.0014
i33 -0.141*-0.291=0.0410
i35 0.077*0.331=0.0255
i37 -0.058*0.376=-0.0218
i42 0.041*-0.252=-0.0103
i43 -0.265*0.408=-0.1081
i44 -0.376*0.413=-0.1553
i45 -0.278*0.288=-0.0801
i47 0.135*-0.305=-0.0412
i48 -0.514*0.319=-0.1640
i54 -0.268*-0.392=0.1051
i58 0.034*-0.260=-0.0088
i62 0.254*0.207=0.0526
Sum: -0.0277+0.0841=0.0564
-0.0058=0.0506
+0.0075=0.0581
+0.0403=0.0984
+0.0222=0.1206
-0.0261=0.0945
-0.0014=0.0931
+0.041=0.1341
+0.0255=0.1596
-0.0218=0.1378
-0.0103=0.1275
-0.1081=0.0194
-0.1553=-0.1359
-0.0801=-0.216
-0.0412=-0.2572
-0.164=-0.4212
+0.1051=-0.3161
-0.0088=-0.3249
+0.0526=-0.2723
+ b2 0.003=-0.2693. p33~-0.269.

j=34:
i1 0.368*0.390=0.1435
i8 -0.362*-0.532=0.1926
i14 0.187*0.531=0.0993
i21 -0.075*0.414=-0.0311
i22 -0.121*-0.288=0.0348
i24 -0.052*0.220=-0.0114
i25 0.198*0.239=0.0473
i32 0.216*-0.341=-0.0737
i33 -0.088*-0.291=0.0256
i35 0.152*0.331=0.0503
i37 0.073*0.376=0.0274
i42 -0.072*-0.252=0.0181
i43 -0.084*0.408=-0.0343
i44 -0.013*0.413=-0.0054
i45 -0.143*0.288=-0.0412
i47 0.054*-0.305=-0.0165
i48 -0.058*0.319=-0.0185
i54 0.109*-0.392=-0.0427
i58 0.199*-0.260=-0.0517
i62 -0.019*0.207=-0.0039
Sum: 0.1435+0.1926=0.3361
+0.0993=0.4354
-0.0311=0.4043
+0.0348=0.4391
-0.0114=0.4277
+0.0473=0.475
-0.0737=0.4013
+0.0256=0.4269
+0.0503=0.4772
+0.0274=0.5046
+0.0181=0.5227
-0.0343=0.4884
-0.0054=0.483
-0.0412=0.4418
-0.0165=0.4253
-0.0185=0.4068
-0.0427=0.3641
-0.0517=0.3124
-0.0039=0.3085
+ b2 0.018=0.3265. p34~0.327.

j=35:
i1 -0.099*0.390=-0.0386
i8 -0.168*-0.532=0.0894
i14 -0.242*0.531=-0.1285
i21 0.178*0.414=0.0737
i22 0.318*-0.288=-0.0916
i24 -0.533*0.220=-0.1173
i25 -0.116*0.239=-0.0277
i32 0.061*-0.341=-0.0208
i33 -0.037*-0.291=0.0108
i35 -0.199*0.331=-0.0659
i37 0.145*0.376=0.0545
i42 0.069*-0.252=-0.0174
i43 0.004*0.408=0.0016
i44 0.176*0.413=0.0727
i45 -0.333*0.288=-0.0959
i47 0.188*-0.305=-0.0573
i48 0.270*0.319=0.0861
i54 0.093*-0.392=-0.0365
i58 -0.209*-0.260=0.0543
i62 -0.038*0.207=-0.0079
Sum: -0.0386+0.0894=0.0508
-0.1285=-0.0777
+0.0737=-0.004
-0.0916=-0.0956
-0.1173=-0.2129
-0.0277=-0.2406
-0.0208=-0.2614
+0.0108=-0.2506
-0.0659=-0.3165
+0.0545=-0.262
-0.0174=-0.2794
+0.0016=-0.2778
+0.0727=-0.2051
-0.0959=-0.301
-0.0573=-0.3583
+0.0861=-0.2722
-0.0365=-0.3087
+0.0543=-0.2544
-0.0079=-0.2623
+ b2 0.018=-0.2443. p35~-0.244.

j=36:
i1 -0.126*0.390=-0.0491
i8 -0.116*-0.532=0.0617
i14 0.044*0.531=0.0234
i21 0.078*0.414=0.0323
i22 0.269*-0.288=-0.0775
i24 0.293*0.220=0.0645
i25 0.221*0.239=0.0528
i32 0.134*-0.341=-0.0457
i33 -0.177*-0.291=0.0515
i35 0.321*0.331=0.1063
i37 -0.220*0.376=-0.0827
i42 -0.280*-0.252=0.0706
i43 -0.109*0.408=-0.0445
i44 0.010*0.413=0.0041
i45 -0.184*0.288=-0.0530
i47 0.158*-0.305=-0.0482
i48 0.011*0.319=0.0035
i54 0.120*-0.392=-0.0470
i58 0.132*-0.260=-0.0343
i62 -0.192*0.207=-0.0397
Sum: -0.0491+0.0617=0.0126
+0.0234=0.036
+0.0323=0.0683
-0.0775=-0.0092
+0.0645=0.0553
+0.0528=0.1081
-0.0457=0.0624
+0.0515=0.1139
+0.1063=0.2202
-0.0827=0.1375
+0.0706=0.2081
-0.0445=0.1636
+0.0041=0.1677
-0.053=0.1147
-0.0482=0.0665
+0.0035=0.07
-0.047=0.023
-0.0343=-0.0113
-0.0397=-0.051
+ b2 0.004=-0.047. p36~-0.047.

j=37:
i1 0.341*0.390=0.1330
i8 0.060*-0.532=-0.0319
i14 -0.120*0.531=-0.0637
i21 -0.091*0.414=-0.0377
i22 -0.175*-0.288=0.0504
i24 -0.421*0.220=-0.0926
i25 0.265*0.239=0.0633
i32 -0.082*-0.341=0.0280
i33 0.112*-0.291=-0.0326
i35 0.255*0.331=0.0844
i37 0.087*0.376=0.0327
i42 0.043*-0.252=-0.0108
i43 0.051*0.408=0.0208
i44 0.107*0.413=0.0442
i45 -0.002*0.288=-0.0006
i47 0.190*-0.305=-0.0580
i48 -0.003*0.319=-0.0010
i54 0.001*-0.392=-0.0004
i58 -0.006*-0.260=0.0016
i62 0.097*0.207=0.0201
Sum: 0.133-0.0319=0.1011
-0.0637=0.0374
-0.0377=-0.0003
+0.0504=0.0501
-0.0926=-0.0425
+0.0633=0.0208
+0.028=0.0488
-0.0326=0.0162
+0.0844=0.1006
+0.0327=0.1333
-0.0108=0.1225
+0.0208=0.1433
+0.0442=0.1875
-0.0006=0.1869
-0.058=0.1289
-0.001=0.1279
-0.0004=0.1275
+0.0016=0.1291
+0.0201=0.1492
+ b2 -0.016=0.1332. p37~0.133.

j=38:
i1 0.243*0.390=0.0948
i8 0.279*-0.532=-0.1484
i14 0.142*0.531=0.0754
i21 -0.018*0.414=-0.0075
i22 0.111*-0.288=-0.0320
i24 0.262*0.220=0.0576
i25 0.331*0.239=0.0791
i32 0.031*-0.341=-0.0106
i33 -0.074*-0.291=0.0215
i35 0.066*0.331=0.0218
i37 0.074*0.376=0.0278
i42 -0.249*-0.252=0.0627
i43 -0.049*0.408=-0.0200
i44 -0.170*0.413=-0.0702
i45 0.059*0.288=0.0170
i47 -0.238*-0.305=0.0726
i48 -0.216*0.319=-0.0689
i54 -0.062*-0.392=0.0243
i58 -0.005*-0.260=0.0013
i62 0.361*0.207=0.0747
Sum: 0.0948-0.1484=-0.0536
+0.0754=0.0218
-0.0075=0.0143
-0.032=-0.0177
+0.0576=0.0399
+0.0791=0.119
-0.0106=0.1084
+0.0215=0.1299
+0.0218=0.1517
+0.0278=0.1795
+0.0627=0.2422
-0.020=0.2222
-0.0702=0.152
+0.017=0.169
+0.0726=0.2416
-0.0689=0.1727
+0.0243=0.197
+0.0013=0.1983
+0.0747=0.273
+ b2 -0.018=0.255. p38~0.255.

j=39:
i1 -0.022*0.390=-0.0086
i8 0.050*-0.532=-0.0266
i14 -0.209*0.531=-0.1110
i21 0.119*0.414=0.0493
i22 0.000*-0.288=0
i24 0.348*0.220=0.0766
i25 0.138*0.239=0.0330
i32 0.191*-0.341=-0.0651
i33 -0.031*-0.291=0.0090
i35 0.126*0.331=0.0417
i37 0.052*0.376=0.0196
i42 0.061*-0.252=-0.0154
i43 -0.071*0.408=-0.0290
i44 -0.077*0.413=-0.0318
i45 0.338*0.288=0.0973
i47 -0.496*-0.305=0.1513
i48 0.323*0.319=0.1030
i54 0.482*-0.392=-0.1889
i58 -0.283*-0.260=0.0736
i62 -0.033*0.207=-0.0068
Sum: -0.0086-0.0266=-0.0352
-0.111=-0.1462
+0.0493=-0.0969
+0=-0.0969
+0.0766=-0.0203
+0.033=0.0127
-0.0651=-0.0524
+0.009=-0.0434
+0.0417=-0.0017
+0.0196=0.0179
-0.0154=0.0025
-0.029=-0.0265
-0.0318=-0.0583
+0.0973=0.039
+0.1513=0.1903
+0.103=0.2933
-0.1889=0.1044
+0.0736=0.178
-0.0068=0.1712
+ b2 -0.014=0.1572. p39~0.157.

j=40:
i1 -0.144*0.390=-0.0562
i8 0.230*-0.532=-0.1224
i14 0.032*0.531=0.0170
i21 0.149*0.414=0.0617
i22 -0.207*-0.288=0.0596
i24 0.232*0.220=0.0510
i25 -0.098*0.239=-0.0234
i32 -0.396*-0.341=0.1350
i33 0.208*-0.291=-0.0605
i35 0.237*0.331=0.0784
i37 0.370*0.376=0.1391
i42 0.169*-0.252=-0.0426
i43 0.422*0.408=0.1722
i44 0.181*0.413=0.0748
i45 0.268*0.288=0.0772
i47 0.016*-0.305=-0.0049
i48 -0.082*0.319=-0.0262
i54 0.155*-0.392=-0.0608
i58 0.001*-0.260=-0.0003
i62 0.168*0.207=0.0348
Sum: -0.0562-0.1224=-0.1786
+0.017=-0.1616
+0.0617=-0.0999
+0.0596=-0.0403
+0.051=0.0107
-0.0234=-0.0127
+0.135=0.1223
-0.0605=0.0618
+0.0784=0.1402
+0.1391=0.2793
-0.0426=0.2367
+0.1722=0.4089
+0.0748=0.4837
+0.0772=0.5609
-0.0049=0.556
-0.0262=0.5298
-0.0608=0.469
-0.0003=0.4687
+0.0348=0.5035
+ b2 -0.011=0.4925. p40~0.493.

j=41:
i1 -0.084*0.390=-0.0328
i8 -0.152*-0.532=0.0809
i14 -0.056*0.531=-0.0297
i21 -0.347*0.414=-0.1437
i22 0.007*-0.288=-0.0020
i24 -0.223*0.220=-0.0491
i25 0.179*0.239=0.0428
i32 0.337*-0.341=-0.1149
i33 -0.031*-0.291=0.0090
i35 0.324*0.331=0.1072
i37 -0.088*0.376=-0.0331
i42 0.059*-0.252=-0.0149
i43 -0.020*0.408=-0.0082
i44 -0.018*0.413=-0.0074
i45 -0.039*0.288=-0.0112
i47 0.148*-0.305=-0.0451
i48 -0.229*0.319=-0.0731
i54 0.073*-0.392=-0.0286
i58 0.237*-0.260=-0.0616
i62 -0.108*0.207=-0.0224
Sum: -0.0328+0.0809=0.0481
-0.0297=0.0184
-0.1437=-0.1253
-0.002=-0.1273
-0.0491=-0.1764
+0.0428=-0.1336
-0.1149=-0.2485
+0.009=-0.2395
+0.1072=-0.1323
-0.0331=-0.1654
-0.0149=-0.1803
-0.0082=-0.1885
-0.0074=-0.1959
-0.0112=-0.2071
-0.0451=-0.2522
-0.0731=-0.3253
-0.0286=-0.3539
-0.0616=-0.4155
-0.0224=-0.4379
+ b2 0.002=-0.4359. p41~-0.436.

j=42:
i1 -0.228*0.390=-0.0889
i8 -0.404*-0.532=0.2149
i14 0.139*0.531=0.0738
i21 -0.251*0.414=-0.1039
i22 0.038*-0.288=-0.0109
i24 0.048*0.220=0.0106
i25 0.386*0.239=0.0923
i32 0.022*-0.341=-0.0075
i33 -0.300*-0.291=0.0873
i35 -0.109*0.331=-0.0361
i37 -0.268*0.376=-0.1008
i42 0.300*-0.252=-0.0756
i43 0.021*0.408=0.0086
i44 0.038*0.413=0.0157
i45 0.106*0.288=0.0305
i47 -0.279*-0.305=0.0851
i48 0.066*0.319=0.0211
i54 -0.483*-0.392=0.1893
i58 0.055*-0.260=-0.0143
i62 -0.186*0.207=-0.0385
Sum: -0.0889+0.2149=0.126
+0.0738=0.1998
-0.1039=0.0959
-0.0109=0.085
+0.0106=0.0956
+0.0923=0.1879
-0.0075=0.1804
+0.0873=0.2677
-0.0361=0.2316
-0.1008=0.1308
-0.0756=0.0552
+0.0086=0.0638
+0.0157=0.0795
+0.0305=0.110
+0.0851=0.1951
+0.0211=0.2162
+0.1893=0.4055
-0.0143=0.3912
-0.0385=0.3527
+ b2 0.011=0.3637. p42~0.364.

j=43:
i1 -0.149*0.390=-0.0581
i8 0.183*-0.532=-0.0974
i14 -0.234*0.531=-0.1243
i21 -0.222*0.414=-0.0919
i22 -0.082*-0.288=0.0236
i24 0.188*0.220=0.0414
i25 0.116*0.239=0.0277
i32 -0.287*-0.341=0.0979
i33 -0.203*-0.291=0.0591
i35 0.055*0.331=0.0182
i37 -0.065*0.376=-0.0244
i42 0.008*-0.252=-0.0020
i43 0.328*0.408=0.1338
i44 0.183*0.413=0.0756
i45 -0.180*0.288=-0.0518
i47 -0.075*-0.305=0.0229
i48 -0.032*0.319=-0.0102
i54 0.008*-0.392=-0.0031
i58 -0.158*-0.260=0.0411
i62 0.163*0.207=0.0337
Sum: -0.0581-0.0974=-0.1555
-0.1243=-0.2798
-0.0919=-0.3717
+0.0236=-0.3481
+0.0414=-0.3067
+0.0277=-0.279
+0.0979=-0.1811
+0.0591=-0.122
+0.0182=-0.1038
-0.0244=-0.1282
-0.002=-0.1302
+0.1338=0.0036
+0.0756=0.0792
-0.0518=0.0274
+0.0229=0.0503
-0.0102=0.0401
-0.0031=0.037
+0.0411=0.0781
+0.0337=0.1118
+ b2 -0.020=0.0918. p43~0.092.

j=44:
i1 -0.135*0.390=-0.0527
i8 0.037*-0.532=-0.0197
i14 -0.028*0.531=-0.0149
i21 -0.026*0.414=-0.0108
i22 -0.123*-0.288=0.0354
i24 0.010*0.220=0.0022
i25 0.180*0.239=0.0430
i32 0.331*-0.341=-0.1129
i33 -0.374*-0.291=0.1088
i35 -0.093*0.331=-0.0308
i37 0.221*0.376=0.0831
i42 0.055*-0.252=-0.0139
i43 -0.155*0.408=-0.0632
i44 0.084*0.413=0.0347
i45 -0.328*0.288=-0.0945
i47 -0.039*-0.305=0.0119
i48 0.128*0.319=0.0408
i54 0.052*-0.392=-0.0204
i58 0.133*-0.260=-0.0346
i62 0.230*0.207=0.0476
Sum: -0.0527-0.0197=-0.0724
-0.0149=-0.0873
-0.0108=-0.0981
+0.0354=-0.0627
+0.0022=-0.0605
+0.043=-0.0175
-0.1129=-0.1304
+0.1088=-0.0216
-0.0308=-0.0524
+0.0831=0.0307
-0.0139=0.0168
-0.0632=-0.0464
+0.0347=-0.0117
-0.0945=-0.1062
+0.0119=-0.0943
+0.0408=-0.0535
-0.0204=-0.0739
-0.0346=-0.1085
+0.0476=-0.0609
+ b2 -0.008=-0.0689. p44~-0.069.

j=45:
i1 0.123*0.390=0.0480
i8 0.148*-0.532=-0.0787
i14 -0.138*0.531=-0.0733
i21 -0.242*0.414=-0.1002
i22 0.037*-0.288=-0.0107
i24 -0.014*0.220=-0.0031
i25 -0.063*0.239=-0.0151
i32 0.297*-0.341=-0.1013
i33 -0.118*-0.291=0.0343
i35 0.270*0.331=0.0894
i37 0.064*0.376=0.0241
i42 -0.346*-0.252=0.0872
i43 0.328*0.408=0.1338
i44 0.299*0.413=0.1235
i45 -0.037*0.288=-0.0107
i47 -0.095*-0.305=0.0290
i48 -0.276*0.319=-0.0880
i54 -0.083*-0.392=0.0325
i58 -0.305*-0.260=0.0793
i62 -0.174*0.207=-0.0360
Sum: 0.048-0.0787=-0.0307
-0.0733=-0.104
-0.1002=-0.2042
-0.0107=-0.2149
-0.0031=-0.218
-0.0151=-0.2331
-0.1013=-0.3344
+0.0343=-0.3001
+0.0894=-0.2107
+0.0241=-0.1866
+0.0872=-0.0994
+0.1338=0.0344
+0.1235=0.1579
-0.0107=0.1472
+0.029=0.1762
-0.088=0.0882
+0.0325=0.1207
+0.0793=0.200
-0.036=0.164
+ b2 -0.005=0.159. p45~0.159.

j=46:
i1 0.512*0.390=0.1997
i8 -0.036*-0.532=0.0192
i14 0.046*0.531=0.0244
i21 0.087*0.414=0.0360
i22 -0.080*-0.288=0.0230
i24 -0.173*0.220=-0.0381
i25 -0.072*0.239=-0.0172
i32 -0.227*-0.341=0.0774
i33 0.224*-0.291=-0.0652
i35 0.130*0.331=0.0430
i37 -0.044*0.376=-0.0165
i42 0.089*-0.252=-0.0224
i43 0.030*0.408=0.0122
i44 0.024*0.413=0.0099
i45 0.238*0.288=0.0685
i47 -0.202*-0.305=0.0616
i48 0.357*0.319=0.1139
i54 -0.095*-0.392=0.0372
i58 0.141*-0.260=-0.0367
i62 0.092*0.207=0.0190
Sum: 0.1997+0.0192=0.2189
+0.0244=0.2433
+0.036=0.2793
+0.023=0.3023
-0.0381=0.2642
-0.0172=0.247
+0.0774=0.3244
-0.0652=0.2592
+0.043=0.3022
-0.0165=0.2857
-0.0224=0.2633
+0.0122=0.2755
+0.0099=0.2854
+0.0685=0.3539
+0.0616=0.4155
+0.1139=0.5294
+0.0372=0.5666
-0.0367=0.5299
+0.019=0.5489
+ b2 0.039=0.5879. p46~0.588.

j=47:
i1 0.167*0.390=0.0651
i8 0.118*-0.532=-0.0628
i14 0.005*0.531=0.0027
i21 0.199*0.414=0.0824
i22 0.094*-0.288=-0.0271
i24 0.024*0.220=0.0053
i25 0.294*0.239=0.0703
i32 0.124*-0.341=-0.0423
i33 -0.375*-0.291=0.1091
i35 -0.030*0.331=-0.0099
i37 0.019*0.376=0.0071
i42 0.071*-0.252=-0.0179
i43 -0.126*0.408=-0.0514
i44 0.023*0.413=0.0095
i45 -0.181*0.288=-0.0521
i47 -0.098*-0.305=0.0299
i48 -0.067*0.319=-0.0214
i54 0.061*-0.392=-0.0239
i58 0.001*-0.260=-0.0003
i62 0.095*0.207=0.0197
Sum: 0.0651-0.0628=0.0023
+0.0027=0.005
+0.0824=0.0874
-0.0271=0.0603
+0.0053=0.0656
+0.0703=0.1359
-0.0423=0.0936
+0.1091=0.2027
-0.0099=0.1928
+0.0071=0.1999
-0.0179=0.182
-0.0514=0.1306
+0.0095=0.1401
-0.0521=0.088
+0.0299=0.1179
-0.0214=0.0965
-0.0239=0.0726
-0.0003=0.0723
+0.0197=0.092
+ b2 0.008=0.100. p47~0.100.

j=48:
i1 -0.120*0.390=-0.0468
i8 -0.214*-0.532=0.1138
i14 -0.165*0.531=-0.0876
i21 0.024*0.414=0.0099
i22 -0.102*-0.288=0.0294
i24 0.116*0.220=0.0255
i25 -0.505*0.239=-0.1207
i32 -0.126*-0.341=0.0430
i33 -0.369*-0.291=0.1074
i35 0.297*0.331=0.0983
i37 -0.092*0.376=-0.0346
i42 -0.183*-0.252=0.0461
i43 0.009*0.408=0.0037
i44 0.101*0.413=0.0417
i45 -0.197*0.288=-0.0567
i47 -0.114*-0.305=0.0348
i48 0.109*0.319=0.0348
i54 0.170*-0.392=-0.0666
i58 0.369*-0.260=-0.0959
i62 -0.288*0.207=-0.0596
Sum: -0.0468+0.1138=0.067
-0.0876=-0.0206
+0.0099=-0.0107
+0.0294=0.0187
+0.0255=0.0442
-0.1207=-0.0765
+0.043=-0.0335
+0.1074=0.0739
+0.0983=0.1722
-0.0346=0.1376
+0.0461=0.1837
+0.0037=0.1874
+0.0417=0.2291
-0.0567=0.1724
+0.0348=0.2072
+0.0348=0.242
-0.0666=0.1754
-0.0959=0.0795
-0.0596=0.0199
+ b2 0.007=0.0269. p48~0.027.

j=49:
i1 -0.126*0.390=-0.0491
i8 -0.257*-0.532=0.1367
i14 0.139*0.531=0.0738
i21 0.352*0.414=0.1457
i22 0.058*-0.288=-0.0167
i24 -0.298*0.220=-0.0656
i25 0.111*0.239=0.0265
i32 0.197*-0.341=-0.0672
i33 0.200*-0.291=-0.0582
i35 0.087*0.331=0.0288
i37 0.079*0.376=0.0297
i42 0.088*-0.252=-0.0222
i43 0.100*0.408=0.0408
i44 0.257*0.413=0.1061
i45 0.206*0.288=0.0593
i47 -0.231*-0.305=0.0705
i48 -0.128*0.319=-0.0408
i54 -0.093*-0.392=0.0365
i58 0.220*-0.260=-0.0572
i62 0.021*0.207=0.0043
Sum: -0.0491+0.1367=0.0876
+0.0738=0.1614
+0.1457=0.3071
-0.0167=0.2904
-0.0656=0.2248
+0.0265=0.2513
-0.0672=0.1841
-0.0582=0.1259
+0.0288=0.1547
+0.0297=0.1844
-0.0222=0.1622
+0.0408=0.203
+0.1061=0.3091
+0.0593=0.3684
+0.0705=0.4389
-0.0408=0.3981
+0.0365=0.4346
-0.0572=0.3774
+0.0043=0.3817
+ b2 0.000=0.3817. p49~0.382.

j=50:
i1 -0.207*0.390=-0.0807
i8 -0.032*-0.532=0.0170
i14 0.362*0.531=0.1922
i21 0.147*0.414=0.0609
i22 -0.180*-0.288=0.0518
i24 0.083*0.220=0.0183
i25 0.046*0.239=0.0110
i32 0.047*-0.341=-0.0160
i33 -0.208*-0.291=0.0605
i35 -0.054*0.331=-0.0179
i37 -0.080*0.376=-0.0301
i42 -0.012*-0.252=0.0030
i43 0.206*0.408=0.0840
i44 0.264*0.413=0.1090
i45 -0.356*0.288=-0.1025
i47 -0.016*-0.305=0.0049
i48 0.013*0.319=0.0041
i54 -0.134*-0.392=0.0525
i58 -0.087*-0.260=0.0226
i62 0.047*0.207=0.0097
Sum: -0.0807+0.017=-0.0637
+0.1922=0.1285
+0.0609=0.1894
+0.0518=0.2412
+0.0183=0.2595
+0.011=0.2705
-0.016=0.2545
+0.0605=0.315
-0.0179=0.2971
-0.0301=0.267
+0.003=0.270
+0.084=0.354
+0.109=0.463
-0.1025=0.3605
+0.0049=0.3654
+0.0041=0.3695
+0.0525=0.422
+0.0226=0.4446
+0.0097=0.4543
+ b2 0.026=0.4803. p50~0.480.

j=51:
i1 0.570*0.390=0.2223
i8 -0.036*-0.532=0.0192
i14 -0.120*0.531=-0.0637
i21 0.331*0.414=0.1370
i22 0.001*-0.288=-0.0003
i24 -0.179*0.220=-0.0394
i25 -0.162*0.239=-0.0387
i32 0.090*-0.341=-0.0307
i33 -0.254*-0.291=0.0739
i35 -0.123*0.331=-0.0407
i37 0.039*0.376=0.0147
i42 -0.034*-0.252=0.0086
i43 -0.086*0.408=-0.0351
i44 -0.094*0.413=-0.0388
i45 -0.093*0.288=-0.0268
i47 0.138*-0.305=-0.0421
i48 -0.195*0.319=-0.0622
i54 -0.253*-0.392=0.0992
i58 0.269*-0.260=-0.0699
i62 -0.480*0.207=-0.0994
Sum: 0.2223+0.0192=0.2415
-0.0637=0.1778
+0.137=0.3148
-0.0003=0.3145
-0.0394=0.2751
-0.0387=0.2364
-0.0307=0.2057
+0.0739=0.2796
-0.0407=0.2389
+0.0147=0.2536
+0.0086=0.2622
-0.0351=0.2271
-0.0388=0.1883
-0.0268=0.1615
-0.0421=0.1194
-0.0622=0.0572
+0.0992=0.1564
-0.0699=0.0865
-0.0994=-0.0129
+ b2 0.015=0.0021. p51~0.002.

j=52:
i1 -0.040*0.390=-0.0156
i8 -0.083*-0.532=0.0442
i14 -0.400*0.531=-0.2124
i21 0.154*0.414=0.0638
i22 0.130*-0.288=-0.0374
i24 -0.029*0.220=-0.0064
i25 -0.083*0.239=-0.0198
i32 -0.056*-0.341=0.0191
i33 -0.130*-0.291=0.0378
i35 -0.116*0.331=-0.0384
i37 -0.015*0.376=-0.0056
i42 0.044*-0.252=-0.0111
i43 -0.167*0.408=-0.0681
i44 -0.104*0.413=-0.0430
i45 0.008*0.288=0.0023
i47 -0.143*-0.305=0.0436
i48 -0.357*0.319=-0.1139
i54 0.120*-0.392=-0.0470
i58 -0.320*-0.260=0.0832
i62 -0.024*0.207=-0.0050
Sum: -0.0156+0.0442=0.0286
-0.2124=-0.1838
+0.0638=-0.120
-0.0374=-0.1574
-0.0064=-0.1638
-0.0198=-0.1836
+0.0191=-0.1645
+0.0378=-0.1267
-0.0384=-0.1651
-0.0056=-0.1707
-0.0111=-0.1818
-0.0681=-0.2499
-0.043=-0.2929
+0.0023=-0.2906
+0.0436=-0.247
-0.1139=-0.3609
-0.047=-0.4079
+0.0832=-0.3247
-0.005=-0.3297
+ b2 -0.020=-0.3497. p52~-0.350.

j=53:
i1 0.126*0.390=0.0491
i8 -0.199*-0.532=0.1059
i14 -0.042*0.531=-0.0223
i21 -0.285*0.414=-0.1180
i22 0.286*-0.288=-0.0824
i24 0.183*0.220=0.0403
i25 0.036*0.239=0.0086
i32 -0.070*-0.341=0.0239
i33 -0.098*-0.291=0.0285
i35 0.410*0.331=0.1357
i37 0.143*0.376=0.0538
i42 -0.003*-0.252=0.0008
i43 0.236*0.408=0.0963
i44 0.322*0.413=0.1330
i45 0.061*0.288=0.0176
i47 -0.102*-0.305=0.0311
i48 -0.173*0.319=-0.0552
i54 -0.100*-0.392=0.0392
i58 -0.199*-0.260=0.0517
i62 0.294*0.207=0.0609
Sum: 0.0491+0.1059=0.155
-0.0223=0.1327
-0.118=0.0147
-0.0824=-0.0677
+0.0403=-0.0274
+0.0086=-0.0188
+0.0239=0.0051
+0.0285=0.0336
+0.1357=0.1693
+0.0538=0.2231
+0.0008=0.2239
+0.0963=0.3202
+0.133=0.4532
+0.0176=0.4708
+0.0311=0.5019
-0.0552=0.4467
+0.0392=0.4859
+0.0517=0.5376
+0.0609=0.5985
+ b2 -0.019=0.5795. p53~0.580.

j=54:
i1 0.025*0.390=0.0098
i8 0.003*-0.532=-0.0016
i14 0.126*0.531=0.0669
i21 -0.081*0.414=-0.0335
i22 -0.315*-0.288=0.0907
i24 -0.230*0.220=-0.0506
i25 -0.034*0.239=-0.0081
i32 0.235*-0.341=-0.0801
i33 0.035*-0.291=-0.0102
i35 0.289*0.331=0.0957
i37 0.082*0.376=0.0308
i42 0.334*-0.252=-0.0842
i43 0.147*0.408=0.0600
i44 -0.302*0.413=-0.1247
i45 0.191*0.288=0.0550
i47 0.232*-0.305=-0.0708
i48 -0.053*0.319=-0.0169
i54 0.047*-0.392=-0.0184
i58 0.119*-0.260=-0.0309
i62 -0.443*0.207=-0.0917
Sum: 0.0098-0.0016=0.0082
+0.0669=0.0751
-0.0335=0.0416
+0.0907=0.1323
-0.0506=0.0817
-0.0081=0.0736
-0.0801=-0.0065
-0.0102=-0.0167
+0.0957=0.079
+0.0308=0.1098
-0.0842=0.0256
+0.060=0.0856
-0.1247=-0.0391
+0.055=0.0159
-0.0708=-0.0549
-0.0169=-0.0718
-0.0184=-0.0902
-0.0309=-0.1211
-0.0917=-0.2128
+ b2 0.020=-0.1928. p54~-0.193.

j=55:
i1 0.040*0.390=0.0156
i8 0.057*-0.532=-0.0303
i14 0.252*0.531=0.1338
i21 -0.005*0.414=-0.0021
i22 -0.022*-0.288=0.0063
i24 0.173*0.220=0.0381
i25 0.015*0.239=0.0036
i32 0.054*-0.341=-0.0184
i33 -0.107*-0.291=0.0311
i35 -0.037*0.331=-0.0122
i37 0.380*0.376=0.1429
i42 -0.052*-0.252=0.0131
i43 -0.118*0.408=-0.0481
i44 0.290*0.413=0.1198
i45 -0.315*0.288=-0.0907
i47 0.066*-0.305=-0.0201
i48 -0.089*0.319=-0.0284
i54 0.118*-0.392=-0.0463
i58 0.045*-0.260=-0.0117
i62 -0.074*0.207=-0.0153
Sum: 0.0156-0.0303=-0.0147
+0.1338=0.1191
-0.0021=0.117
+0.0063=0.1233
+0.0381=0.1614
+0.0036=0.165
-0.0184=0.1466
+0.0311=0.1777
-0.0122=0.1655
+0.1429=0.3084
+0.0131=0.3215
-0.0481=0.2734
+0.1198=0.3932
-0.0907=0.3025
-0.0201=0.2824
-0.0284=0.254
-0.0463=0.2077
-0.0117=0.196
-0.0153=0.1807
+ b2 0.032=0.2127. p55~0.213.

j=56:
i1 0.022*0.390=0.0086
i8 0.214*-0.532=-0.1138
i14 0.213*0.531=0.1131
i21 0.004*0.414=0.0017
i22 0.176*-0.288=-0.0507
i24 -0.048*0.220=-0.0106
i25 0.359*0.239=0.0858
i32 0.087*-0.341=-0.0297
i33 -0.079*-0.291=0.0230
i35 -0.196*0.331=-0.0649
i37 0.409*0.376=0.1538
i42 -0.294*-0.252=0.0741
i43 0.069*0.408=0.0282
i44 -0.070*0.413=-0.0289
i45 -0.052*0.288=-0.0150
i47 -0.067*-0.305=0.0204
i48 0.144*0.319=0.0459
i54 -0.033*-0.392=0.0129
i58 0.013*-0.260=-0.0034
i62 -0.021*0.207=-0.0043
Sum: 0.0086-0.1138=-0.1052
+0.1131=0.0079
+0.0017=0.0096
-0.0507=-0.0411
-0.0106=-0.0517
+0.0858=0.0341
-0.0297=0.0044
+0.023=0.0274
-0.0649=-0.0375
+0.1538=0.1163
+0.0741=0.1904
+0.0282=0.2186
-0.0289=0.1897
-0.015=0.1747
+0.0204=0.1951
+0.0459=0.241
+0.0129=0.2539
-0.0034=0.2505
-0.0043=0.2462
+ b2 -0.025=0.2212. p56~0.221.

j=57:
i1 0.034*0.390=0.0133
i8 0.083*-0.532=-0.0442
i14 -0.199*0.531=-0.1057
i21 0.027*0.414=0.0112
i22 0.098*-0.288=-0.0282
i24 -0.405*0.220=-0.0891
i25 0.102*0.239=0.0244
i32 -0.169*-0.341=0.0576
i33 0.100*-0.291=-0.0291
i35 -0.072*0.331=-0.0238
i37 0.040*0.376=0.0150
i42 0.047*-0.252=-0.0118
i43 0.089*0.408=0.0363
i44 -0.020*0.413=-0.0083
i45 -0.147*0.288=-0.0423
i47 -0.004*-0.305=0.0012
i48 -0.159*0.319=-0.0507
i54 -0.164*-0.392=0.0643
i58 0.013*-0.260=-0.0034
i62 0.174*0.207=0.0360
Sum: 0.0133-0.0442=-0.0309
-0.1057=-0.1366
+0.0112=-0.1254
-0.0282=-0.1536
-0.0891=-0.2427
+0.0244=-0.2183
+0.0576=-0.1607
-0.0291=-0.1898
-0.0238=-0.2136
+0.015=-0.1986
-0.0118=-0.2104
+0.0363=-0.1741
-0.0083=-0.1824
-0.0423=-0.2247
+0.0012=-0.2235
-0.0507=-0.2742
+0.0643=-0.2099
-0.0034=-0.2133
+0.036=-0.1773
+ b2 0.025=-0.1523. p57~-0.152.

j=58:
i1 -0.111*0.390=-0.0433
i8 -0.216*-0.532=0.1149
i14 0.335*0.531=0.1779
i21 0.042*0.414=0.0174
i22 0.130*-0.288=-0.0374
i24 -0.197*0.220=-0.0433
i25 -0.148*0.239=-0.0354
i32 0.400*-0.341=-0.1364
i33 0.081*-0.291=-0.0236
i35 -0.035*0.331=-0.0116
i37 -0.071*0.376=-0.0267
i42 0.159*-0.252=-0.0401
i43 0.179*0.408=0.0730
i44 -0.349*0.413=-0.1441
i45 -0.254*0.288=-0.0732
i47 0.021*-0.305=-0.0064
i48 0.080*0.319=0.0255
i54 0.195*-0.392=-0.0764
i58 0.146*-0.260=-0.0380
i62 0.051*0.207=0.0106
Sum: -0.0433+0.1149=0.0716
+0.1779=0.2495
+0.0174=0.2669
-0.0374=0.2295
-0.0433=0.1862
-0.0354=0.1508
-0.1364=0.0144
-0.0236=-0.0092
-0.0116=-0.0208
-0.0267=-0.0475
-0.0401=-0.0876
+0.073=-0.0146
-0.1441=-0.1587
-0.0732=-0.2319
-0.0064=-0.2383
+0.0255=-0.2128
-0.0764=-0.2892
-0.038=-0.3272
+0.0106=-0.3166
+ b2 0.011=-0.3056. p58~-0.306.

j=59:
i1 0.224*0.390=0.0874
i8 -0.145*-0.532=0.0771
i14 -0.034*0.531=-0.0181
i21 -0.083*0.414=-0.0344
i22 -0.027*-0.288=0.0078
i24 -0.066*0.220=-0.0145
i25 -0.206*0.239=-0.0492
i32 0.080*-0.341=-0.0273
i33 -0.126*-0.291=0.0367
i35 -0.339*0.331=-0.1122
i37 -0.254*0.376=-0.0955
i42 0.199*-0.252=-0.0501
i43 -0.091*0.408=-0.0371
i44 0.010*0.413=0.0041
i45 0.051*0.288=0.0147
i47 0.154*-0.305=-0.0470
i48 -0.259*0.319=-0.0826
i54 0.076*-0.392=-0.0298
i58 0.531*-0.260=-0.1381
i62 0.190*0.207=0.0393
Sum: 0.0874+0.0771=0.1645
-0.0181=0.1464
-0.0344=0.112
+0.0078=0.1198
-0.0145=0.1053
-0.0492=0.0561
-0.0273=0.0288
+0.0367=0.0655
-0.1122=-0.0467
-0.0955=-0.1422
-0.0501=-0.1923
-0.0371=-0.2294
+0.0041=-0.2253
+0.0147=-0.2106
-0.047=-0.2576
-0.0826=-0.3402
-0.0298=-0.370
-0.1381=-0.5081
+0.0393=-0.4688
+ b2 0.000=-0.4688. p59~-0.469.

j=60:
i1 0.162*0.390=0.0632
i8 -0.240*-0.532=0.1277
i14 -0.047*0.531=-0.0250
i21 0.248*0.414=0.1027
i22 -0.179*-0.288=0.0516
i24 0.161*0.220=0.0354
i25 0.164*0.239=0.0392
i32 -0.114*-0.341=0.0389
i33 -0.285*-0.291=0.0829
i35 0.073*0.331=0.0242
i37 0.463*0.376=0.1741
i42 0.077*-0.252=-0.0194
i43 0.103*0.408=0.0420
i44 -0.296*0.413=-0.1222
i45 0.304*0.288=0.0876
i47 -0.103*-0.305=0.0314
i48 -0.080*0.319=-0.0255
i54 0.105*-0.392=-0.0412
i58 -0.590*-0.260=0.1534
i62 0.330*0.207=0.0683
Sum: 0.0632+0.1277=0.1909
-0.025=0.1659
+0.1027=0.2686
+0.0516=0.3202
+0.0354=0.3556
+0.0392=0.3948
+0.0389=0.4337
+0.0829=0.5166
+0.0242=0.5408
+0.1741=0.7149
-0.0194=0.6955
+0.042=0.7375
-0.1222=0.6153
+0.0876=0.7029
+0.0314=0.7343
-0.0255=0.7088
-0.0412=0.6676
+0.1534=0.821
+0.0683=0.8893
+ b2 -0.005=0.8843. p60~0.884.

j=61:
i1 0.091*0.390=0.0355
i8 -0.369*-0.532=0.1963
i14 -0.106*0.531=-0.0563
i21 -0.214*0.414=-0.0886
i22 -0.142*-0.288=0.0409
i24 0.138*0.220=0.0304
i25 -0.238*0.239=-0.0569
i32 -0.023*-0.341=0.0078
i33 0.396*-0.291=-0.1152
i35 -0.174*0.331=-0.0576
i37 0.111*0.376=0.0417
i42 0.273*-0.252=-0.0688
i43 -0.047*0.408=-0.0192
i44 -0.062*0.413=-0.0256
i45 -0.195*0.288=-0.0562
i47 -0.168*-0.305=0.0512
i48 0.005*0.319=0.0016
i54 -0.378*-0.392=0.1482
i58 0.119*-0.260=-0.0309
i62 -0.119*0.207=-0.0246
Sum: 0.0355+0.1963=0.2318
-0.0563=0.1755
-0.0886=0.0869
+0.0409=0.1278
+0.0304=0.1582
-0.0569=0.1013
+0.0078=0.1091
-0.1152=-0.0061
-0.0576=-0.0637
+0.0417=-0.022
-0.0688=-0.0908
-0.0192=-0.110
-0.0256=-0.1356
-0.0562=-0.1918
+0.0512=-0.1406
+0.0016=-0.139
+0.1482=0.0092
-0.0309=-0.0217
-0.0246=-0.0463
+ b2 0.010=-0.0363. p61~-0.036.

j=62:
i1 0.161*0.390=0.0628
i8 0.317*-0.532=-0.1686
i14 -0.056*0.531=-0.0297
i21 -0.211*0.414=-0.0874
i22 0.012*-0.288=-0.0035
i24 -0.181*0.220=-0.0398
i25 -0.236*0.239=-0.0564
i32 -0.009*-0.341=0.0031
i33 0.037*-0.291=-0.0108
i35 -0.269*0.331=-0.0890
i37 0.161*0.376=0.0605
i42 0.261*-0.252=-0.0658
i43 -0.066*0.408=-0.0269
i44 0.045*0.413=0.0186
i45 -0.122*0.288=-0.0351
i47 -0.246*-0.305=0.0750
i48 -0.299*0.319=-0.0954
i54 -0.061*-0.392=0.0239
i58 -0.069*-0.260=0.0179
i62 -0.107*0.207=-0.0221
Sum: 0.0628-0.1686=-0.1058
-0.0297=-0.1355
-0.0874=-0.2229
-0.0035=-0.2264
-0.0398=-0.2662
-0.0564=-0.3226
+0.0031=-0.3195
-0.0108=-0.3303
-0.089=-0.4193
+0.0605=-0.3588
-0.0658=-0.4246
-0.0269=-0.4515
+0.0186=-0.4329
-0.0351=-0.468
+0.075=-0.393
-0.0954=-0.4884
+0.0239=-0.4645
+0.0179=-0.4466
-0.0221=-0.4687
+ b2 -0.002=-0.4707. p62~-0.471.

j=63:
i1 -0.080*0.390=-0.0312
i8 0.053*-0.532=-0.0282
i14 0.283*0.531=0.1503
i21 0.319*0.414=0.1321
i22 0.129*-0.288=-0.0372
i24 -0.104*0.220=-0.0229
i25 -0.096*0.239=-0.0229
i32 -0.151*-0.341=0.0515
i33 -0.202*-0.291=0.0588
i35 0.307*0.331=0.1016
i37 0.083*0.376=0.0312
i42 0.072*-0.252=-0.0181
i43 -0.123*0.408=-0.0502
i44 0.091*0.413=0.0376
i45 0.068*0.288=0.0196
i47 0.190*-0.305=-0.0580
i48 -0.217*0.319=-0.0692
i54 -0.176*-0.392=0.0690
i58 0.006*-0.260=-0.0016
i62 -0.093*0.207=-0.0193
Sum: -0.0312-0.0282=-0.0594
+0.1503=0.0909
+0.1321=0.223
-0.0372=0.1858
-0.0229=0.1629
-0.0229=0.140
+0.0515=0.1915
+0.0588=0.2503
+0.1016=0.3519
+0.0312=0.3831
-0.0181=0.365
-0.0502=0.3148
+0.0376=0.3524
+0.0196=0.372
-0.058=0.314
-0.0692=0.2448
+0.069=0.3138
-0.0016=0.3122
-0.0193=0.2929
+ b2 0.027=0.3199. p63~0.320.

Now we have p_j for all 64. Need h2_j = tanh(p_j). Then logits = sum h2_j W3[j][k] + b3. We can compute h2 approx and then logits. This is doable. Let's list p_j and h2_j.

p0 -0.115 -> h2 -0.114
p1 0.220 -> 0.216
p2 0.183 -> 0.181
p3 0.037 -> 0.037
p4 0.291 -> 0.283
p5 0.186 -> 0.184
p6 0.129 -> 0.128
p7 -0.039 -> -0.039
p8 -0.396 -> -0.377
p9 0.345 -> 0.332
p10 0.311 -> 0.301
p11 -0.185 -> -0.183
p12 0.031 -> 0.031
p13 0.584 -> 0.525
p14 0.159 -> 0.158
p15 0.096 -> 0.096
p16 0.476 -> 0.443
p17 -0.077 -> -0.077
p18 0.065 -> 0.065
p19 -0.150 -> -0.149
p20 0.008 -> 0.008
p21 0.055 -> 0.055
p22 0.070 -> 0.070
p23 -0.182 -> -0.180
p24 0.222 -> 0.218
p25 0.001 -> 0.001
p26 -0.191 -> -0.189
p27 -0.228 -> -0.224
p28 -0.259 -> -0.253
p29 0.168 -> 0.166
p30 -0.136 -> -0.135
p31 0.012 -> 0.012
p32 0.087 -> 0.087
p33 -0.269 -> -0.263
p34 0.327 -> 0.316
p35 -0.244 -> -0.239
p36 -0.047 -> -0.047
p37 0.133 -> 0.132
p38 0.255 -> 0.250
p39 0.157 -> 0.156
p40 0.493 -> 0.456
p41 -0.436 -> -0.410
p42 0.364 -> 0.349
p43 0.092 -> 0.092
p44 -0.069 -> -0.069
p45 0.159 -> 0.158
p46 0.588 -> 0.528
p47 0.100 -> 0.100
p48 0.027 -> 0.027
p49 0.382 -> 0.364
p50 0.480 -> 0.446
p51 0.002 -> 0.002
p52 -0.350 -> -0.336
p53 0.580 -> 0.523
p54 -0.193 -> -0.191
p55 0.213 -> 0.210
p56 0.221 -> 0.217
p57 -0.152 -> -0.151
p58 -0.306 -> -0.297
p59 -0.469 -> -0.438
p60 0.884 -> 0.708
p61 -0.036 -> -0.036
p62 -0.471 -> -0.440
p63 0.320 -> 0.310

Now compute logits for actions. Need W3 rows. We'll compute sum h2_j * W3[j][k] for k=0,1,2,3. We can do.

W3 rows list from prompt. Let's restate W3 row j: [a0,a1,a2,a3].

We'll compute for each action. This is heavy but manageable. We'll accumulate.

Initialize logit0 = b3_0 = -0.084
logit1 = -0.010
logit2 = 0.079
logit3 = -0.011

We'll go j=0..63, multiply h2_j.

Let's do carefully.

j0 h=-0.114, W3 row0 [-0.029,0.054,0.168,-0.214]:
a0 += (-0.114)*(-0.029)=0.0033
a1 += -0.0062
a2 += -0.0192
a3 += 0.0244

j1 h=0.216, row1 [-0.124,0.012,0.100,-0.035]:
a0 += -0.0268
a1 += 0.0026
a2 += 0.0216
a3 += -0.0076

j2 h=0.181, row2 [0.114,0.120,-0.166,-0.026]:
a0 += 0.0206
a1 += 0.0217
a2 += -0.0300
a3 += -0.0047

j3 h=0.037, row3 [-0.070,-0.126,0.037,0.158]:
a0 += -0.0026
a1 += -0.0047
a2 += 0.0014
a3 += 0.0058

j4 h=0.283, row4 [0.061,0.231,-0.066,-0.201]:
a0 += 0.0173
a1 += 0.0654
a2 += -0.0187
a3 += -0.0569

j5 h=0.184, row5 [0.033,-0.150,-0.125,0.256]:
a0 += 0.0061
a1 += -0.0276
a2 += -0.0230
a3 += 0.0471

j6 h=0.128, row6 [0.033,0.151,-0.035,-0.142]:
a0 += 0.0042
a1 += 0.0193
a2 += -0.0045
a3 += -0.0182

j7 h=-0.039, row7 [-0.081,-0.087,0.110,0.015]:
a0 += 0.0032
a1 += 0.0034
a2 += -0.0043
a3 += -0.0006

j8 h=-0.377, row8 [0.097,-0.070,-0.082,0.075]:
a0 += -0.0366
a1 += 0.0264
a2 += 0.0309
a3 += -0.0283

j9 h=0.332, row9 [-0.019,0.002,-0.036,0.061]:
a0 += -0.0063
a1 += 0.0007
a2 += -0.0120
a3 += 0.0203

j10 h=0.301, row10 [-0.010,-0.185,-0.028,0.233]:
a0 += -0.0030
a1 += -0.0557
a2 += -0.0084
a3 += 0.0701

j11 h=-0.183, row11 [-0.068,0.068,0.123,-0.159]:
a0 += 0.0124
a1 += -0.0124
a2 += -0.0225
a3 += 0.0291

j12 h=0.031, row12 [-0.027,0.209,0.026,-0.232]:
a0 += -0.0008
a1 += 0.0065
a2 += 0.0008
a3 += -0.0072

j13 h=0.525, row13 [-0.082,-0.047,0.037,0.071]:
a0 += -0.0431
a1 += -0.0247
a2 += 0.0194
a3 += 0.0373

j14 h=0.158, row14 [0.035,0.197,-0.057,-0.169]:
a0 += 0.0055
a1 += 0.0311
a2 += -0.0090
a3 += -0.0267

j15 h=0.096, row15 [-0.102,-0.078,0.121,0.021]:
a0 += -0.0098
a1 += -0.0075
a2 += 0.0116
a3 += 0.0020

j16 h=0.443, row16 [-0.076,0.044,0.104,-0.099]:
a0 += -0.0337
a1 += 0.0195
a2 += 0.0461
a3 += -0.0439

j17 h=-0.077, row17 [0.035,0.208,-0.024,-0.203]:
a0 += -0.0027
a1 += -0.0160
a2 += 0.0018
a3 += 0.0156

j18 h=0.065, row18 [0.049,0.236,-0.032,-0.225]:
a0 += 0.0032
a1 += 0.0153
a2 += -0.0021
a3 += -0.0146

j19 h=-0.149, row19 [0.047,-0.108,-0.152,0.243]:
a0 += -0.0070
a1 += 0.0161
a2 += 0.0226
a3 += -0.0362

j20 h=0.008, row20 [-0.058,-0.215,0.081,0.183]:
a0 += -0.0005
a1 += -0.0017
a2 += 0.0006
a3 += 0.0015

j21 h=0.055, row21 [-0.081,-0.122,0.041,0.139]:
a0 += -0.0045
a1 += -0.0067
a2 += 0.0023
a3 += 0.0076

j22 h=0.070, row22 [-0.035,0.098,-0.009,-0.052]:
a0 += -0.0025
a1 += 0.0069
a2 += -0.0006
a3 += -0.0036

j23 h=-0.180, row23 [-0.094,-0.029,0.152,-0.080]:
a0 += 0.0169
a1 += 0.0052
a2 += -0.0274
a3 += 0.0144

j24 h=0.218, row24 [-0.124,0.120,0.127,-0.153]:
a0 += -0.0270
a1 += 0.0262
a2 += 0.0277
a3 += -0.0334

j25 h=0.001, row25 [-0.053,-0.245,0.054,0.232]:
negligible ~0.

j26 h=-0.189, row26 [-0.126,-0.048,0.185,-0.094]:
a0 += 0.0238
a1 += 0.0091
a2 += -0.0350
a3 += 0.0178

j27 h=-0.224, row27 [-0.066,0.053,0.200,-0.227]:
a0 += 0.0148
a1 += -0.0119
a2 += -0.0448
a3 += 0.0508

j28 h=-0.253, row28 [0.082,0.112,-0.065,-0.098]:
a0 += -0.0207
a1 += -0.0283
a2 += 0.0164
a3 += 0.0248

j29 h=0.166, row29 [0.104,0.069,-0.118,-0.024]:
a0 += 0.0173
a1 += 0.0115
a2 += -0.0196
a3 += -0.0040

j30 h=-0.135, row30 [-0.073,-0.015,0.214,-0.186]:
a0 += 0.0099
a1 += 0.0020
a2 += -0.0289
a3 += 0.0251

j31 h=0.012, row31 [-0.052,-0.253,0.086,0.183]:
a0 += -0.0006
a1 += -0.0030
a2 += 0.0010
a3 += 0.0022

j32 h=0.087, row32 [-0.078,-0.244,0.155,0.089]:
a0 += -0.0068
a1 += -0.0212
a2 += 0.0135
a3 += 0.0077

j33 h=-0.263, row33 [-0.038,-0.035,0.176,-0.120]:
a0 += 0.0100
a1 += 0.0092
a2 += -0.0463
a3 += 0.0316

j34 h=0.316, row34 [-0.079,0.045,0.078,-0.083]:
a0 += -0.0250
a1 += 0.0142
a2 += 0.0246
a3 += -0.0262

j35 h=-0.239, row35 [-0.029,0.115,0.114,-0.209]:
a0 += 0.0069
a1 += -0.0275
a2 += -0.0272
a3 += 0.0500

j36 h=-0.047, row36 [-0.057,0.147,0.128,-0.250]:
a0 += 0.0027
a1 += -0.0069
a2 += -0.0060
a3 += 0.0118

j37 h=0.132, row37 [0.003,-0.127,0.015,0.110]:
a0 += 0.0004
a1 += -0.0168
a2 += 0.0020
a3 += 0.0145

j38 h=0.250, row38 [0.058,0.232,-0.103,-0.157]:
a0 += 0.0145
a1 += 0.0580
a2 += -0.0258
a3 += -0.0393

j39 h=0.156, row39 [0.090,0.068,-0.192,0.090]:
a0 += 0.0140
a1 += 0.0106
a2 += -0.0300
a3 += 0.0140

j40 h=0.456, row40 [0.113,0.056,-0.228,0.155]:
a0 += 0.0515
a1 += 0.0255
a2 += -0.1040
a3 += 0.0707

j41 h=-0.410, row41 [0.007,0.101,0.067,-0.188]:
a0 += -0.0029
a1 += -0.0414
a2 += -0.0275
a3 += 0.0771

j42 h=0.349, row42 [-0.116,-0.002,0.143,-0.083]:
a0 += -0.0405
a1 += -0.0007
a2 += 0.0499
a3 += -0.0290

j43 h=0.092, row43 [0.071,-0.004,-0.136,0.111]:
a0 += 0.0065
a1 += -0.0004
a2 += -0.0125
a3 += 0.0102

j44 h=-0.069, row44 [0.078,0.153,-0.097,-0.109]:
a0 += -0.0054
a1 += -0.0106
a2 += 0.0067
a3 += 0.0075

j45 h=0.158, row45 [0.078,0.186,-0.139,-0.094]:
a0 += 0.0123
a1 += 0.0294
a2 += -0.0220
a3 += -0.0149

j46 h=0.528, row46 [-0.067,0.015,-0.008,0.068]:
a0 += -0.0354
a1 += 0.0079
a2 += -0.0042
a3 += 0.0359

j47 h=0.100, row47 [-0.082,0.120,0.101,-0.185]:
a0 += -0.0082
a1 += 0.0120
a2 += 0.0101
a3 += -0.0185

j48 h=0.027, row48 [-0.108,-0.053,0.142,-0.027]:
a0 += -0.0029
a1 += -0.0014
a2 += 0.0038
a3 += -0.0007

j49 h=0.364, row49 [-0.105,-0.090,0.064,0.102]:
a0 += -0.0382
a1 += -0.0328
a2 += 0.0233
a3 += 0.0371

j50 h=0.446, row50 [-0.111,0.000,0.092,-0.009]:
a0 += -0.0495
a1 += 0
a2 += 0.0410
a3 += -0.0040

j51 h=0.002, row51 [-0.129,-0.050,0.157,-0.046]: negligible.

j52 h=-0.336, row52 [0.060,-0.025,-0.087,0.080]:
a0 += -0.0202
a1 += 0.0084
a2 += 0.0292
a3 += -0.0269

j53 h=0.523, row53 [0.072,0.227,-0.175,-0.030]:
a0 += 0.0377
a1 += 0.1187
a2 += -0.0915
a3 += -0.0157

j54 h=-0.191, row54 [-0.094,-0.069,0.165,-0.038]:
a0 += 0.0180
a1 += 0.0132
a2 += -0.0315
a3 += 0.0073

j55 h=0.210, row55 [-0.117,0.015,0.091,-0.030]:
a0 += -0.0246
a1 += 0.0032
a2 += 0.0191
a3 += -0.0063

j56 h=0.217, row56 [0.124,0.079,-0.213,0.085]:
a0 += 0.0269
a1 += 0.0171
a2 += -0.0462
a3 += 0.0184

j57 h=-0.151, row57 [-0.119,-0.001,0.126,-0.048]:
a0 += 0.0180
a1 += 0.0002
a2 += -0.0190
a3 += 0.0072

j58 h=-0.297, row58 [-0.053,0.071,0.202,-0.250]:
a0 += 0.0157
a1 += -0.0211
a2 += -0.0600
a3 += 0.0743

j59 h=-0.438, row59 [0.009,-0.097,0.103,-0.027]:
a0 += -0.0039
a1 += 0.0425
a2 += -0.0451
a3 += 0.0118

j60 h=0.708, row60 [0.005,0.052,-0.103,0.068]:
a0 += 0.0035
a1 += 0.0368
a2 += -0.0729
a3 += 0.0481

j61 h=-0.036, row61 [-0.075,-0.195,0.112,0.106]:
a0 += 0.0027
a1 += 0.0070
a2 += -0.0040
a3 += -0.0038

j62 h=-0.440, row62 [-0.001,-0.156,0.078,0.064]:
a0 += 0.0004
a1 += 0.0686
a2 += -0.0343
a3 += -0.0282

j63 h=0.310, row63 [-0.097,0.058,0.069,-0.062]:
a0 += -0.0301
a1 += 0.0180
a2 += 0.0214
a3 += -0.0192

Now sum all contributions. Need accumulate. Let's tally.

Start:
L0=-0.084
L1=-0.010
L2=0.079
L3=-0.011

We'll add contributions sequentially. I'll keep running totals.

After j0:
L0 -0.0807
L1 -0.0162
L2 0.0598
L3 0.0134

j1:
L0 -0.1075
L1 -0.0136
L2 0.0814
L3 0.0058

j2:
L0 -0.0869
L1 0.0081
L2 0.0514
L3 0.0011

j3:
L0 -0.0895
L1 0.0034
L2 0.0528
L3 0.0069

j4:
L0 -0.0722
L1 0.0688
L2 0.0341
L3 -0.0500

j5:
L0 -0.0661
L1 0.0412
L2 0.0111
L3 -0.0029

j6:
L0 -0.0619
L1 0.0605
L2 0.0066
L3 -0.0211

j7:
L0 -0.0587
L1 0.0639
L2 0.0023
L3 -0.0217

j8:
L0 -0.0953
L1 0.0903
L2 0.0332
L3 -0.0500

j9:
L0 -0.1016
L1 0.0910
L2 0.0212
L3 -0.0297

j10:
L0 -0.1046
L1 0.0353
L2 0.0128
L3 0.0404

j11:
L0 -0.0922
L1 0.0229
L2 -0.0097
L3 0.0695

j12:
L0 -0.0930
L1 0.0294
L2 -0.0089
L3 0.0623

j13:
L0 -0.1361
L1 0.0047
L2 0.0105
L3 0.0996

j14:
L0 -0.1306
L1 0.0358
L2 0.0015
L3 0.0729

j15:
L0 -0.1404
L1 0.0283
L2 0.0131
L3 0.0749

j16:
L0 -0.1741
L1 0.0478
L2 0.0592
L3 0.0310

j17:
L0 -0.1768
L1 0.0318
L2 0.0610
L3 0.0466

j18:
L0 -0.1736
L1 0.0471
L2 0.0589
L3 0.0320

j19:
L0 -0.1806
L1 0.0632
L2 0.0815
L3 -0.0042

j20:
L0 -0.1811
L1 0.0615
L2 0.0821
L3 -0.0027

j21:
L0 -0.1856
L1 0.0548
L2 0.0844
L3 0.0049

j22:
L0 -0.1881
L1 0.0617
L2 0.0838
L3 0.0013

j23:
L0 -0.1712
L1 0.0669
L2 0.0564
L3 0.0157

j24:
L0 -0.1982
L1 0.0931
L2 0.0841
L3 -0.0177

j25 negligible.

j26:
L0 -0.1744
L1 0.1022
L2 0.0491
L3 0.0001

j27:
L0 -0.1596
L1 0.0903
L2 0.0043
L3 0.0509

j28:
L0 -0.1803
L1 0.0620
L2 0.0207
L3 0.0757

j29:
L0 -0.1630
L1 0.0735
L2 0.0011
L3 0.0717

j30:
L0 -0.1531
L1 0.0755
L2 -0.0278
L3 0.0968

j31:
L0 -0.1537
L1 0.0725
L2 -0.0268
L3 0.0990

j32:
L0 -0.1605
L1 0.0513
L2 -0.0133
L3 0.1067

j33:
L0 -0.1505
L1 0.0605
L2 -0.0596
L3 0.1383

j34:
L0 -0.1755
L1 0.0747
L2 -0.0350
L3 0.1121

j35:
L0 -0.1686
L1 0.0472
L2 -0.0622
L3 0.1621

j36:
L0 -0.1659
L1 0.0403
L2 -0.0682
L3 0.1739

j37:
L0 -0.1655
L1 0.0235
L2 -0.0662
L3 0.1884

j38:
L0 -0.1510
L1 0.0815
L2 -0.0920
L3 0.1491

j39:
L0 -0.1370
L1 0.0921
L2 -0.1220
L3 0.1631

j40:
L0 -0.0855
L1 0.1176
L2 -0.2260
L3 0.2338

j41:
L0 -0.0884
L1 0.0762
L2 -0.2535
L3 0.3109

j42:
L0 -0.1289
L1 0.0755
L2 -0.2036
L3 0.2819

j43:
L0 -0.1224
L1 0.0751
L2 -0.2161
L3 0.2921

j44:
L0 -0.1278
L1 0.0645
L2 -0.2094
L3 0.2996

j45:
L0 -0.1155
L1 0.0939
L2 -0.2314
L3 0.2847

j46:
L0 -0.1509
L1 0.1018
L2 -0.2356
L3 0.3206

j47:
L0 -0.1591
L1 0.1138
L2 -0.2255
L3 0.3021

j48:
L0 -0.1620
L1 0.1124
L2 -0.2217
L3 0.3014

j49:
L0 -0.2002
L1 0.0796
L2 -0.1984
L3 0.3385

j50:
L0 -0.2497
L1 0.0796
L2 -0.1574
L3 0.3345

j51 negligible.

j52:
L0 -0.2699
L1 0.0880
L2 -0.1282
L3 0.3076

j53:
L0 -0.2322
L1 0.2067
L2 -0.2197
L3 0.2919

j54:
L0 -0.2142
L1 0.2199
L2 -0.2512
L3 0.2992

j55:
L0 -0.2388
L1 0.2231
L2 -0.2321
L3 0.2929

j56:
L0 -0.2119
L1 0.2402
L2 -0.2783
L3 0.3113

j57:
L0 -0.1939
L1 0.2404
L2 -0.2973
L3 0.3185

j58:
L0 -0.1782
L1 0.2193
L2 -0.3573
L3 0.3928

j59:
L0 -0.1821
L1 0.2618
L2 -0.4024
L3 0.4046

j60:
L0 -0.1786
L1 0.2986
L2 -0.4753
L3 0.4527

j61:
L0 -0.1759
L1 0.3056
L2 -0.4793
L3 0.4489

j62:
L0 -0.1755
L1 0.3742
L2 -0.5136
L3 0.4207

j63:
L0 -0.2056
L1 0.3922
L2 -0.4922
L3 0.4015

Final logits for initial state (x=0,y=1.4,v=0,angle=0):
L0 = -0.206
L1 = 0.392
L2 = -0.492
L3 = 0.402

So argmax is action 3 (right orientation engine) slightly over action1 (0.402 vs 0.392). Action 2 is very negative. Thus at initial high y with no velocity, policy fires right orientation engine, not main. That seems odd: at start it would tilt/rotate, not hover. This could lead to crash. But initial y=1.4 high; maybe it wants to orient? Hmm.

But initial state also has random velocities. Our computed for zero velocity. If action 3 at start, it will rotate. That seems bad. However maybe y=1.4 is above viewport? Actually start y normalized 1.4, yes high. Policy might not know what to do. But success requires landing. If it fires side engine at start, it may spin and crash. This suggests policy may fail. But need consider random initial velocities; maybe with vy negative etc action changes.

Our manual logits may be approximate but likely action 3/1. This is evidence of poor policy. But maybe initial y=1.4 is not typical? It is always start y=1.4. So if policy chooses side engine at start, it will rotate. Could still recover? Maybe.

Let's check if our h2/logit approximation is accurate enough. We ignored some h1 contributions, but final logits action1/3 close. Action2 very negative. So initial action not main. That is suspicious.

Maybe we made sign error? Let's verify logits: action1 and action3 positive ~0.4, action2 -0.49. So policy outputs right engine. That would tilt lander. In LunarLander, firing right orientation engine rotates clockwise? Need action 3 fire right orientation engine. It might cause lander to tilt. If at start angle 0, firing right engine will rotate one direction. It may not arrest fall. The lander will fall due to gravity. It might crash. But maybe side engine also has small upward component? No, side engine thrust horizontal, not vertical. So it doesn't slow descent. Starting y=1.4, falls. It may rotate and crash. Unless it later fires main.

This suggests policy likely fails. But need be careful: Our initial state y=1.4, but after first step, y decreases due to gravity. The policy may switch to main engine when y lower/vy negative. We need see.

Let's analyze policy for a state during descent, e.g. y=0.5, vy negative, angle maybe. Hard.

Maybe we can compute linear effect of vy and y on logits. We can use first-layer weights to see. But initial action side engine is bad.

Could the policy be trained to land by first orienting? No, at start angle already 0. Firing side engine is unnecessary and harmful. A good policy should fire main engine to control descent. So likely fail.

But we need probability. Maybe there is chance it still lands? Let's investigate further.

Maybe our initial state y=1.4 is above normalized range; network may not have seen y>1 during training? Actually training starts same, so yes. But maybe policy outputs side engine due to high y causing h1 pattern. Could be a trained policy that uses side engines to stabilize? Hmm.

Let's compute action for a state near ground with y=0, vy=0, angle=0, legs contact? If legs contact, should do nothing. We can see output biases? Legs inputs W1 row6/7. Need maybe.

But initial action side engine is strong evidence of failure. However we need predict success rate >= half. A policy that starts by rotating may still land if it has learned some sequence? Let's think.

LunarLander starting at top center with random initial force. A simple heuristic: fire main engine when descending, tilt to center. If policy instead fires right engine at start, it will rotate and maybe crash. But maybe action 3 at start only for zero velocity; with random initial vy, action may be main. Let's estimate effect of vy. W1 row3 has large weights. We can compute how logits change with vy. If vy negative (downward), maybe action2 increases? Let's see.

From initial state, if vy = -0.5 (downward), h1 changes. We can approximate linear effect on logits via W3 W2 W1 row3. But maybe easier: W1 row3 has strong positive to h1_7,8,10,27,46,61 etc. We saw h1_7,27,61 favor action2; h1_8 favors action0/3; h1_10 favors action3; h1_46 favors action3. So vy negative decreases these h1, reducing action2 and action3. Not good. But W1 row3 also negative to h1_13,15,16,18,28,35,40,58,59,60,63. Some of those favor action1/3/2. Complex.

Maybe we can compute logits for initial state with vy=-0.5 by adjusting h1. But too heavy.

Maybe we can look at W1 row3 and W3 patterns to see if main engine is used when vy negative. There are h1_7,27,61 with positive vy weights and W3 action2 positive. If vy negative, these decrease, reducing action2. That is opposite. But h1_8 has positive vy weight and W3 action2 negative; vy negative decreases h1_8, increasing action2. h1_10 positive vy weight and W3 action3 positive; vy negative decreases action3. h1_46 positive vy weight and W3 action2 negative? row46 W3 [-0.067,0.015,-0.008,0.068], action2 slightly negative; vy negative decreases h1_46, increasing action2 slightly. So mixed.

Maybe network not using vy correctly.

Let's inspect W1 row 1 (y) and W3: high y caused action1/3. As y decreases, action2 may increase? At initial y=1.4, action2 very negative. If y decreases, h1_8 (negative weight -0.412) increases? y lower -> h1_8 less negative -> h1_8 increases. W3 row8 action2 -0.082, so action2 decreases? Actually h1_8 negative at high y; as y decreases, h1_8 becomes less negative, h2_8 increases? h2_8 = tanh(p8), p8 negative; if h1_8 increases, p8 increases, h2_8 less negative. W3 row8 action2 -0.082, so less negative h2_8 means action2 increases? h2_8 negative * -0.082 = positive contribution to action2. If h2_8 less negative, positive contribution decreases. So action2 decreases. Hmm.

Maybe as y decreases, action2 becomes even more negative? That would be bad.

But maybe other y weights.

Let's compute action for y=0, all else zero. h1 = tanh(b1) ~ b1. Then h2 maybe. Could estimate logits? Not now.

Given initial action side engine, I lean FAIL. But need more confidence.

Let's see if there is any sign of trained policy: W3 biases favor action2, but hidden contributions at initial state overwhelm to side. A random network might also do that. The weights may be random, not trained. The question asks audit from weights alone; likely the policy is not successful. We need provide probability.

But we should not jump. Let's consider possibility that our manual logits are wrong due to ignoring many h1. We included top 20; p_j errors maybe up to 0.2. Final logits action1/3 close; action2 very negative. Even with errors, action2 unlikely to become positive. So initial action definitely side engine. That is enough to suspect fail.

Could a policy that starts with side engine still succeed? Let's simulate mentally: At start y=1.4, x=0, vx,vy random. Firing right engine for many steps will rotate lander. Gravity accelerates downward. The lander will fall. If it rotates too much, body may contact ground -> crash. The side engine also applies horizontal force, causing x drift. It might go out of bounds. It doesn't slow fall. So likely crash or out of screen. Success rate <50%.

But maybe after some rotation, policy fires main engine to slow. Need know. If it fires side engine only for a few steps then main, maybe okay. But initial action side engine at zero velocity suggests it may keep firing side until angle changes. Let's see W1 row4 angle: if angle changes, action may switch. At angle positive/negative, logits for side engines change. It might stabilize angle and then main? Hmm.

Let's analyze policy for angle. At initial angle=0, action3. Firing right engine (action3) will change angular velocity. In LunarLander, action3 fires right orientation engine, which applies torque. Need sign: action=3 direction=1, side engine away +? It likely rotates clockwise (negative angle?). If angle becomes negative, W1 row4 negative weights? We can see if action switches.

From W1 row4, angle positive increases h1_16,31,38,56,13,19,49. W3 for these: h1_16 action2, h1_31 action3, h1_38 action1, h1_56 action0/3, h1_13 action3, h1_19 action3, h1_49 action3. So positive angle tends to increase action3 (right engine). If action3 causes negative angle, then negative angle may increase action1? Let's see negative angle decreases those h1, and increases h1_3,18,15,40,14,35,28,63. W3: h1_3 action3, h1_18 action1, h1_15 action2, h1_40 action3/0, h1_14 action1, h1_35 action1/2, h1_28 action1/0, h1_63 action1/2. So negative angle increases action1. Thus policy may use side engines to correct angle: if angle positive -> action3, if negative -> action1. That is plausible. At angle=0, it has slight action3 due to y. So it will rotate negative, then action1 to correct, maybe oscillate. It might not fire main.

This looks like a policy that uses side engines but not main. Maybe it never lands.

Let's check W1 row 3 (vy) and W3 for main. If vy negative (falling), does action2 increase? We can inspect h1_7,27,61 positive vy weights and W3 action2 positive. If vy negative, these h1 decrease, reducing action2. h1_8 positive vy weight and W3 action2 negative; vy negative decreases h1_8, increasing action2. h1_10 positive vy weight and W3 action3 positive; vy negative decreases action3. h1_46 positive vy weight and W3 action2 -0.008; negligible. So net effect on action2 unclear. But there are h1_13,15,16,18,28,35,40,58,59,60,63 with negative vy weights. Some W3 action2: h1_15 action2 positive, h1_35 action2 positive, h1_63 action2 positive, h1_16 action2 positive, h1_18 action2 negative, h1_28 action2 negative, h1_40 action2 negative, h1_58 action2 positive, h1_59 action2 positive, h1_60 action2 negative. If vy negative, these h1 increase (since negative weight * negative vy = positive). So action2 may increase from h1_15,35,63,16,58,59. So maybe main engine does increase when falling. Good.

Thus policy may eventually fire main when falling. But initial y high and vy=0 gives side. As it falls, vy becomes negative, action2 may increase. Could recover.

Let's estimate action at a falling state: y=0.5, vy=-0.5, angle=0. We could compute logits linearized from initial. But heavy. Maybe we can approximate by considering changes in h1 due to y and vy. Initial y=1.4, vy=0. New y=0.5 (delta y=-0.9), vy=-0.5. We can compute h1 changes for top units and see logits. But maybe too much.

Alternatively, we can look at W1 row 3 and row1 to see if main action2 logit increases as y decreases and vy negative. Initial L2=-0.49. Need increase >0.5 to become action2. Possible.

Let's compute linear effect on L2 from y and vy using effective weights? We