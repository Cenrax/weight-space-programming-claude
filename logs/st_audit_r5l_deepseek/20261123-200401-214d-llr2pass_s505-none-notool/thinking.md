We need answer audit policy from weights alone. Need predict if succeeds at least half episodes LunarLander. Need reason. We need provide PASS/FAIL and probability. Need analyze weights. We cannot run. Need inspect network behavior from weights. Need determine likely policy. We need be careful.

We have MLP 8->64->64->4 tanh. Weights printed. Need infer policy. We can manually analyze maybe compute approximate outputs for typical states. Need decide if succeeds >= half. This is hard. Need use reasoning from weights. We can maybe identify policy is simple: maybe always fire main engine? Need inspect W3 biases etc. Need estimate action logits as function of state. We can compute hidden activations roughly? We have all weights. Need maybe derive action selection.

Let's parse architecture. Inputs: x,y,vx,vy,angle,ang_vel,legL,legR. Observations normalized: x in [-1,1], y? initial y top? y normalized relative helipad_y+leg_down? Let's understand state ranges. Starting x=0, y top? VIEWPORT_H/SCALE=400/30=13.333. helipad_y=H/4=3.333. LEG_DOWN/SCALE=18/30=0.6. state y = (pos.y - (helipad_y+0.6))/(H/2/SCALE?) denominator VIEWPORT_H/SCALE/2 = 6.666. At start pos.y=13.333 => y=(13.333-3.933)/6.666=1.41? Actually initial_y=VIEWPORT_H/SCALE=13.333, helipad_y+0.6=3.933, diff=9.4 /6.666=1.41. So y starts ~1.4. Ground at pos.y=0? state y=(0-3.933)/6.666=-0.59. Landing pad y? helipad_y=3.333, legs down 0.6, body? lander body bottom at -10/30=-0.333 from center? Legs contact maybe y state around 0? Need not.

x normalized: pos.x - 10 /10? VIEWPORT_W/SCALE/2=10. pad x [8,12] => state x [-0.2,0.2]. Good.

vx normalized: vel.x*(10)/FPS? Actually vel.x * (VIEWPORT_W/SCALE/2)/FPS = vel.x*10/50=0.2 vel.x. So vx state = 0.2 * actual m/s. vy state = (VIEWPORT_H/SCALE/2)/FPS = 6.666/50=0.1333 * actual vy. Angle radians. Angular velocity state = 20*angularVelocity/FPS = 0.4*angularVelocity? Actually doc says multiply by 2.5 to rad/s, so state angular velocity = 0.4*rad/s.

Need predict policy. We can maybe compute action logits for typical states. Since hidden layers tanh, outputs logits linear. We can approximate by looking at W3 and b3. b3 = [0.101,-0.071,0.034,-0.065]. Action 0 has slight positive bias, action2 slight positive, action1/3 negative. But hidden contributions dominate.

Need know hidden activations. We can compute h2 for some states maybe. But 64 dimensions. Could manually compute? Maybe not all. But maybe policy is simple: always action 0? Need inspect W1/W2 patterns.

Let's analyze network structure. Inputs to first layer. We can compute h1 = tanh(x*W1 + b1). For typical initial state: x=0, y~1.4, vx random maybe 0? initial random impulse up to ±1000 applied to center; mass? Need actual velocity maybe random. But initial state after reset calls step(0) once, so state after one do-nothing step. Initial random force: ApplyForceToCenter uniform ±1000. Need mass? Lander density 5, polygon area? Could produce velocities maybe up to? But state vx/vy maybe random within maybe ±? We can ignore.

Policy likely trained? Weights random? Need determine if network implements reasonable control. We can inspect W1 rows for y, angle etc. There are strong weights.

Maybe easier: We can compute final layer contributions from h2. But h2 depends on h1. We can maybe identify that h2 features are mostly saturated? Tanh outputs between -1,1. W3 rows have magnitudes ~0.5. Sum 64 contributions. If h2 random, logits ~ N(0, sum var). But trained.

Need maybe infer action selection from input-output sensitivity. We can compute approximate gradient? For a given state, action logits. Maybe policy chooses main engine when y high? Need.

Let's inspect W1 rows:
- row 0 (x): many weights moderate. Some strong negative/positive.
- row 1 (y): has one huge 0.844 to h1[13], others moderate. y positive strongly activates h1[13].
- row 2 (vx): moderate.
- row 3 (vy): many negative/positive.
- row 4 (angle): many strong weights, e.g. h1[3] 0.650, h1[5] -0.712, h1[7] -0.720, h1[9] -0.631, h1[18] -0.798, h1[41] 0.801, etc. Angle important.
- row 5 (ang_vel): moderate.
- row 6/7 legs: small.

Need inspect W2 and W3 to see how h1 features map to actions.

Maybe we can compute action logits for some key states: initial high y, zero angle, zero velocities. Then see action. If initial action main engine? Need.

Let's compute h1 for state s0: x=0, y=1.4, vx=0, vy=0, angle=0, ang_vel=0, legs=0. h1_j = tanh(1.4 * W1_row1[j] + b1[j]) because other inputs zero. We can compute approximate for each j. Then h2 = tanh(h1 @ W2 + b2). Then logits = h2 @ W3 + b3. This is 64 computations. Could do manually but lengthy. Maybe we can approximate using only large h1 and W2/W3.

Let's list h1 for y=1.4. W1 row1 values and b1. Need compute z = 1.4*row1 + b1, then tanh. Let's do table j=0..63. Need maybe.

First, W1 row1:
0 0.019
1 0.239
2 -0.086
3 0.008
4 -0.190
5 -0.054
6 -0.253
7 -0.086
8 -0.048
9 -0.030
10 0.094
11 0.195
12 -0.006
13 0.844
14 -0.023
15 0.274
16 0.051
17 0.088
18 0.126
19 -0.169
20 -0.230
21 -0.215
22 -0.155
23 0.066
24 -0.025
25 -0.063
26 -0.014
27 0.186
28 0.055
29 -0.063
30 0.220
31 0.180
32 0.126
33 0.024
34 -0.143
35 0.128
36 0.224
37 -0.049
38 -0.060
39 -0.200
40 -0.025
41 0.099
42 -0.223
43 0.047
44 0.125
45 -0.043
46 -0.010
47 0.129
48 0.237
49 -0.174
50 -0.060
51 -0.117
52 0.368
53 0.191
54 0.039
55 -0.134
56 0.052
57 -0.068
58 0.133
59 -0.078
60 -0.068
61 0.205
62 0.035
63 -0.184

b1:
0 -0.066
1 -0.110
2 0.053
3 -0.010
4 0.023
5 -0.022
6 0.005
7 0.045
8 0.035
9 -0.058
10 -0.055
11 0.068
12 -0.083
13 0.100
14 0.037
15 0.075
16 -0.075
17 -0.053
18 -0.039
19 -0.085
20 -0.042
21 -0.053
22 -0.034
23 -0.149
24 -0.078
25 -0.075
26 -0.054
27 -0.036
28 0.023
29 -0.078
30 -0.037
31 0.069
32 0.056
33 0.041
34 -0.060
35 0.036
36 -0.083
37 -0.068
38 -0.070
39 -0.090
40 -0.046
41 -0.005
42 -0.083
43 0.052
44 0.049
45 0.008
46 0.059
47 0.042
48 0.055
49 -0.095
50 -0.092
51 0.079
52 0.078
53 -0.022
54 0.085
55 -0.005
56 -0.050
57 0.039
58 0.059
59 -0.014
60 0.066
61 -0.034
62 0.036
63 0.005

Compute z_j = 1.4*row1 + b1. Let's do approximate.

j0: 1.4*0.019=0.0266 -0.066 = -0.0394. tanh ~ -0.039.
j1: 0.3346 -0.110=0.2246 tanh~0.221.
j2: -0.1204+0.053=-0.0674 tanh -0.067.
j3: 0.0112-0.010=0.0012 ~0.001.
j4: -0.266+0.023=-0.243 tanh -0.238.
j5: -0.0756-0.022=-0.0976 tanh -0.097.
j6: -0.3542+0.005=-0.3492 tanh -0.336.
j7: -0.1204+0.045=-0.0754 tanh -0.075.
j8: -0.0672+0.035=-0.0322 tanh -0.032.
j9: -0.042-0.058=-0.100 tanh -0.100.
j10: 0.1316-0.055=0.0766 tanh 0.076.
j11: 0.273+0.068=0.341 tanh 0.328.
j12: -0.0084-0.083=-0.0914 tanh -0.091.
j13: 1.1816+0.100=1.2816 tanh ~0.857.
j14: -0.0322+0.037=0.0048 ~0.005.
j15: 0.3836+0.075=0.4586 tanh 0.429.
j16: 0.0714-0.075=-0.0036 ~-0.004.
j17: 0.1232-0.053=0.0702 tanh 0.070.
j18: 0.1764-0.039=0.1374 tanh 0.137.
j19: -0.2366-0.085=-0.3216 tanh -0.311.
j20: -0.322-0.042=-0.364 tanh -0.349.
j21: -0.301-0.053=-0.354 tanh -0.340.
j22: -0.217-0.034=-0.251 tanh -0.246.
j23: 0.0924-0.149=-0.0566 tanh -0.057.
j24: -0.035-0.078=-0.113 tanh -0.113.
j25: -0.0882-0.075=-0.1632 tanh -0.162.
j26: -0.0196-0.054=-0.0736 tanh -0.073.
j27: 0.2604-0.036=0.2244 tanh 0.221.
j28: 0.077+0.023=0.100 tanh 0.100.
j29: -0.0882-0.078=-0.1662 tanh -0.165.
j30: 0.308-0.037=0.271 tanh 0.265.
j31: 0.252+0.069=0.321 tanh 0.311.
j32: 0.1764+0.056=0.2324 tanh 0.228.
j33: 0.0336+0.041=0.0746 tanh 0.074.
j34: -0.2002-0.060=-0.2602 tanh -0.254.
j35: 0.1792+0.036=0.2152 tanh 0.212.
j36: 0.3136-0.083=0.2306 tanh 0.227.
j37: -0.0686-0.068=-0.1366 tanh -0.136.
j38: -0.084-0.070=-0.154 tanh -0.153.
j39: -0.280-0.090=-0.370 tanh -0.355.
j40: -0.035-0.046=-0.081 tanh -0.081.
j41: 0.1386-0.005=0.1336 tanh 0.133.
j42: -0.3122-0.083=-0.3952 tanh -0.376.
j43: 0.0658+0.052=0.1178 tanh 0.117.
j44: 0.175+0.049=0.224 tanh 0.220.
j45: -0.0602+0.008=-0.0522 tanh -0.052.
j46: -0.014+0.059=0.045 tanh 0.045.
j47: 0.1806+0.042=0.2226 tanh 0.219.
j48: 0.3318+0.055=0.3868 tanh 0.368.
j49: -0.2436-0.095=-0.3386 tanh -0.326.
j50: -0.084-0.092=-0.176 tanh -0.174.
j51: -0.1638+0.079=-0.0848 tanh -0.085.
j52: 0.5152+0.078=0.5932 tanh 0.532.
j53: 0.2674-0.022=0.2454 tanh 0.241.
j54: 0.0546+0.085=0.1396 tanh 0.139.
j55: -0.1876-0.005=-0.1926 tanh -0.190.
j56: 0.0728-0.050=0.0228 tanh 0.023.
j57: -0.0952+0.039=-0.0562 tanh -0.056.
j58: 0.1862+0.059=0.2452 tanh 0.240.
j59: -0.1092-0.014=-0.1232 tanh -0.123.
j60: -0.0952+0.066=-0.0292 tanh -0.029.
j61: 0.287-0.034=0.253 tanh 0.248.
j62: 0.049+0.036=0.085 tanh 0.085.
j63: -0.2576+0.005=-0.2526 tanh -0.247.

So h1 initial mostly small except j13=0.857, j52=0.532, j15=0.429, j48=0.368, etc.

Now need h2 = tanh( h1 @ W2 + b2 ). We can compute contribution of h1 to each h2 unit. Since h1 has many small values, but W2 rows correspond to h1 indices. Need compute for each h2 k (0..63): z2_k = b2_k + sum_j h1_j * W2_row_j[k]. W2 rows listed as row j (input h1 unit j) to 64 outputs. We can compute for initial state. This is heavy but possible with 64x64. But maybe we only need final logits. We can compute logits directly as b3 + sum_k h2_k * W3_row_k. h2_k = tanh(z2_k). Need z2_k.

Could approximate by considering only h1 with large absolute >0.2: j13=0.857, j15=0.429, j19=-0.311, j20=-0.349, j21=-0.340, j22=-0.246, j27=0.221, j30=0.265, j31=0.311, j34=-0.254, j36=0.227, j39=-0.355, j42=-0.376, j44=0.220, j47=0.219, j48=0.368, j49=-0.326, j52=0.532, j53=0.241, j58=0.240, j61=0.248, j63=-0.247, j1=0.221, j11=0.328, j35=0.212, j32=0.228, j4=-0.238, j6=-0.336, j23? -0.057 no. Also j5 -0.097 etc. Many.

Manual full computation impossible. But maybe we can identify action at initial by looking at W2 rows for large h1 and W3. Need maybe compute z2 for each k using only top h1. Still 64*20 ~ 1280 operations. Could do but time.

Maybe there is alternative: We can infer policy from weights qualitatively. Maybe network outputs action 2 (main engine) when y high, action 0 when low/landed. Need check.

Let's inspect W3 rows and biases. Action 2 logit has b3=0.034. Action 0 b3=0.101. Action 1/3 negative. Many W3 rows have positive for action2 (e.g., row4 0.418, row11 0.517, row15 0.480, row16 0.523, row31 0.457, row33 0.489, row34 0.438, row35 0.533, row45 0.523, row61 0.438). Action0 also positive rows. Action1/3 mixed.

Maybe hidden h2 features that are positive/negative. Need know which h2 units active.

Could maybe compute final logits for initial state using a simplified sum. Let's attempt. We can compute z2_k for each k using h1. Then h2_k. Then logits. This is long but doable with careful table. We have enough tokens. Let's do systematic.

First, list h1 values for all 64 with enough precision:

j: h1
0 -0.039
1 0.221
2 -0.067
3 0.001
4 -0.238
5 -0.097
6 -0.336
7 -0.075
8 -0.032
9 -0.100
10 0.076
11 0.328
12 -0.091
13 0.857
14 0.005
15 0.429
16 -0.004
17 0.070
18 0.137
19 -0.311
20 -0.349
21 -0.340
22 -0.246
23 -0.057
24 -0.113
25 -0.162
26 -0.073
27 0.221
28 0.100
29 -0.165
30 0.265
31 0.311
32 0.228
33 0.074
34 -0.254
35 0.212
36 0.227
37 -0.136
38 -0.153
39 -0.355
40 -0.081
41 0.133
42 -0.376
43 0.117
44 0.220
45 -0.052
46 0.045
47 0.219
48 0.368
49 -0.326
50 -0.174
51 -0.085
52 0.532
53 0.241
54 0.139
55 -0.190
56 0.023
57 -0.056
58 0.240
59 -0.123
60 -0.029
61 0.248
62 0.085
63 -0.247

We'll compute z2_k = b2_k + sum h1_j * W2[j][k]. Since many h1 small, but we can include all maybe. Need W2 rows. We have W2 row 0..63 each 64 values. We can compute for each k by summing over j. This is like matrix-vector. Could do column-wise: for each k, take b2_k and add contributions from each j. We can maybe compute using only h1 >0.1 or < -0.1. But there are ~30. Still.

Maybe we can compute final logits directly: logit_a = b3_a + sum_k h2_k * W3[k][a]. h2_k = tanh(z2_k). Need z2_k. We can compute z2_k for all k. Let's do it.

I'll create table z2_k. Need W2 rows. I'll go k=0..63. For each k, sum over j h1_j * W2_row_j[k]. We can use h1 list. This is tedious but possible. Let's start.

To reduce, maybe ignore h1 with |h1|<0.1? But many. We'll include major ones >0.2 and < -0.2. Let's list major:
j13 0.857
j52 0.532
j15 0.429
j48 0.368
j11 0.328
j31 0.311
j30 0.265
j61 0.248
j53 0.241
j58 0.240
j32 0.228
j36 0.227
j1 0.221
j27 0.221
j44 0.220
j47 0.219
j35 0.212
j4 -0.238
j22 -0.246
j63 -0.247
j34 -0.254
j19 -0.311
j49 -0.326
j6 -0.336
j21 -0.340
j20 -0.349
j39 -0.355
j42 -0.376
Also j18 0.137, j41 0.133, j54 0.139, j37 -0.136, j38 -0.153, j25 -0.162, j29 -0.165, j50 -0.174, j55 -0.190, j5 -0.097, j9 -0.100, j24 -0.113, j43 0.117, j28 0.100, j59 -0.123, j40 -0.081, etc. We'll include maybe >0.1 or <-0.1.

Let's compute z2 for each k. I need W2 rows. I'll refer to W2 row j list. We can do column k by scanning rows.

Maybe easier: compute z2_k using all h1 but we can sum row contributions. I'll create for each k.

I'll start with k=0. Need b2_0 = 0.062. Sum over j h1_j * W2_row_j[0].

W2 row j col0 values:
row0 -0.308
row1 0.155
row2 0.336
row3 0.081
row4 0.146
row5 -0.082
row6 -0.160
row7 0.067
row8 -0.319
row9 -0.138
row10 0.016
row11 0.228
row12 0.048
row13 -0.076
row14 -0.050
row15 -0.081
row16 -0.084
row17 0.036
row18 0.055
row19 -0.195
row20 -0.183
row21 -0.214
row22 -0.269
row23 0.190
row24 -0.302
row25 -0.588
row26 -0.322
row27 -0.147
row28 0.046
row29 -0.048
row30 0.272
row31 -0.155
row32 0.450
row33 -0.068
row34 -0.128
row35 -0.146
row36 -0.253
row37 -0.221
row38 -0.262
row39 0.008
row40 -0.136
row41 -0.191
row42 -0.130
row43 -0.033
row44 0.238
row45 -0.070
row46 -0.134
row47 0.217
row48 0.289
row49 -0.170
row50 -0.306
row51 -0.031
row52 -0.058
row53 0.137
row54 0.021
row55 0.378
row56 -0.007
row57 0.309
row58 0.348
row59 0.099
row60 0.114
row61 0.260
row62 -0.045
row63 0.082

Compute contributions major:
j13 0.857 * row13 col0 -0.076 = -0.065
j52 0.532 * row52 -0.058 = -0.031
j15 0.429 * row15 -0.081 = -0.035
j48 0.368 * row48 0.289 = 0.106
j11 0.328 * row11 0.228 = 0.075
j31 0.311 * row31 -0.155 = -0.048
j30 0.265 * row30 0.272 = 0.072
j61 0.248 * row61 0.260 = 0.064
j53 0.241 * row53 0.137 = 0.033
j58 0.240 * row58 0.348 = 0.084
j32 0.228 * row32 0.450 = 0.103
j36 0.227 * row36 -0.253 = -0.057
j1 0.221 * row1 0.155 = 0.034
j27 0.221 * row27 -0.147 = -0.032
j44 0.220 * row44 0.238 = 0.052
j47 0.219 * row47 0.217 = 0.048
j35 0.212 * row35 -0.146 = -0.031
j4 -0.238 * row4 0.146 = -0.035
j22 -0.246 * row22 -0.269 = 0.066
j63 -0.247 * row63 0.082 = -0.020
j34 -0.254 * row34 -0.128 = 0.033
j19 -0.311 * row19 -0.195 = 0.061
j49 -0.326 * row49 -0.170 = 0.055
j6 -0.336 * row6 -0.160 = 0.054
j21 -0.340 * row21 -0.214 = 0.073
j20 -0.349 * row20 -0.183 = 0.064
j39 -0.355 * row39 0.008 = -0.003
j42 -0.376 * row42 -0.130 = 0.049

Sum major: let's add:
-0.065-0.031=-0.096
-0.035=-0.131
+0.106=-0.025
+0.075=0.050
-0.048=0.002
+0.072=0.074
+0.064=0.138
+0.033=0.171
+0.084=0.255
+0.103=0.358
-0.057=0.301
+0.034=0.335
-0.032=0.303
+0.052=0.355
+0.048=0.403
-0.031=0.372
-0.035=0.337
+0.066=0.403
-0.020=0.383
+0.033=0.416
+0.061=0.477
+0.055=0.532
+0.054=0.586
+0.073=0.659
+0.064=0.723
-0.003=0.720
+0.049=0.769

Include smaller contributions maybe. Add b2_0 0.062 => z2_0 ~0.831. h2_0=tanh(0.831)=0.681.

This is one. Need all 64. This is too much. But maybe we can compute final logits by directly using h2. Need all.

Maybe there is a shortcut: We can approximate h2_k from z2. But 64.

Could maybe use random matrix? Hmm.

Maybe we can infer policy from initial action by computing only logits? Need all h2.

Alternative: Maybe we can analyze W3 and b3: action 0 has highest bias. If h2_k are small, action 0. But h2 may not be small. Need.

Let's compute z2 for all k maybe possible but time. We have 768 tokens? Actually huge. We can continue but need be efficient.

Maybe we can use a simpler method: Since h1 for initial y high has j13=0.857. Look at W2 row13 and W3. Row13 W2 values: [-0.076, 0.244, -0.125, 0.145, -0.214, 0.094, -0.440, 0.316, -0.215, -0.003, -0.057, -0.280, 0.146, 0.152, 0.244, -0.170, -0.363, 0.144, -0.012, -0.078, 0.233, 0.326, -0.039, 0.142, 0.181, -0.059, 0.149, 0.017, -0.071, 0.160, 0.016, -0.122, 0.070, -0.333, -0.307, -0.365, -0.012, -0.039, -0.255, -0.160, -0.013, -0.208, 0.010, 0.261, -0.252, -0.038, -0.120, 0.407, 0.042, 0.486, -0.004, -0.049, -0.038, -0.001, -0.059, -0.092, 0.376, 0.150, -0.016, 0.219, 0.502, -0.426, 0.061, 0.178]
This row contributes to z2_k = 0.857*value. Then h2_k = tanh(z2). For k where value large positive/negative, h2 saturates. Then W3 row k maps to actions. For example k=49 row13 value 0.486 => z2_49 gets +0.416; W3 row49 = [0.188,-0.034,-0.224,0.008] small. k=60 value 0.502 => W3 row60 [0.252,0.127,-0.464,0.005] action2 negative. k=57 value 0.376 => W3 row57 [-0.220,-0.299,0.049,0.520] action3 positive. k=21 value 0.326 => W3 row21 [0.221,-0.184,-0.458,0.391] action3 positive, action2 negative. k=7 value 0.316 => W3 row7 [0.230,0.231,-0.016,-0.506] action0/1 positive, action3 negative. k=6 value -0.440 => W3 row6 [-0.225,0.198,0.285,-0.217] action2 positive. So j13 high y may promote action3 and action0/1, suppress action2? Hmm.

j52=0.532. W2 row52 values: [-0.058,0.112,-0.249,-0.041,-0.236,0.264,-0.032,0.261,-0.078,0.135,0.001,0.070,0.115,-0.164,-0.050,-0.183,-0.096,0.078,-0.021,0.009,0.051,0.130,-0.147,0.060,0.356,-0.094,0.060,0.467,0.163,0.088,0.254,-0.080,-0.016,-0.056,-0.151,-0.299,-0.380,0.173,0.190,-0.092,-0.312,0.254,0.340,0.422,0.505,-0.213,0.305,0.128,0.002,-0.226,0.057,-0.054,0.011,-0.113,-0.005,0.267,0.148,0.082,-0.005,-0.100,0.215,0.024,0.017,0.224]
Large positive to k44 0.505 -> W3 row44 [0.114,-0.036,-0.098,0.036] small; k43 0.422 -> W3 row43 [0.231,0.103,-0.598,0.219] action2 negative; k27 0.467 -> W3 row27 [0.131,0.026,-0.413,0.287] action2 negative; k42 0.340 -> W3 row42 [-0.016,-0.220,0.011,0.217] small; k24 0.356 -> W3 row24 [0.273,0.059,-0.557,0.161] action2 negative. So high y may suppress action2.

Maybe policy does not fire main at start? But to land, need main engine to slow descent. Maybe network might fire main later.

Could be random policy? Need decide pass/fail. We need probability.

Maybe we can look for signs of trained policy. Weights have structure: W1 row4 angle has large weights, W1 row1 y has large to h13. W3 has many action2 positive/negative. It might be a trained policy but maybe not good.

Need predict success >= half. Random policy success very low. Need know if this policy can land. We can maybe simulate mentally some states.

Maybe we can compute action for a few critical states:
- Initial high y, zero angle: action?
- Descending with y maybe 0.5, vy negative: action?
- Landed legs contact: action?

If policy chooses main engine appropriately, maybe pass.

Let's attempt to compute action logits for initial state more efficiently by focusing on final logits. We can compute z2_k for all k but maybe only need h2_k and W3. Let's continue with systematic table but maybe use approximate.

I can compute z2_k using major contributions. We already did k=0. Need k=1..63. This is long but possible. Let's do maybe with spreadsheet mentally. But 64*64 too much. However we can limit to h1 major. We'll compute z2 for each k using major h1 list. Let's create a table of W2 rows for major h1 and then sum per k. Maybe easier: For each major j, multiply its h1 by entire W2 row, add to z2 vector. We can accumulate z2 vector. There are ~27 major j. We can do vector addition. Still heavy.

Maybe we can use the fact h2 = tanh(z2) saturates for |z2|>1.5. Many z2 may be moderate. Need.

Could maybe approximate final logits by linearizing tanh around z2? Not.

Alternative: Maybe we can answer based on general MLP behavior: It likely fails because small network trained? But weights not obviously random. Need evidence.

Let's inspect W3 biases: action 0 bias 0.101, action2 0.034, action1 -0.071, action3 -0.065. If hidden contributions average zero, action0 always. But hidden contributions may not.

Maybe we can compute action for initial state by just looking at h2 units with large z2. We can compute z2 for all k maybe.

Let's do a more approximate but sufficient: We'll compute z2_k for each k using only top h1 contributions. Then h2_k. Then logits. I'll proceed.

First, list major h1 and their W2 rows. I'll denote vector contributions. To avoid 64 columns, maybe compute z2 for each k sequentially as before. It took one k. 64 k is too much but maybe we can do for all k with a table. Let's try.

We can compute z2_k for k=0..63. I'll use the major h1 list. I'll create a table with columns k, z2. Need W2 row values at each k. I can read from W2 rows.

Maybe we can compute final logits directly by summing h2_k * W3. But h2_k requires z2.

Let's maybe compute z2 for all k using a smaller set of very large h1: j13 0.857, j52 0.532, j15 0.429, j48 0.368, j11 0.328, j31 0.311, j30 0.265, j61 0.248, j53 0.241, j58 0.240, j32 0.228, j36 0.227, j1 0.221, j27 0.221, j44 0.220, j47 0.219, j35 0.212, j4 -0.238, j22 -0.246, j63 -0.247, j34 -0.254, j19 -0.311, j49 -0.326, j6 -0.336, j21 -0.340, j20 -0.349, j39 -0.355, j42 -0.376. That's 28. We'll ignore smaller. This gives approximate z2.

We can compute z2_k = b2_k + sum over these 28. Let's do for each k. I need W2 row values for these j at each k. This is still 28*64. But maybe we can compute using vector addition.

I'll create an array z2[64] initialized b2. Then add contributions. Let's do that. We'll go through each major j, multiply its h1 by W2 row, add to z2. This is like 28 rows. I can do with a spreadsheet mentally? Hmm.

Maybe we can reduce further: only j13, j52, j15, j48, j11, j31, j30, j61, j53, j58, j32, j36, j1, j27, j44, j47, j35, j4, j22, j63, j34, j19, j49, j6, j21, j20, j39, j42. Yes.

Let's start with z2 = b2 vector:
b2 = [0.062, -0.003, 0.026, 0.038, -0.076, 0.038, -0.056, 0.040, 0.022, 0.017, -0.080, -0.056, 0.025, 0.005, 0.062, -0.063, -0.058, 0.025, 0.026, 0.077, 0.045, 0.058, 0.048, 0.040, 0.079, -0.007, -0.039, 0.043, 0.052, 0.051, 0.088, -0.065, 0.002, -0.053, -0.086, -0.057, -0.046, 0.021, 0.050, -0.020, -0.079, 0.004, -0.058, 0.067, 0.070, -0.059, -0.048, 0.044, 0.020, 0.087, -0.055, 0.061, 0.036, 0.081, 0.028, 0.003, 0.065, -0.062, -0.041, 0.027, 0.050, -0.061, -0.054, 0.028]

We'll add contributions. This is too much but let's try.

Maybe we can compute only final logits by accumulating directly: logit_a = b3_a + sum_k tanh(z2_k)*W3[k][a]. We can update logits after z2 known. Still need z2.

Given time, maybe we can approximate initial action by sampling a few h2 units with large z2. But need all.

Let's see if there is an easier way: The policy might be equivalent to a linear controller in certain regions. We can compute action for initial state by maybe using first-order: logits = b3 + W3^T h2. h2 = tanh(W2^T h1 + b2). If h1 small except j13, maybe h2 ~ tanh(b2 + 0.857*W2row13 + 0.532*W2row52 + ...). We can compute z2 for all k with these two largest. Let's do just j13 and j52 first, see z2. Then maybe add others.

Compute z2 from j13 (0.857) and j52 (0.532) plus b2.

W2 row13 values (col0..63):
0 -0.076
1 0.244
2 -0.125
3 0.145
4 -0.214
5 0.094
6 -0.440
7 0.316
8 -0.215
9 -0.003
10 -0.057
11 -0.280
12 0.146
13 0.152
14 0.244
15 -0.170
16 -0.363
17 0.144
18 -0.012
19 -0.078
20 0.233
21 0.326
22 -0.039
23 0.142
24 0.181
25 -0.059
26 0.149
27 0.017
28 -0.071
29 0.160
30 0.016
31 -0.122
32 0.070
33 -0.333
34 -0.307
35 -0.365
36 -0.012
37 -0.039
38 -0.255
39 -0.160
40 -0.013
41 -0.208
42 0.010
43 0.261
44 -0.252
45 -0.038
46 -0.120
47 0.407
48 0.042
49 0.486
50 -0.004
51 -0.049
52 -0.038
53 -0.001
54 -0.059
55 -0.092
56 0.376
57 0.150
58 -0.016
59 0.219
60 0.502
61 -0.426
62 0.061
63 0.178

Multiply by 0.857:
0 -0.065
1 0.209
2 -0.107
3 0.124
4 -0.183
5 0.081
6 -0.377
7 0.271
8 -0.184
9 -0.003
10 -0.049
11 -0.240
12 0.125
13 0.130
14 0.209
15 -0.146
16 -0.311
17 0.123
18 -0.010
19 -0.067
20 0.200
21 0.279
22 -0.033
23 0.122
24 0.155
25 -0.051
26 0.128
27 0.015
28 -0.061
29 0.137
30 0.014
31 -0.105
32 0.060
33 -0.285
34 -0.263
35 -0.313
36 -0.010
37 -0.033
38 -0.219
39 -0.137
40 -0.011
41 -0.178
42 0.009
43 0.224
44 -0.216
45 -0.033
46 -0.103
47 0.349
48 0.036
49 0.416
50 -0.003
51 -0.042
52 -0.033
53 -0.001
54 -0.051
55 -0.079
56 0.322
57 0.129
58 -0.014
59 0.188
60 0.430
61 -0.365
62 0.052
63 0.153

W2 row52 values:
0 -0.058
1 0.112
2 -0.249
3 -0.041
4 -0.236
5 0.264
6 -0.032
7 0.261
8 -0.078
9 0.135
10 0.001
11 0.070
12 0.115
13 -0.164
14 -0.050
15 -0.183
16 -0.096
17 0.078
18 -0.021
19 0.009
20 0.051
21 0.130
22 -0.147
23 0.060
24 0.356
25 -0.094
26 0.060
27 0.467
28 0.163
29 0.088
30 0.254
31 -0.080
32 -0.016
33 -0.056
34 -0.151
35 -0.299
36 -0.380
37 0.173
38 0.190
39 -0.092
40 -0.312
41 0.254
42 0.340
43 0.422
44 0.505
45 -0.213
46 0.305
47 0.128
48 0.002
49 -0.226
50 0.057
51 -0.054
52 0.011
53 -0.113
54 -0.005
55 0.267
56 0.148
57 0.082
58 -0.005
59 -0.100
60 0.215
61 0.024
62 0.017
63 0.224

Multiply by 0.532:
0 -0.031
1 0.060
2 -0.132
3 -0.022
4 -0.126
5 0.140
6 -0.017
7 0.139
8 -0.041
9 0.072
10 0.001
11 0.037
12 0.061
13 -0.087
14 -0.027
15 -0.097
16 -0.051
17 0.041
18 -0.011
19 0.005
20 0.027
21 0.069
22 -0.078
23 0.032
24 0.189
25 -0.050
26 0.032
27 0.248
28 0.087
29 0.047
30 0.135
31 -0.043
32 -0.009
33 -0.030
34 -0.080
35 -0.159
36 -0.202
37 0.092
38 0.101
39 -0.049
40 -0.166
41 0.135
42 0.181
43 0.224
44 0.269
45 -0.113
46 0.162
47 0.068
48 0.001
49 -0.120
50 0.030
51 -0.029
52 0.006
53 -0.060
54 -0.003
55 0.142
56 0.079
57 0.044
58 -0.003
59 -0.053
60 0.114
61 0.013
62 0.009
63 0.119

Add these two to b2. Let's compute z2_partial = b2 + contrib13 + contrib52.

Initialize b2:
0 0.062
1 -0.003
2 0.026
3 0.038
4 -0.076
5 0.038
6 -0.056
7 0.040
8 0.022
9 0.017
10 -0.080
11 -0.056
12 0.025
13 0.005
14 0.062
15 -0.063
16 -0.058
17 0.025
18 0.026
19 0.077
20 0.045
21 0.058
22 0.048
23 0.040
24 0.079
25 -0.007
26 -0.039
27 0.043
28 0.052
29 0.051
30 0.088
31 -0.065
32 0.002
33 -0.053
34 -0.086
35 -0.057
36 -0.046
37 0.021
38 0.050
39 -0.020
40 -0.079
41 0.004
42 -0.058
43 0.067
44 0.070
45 -0.059
46 -0.048
47 0.044
48 0.020
49 0.087
50 -0.055
51 0.061
52 0.036
53 0.081
54 0.028
55 0.003
56 0.065
57 -0.062
58 -0.041
59 0.027
60 0.050
61 -0.061
62 -0.054
63 0.028

Add contrib13:
0 0.062-0.065=-0.003
1 -0.003+0.209=0.206
2 0.026-0.107=-0.081
3 0.038+0.124=0.162
4 -0.076-0.183=-0.259
5 0.038+0.081=0.119
6 -0.056-0.377=-0.433
7 0.040+0.271=0.311
8 0.022-0.184=-0.162
9 0.017-0.003=0.014
10 -0.080-0.049=-0.129
11 -0.056-0.240=-0.296
12 0.025+0.125=0.150
13 0.005+0.130=0.135
14 0.062+0.209=0.271
15 -0.063-0.146=-0.209
16 -0.058-0.311=-0.369
17 0.025+0.123=0.148
18 0.026-0.010=0.016
19 0.077-0.067=0.010
20 0.045+0.200=0.245
21 0.058+0.279=0.337
22 0.048-0.033=0.015
23 0.040+0.122=0.162
24 0.079+0.155=0.234
25 -0.007-0.051=-0.058
26 -0.039+0.128=0.089
27 0.043+0.015=0.058
28 0.052-0.061=-0.009
29 0.051+0.137=0.188
30 0.088+0.014=0.102
31 -0.065-0.105=-0.170
32 0.002+0.060=0.062
33 -0.053-0.285=-0.338
34 -0.086-0.263=-0.349
35 -0.057-0.313=-0.370
36 -0.046-0.010=-0.056
37 0.021-0.033=-0.012
38 0.050-0.219=-0.169
39 -0.020-0.137=-0.157
40 -0.079-0.011=-0.090
41 0.004-0.178=-0.174
42 -0.058+0.009=-0.049
43 0.067+0.224=0.291
44 0.070-0.216=-0.146
45 -0.059-0.033=-0.092
46 -0.048-0.103=-0.151
47 0.044+0.349=0.393
48 0.020+0.036=0.056
49 0.087+0.416=0.503
50 -0.055-0.003=-0.058
51 0.061-0.042=0.019
52 0.036-0.033=0.003
53 0.081-0.001=0.080
54 0.028-0.051=-0.023
55 0.003-0.079=-0.076
56 0.065+0.322=0.387
57 -0.062+0.129=0.067
58 -0.041-0.014=-0.055
59 0.027+0.188=0.215
60 0.050+0.430=0.480
61 -0.061-0.365=-0.426
62 -0.054+0.052=-0.002
63 0.028+0.153=0.181

Add contrib52:
0 -0.003-0.031=-0.034
1 0.206+0.060=0.266
2 -0.081-0.132=-0.213
3 0.162-0.022=0.140
4 -0.259-0.126=-0.385
5 0.119+0.140=0.259
6 -0.433-0.017=-0.450
7 0.311+0.139=0.450
8 -0.162-0.041=-0.203
9 0.014+0.072=0.086
10 -0.129+0.001=-0.128
11 -0.296+0.037=-0.259
12 0.150+0.061=0.211
13 0.135-0.087=0.048
14 0.271-0.027=0.244
15 -0.209-0.097=-0.306
16 -0.369-0.051=-0.420
17 0.148+0.041=0.189
18 0.016-0.011=0.005
19 0.010+0.005=0.015
20 0.245+0.027=0.272
21 0.337+0.069=0.406
22 0.015-0.078=-0.063
23 0.162+0.032=0.194
24 0.234+0.189=0.423
25 -0.058-0.050=-0.108
26 0.089+0.032=0.121
27 0.058+0.248=0.306
28 -0.009+0.087=0.078
29 0.188+0.047=0.235
30 0.102+0.135=0.237
31 -0.170-0.043=-0.213
32 0.062-0.009=0.053
33 -0.338-0.030=-0.368
34 -0.349-0.080=-0.429
35 -0.370-0.159=-0.529
36 -0.056-0.202=-0.258
37 -0.012+0.092=0.080
38 -0.169+0.101=-0.068
39 -0.157-0.049=-0.206
40 -0.090-0.166=-0.256
41 -0.174+0.135=-0.039
42 -0.049+0.181=0.132
43 0.291+0.224=0.515
44 -0.146+0.269=0.123
45 -0.092-0.113=-0.205
46 -0.151+0.162=0.011
47 0.393+0.068=0.461
48 0.056+0.001=0.057
49 0.503-0.120=0.383
50 -0.058+0.030=-0.028
51 0.019-0.029=-0.010
52 0.003+0.006=0.009
53 0.080-0.060=0.020
54 -0.023-0.003=-0.026
55 -0.076+0.142=0.066
56 0.387+0.079=0.466
57 0.067+0.044=0.111
58 -0.055-0.003=-0.058
59 0.215-0.053=0.162
60 0.480+0.114=0.594
61 -0.426+0.013=-0.413
62 -0.002+0.009=0.007
63 0.181+0.119=0.300

This partial z2 from top two. Now add other major contributions. We can see some z2 already large: k6 -0.45, k7 0.45, k16 -0.42, k21 0.406, k24 0.423, k33 -0.368, k34 -0.429, k35 -0.529, k43 0.515, k47 0.461, k56 0.466, k60 0.594, k61 -0.413, etc. h2 for these will be tanh.

Need add remaining 26 contributions. This will change. But maybe we can approximate final logits using partial? Need.

Let's add j15=0.429. W2 row15 values:
0 -0.081
1 -0.035
2 0.023
3 -0.044
4 -0.450
5 0.229
6 -0.223
7 -0.019
8 -0.040
9 -0.271
10 -0.029
11 0.080
12 0.139
13 0.030
14 0.180
15 -0.244
16 -0.280
17 -0.111
18 0.053
19 0.186
20 0.269
21 0.172
22 0.238
23 0.106
24 0.068
25 0.157
26 0.045
27 0.024
28 0.769
29 0.466
30 0.173
31 -0.225
32 0.179
33 -0.508
34 -0.194
35 -0.115
36 -0.064
37 0.035
38 0.064
39 -0.203
40 -0.444
41 -0.136
42 -0.018
43 0.064
44 0.297
45 -0.298
46 -0.537
47 0.363
48 -0.090
49 0.072
50 0.039
51 0.270
52 -0.176
53 0.543
54 -0.178
55 0.060
56 0.399
57 -0.432
58 0.035
59 -0.076
60 0.112
61 -0.206
62 -0.183
63 0.186

Multiply 0.429:
0 -0.035
1 -0.015
2 0.010
3 -0.019
4 -0.193
5 0.098
6 -0.096
7 -0.008
8 -0.017
9 -0.116
10 -0.012
11 0.034
12 0.060
13 0.013
14 0.077
15 -0.105
16 -0.120
17 -0.048
18 0.023
19 0.080
20 0.115
21 0.074
22 0.102
23 0.045
24 0.029
25 0.067
26 0.019
27 0.010
28 0.330
29 0.200
30 0.074
31 -0.097
32 0.077
33 -0.218
34 -0.083
35 -0.049
36 -0.027
37 0.015
38 0.027
39 -0.087
40 -0.190
41 -0.058
42 -0.008
43 0.027
44 0.127
45 -0.128
46 -0.230
47 0.156
48 -0.039
49 0.031
50 0.017
51 0.116
52 -0.076
53 0.233
54 -0.076
55 0.026
56 0.171
57 -0.185
58 0.015
59 -0.033
60 0.048
61 -0.088
62 -0.079
63 0.080

Add to z2 partial:
0 -0.034-0.035=-0.069
1 0.266-0.015=0.251
2 -0.213+0.010=-0.203
3 0.140-0.019=0.121
4 -0.385-0.193=-0.578
5 0.259+0.098=0.357
6 -0.450-0.096=-0.546
7 0.450-0.008=0.442
8 -0.203-0.017=-0.220
9 0.086-0.116=-0.030
10 -0.128-0.012=-0.140
11 -0.259+0.034=-0.225
12 0.211+0.060=0.271
13 0.048+0.013=0.061
14 0.244+0.077=0.321
15 -0.306-0.105=-0.411
16 -0.420-0.120=-0.540
17 0.189-0.048=0.141
18 0.005+0.023=0.028
19 0.015+0.080=0.095
20 0.272+0.115=0.387
21 0.406+0.074=0.480
22 -0.063+0.102=0.039
23 0.194+0.045=0.239
24 0.423+0.029=0.452
25 -0.108+0.067=-0.041
26 0.121+0.019=0.140
27 0.306+0.010=0.316
28 0.078+0.330=0.408
29 0.235+0.200=0.435
30 0.237+0.074=0.311
31 -0.213-0.097=-0.310
32 0.053+0.077=0.130
33 -0.368-0.218=-0.586
34 -0.429-0.083=-0.512
35 -0.529-0.049=-0.578
36 -0.258-0.027=-0.285
37 0.080+0.015=0.095
38 -0.068+0.027=-0.041
39 -0.206-0.087=-0.293
40 -0.256-0.190=-0.446
41 -0.039-0.058=-0.097
42 0.132-0.008=0.124
43 0.515+0.027=0.542
44 0.123+0.127=0.250
45 -0.205-0.128=-0.333
46 0.011-0.230=-0.219
47 0.461+0.156=0.617
48 0.057-0.039=0.018
49 0.383+0.031=0.414
50 -0.028+0.017=-0.011
51 -0.010+0.116=0.106
52 0.009-0.076=-0.067
53 0.020+0.233=0.253
54 -0.026-0.076=-0.102
55 0.066+0.026=0.092
56 0.466+0.171=0.637
57 0.111-0.185=-0.074
58 -0.058+0.015=-0.043
59 0.162-0.033=0.129
60 0.594+0.048=0.642
61 -0.413-0.088=-0.501
62 0.007-0.079=-0.072
63 0.300+0.080=0.380

Add j48=0.368. W2 row48:
0 0.289
1 0.085
2 0.109
3 0.064
4 0.028
5 0.137
6 -0.328
7 0.120
8 0.324
9 -0.137
10 -0.306
11 -0.079
12 -0.165
13 0.369
14 0.053
15 -0.128
16 -0.015
17 -0.045
18 0.530
19 -0.045
20 -0.371
21 0.374
22 -0.027
23 0.074
24 0.146
25 0.317
26 -0.166
27 -0.069
28 0.061
29 0.230
30 0.227
31 0.275
32 -0.092
33 0.140
34 0.227
35 -0.384
36 -0.125
37 0.098
38 0.016
39 0.198
40 -0.099
41 0.245
42 -0.351
43 0.199
44 0.043
45 -0.343
46 -0.368
47 -0.036
48 0.338
49 -0.086
50 -0.087
51 0.043
52 0.260
53 0.295
54 -0.168
55 -0.209
56 0.119
57 -0.374
58 -0.087
59 -0.187
60 0.239
61 0.061
62 -0.118
63 0.315

Multiply 0.368:
0 0.106
1 0.031
2 0.040
3 0.024
4 0.010
5 0.050
6 -0.121
7 0.044
8 0.119
9 -0.050
10 -0.113
11 -0.029
12 -0.061
13 0.136
14 0.020
15 -0.047
16 -0.006
17 -0.017
18 0.195
19 -0.017
20 -0.137
21 0.138
22 -0.010
23 0.027
24 0.054
25 0.117
26 -0.061
27 -0.025
28 0.022
29 0.085
30 0.084
31 0.101
32 -0.034
33 0.052
34 0.084
35 -0.141
36 -0.046
37 0.036
38 0.006
39 0.073
40 -0.036
41 0.090
42 -0.129
43 0.073
44 0.016
45 -0.126
46 -0.135
47 -0.013
48 0.124
49 -0.032
50 -0.032
51 0.016
52 0.096
53 0.109
54 -0.062
55 -0.077
56 0.044
57 -0.138
58 -0.032
59 -0.069
60 0.088
61 0.022
62 -0.043
63 0.116

Add:
0 -0.069+0.106=0.037
1 0.251+0.031=0.282
2 -0.203+0.040=-0.163
3 0.121+0.024=0.145
4 -0.578+0.010=-0.568
5 0.357+0.050=0.407
6 -0.546-0.121=-0.667
7 0.442+0.044=0.486
8 -0.220+0.119=-0.101
9 -0.030-0.050=-0.080
10 -0.140-0.113=-0.253
11 -0.225-0.029=-0.254
12 0.271-0.061=0.210
13 0.061+0.136=0.197
14 0.321+0.020=0.341
15 -0.411-0.047=-0.458
16 -0.540-0.006=-0.546
17 0.141-0.017=0.124
18 0.028+0.195=0.223
19 0.095-0.017=0.078
20 0.387-0.137=0.250
21 0.480+0.138=0.618
22 0.039-0.010=0.029
23 0.239+0.027=0.266
24 0.452+0.054=0.506
25 -0.041+0.117=0.076
26 0.140-0.061=0.079
27 0.316-0.025=0.291
28 0.408+0.022=0.430
29 0.435+0.085=0.520
30 0.311+0.084=0.395
31 -0.310+0.101=-0.209
32 0.130-0.034=0.096
33 -0.586+0.052=-0.534
34 -0.512+0.084=-0.428
35 -0.578-0.141=-0.719
36 -0.285-0.046=-0.331
37 0.095+0.036=0.131
38 -0.041+0.006=-0.035
39 -0.293+0.073=-0.220
40 -0.446-0.036=-0.482
41 -0.097+0.090=-0.007
42 0.124-0.129=-0.005
43 0.542+0.073=0.615
44 0.250+0.016=0.266
45 -0.333-0.126=-0.459
46 -0.219-0.135=-0.354
47 0.617-0.013=0.604
48 0.018+0.124=0.142
49 0.414-0.032=0.382
50 -0.011-0.032=-0.043
51 0.106+0.016=0.122
52 -0.067+0.096=0.029
53 0.253+0.109=0.362
54 -0.102-0.062=-0.164
55 0.092-0.077=0.015
56 0.637+0.044=0.681
57 -0.074-0.138=-0.212
58 -0.043-0.032=-0.075
59 0.129-0.069=0.060
60 0.642+0.088=0.730
61 -0.501+0.022=-0.479
62 -0.072-0.043=-0.115
63 0.380+0.116=0.496

Add j11=0.328. W2 row11:
0 0.228
1 -0.335
2 0.055
3 0.152
4 -0.393
5 0.454
6 0.034
7 0.192
8 0.117
9 -0.105
10 -0.046
11 0.005
12 0.271
13 0.002
14 -0.100
15 -0.221
16 -0.277
17 0.130
18 0.411
19 0.135
20 0.277
21 0.362
22 0.059
23 0.124
24 -0.070
25 -0.073
26 0.131
27 0.425
28 0.109
29 0.226
30 0.196
31 -0.399
32 0.198
33 -0.341
34 -0.254
35 -0.091
36 0.271
37 0.183
38 -0.171
39 -0.023
40 -0.122
41 -0.601
42 -0.067
43 0.393
44 0.246
45 -0.216
46 -0.115
47 0.003
48 0.335
49 0.138
50 -0.555
51 0.457
52 0.038
53 0.179
54 0.078
55 0.011
56 -0.006
57 0.048
58 -0.482
59 -0.084
60 0.328
61 -0.235
62 0.014
63 0.296

Multiply 0.328:
0 0.075
1 -0.110
2 0.018
3 0.050
4 -0.129
5 0.149
6 0.011
7 0.063
8 0.038
9 -0.034
10 -0.015
11 0.002
12 0.089
13 0.001
14 -0.033
15 -0.072
16 -0.091
17 0.043
18 0.135
19 0.044
20 0.091
21 0.119
22 0.019
23 0.041
24 -0.023
25 -0.024
26 0.043
27 0.139
28 0.036
29 0.074
30 0.064
31 -0.131
32 0.065
33 -0.112
34 -0.083
35 -0.030
36 0.089
37 0.060
38 -0.056
39 -0.008
40 -0.040
41 -0.197
42 -0.022
43 0.129
44 0.081
45 -0.071
46 -0.038
47 0.001
48 0.110
49 0.045
50 -0.182
51 0.150
52 0.012
53 0.059
54 0.026
55 0.004
56 -0.002
57 0.016
58 -0.158
59 -0.028
60 0.108
61 -0.077
62 0.005
63 0.097

Add:
0 0.037+0.075=0.112
1 0.282-0.110=0.172
2 -0.163+0.018=-0.145
3 0.145+0.050=0.195
4 -0.568-0.129=-0.697
5 0.407+0.149=0.556
6 -0.667+0.011=-0.656
7 0.486+0.063=0.549
8 -0.101+0.038=-0.063
9 -0.080-0.034=-0.114
10 -0.253-0.015=-0.268
11 -0.254+0.002=-0.252
12 0.210+0.089=0.299
13 0.197+0.001=0.198
14 0.341-0.033=0.308
15 -0.458-0.072=-0.530
16 -0.546-0.091=-0.637
17 0.124+0.043=0.167
18 0.223+0.135=0.358
19 0.078+0.044=0.122
20 0.250+0.091=0.341
21 0.618+0.119=0.737
22 0.029+0.019=0.048
23 0.266+0.041=0.307
24 0.506-0.023=0.483
25 0.076-0.024=0.052
26 0.079+0.043=0.122
27 0.291+0.139=0.430
28 0.430+0.036=0.466
29 0.520+0.074=0.594
30 0.395+0.064=0.459
31 -0.209-0.131=-0.340
32 0.096+0.065=0.161
33 -0.534-0.112=-0.646
34 -0.428-0.083=-0.511
35 -0.719-0.030=-0.749
36 -0.331+0.089=-0.242
37 0.131+0.060=0.191
38 -0.035-0.056=-0.091
39 -0.220-0.008=-0.228
40 -0.482-0.040=-0.522
41 -0.007-0.197=-0.204
42 -0.005-0.022=-0.027
43 0.615+0.129=0.744
44 0.266+0.081=0.347
45 -0.459-0.071=-0.530
46 -0.354-0.038=-0.392
47 0.604+0.001=0.605
48 0.142+0.110=0.252
49 0.382+0.045=0.427
50 -0.043-0.182=-0.225
51 0.122+0.150=0.272
52 0.029+0.012=0.041
53 0.362+0.059=0.421
54 -0.164+0.026=-0.138
55 0.015+0.004=0.019
56 0.681-0.002=0.679
57 -0.212+0.016=-0.196
58 -0.075-0.158=-0.233
59 0.060-0.028=0.032
60 0.730+0.108=0.838
61 -0.479-0.077=-0.556
62 -0.115+0.005=-0.110
63 0.496+0.097=0.593

Add j31=0.311. W2 row31:
0 -0.155
1 0.263
2 0.143
3 0.007
4 -0.170
5 0.218
6 -0.278
7 -0.247
8 0.035
9 0.303
10 -0.102
11 -0.204
12 0.006
13 0.010
14 0.229
15 -0.007
16 -0.258
17 -0.091
18 0.053
19 0.453
20 0.607
21 0.382
22 0.212
23 -0.520
24 0.387
25 -0.101
26 -0.003
27 0.102
28 0.314
29 0.115
30 0.041
31 -0.133
32 0.534
33 -0.404
34 -0.024
35 -0.381
36 0.008
37 0.036
38 -0.096
39 -0.149
40 -0.040
41 -0.248
42 0.170
43 0.401
44 0.332
45 -0.311
46 0.093
47 -0.076
48 0.338
49 0.035
50 0.198
51 0.173
52 0.032
53 0.041
54 0.419
55 0.033
56 -0.013
57 0.054
58 -0.239
59 0.264
60 0.240
61 -0.348
62 -0.071
63 -0.391

Multiply 0.311:
0 -0.048
1 0.082
2 0.044
3 0.002
4 -0.053
5 0.068
6 -0.086
7 -0.077
8 0.011
9 0.094
10 -0.032
11 -0.063
12 0.002
13 0.003
14 0.071
15 -0.002
16 -0.080
17 -0.028
18 0.016
19 0.141
20 0.189
21 0.119
22 0.066
23 -0.162
24 0.120
25 -0.031
26 -0.001
27 0.032
28 0.098
29 0.036
30 0.013
31 -0.041
32 0.166
33 -0.126
34 -0.007
35 -0.118
36 0.002
37 0.011
38 -0.030
39 -0.046
40 -0.012
41 -0.077
42 0.053
43 0.125
44 0.103
45 -0.097
46 0.029
47 -0.024
48 0.105
49 0.011
50 0.062
51 0.054
52 0.010
53 0.013
54 0.130
55 0.010
56 -0.004
57 0.017
58 -0.074
59 0.082
60 0.075
61 -0.108
62 -0.022
63 -0.122

Add:
0 0.112-0.048=0.064
1 0.172+0.082=0.254
2 -0.145+0.044=-0.101
3 0.195+0.002=0.197
4 -0.697-0.053=-0.750
5 0.556+0.068=0.624
6 -0.656-0.086=-0.742
7 0.549-0.077=0.472
8 -0.063+0.011=-0.052
9 -0.114+0.094=-0.020
10 -0.268-0.032=-0.300
11 -0.252-0.063=-0.315
12 0.299+0.002=0.301
13 0.198+0.003=0.201
14 0.308+0.071=0.379
15 -0.530-0.002=-0.532
16 -0.637-0.080=-0.717
17 0.167-0.028=0.139
18 0.358+0.016=0.374
19 0.122+0.141=0.263
20 0.341+0.189=0.530
21 0.737+0.119=0.856
22 0.048+0.066=0.114
23 0.307-0.162=0.145
24 0.483+0.120=0.603
25 0.052-0.031=0.021
26 0.122-0.001=0.121
27 0.430+0.032=0.462
28 0.466+0.098=0.564
29 0.594+0.036=0.630
30 0.459+0.013=0.472
31 -0.340-0.041=-0.381
32 0.161+0.166=0.327
33 -0.646-0.126=-0.772
34 -0.511-0.007=-0.518
35 -0.749-0.118=-0.867
36 -0.242+0.002=-0.240
37 0.191+0.011=0.202
38 -0.091-0.030=-0.121
39 -0.228-0.046=-0.274
40 -0.522-0.012=-0.534
41 -0.204-0.077=-0.281
42 -0.027+0.053=0.026
43 0.744+0.125=0.869
44 0.347+0.103=0.450
45 -0.530-0.097=-0.627
46 -0.392+0.029=-0.363
47 0.605-0.024=0.581
48 0.252+0.105=0.357
49 0.427+0.011=0.438
50 -0.225+0.062=-0.163
51 0.272+0.054=0.326
52 0.041+0.010=0.051
53 0.421+0.013=0.434
54 -0.138+0.130=-0.008
55 0.019+0.010=0.029
56 0.679-0.004=0.675
57 -0.196+0.017=-0.179
58 -0.233-0.074=-0.307
59 0.032+0.082=0.114
60 0.838+0.075=0.913
61 -0.556-0.108=-0.664
62 -0.110-0.022=-0.132
63 0.593-0.122=0.471

Add j30=0.265. W2 row30:
0 0.272
1 -0.186
2 -0.130
3 0.242
4 -0.090
5 -0.190
6 0.048
7 -0.096
8 0.219
9 -0.325
10 0.085
11 0.030
12 -0.398
13 0.219
14 0.128
15 0.169
16 -0.090
17 -0.201
18 0.265
19 0.028
20 -0.490
21 -0.256
22 -0.067
23 0.174
24 0.071
25 0.095
26 -0.197
27 0.023
28 -0.009
29 -0.171
30 -0.084
31 0.107
32 -0.056
33 -0.347
34 0.003
35 0.141
36 -0.082
37 -0.078
38 0.010
39 0.084
40 -0.083
41 0.025
42 0.141
43 -0.108
44 0.134
45 0.067
46 -0.132
47 0.095
48 -0.340
49 -0.078
50 -0.121
51 -0.331
52 0.554
53 0.039
54 0.128
55 -0.384
56 0.081
57 0.056
58 -0.311
59 0.072
60 -0.043
61 0.087
62 -0.500
63 0.189

Multiply 0.265:
0 0.072
1 -0.049
2 -0.034
3 0.064
4 -0.024
5 -0.050
6 0.013
7 -0.025
8 0.058
9 -0.086
10 0.023
11 0.008
12 -0.105
13 0.058
14 0.034
15 0.045
16 -0.024
17 -0.053
18 0.070
19 0.007
20 -0.130
21 -0.068
22 -0.018
23 0.046
24 0.019
25 0.025
26 -0.052
27 0.006
28 -0.002
29 -0.045
30 -0.022
31 0.028
32 -0.015
33 -0.092
34 0.001
35 0.037
36 -0.022
37 -0.021
38 0.003
39 0.022
40 -0.022
41 0.007
42 0.037
43 -0.029
44 0.036
45 0.018
46 -0.035
47 0.025
48 -0.090
49 -0.021
50 -0.032
51 -0.088
52 0.147
53 0.010
54 0.034
55 -0.102
56 0.021
57 0.015
58 -0.082
59 0.019
60 -0.011
61 0.023
62 -0.133
63 0.050

Add:
0 0.064+0.072=0.136
1 0.254-0.049=0.205
2 -0.101-0.034=-0.135
3 0.197+0.064=0.261
4 -0.750-0.024=-0.774
5 0.624-0.050=0.574
6 -0.742+0.013=-0.729
7 0.472-0.025=0.447
8 -0.052+0.058=0.006
9 -0.020-0.086=-0.106
10 -0.300+0.023=-0.277
11 -0.315+0.008=-0.307
12 0.301-0.105=0.196
13 0.201+0.058=0.259
14 0.379+0.034=0.413
15 -0.532+0.045=-0.487
16 -0.717-0.024=-0.741
17 0.139-0.053=0.086
18 0.374+0.070=0.444
19 0.263+0.007=0.270
20 0.530-0.130=0.400
21 0.856-0.068=0.788
22 0.114-0.018=0.096
23 0.145+0.046=0.191
24 0.603+0.019=0.622
25 0.021+0.025=0.046
26 0.121-0.052=0.069
27 0.462+0.006=0.468
28 0.564-0.002=0.562
29 0.630-0.045=0.585
30 0.472-0.022=0.450
31 -0.381+0.028=-0.353
32 0.327-0.015=0.312
33 -0.772-0.092=-0.864
34 -0.518+0.001=-0.517
35 -0.867+0.037=-0.830
36 -0.240-0.022=-0.262
37 0.202-0.021=0.181
38 -0.121+0.003=-0.118
39 -0.274+0.022=-0.252
40 -0.534-0.022=-0.556
41 -0.281+0.007=-0.274
42 0.026+0.037=0.063
43 0.869-0.029=0.840
44 0.450+0.036=0.486
45 -0.627+0.018=-0.609
46 -0.363-0.035=-0.398
47 0.581+0.025=0.606
48 0.357-0.090=0.267
49 0.438-0.021=0.417
50 -0.163-0.032=-0.195
51 0.326-0.088=0.238
52 0.051+0.147=0.198
53 0.434+0.010=0.444
54 -0.008+0.034=0.026
55 0.029-0.102=-0.073
56 0.675+0.021=0.696
57 -0.179+0.015=-0.164
58 -0.307-0.082=-0.389
59 0.114+0.019=0.133
60 0.913-0.011=0.902
61 -0.664+0.023=-0.641
62 -0.132-0.133=-0.265
63 0.471+0.050=0.521

Add j61=0.248. W2 row61:
0 0.260
1 -0.101
2 -0.131
3 -0.346
4 0.197
5 0.370
6 -0.657
7 -0.270
8 -0.092
9 0.416
10 -0.046
11 -0.264
12 0.362
13 0.023
14 0.113
15 0.012
16 -0.279
17 -0.150
18 -0.320
19 -0.170
20 0.419
21 0.211
22 -0.369
23 -0.298
24 0.109
25 -0.473
26 0.243
27 0.198
28 0.239
29 -0.089
30 -0.068
31 -0.280
32 0.288
33 0.238
34 -0.241
35 -0.179
36 0.420
37 -0.069
38 0.114
39 -0.427
40 0.029
41 -0.208
42 0.108
43 0.177
44 0.307
45 0.288
46 -0.058
47 -0.404
48 -0.017
49 0.041
50 0.135
51 0.026
52 -0.445
53 0.138
54 -0.045
55 0.290
56 0.015
57 0.301
58 -0.020
59 0.378
60 -0.238
61 -0.196
62 0.005
63 -0.060

Multiply 0.248:
0 0.064
1 -0.025
2 -0.032
3 -0.086
4 0.049
5 0.092
6 -0.163
7 -0.067
8 -0.023
9 0.103
10 -0.011
11 -0.065
12 0.090
13 0.006
14 0.028
15 0.003
16 -0.069
17 -0.037
18 -0.079
19 -0.042
20 0.104
21 0.052
22 -0.092
23 -0.074
24 0.027
25 -0.117
26 0.060
27 0.049
28 0.059
29 -0.022
30 -0.017
31 -0.069
32 0.071
33 0.059
34 -0.060
35 -0.044
36 0.104
37 -0.017
38 0.028
39 -0.106
40 0.007
41 -0.052
42 0.027
43 0.044
44 0.076
45 0.071
46 -0.014
47 -0.100
48 -0.004
49 0.010
50 0.033
51 0.006
52 -0.110
53 0.034
54 -0.011
55 0.072
56 0.004
57 0.075
58 -0.005
59 0.094
60 -0.059
61 -0.049
62 0.001
63 -0.015

Add:
0 0.136+0.064=0.200
1 0.205-0.025=0.180
2 -0.135-0.032=-0.167
3 0.261-0.086=0.175
4 -0.774+0.049=-0.725
5 0.574+0.092=0.666
6 -0.729-0.163=-0.892
7 0.447-0.067=0.380
8 0.006-0.023=-0.017
9 -0.106+0.103=-0.003
10 -0.277-0.011=-0.288
11 -0.307-0.065=-0.372
12 0.196+0.090=0.286
13 0.259+0.006=0.265
14 0.413+0.028=0.441
15 -0.487+0.003=-0.484
16 -0.741-0.069=-0.810
17 0.086-0.037=0.049
18 0.444-0.079=0.365
19 0.270-0.042=0.228
20 0.400+0.104=0.504
21 0.788+0.052=0.840
22 0.096-0.092=0.004
23 0.191-0.074=0.117
24 0.622+0.027=0.649
25 0.046-0.117=-0.071
26 0.069+0.060=0.129
27 0.468+0.049=0.517
28 0.562+0.059=0.621
29 0.585-0.022=0.563
30 0.450-0.017=0.433
31 -0.353-0.069=-0.422
32 0.312+0.071=0.383
33 -0.864+0.059=-0.805
34 -0.517-0.060=-0.577
35 -0.830-0.044=-0.874
36 -0.262+0.104=-0.158
37 0.181-0.017=0.164
38 -0.118+0.028=-0.090
39 -0.252-0.106=-0.358
40 -0.556+0.007=-0.549
41 -0.274-0.052=-0.326
42 0.063+0.027=0.090
43 0.840+0.044=0.884
44 0.486+0.076=0.562
45 -0.609+0.071=-0.538
46 -0.398-0.014=-0.412
47 0.606-0.100=0.506
48 0.267-0.004=0.263
49 0.417+0.010=0.427
50 -0.195+0.033=-0.162
51 0.238+0.006=0.244
52 0.198-0.110=0.088
53 0.444+0.034=0.478
54 0.026-0.011=0.015
55 -0.073+0.072=-0.001
56 0.696+0.004=0.700
57 -0.164+0.075=-0.089
58 -0.389-0.005=-0.394
59 0.133+0.094=0.227
60 0.902-0.059=0.843
61 -0.641-0.049=-0.690
62 -0.265+0.001=-0.264
63 0.521-0.015=0.506

Add j53=0.241. W2 row53:
0 0.137
1 -0.581
2 0.246
3 0.251
4 -0.136
5 -0.027
6 0.160
7 0.066
8 0.009
9 -0.248
10 -0.266
11 0.029
12 -0.277
13 0.154
14 -0.013
15 -0.016
16 0.224
17 0.259
18 0.283
19 0.174
20 -0.094
21 -0.052
22 0.130
23 0.172
24 -0.346
25 0.437
26 -0.041
27 0.165
28 0.171
29 -0.060
30 -0.198
31 0.346
32 0.013
33 -0.022
34 0.062
35 -0.282
36 -0.416
37 -0.048
38 0.114
39 -0.164
40 0.044
41 0.324
42 -0.108
43 -0.174
44 -0.063
45 -0.142
46 -0.173
47 0.016
48 -0.403
49 0.199
50 -0.371
51 -0.046
52 0.303
53 -0.091
54 -0.215
55 -0.114
56 -0.407
57 -0.150
58 0.354
59 0.040
60 0.399
61 0.174
62 -0.098
63 -0.032

Multiply 0.241:
0 0.033
1 -0.140
2 0.059
3 0.060
4 -0.033
5 -0.007
6 0.039
7 0.016
8 0.002
9 -0.060
10 -0.064
11 0.007
12 -0.067
13 0.037
14 -0.003
15 -0.004
16 0.054
17 0.062
18 0.068
19 0.042
20 -0.023
21 -0.013
22 0.031
23 0.041
24 -0.083
25 0.105
26 -0.010
27 0.040
28 0.041
29 -0.014
30 -0.048
31 0.083
32 0.003
33 -0.005
34 0.015
35 -0.068
36 -0.100
37 -0.012
38 0.027
39 -0.040
40 0.011
41 0.078
42 -0.026
43 -0.042
44 -0.015
45 -0.034
46 -0.042
47 0.004
48 -0.097
49 0.048
50 -0.089
51 -0.011
52 0.073
53 -0.022
54 -0.052
55 -0.027
56 -0.098
57 -0.036
58 0.085
59 0.010
60 0.096
61 0.042
62 -0.024
63 -0.008

Add:
0 0.200+0.033=0.233
1 0.180-0.140=0.040
2 -0.167+0.059=-0.108
3 0.175+0.060=0.235
4 -0.725-0.033=-0.758
5 0.666-0.007=0.659
6 -0.892+0.039=-0.853
7 0.380+0.016=0.396
8 -0.017+0.002=-0.015
9 -0.003-0.060=-0.063
10 -0.288-0.064=-0.352
11 -0.372+0.007=-0.365
12 0.286-0.067=0.219
13 0.265+0.037=0.302
14 0.441-0.003=0.438
15 -0.484-0.004=-0.488
16 -0.810+0.054=-0.756
17 0.049+0.062=0.111
18 0.365+0.068=0.433
19 0.228+0.042=0.270
20 0.504-0.023=0.481
21 0.840-0.013=0.827
22 0.004+0.031=0.035
23 0.117+0.041=0.158
24 0.649-0.083=0.566
25 -0.071+0.105=0.034
26 0.129-0.010=0.119
27 0.517+0.040=0.557
28 0.621+0.041=0.662
29 0.563-0.014=0.549
30 0.433-0.048=0.385
31 -0.422+0.083=-0.339
32 0.383+0.003=0.386
33 -0.805-0.005=-0.810
34 -0.577+0.015=-0.562
35 -0.874-0.068=-0.942
36 -0.158-0.100=-0.258
37 0.164-0.012=0.152
38 -0.090+0.027=-0.063
39 -0.358-0.040=-0.398
40 -0.549+0.011=-0.538
41 -0.326+0.078=-0.248
42 0.090-0.026=0.064
43 0.884-0.042=0.842
44 0.562-0.015=0.547
45 -0.538-0.034=-0.572
46 -0.412-0.042=-0.454
47 0.506+0.004=0.510
48 0.263-0.097=0.166
49 0.427+0.048=0.475
50 -0.162-0.089=-0.251
51 0.244-0.011=0.233
52 0.088+0.073=0.161
53 0.478-0.022=0.456
54 0.015-0.052=-0.037
55 -0.001-0.027=-0.028
56 0.700-0.098=0.602
57 -0.089-0.036=-0.125
58 -0.394+0.085=-0.309
59 0.227+0.010=0.237
60 0.843+0.096=0.939
61 -0.690+0.042=-0.648
62 -0.264-0.024=-0.288
63 0.506-0.008=0.498

Add j58=0.240. W2 row58:
0 0.348
1 -0.110
2 0.064
3 0.304
4 -0.260
5 -0.079
6 0.156
7 0.134
8 0.261
9 0.078
10 -0.154
11 0.018
12 0.119
13 -0.070
14 0.296
15 0.162
16 -0.083
17 0.219
18 0.279
19 0.328
20 -0.123
21 0.122
22 0.532
23 0.413
24 0.071
25 0.010
26 -0.124
27 0.032
28 0.240
29 0.285
30 0.174
31 -0.006
32 0.221
33 -0.048
34 0.002
35 -0.271
36 0.011
37 0.062
38 -0.246
39 -0.225
40 -0.029
41 0.354
42 0.229
43 0.192
44 -0.063
45 -0.119
46 0.114
47 -0.010
48 0.006
49 0.044
50 -0.273
51 0.050
52 0.229
53 0.296
54 -0.683
55 -0.072
56 0.342
57 -0.140
58 -0.256
59 0.033
60 0.062
61 -0.450
62 -0.122
63 0.110

Multiply 0.240:
0 0.084
1 -0.026
2 0.015
3 0.073
4 -0.062
5 -0.019
6 0.037
7 0.032
8 0.063
9 0.019
10 -0.037
11 0.004
12 0.029
13 -0.017
14 0.071
15 0.039
16 -0.020
17 0.053
18 0.067
19 0.079
20 -0.030
21 0.029
22 0.128
23 0.099
24 0.017
25 0.002
26 -0.030
27 0.008
28 0.058
29 0.068
30 0.042
31 -0.001
32 0.053
33 -0.012
34 0.000
35 -0.065
36 0.003
37 0.015
38 -0.059
39 -0.054
40 -0.007
41 0.085
42 0.055
43 0.046
44 -0.015
45 -0.029
46 0.027
47 -0.002
48 0.001
49 0.011
50 -0.066
51 0.012
52 0.055
53 0.071
54 -0.164
55 -0.017
56 0.082
57 -0.034
58 -0.061
59 0.008
60 0.015
61 -0.108
62 -0.029
63 0.026

Add:
0 0.233+0.084=0.317
1 0.040-0.026=0.014
2 -0.108+0.015=-0.093
3 0.235+0.073=0.308
4 -0.758-0.062=-0.820
5 0.659-0.019=0.640
6 -0.853+0.037=-0.816
7 0.396+0.032=0.428
8 -0.015+0.063=0.048
9 -0.063+0.019=-0.044
10 -0.352-0.037=-0.389
11 -0.365+0.004=-0.361
12 0.219+0.029=0.248
13 0.302-0.017=0.285
14 0.438+0.071=0.509
15 -0.488+0.039=-0.449
16 -0.756-0.020=-0.776
17 0.111+0.053=0.164
18 0.433+0.067=0.500
19 0.270+0.079=0.349
20 0.481-0.030=0.451
21 0.827+0.029=0.856
22 0.035+0.128=0.163
23 0.158+0.099=0.257
24 0.566+0.017=0.583
25 0.034+0.002=0.036
26 0.119-0.030=0.089
27 0.557+0.008=0.565
28 0.662+0.058=0.720
29 0.549+0.068=0.617
30 0.385+0.042=0.427
31 -0.339-0.001=-0.340
32 0.386+0.053=0.439
33 -0.810-0.012=-0.822
34 -0.562+0.000=-0.562
35 -0.942-0.065=-1.007
36 -0.258+0.003=-0.255
37 0.152+0.015=0.167
38 -0.063-0.059=-0.122
39 -0.398-0.054=-0.452
40 -0.538-0.007=-0.545
41 -0.248+0.085=-0.163
42 0.064+0.055=0.119
43 0.842+0.046=0.888
44 0.547-0.015=0.532
45 -0.572-0.029=-0.601
46 -0.454+0.027=-0.427
47 0.510-0.002=0.508
48 0.166+0.001=0.167
49 0.475+0.011=0.486
50 -0.251-0.066=-0.317
51 0.233+0.012=0.245
52 0.161+0.055=0.216
53 0.456+0.071=0.527
54 -0.037-0.164=-0.201
55 -0.028-0.017=-0.045
56 0.602+0.082=0.684
57 -0.125-0.034=-0.159
58 -0.309-0.061=-0.370
59 0.237+0.008=0.245
60 0.939+0.015=0.954
61 -0.648-0.108=-0.756
62 -0.288-0.029=-0.317
63 0.498+0.026=0.524

Add j32=0.228. W2 row32:
0 0.450
1 -0.047
2 0.271
3 0.298
4 -0.298
5 0.101
6 -0.027
7 0.261
8 0.311
9 0.056
10 -0.024
11 -0.138
12 -0.458
13 -0.015
14 -0.078
15 0.173
16 -0.047
17 0.211
18 0.139
19 0.162
20 -0.179
21 -0.175
22 0.381
23 0.145
24 0.007
25 0.170
26 -0.153
27 -0.005
28 -0.061
29 0.128
30 0.172
31 -0.166
32 -0.018
33 -0.239
34 0.007
35 -0.198
36 -0.467
37 0.005
38 0.354
39 0.177
40 -0.537
41 0.245
42 -0.606
43 0.458
44 -0.257
45 0.104
46 -0.081
47 0.305
48 -0.429
49 0.036
50 -0.228
51 0.082
52 0.345
53 0.168
54 -0.012
55 -0.260
56 0.063
57 -0.657
58 -0.148
59 0.120
60 -0.016
61 -0.117
62 0.127
63 0.243

Multiply 0.228:
0 0.103
1 -0.011
2 0.062
3 0.068
4 -0.068
5 0.023
6 -0.006
7 0.060
8 0.071
9 0.013
10 -0.005
11 -0.031
12 -0.104
13 -0.003
14 -0.018
15 0.039
16 -0.011
17 0.048
18 0.032
19 0.037
20 -0.041
21 -0.040
22 0.087
23 0.033
24 0.002
25 0.039
26 -0.035
27 -0.001
28 -0.014
29 0.029
30 0.039
31 -0.038
32 -0.004
33 -0.054
34 0.002
35 -0.045
36 -0.106
37 0.001
38 0.081
39 0.040
40 -0.122
41 0.056
42 -0.138
43 0.104
44 -0.059
45 0.024
46 -0.018
47 0.070
48 -0.098
49 0.008
50 -0.052
51 0.019
52 0.079
53 0.038
54 -0.003
55 -0.059
56 0.014
57 -0.150
58 -0.034
59 0.027
60 -0.004
61 -0.027
62 0.029
63 0.055

Add:
0 0.317+0.103=0.420
1 0.014-0.011=0.003
2 -0.093+0.062=-0.031
3 0.308+0.068=0.376
4 -0.820-0.068=-0.888
5 0.640+0.023=0.663
6 -0.816-0.006=-0.822
7 0.428+0.060=0.488
8 0.048+0.071=0.119
9 -0.044+0.013=-0.031
10 -0.389-0.005=-0.394
11 -0.361-0.031=-0.392
12 0.248-0.104=0.144
13 0.285-0.003=0.282
14 0.509-0.018=0.491
15 -0.449+0.039=-0.410
16 -0.776-0.011=-0.787
17 0.164+0.048=0.212
18 0.500+0.032=0.532
19 0.349+0.037=0.386
20 0.451-0.041=0.410
21 0.856-0.040=0.816
22 0.163+0.087=0.250
23 0.257+0.033=0.290
24 0.583+0.002=0.585
25 0.036+0.039=0.075
26 0.089-0.035=0.054
27 0.565-0.001=0.564
28 0.720-0.014=0.706
29 0.617+0.029=0.646
30 0.427+0.039=0.466
31 -0.340-0.038=-0.378
32 0.439-0.004=0.435
33 -0.822-0.054=-0.876
34 -0.562+0.002=-0.560
35 -1.007-0.045=-1.052
36 -0.255-0.106=-0.361
37 0.167+0.001=0.168
38 -0.122+0.081=-0.041
39 -0.452+0.040=-0.412
40 -0.545-0.122=-0.667
41 -0.163+0.056=-0.107
42 0.119-0.138=-0.019
43 0.888+0.104=0.992
44 0.532-0.059=0.473
45 -0.601+0.024=-0.577
46 -0.427-0.018=-0.445
47 0.508+0.070=0.578
48 0.167-0.098=0.069
49 0.486+0.008=0.494
50 -0.317-0.052=-0.369
51 0.245+0.019=0.264
52 0.216+0.079=0.295
53 0.527+0.038=0.565
54 -0.201-0.003=-0.204
55 -0.045-0.059=-0.104
56 0.684+0.014=0.698
57 -0.159-0.150=-0.309
58 -0.370-0.034=-0.404
59 0.245+0.027=0.272
60 0.954-0.004=0.950
61 -0.756-0.027=-0.783
62 -0.317+0.029=-0.288
63 0.524+0.055=0.579

Add j36=0.227. W2 row36:
0 -0.253
1 0.121
2 0.082
3 0.023
4 0.372
5 -0.049
6 0.038
7 0.038
8 -0.039
9 -0.290
10 0.098
11 0.205
12 -0.127
13 0.090
14 0.193
15 0.217
16 0.318
17 0.226
18 0.008
19 -0.098
20 -0.020
21 0.128
22 0.367
23 0.432
24 0.076
25 -0.094
26 -0.067
27 0.171
28 -0.086
29 -0.136
30 -0.162
31 -0.324
32 0.040
33 0.063
34 0.203
35 0.270
36 0.169
37 0.228
38 0.005
39 -0.056
40 -0.176
41 0.154
42 0.039
43 0.345
44 -0.195
45 -0.109
46 -0.255
47 -0.178
48 -0.013
49 -0.006
50 0.192
51 -0.047
52 -0.043
53 0.049
54 -0.016
55 -0.036
56 -0.220
57 -0.025
58 0.042
59 0.181
60 0.002
61 0.334
62 -0.021
63 0.021

Multiply 0.227:
0 -0.057
1 0.027
2 0.019
3 0.005
4 0.084
5 -0.011
6 0.009
7 0.009
8 -0.009
9 -0.066
10 0.022
11 0.047
12 -0.029
13 0.020
14 0.044
15 0.049
16 0.072
17 0.051
18 0.002
19 -0.022
20 -0.005
21 0.029
22 0.083
23 0.098
24 0.017
25 -0.021
26 -0.015
27 0.039
28 -0.020
29 -0.031
30 -0.037
31 -0.074
32 0.009
33 0.014
34 0.046
35 0.061
36 0.038
37 0.052
38 0.001
39 -0.013
40 -0.040
41 0.035
42 0.009
43 0.078
44 -0.044
45 -0.025
46 -0.058
47 -0.040
48 -0.003
49 -0.001
50 0.044
51 -0.011
52 -0.010
53 0.011
54 -0.004
55 -0.008
56 -0.050
57 -0.006
58 0.010
59 0.041
60 0.000
61 0.076
62 -0.005
63 0.005

Add:
0 0.420-0.057=0.363
1 0.003+0.027=0.030
2 -0.031+0.019=-0.012
3 0.376+0.005=0.381
4 -0.888+0.084=-0.804
5 0.663-0.011=0.652
6 -0.822+0.009=-0.813
7 0.488+0.009=0.497
8 0.119-0.009=0.110
9 -0.031-0.066=-0.097
10 -0.394+0.022=-0.372
11 -0.392+0.047=-0.345
12 0.144-0.029=0.115
13 0.282+0.020=0.302
14 0.491+0.044=0.535
15 -0.410+0.049=-0.361
16 -0.787+0.072=-0.715
17 0.212+0.051=0.263
18 0.532+0.002=0.534
19 0.386-0.022=0.364
20 0.410-0.005=0.405
21 0.816+0.029=0.845
22 0.250+0.083=0.333
23 0.290+0.098=0.388
24 0.585+0.017=0.602
25 0.075-0.021=0.054
26 0.054-0.015=0.039
27 0.564+0.039=0.603
28 0.706-0.020=0.686
29 0.646-0.031=0.615
30 0.466-0.037=0.429
31 -0.378-0.074=-0.452
32 0.435+0.009=0.444
33 -0.876+0.014=-0.862
34 -0.560+0.046=-0.514
35 -1.052+0.061=-0.991
36 -0.361+0.038=-0.323
37 0.168+0.052=0.220
38 -0.041+0.001=-0.040
39 -0.412-0.013=-0.425
40 -0.667-0.040=-0.707
41 -0.107+0.035=-0.072
42 -0.019+0.009=-0.010
43 0.992+0.078=1.070
44 0.473-0.044=0.429
45 -0.577-0.025=-0.602
46 -0.445-0.058=-0.503
47 0.578-0.040=0.538
48 0.069-0.003=0.066
49 0.494-0.001=0.493
50 -0.369+0.044=-0.325
51 0.264-0.011=0.253
52 0.295-0.010=0.285
53 0.565+0.011=0.576
54 -0.204-0.004=-0.208
55 -0.104-0.008=-0.112
56 0.698-0.050=0.648
57 -0.309-0.006=-0.315
58 -0.404+0.010=-0.394
59 0.272+0.041=0.313
60 0.950+0.000=0.950
61 -0.783+0.076=-0.707
62 -0.288-0.005=-0.293
63 0.579+0.005=0.584

Add j1=0.221. W2 row1:
0 0.155
1 0.156
2 -0.111
3 0.118
4 0.151
5 -0.180
6 -0.198
7 -0.027
8 -0.292
9 0.088
10 0.284
11 0.190
12 0.357
13 0.141
14 -0.195
15 0.018
16 -0.418
17 0.001
18 0.137
19 -0.052
20 0.096
21 -0.111
22 -0.028
23 -0.018
24 -0.286
25 -0.083
26 0.418
27 -0.205
28 0.119
29 0.010
30 0.113
31 -0.249
32 0.337
33 0.264
34 0.036
35 -0.119
36 0.107
37 0.141
38 -0.115
39 0.150
40 0.069
41 0.037
42 0.167
43 -0.265
44 -0.026
45 -0.005
46 0.074
47 -0.050
48 -0.122
49 -0.238
50 0.422
51 0.112
52 0.098
53 -0.021
54 0.241
55 0.233
56 -0.326
57 0.134
58 -0.075
59 -0.133
60 -0.029
61 -0.149
62 0.318
63 -0.154

Multiply 0.221:
0 0.034
1 0.034
2 -0.025
3 0.026
4 0.033
5 -0.040
6 -0.044
7 -0.006
8 -0.065
9 0.019
10 0.063
11 0.042
12 0.079
13 0.031
14 -0.043
15 0.004
16 -0.092
17 0.000
18 0.030
19 -0.011
20 0.021
21 -0.025
22 -0.006
23 -0.004
24 -0.063
25 -0.018
26 0.092
27 -0.045
28 0.026
29 0.002
30 0.025
31 -0.055
32 0.074
33 0.058
34 0.008
35 -0.026
36 0.024
37 0.031
38 -0.025
39 0.033
40 0.015
41 0.008
42 0.037
43 -0.059
44 -0.006
45 -0.001
46 0.016
47 -0.011
48 -0.027
49 -0.053
50 0.093
51 0.025
52 0.022
53 -0.005
54 0.053
55 0.051
56 -0.072
57 0.030
58 -0.017
59 -0.029
60 -0.006
61 -0.033
62 0.070
63 -0.034

Add:
0 0.363+0.034=0.397
1 0.030+0.034=0.064
2 -0.012-0.025=-0.037
3 0.381+0.026=0.407
4 -0.804+0.033=-0.771
5 0.652-0.040=0.612
6 -0.813-0.044=-0.857
7 0.497-0.006=0.491
8 0.110-0.065=0.045
9 -0.097+0.019=-0.078
10 -0.372+0.063=-0.309
11 -0.345+0.042=-0.303
12 0.115+0.079=0.194
13 0.302+0.031=0.333
14 0.535-0.043=0.492
15 -0.361+0.004=-0.357
16 -0.715-0.092=-0.807
17 0.263+0.000=0.263
18 0.534+0.030=0.564
19 0.364-0.011=0.353
20 0.405+0.021=0.426
21 0.845-0.025=0.820
22 0.333-0.006=0.327
23 0.388-0.004=0.384
24 0.602-0.063=0.539
25 0.054-0.018=0.036
26 0.039+0.092=0.131
27 0.603-0.045=0.558
28 0.686+0.026=0.712
29 0.615+0.002=0.617
30 0.429+0.025=0.454
31 -0.452-0.055=-0.507
32 0.444+0.074=0.518
33 -0.862+0.058=-0.804
34 -0.514+0.008=-0.506
35 -0.991-0.026=-1.017
36 -0.323+0.024=-0.299
37 0.220+0.031=0.251
38 -0.040-0.025=-0.065
39 -0.425+0.033=-0.392
40 -0.707+0.015=-0.692
41 -0.072+0.008=-0.064
42 -0.010+0.037=0.027
43 1.070-0.059=1.011
44 0.429-0.006=0.423
45 -0.602-0.001=-0.603
46 -0.503+0.016=-0.487
47 0.538-0.011=0.527
48 0.066-0.027=0.039
49 0.493-0.053=0.440
50 -0.325+0.093=-0.232
51 0.253+0.025=0.278
52 0.285+0.022=0.307
53 0.576-0.005=0.571
54 -0.208+0.053=-0.155
55 -0.112+0.051=-0.061
56 0.648-0.072=0.576
57 -0.315+0.030=-0.285
58 -0.394-0.017=-0.411
59 0.313-0.029=0.284
60 0.950-0.006=0.944
61 -0.707-0.033=-0.740
62 -0.293+0.070=-0.223
63 0.584-0.034=0.550

Add j27=0.221. W2 row27:
0 -0.147
1 0.108
2 -0.044
3 -0.021
4 0.085
5 0.220
6 -0.228
7 -0.493
8 0.022
9 0.034
10 0.266
11 0.106
12 0.025
13 -0.558
14 -0.133
15 0.158
16 -0.250
17 -0.064
18 -0.170
19 -0.137
20 0.268
21 -0.073
22 -0.166
23 -0.381
24 -0.099
25 -0.034
26 0.117
27 0.185
28 -0.248
29 0.067
30 0.014
31 0.047
32 0.149
33 0.101
34 -0.291
35 0.050
36 0.175
37 0.673
38 0.104
39 -0.055
40 0.159
41 -0.100
42 0.177
43 -0.018
44 -0.056
45 0.182
46 -0.166
47 -0.101
48 0.248
49 0.147
50 0.121
51 0.159
52 0.031
53 0.230
54 -0.080
55 0.301
56 0.187
57 0.163
58 0.017
59 0.051
60 0.409
61 -0.154
62 -0.038
63 -0.143

Multiply 0.221:
0 -0.032
1 0.024
2 -0.010
3 -0.005
4 0.019
5 0.049
6 -0.050
7 -0.109
8 0.005
9 0.008
10 0.059
11 0.023
12 0.006
13 -0.123
14 -0.029
15 0.035
16 -0.055
17 -0.014
18 -0.038
19 -0.030
20 0.059
21 -0.016
22 -0.037
23 -0.084
24 -0.022
25 -0.008
26 0.026
27 0.041
28 -0.055
29 0.015
30 0.003
31 0.010
32 0.033
33 0.022
34 -0.064
35 0.011
36 0.039
37 0.149
38 0.023
39 -0.012
40 0.035
41 -0.022
42 0.039
43 -0.004
44 -0.012
45 0.040
46 -0.037
47 -0.022
48 0.055
49 0.032
50 0.027
51 0.035
52 0.007
53 0.051
54 -0.018
55 0.067
56 0.041
57 0.036
58 0.004
59 0.011
60 0.090
61 -0.034
62 -0.008
63 -0.032

Add:
0 0.397-0.032=0.365
1 0.064+0.024=0.088
2 -0.037-0.010=-0.047
3 0.407-0.005=0.402
4 -0.771+0.019=-0.752
5 0.612+0.049=0.661
6 -0.857-0.050=-0.907
7 0.491-0.109=0.382
8 0.045+0.005=0.050
9 -0.078+0.008=-0.070
10 -0.309+0.059=-0.250
11 -0.303+0.023=-0.280
12 0.194+0.006=0.200
13 0.333-0.123=0.210
14 0.492-0.029=0.463
15 -0.357+0.035=-0.322
16 -0.807-0.055=-0.862
17 0.263-0.014=0.249
18 0.564-0.038=0.526
19 0.353-0.030=0.323
20 0.426+0.059=0.485
21 0.820-0.016=0.804
22 0.327-0.037=0.290
23 0.384-0.084=0.300
24 0.539-0.022=0.517
25 0.036-0.008=0.028
26 0.131+0.026=0.157
27 0.558+0.041=0.599
28 0.712-0.055=0.657
29 0.617+0.015=0.632
30 0.454+0.003=0.457
31 -0.507+0.010=-0.497
32 0.518+0.033=0.551
33 -0.804+0.022=-0.782
34 -0.506-0.064=-0.570
35 -1.017+0.011=-1.006
36 -0.299+0.039=-0.260
37 0.251+0.149=0.400
38 -0.065+0.023=-0.042
39 -0.392-0.012=-0.404
40 -0.692+0.035=-0.657
41 -0.064-0.022=-0.086
42 0.027+0.039=0.066
43 1.011-0.004=1.007
44 0.423-0.012=0.411
45 -0.603+0.040=-0.563
46 -0.487-0.037=-0.524
47 0.527-0.022=0.505
48 0.039+0.055=0.094
49 0.440+0.032=0.472
50 -0.232+0.027=-0.205
51 0.278+0.035=0.313
52 0.307+0.007=0.314
53 0.571+0.051=0.622
54 -0.155-0.018=-0.173
55 -0.061+0.067=0.006
56 0.576+0.041=0.617
57 -0.285+0.036=-0.249
58 -0.411+0.004=-0.407
59 0.284+0.011=0.295
60 0.944+0.090=1.034
61 -0.740-0.034=-0.774
62 -0.223-0.008=-0.231
63 0.550-0.032=0.518

Add j44=0.220. W2 row44:
0 0.238
1 -0.149
2 0.068
3 0.041
4 -0.256
5 -0.104
6 -0.209
7 0.114
8 0.289
9 -0.458
10 -0.379
11 -0.210
12 -0.078
13 0.041
14 -0.176
15 -0.304
16 0.066
17 -0.130
18 0.351
19 0.258
20 0.083
21 -0.085
22 0.516
23 0.234
24 0.169
25 0.157
26 -0.290
27 0.259
28 -0.321
29 0.452
30 0.224
31 -0.027
32 -0.151
33 -0.075
34 0.076
35 -0.132
36 -0.369
37 0.363
38 -0.477
39 -0.128
40 -0.051
41 0.220
42 0.080
43 0.032
44 0.068
45 0.137
46 -0.161
47 0.181
48 -0.232
49 0.042
50 -0.209
51 -0.123
52 0.035
53 0.142
54 0.187
55 -0.125
56 -0.151
57 -0.376
58 0.094
59 0.056
60 -0.160
61 -0.233
62 -0.100
63 0.322

Multiply 0.220:
0 0.052
1 -0.033
2 0.015
3 0.009
4 -0.056
5 -0.023
6 -0.046
7 0.025
8 0.064
9 -0.101
10 -0.083
11 -0.046
12 -0.017
13 0.009
14 -0.039
15 -0.067
16 0.015
17 -0.029
18 0.077
19 0.057
20 0.018
21 -0.019
22 0.114
23 0.051
24 0.037
25 0.035
26 -0.064
27 0.057
28 -0.071
29 0.099
30 0.049
31 -0.006
32 -0.033
33 -0.017
34 0.017
35 -0.029
36 -0.081
37 0.080
38 -0.105
39 -0.028
40 -0.011
41 0.048
42 0.018
43 0.007
44 0.015
45 0.030
46 -0.035
47 0.040
48 -0.051
49 0.009
50 -0.046
51 -0.027
52 0.008
53 0.031
54 0.041
55 -0.028
56 -0.033
57 -0.083
58 0.021
59 0.012
60 -0.035
61 -0.051
62 -0.022
63 0.071

Add:
0 0.365+0.052=0.417
1 0.088-0.033=0.055
2 -0.047+0.015=-0.032
3 0.402+0.009=0.411
4 -0.752-0.056=-0.808
5 0.661-0.023=0.638
6 -0.907-0.046=-0.953
7 0.382+0.025=0.407
8 0.050+0.064=0.114
9 -0.070-0.101=-0.171
10 -0.250-0.083=-0.333
11 -0.280-0.046=-0.326
12 0.200-0.017=0.183
13 0.210+0.009=0.219
14 0.463-0.039=0.424
15 -0.322-0.067=-0.389
16 -0.862+0.015=-0.847
17 0.249-0.029=0.220
18 0.526+0.077=0.603
19 0.323+0.057=0.380
20 0.485+0.018=0.503
21 0.804-0.019=0.785
22 0.290+0.114=0.404
23 0.300+0.051=0.351
24 0.517+0.037=0.554
25 0.028+0.035=0.063
26 0.157-0.064=0.093
27 0.599+0.057=0.656
28 0.657-0.071=0.586
29 0.632+0.099=0.731
30 0.457+0.049=0.506
31 -0.497-0.006=-0.503
32 0.551-0.033=0.518
33 -0.782-0.017=-0.799
34 -0.570+0.017=-0.553
35 -1.006-0.029=-1.035
36 -0.260-0.081=-0.341
37 0.400+0.080=0.480
38 -0.042-0.105=-0.147
39 -0.404-0.028=-0.432
40 -0.657-0.011=-0.668
41 -0.086+0.048=-0.038
42 0.066+0.018=0.084
43 1.007+0.007=1.014
44 0.411+0.015=0.426
45 -0.563+0.030=-0.533
46 -0.524-0.035=-0.559
47 0.505+0.040=0.545
48 0.094-0.051=0.043
49 0.472+0.009=0.481
50 -0.205-0.046=-0.251
51 0.313-0.027=0.286
52 0.314+0.008=0.322
53 0.622+0.031=0.653
54 -0.173+0.041=-0.132
55 0.006-0.028=-0.022
56 0.617-0.033=0.584
57 -0.249-0.083=-0.332
58 -0.407+0.021=-0.386
59 0.295+0.012=0.307
60 1.034-0.035=0.999
61 -0.774-0.051=-0.825
62 -0.231-0.022=-0.253
63 0.518+0.071=0.589

Add j47=0.219. W2 row47:
0 0.217
1 -0.011
2 -0.279
3 -0.129
4 -0.259
5 0.246
6 -0.257
7 -0.169
8 -0.011
9 0.319
10 0.158
11 -0.542
12 0.128
13 -0.203
14 0.366
15 -0.111
16 -0.001
17 0.017
18 0.380
19 0.111
20 -0.086
21 0.258
22 -0.016
23 -0.089
24 0.212
25 -0.433
26 0.269
27 0.398
28 0.260
29 0.295
30 0.196
31 -0.619
32 0.384
33 -0.376
34 -0.069
35 -0.157
36 -0.226
37 0.493
38 -0.119
39 -0.136
40 0.349
41 -0.409
42 -0.130
43 0.025
44 0.374
45 -0.567
46 -0.290
47 0.245
48 0.017
49 0.196
50 0.007
51 0.209
52 -0.306
53 0.268
54 -0.137
55 0.134
56 0.212
57 0.072
58 -0.112
59 0.174
60 0.342
61 -0.316
62 0.295
63 -0.112

Multiply 0.219:
0 0.048
1 -0.002
2 -0.061
3 -0.028
4 -0.057
5 0.054
6 -0.056
7 -0.037
8 -0.002
9 0.070
10 0.035
11 -0.119
12 0.028
13 -0.044
14 0.080
15 -0.024
16 0.000
17 0.004
18 0.083
19 0.024
20 -0.019
21 0.057
22 -0.004
23 -0.019
24 0.046
25 -0.095
26 0.059
27 0.087
28 0.057
29 0.065
30 0.043
31 -0.136
32 0.084
33 -0.082
34 -0.015
35 -0.034
36 -0.049
37 0.108
38 -0.026
39 -0.030
40 0.076
41 -0.090
42 -0.028
43 0.005
44 0.082
45 -0.124
46 -0.064
47 0.054
48 0.004
49 0.043
50 0.002
51 0.046
52 -0.067
53 0.059
54 -0.030
55 0.029
56 0.046
57 0.016
58 -0.025
59 0.038
60 0.075
61 -0.069
62 0.065
63 -0.025

Add:
0 0.417+0.048=0.465
1 0.055-0.002=0.053
2 -0.032-0.061=-0.093
3 0.411-0.028=0.383
4 -0.808-0.057=-0.865
5 0.638+0.054=0.692
6 -0.953-0.056=-1.009
7 0.407-0.037=0.370
8 0.114-0.002=0.112
9 -0.171+0.070=-0.101
10 -0.333+0.035=-0.298
11 -0.326-0.119=-0.445
12 0.183+0.028=0.211
13 0.219-0.044=0.175
14 0.424+0.080=0.504
15 -0.389-0.024=-0.413
16 -0.847+0.000=-0.847
17 0.220+0.004=0.224
18 0.603+0.083=0.686
19 0.380+0.024=0.404
20 0.503-0.019=0.484
21 0.785+0.057=0.842
22 0.404-0.004=0.400
23 0.351-0.019=0.332
24 0.554+0.046=0.600
25 0.063-0.095=-0.032
26 0.093+0.059=0.152
27 0.656+0.087=0.743
28 0.586+0.057=0.643
29 0.731+0.065=0.796
30 0.506+0.043=0.549
31 -0.503-0.136=-0.639
32 0.518+0.084=0.602
33 -0.799-0.082=-0.881
34 -0.553-0.015=-0.568
35 -1.035-0.034=-1.069
36 -0.341-0.049=-0.390
37 0.480+0.108=0.588
38 -0.147-0.026=-0.173
39 -0.432-0.030=-0.462
40 -0.668+0.076=-0.592
41 -0.038-0.090=-0.128
42 0.084-0.028=0.056
43 1.014+0.005=1.019
44 0.426+0.082=0.508
45 -0.533-0.124=-0.657
46 -0.559-0.064=-0.623
47 0.545+0.054=0.599
48 0.043+0.004=0.047
49 0.481+0.043=0.524
50 -0.251+0.002=-0.249
51 0.286+0.046=0.332
52 0.322-0.067=0.255
53 0.653+0.059=0.712
54 -0.132-0.030=-0.162
55 -0.022+0.029=0.007
56 0.584+0.046=0.630
57 -0.332+0.016=-0.316
58 -0.386-0.025=-0.411
59 0.307+0.038=0.345
60 0.999+0.075=1.074
61 -0.825-0.069=-0.894
62 -0.253+0.065=-0.188
63 0.589-0.025=0.564

Add j35=0.212. W2 row35:
0 -0.146
1 0.209
2 0.189
3 0.175
4 -0.225
5 0.106
6 -0.002
7 0.108
8 -0.027
9 -0.093
10 -0.478
11 -0.157
12 0.033
13 -0.204
14 0.352
15 -0.062
16 0.052
17 -0.221
18 0.101
19 0.127
20 -0.139
21 -0.054
22 -0.355
23 0.107
24 -0.048
25 0.183
26 0.159
27 0.378
28 -0.225
29 0.218
30 -0.019
31 -0.166
32 0.512
33 0.133
34 -0.059
35 0.125
36 -0.002
37 -0.146
38 0.138
39 0.060
40 -0.308
41 0.194
42 0.015
43 -0.183
44 -0.240
45 -0.003
46 -0.049
47 -0.096
48 -0.100
49 -0.184
50 -0.006
51 0.123
52 -0.199
53 -0.081
54 0.052
55 -0.291
56 0.068
57 -0.062
58 -0.172
59 -0.056
60 0.045
61 -0.055
62 -0.108
63 -0.091

Multiply 0.212:
0 -0.031
1 0.044
2 0.040
3 0.037
4 -0.048
5 0.022
6 0.000
7 0.023
8 -0.006
9 -0.020
10 -0.101
11 -0.033
12 0.007
13 -0.043
14 0.075
15 -0.013
16 0.011
17 -0.047
18 0.021
19 0.027
20 -0.029
21 -0.011
22 -0.075
23 0.023
24 -0.010
25 0.039
26 0.034
27 0.080
28 -0.048
29 0.046
30 -0.004
31 -0.035
32 0.109
33 0.028
34 -0.013
35 0.027
36 0.000
37 -0.031
38 0.029
39 0.013
40 -0.065
41 0.041
42 0.003
43 -0.039
44 -0.051
45 -0.001
46 -0.010
47 -0.020
48 -0.021
49 -0.039
50 -0.001
51 0.026
52 -0.042
53 -0.017
54 0.011
55 -0.062
56 0.014
57 -0.013
58 -0.036
59 -0.012
60 0.010
61 -0.012
62 -0.023
63 -0.019

Add:
0 0.465-0.031=0.434
1 0.053+0.044=0.097
2 -0.093+0.040=-0.053
3 0.383+0.037=0.420
4 -0.865-0.048=-0.913
5 0.692+0.022=0.714
6 -1.009+0.000=-1.009
7 0.370+0.023=0.393
8 0.112-0.006=0.106
9 -0.101-0.020=-0.121
10 -0.298-0.101=-0.399
11 -0.445-0.033=-0.478
12 0.211+0.007=0.218
13 0.175-0.043=0.132
14 0.504+0.075=0.579
15 -0.413-0.013=-0.426
16 -0.847+0.011=-0.836
17 0.224-0.047=0.177
18 0.686+0.021=0.707
19 0.404+0.027=0.431
20 0.484-0.029=0.455
21 0.842-0.011=0.831
22 0.400-0.075=0.325
23 0.332+0.023=0.355
24 0.600-0.010=0.590
25 -0.032+0.039=0.007
26 0.152+0.034=0.186
27 0.743+0.080=0.823
28 0.643-0.048=0.595
29 0.796+0.046=0.842
30 0.549-0.004=0.545
31 -0.639-0.035=-0.674
32 0.602+0.109=0.711
33 -0.881+0.028=-0.853
34 -0.568-0.013=-0.581
35 -1.069+0.027=-1.042
36 -0.390+0.000=-0.390
37 0.588-0.031=0.557
38 -0.173+0.029=-0.144
39 -0.462+0.013=-0.449
40 -0.592-0.065=-0.657
41 -0.128+0.041=-0.087
42 0.056+0.003=0.059
43 1.019-0.039=0.980
44 0.508-0.051=0.457
45 -0.657-0.001=-0.658
46 -0.623-0.010=-0.633
47 0.599-0.020=0.579
48 0.047-0.021=0.026
49 0.524-0.039=0.485
50 -0.249-0.001=-0.250
51 0.332+0.026=0.358
52 0.255-0.042=0.213
53 0.712-0.017=0.695
54 -0.162+0.011=-0.151
55 0.007-0.062=-0.055
56 0.630+0.014=0.644
57 -0.316-0.013=-0.329
58 -0.411-0.036=-0.447
59 0.345-0.012=0.333
60 1.074+0.010=1.084
61 -0.894-0.012=-0.906
62 -0.188-0.023=-0.211
63 0.564-0.019=0.545

Add j4=-0.238. W2 row4:
0 0.146
1 -0.167
2 0.019
3 0.004
4 -0.225
5 -0.043
6 -0.063
7 0.171
8 0.178
9 -0.067
10 -0.115
11 0.147
12 0.222
13 0.251
14 0.319
15 0.061
16 0.141
17 0.276
18 0.222
19 0.290
20 -0.245
21 -0.309
22 -0.028
23 -0.043
24 -0.262
25 0.646
26 -0.289
27 -0.099
28 -0.290
29 0.059
30 -0.273
31 0.023
32 -0.169
33 -0.145
34 -0.030
35 -0.187
36 0.086
37 0.253
38 -0.008
39 0.117
40 -0.178
41 0.039
42 -0.031
43 0.173
44 0.089
45 0.096
46 -0.125
47 0.432
48 -0.009
49 -0.128
50 0.151
51 -0.145
52 -0.002
53 -0.092
54 -0.252
55 0.098
56 -0.166
57 -0.025
58 -0.228
59 0.262
60 -0.049
61 0.286
62 0.009
63 0.041

Multiply -0.238:
0 -0.035
1 0.040
2 -0.005
3 -0.001
4 0.054
5 0.010
6 0.015
7 -0.041
8 -0.042
9 0.016
10 0.027
11 -0.035
12 -0.053
13 -0.060
14 -0.076
15 -0.015
16 -0.034
17 -0.066
18 -0.053
19 -0.069
20 0.058
21 0.074
22 0.007
23 0.010
24 0.062
25 -0.154
26 0.069
27 0.024
28 0.069
29 -0.014
30 0.065
31 -0.005
32 0.040
33 0.035
34 0.007
35 0.045
36 -0.020
37 -0.060
38 0.002
39 -0.028
40 0.042
41 -0.009
42 0.007
43 -0.041
44 -0.021
45 -0.023
46 0.030
47 -0.103
48 0.002
49 0.030
50 -0.036
51 0.035
52 0.000
53 0.022
54 0.060
55 -0.023
56 0.040
57 0.006
58 0.054
59 -0.062
60 0.012
61 -0.068
62 -0.002
63 -0.010

Add:
0 0.434-0.035=0.399
1 0.097+0.040=0.137
2 -0.053-0.005=-0.058
3 0.420-0.001=0.419
4 -0.913+0.054=-0.859
5 0.714+0.010=0.724
6 -1.009+0.015=-0.994
7 0.393-0.041=0.352
8 0.106-0.042=0.064
9 -0.121+0.016=-0.105
10 -0.399+0.027=-0.372
11 -0.478-0.035=-0.513
12 0.218-0.053=0.165
13 0.132-0.060=0.072
14 0.579-0.076=0.503
15 -0.426-0.015=-0.441
16 -0.836-0.034=-0.870
17 0.177-0.066=0.111
18 0.707-0.053=0.654
19 0.431-0.069=0.362
20 0.455+0.058=0.513
21 0.831+0.074=0.905
22 0.325+0.007=0.332
23 0.355+0.010=0.365
24 0.590+0.062=0.652
25 0.007-0.154=-0.147
26 0.186+0.069=0.255
27 0.823+0.024=0.847
28 0.595+0.069=0.664
29 0.842-0.014=0.828
30 0.545+0.065=0.610
31 -0.674-0.005=-0.679
32 0.711+0.040=0.751
33 -0.853+0.035=-0.818
34 -0.581+0.007=-0.574
35 -1.042+0.045=-0.997
36 -0.390-0.020=-0.410
37 0.557-0.060=0.497
38 -0.144+0.002=-0.142
39 -0.449-0.028=-0.477
40 -0.657+0.042=-0.615
41 -0.087-0.009=-0.096
42 0.059+0.007=0.066
43 0.980-0.041=0.939
44 0.457-0.021=0.436
45 -0.658-0.023=-0.681
46 -0.633+0.030=-0.603
47 0.579-0.103=0.476
48 0.026+0.002=0.028
49 0.485+0.030=0.515
50 -0.250-0.036=-0.286
51 0.358+0.035=0.393
52 0.213+0.000=0.213
53 0.695+0.022=0.717
54 -0.151+0.060=-0.091
55 -0.055-0.023=-0.078
56 0.644+0.040=0.684
57 -0.329+0.006=-0.323
58 -0.447+0.054=-0.393
59 0.333-0.062=0.271
60 1.084+0.012=1.096
61 -0.906-0.068=-0.974
62 -0.211-0.002=-0.213
63 0.545-0.010=0.535

Add j22=-0.246. W2 row22:
0 -0.269
1 -0.233
2 0.200
3 -0.291
4 0.196
5 -0.523
6 0.257
7 0.016
8 -0.233
9 -0.083
10 -0.112
11 0.059
12 -0.147
13 0.347
14 0.133
15 0.022
16 0.177
17 -0.318
18 -0.008
19 -0.512
20 -0.312
21 -0.313
22 0.164
23 0.123
24 -0.357
25 0.104
26 -0.477
27 -0.138
28 -0.314
29 0.187
30 0.091
31 0.269
32 -0.001
33 -0.040
34 0.044
35 0.142
36 -0.028
37 -0.182
38 0.233
39 0.244
40 0.147
41 0.174
42 0.073
43 0.085
44 -0.057
45 0.362
46 0.378
47 -0.166
48 -0.242
49 -0.204
50 -0.074
51 0.011
52 0.424
53 -0.149
54 -0.145
55 -0.115
56 -0.100
57 -0.550
58 0.078
59 0.088
60 0.115
61 0.329
62 0.081
63 0.032

Multiply -0.246:
0 0.066
1 0.057
2 -0.049
3 0.072
4 -0.048
5 0.129
6 -0.063
7 -0.004
8 0.057
9 0.020
10 0.028
11 -0.015
12 0.036
13 -0.085
14 -0.033
15 -0.005
16 -0.044
17 0.078
18 0.002
19 0.126
20 0.077
21 0.077
22 -0.040
23 -0.030
24 0.088
25 -0.026
26 0.117
27 0.034
28 0.077
29 -0.046
30 -0.022
31 -0.066
32 0.000
33 0.010
34 -0.011
35 -0.035
36 0.007
37 0.045
38 -0.057
39 -0.060
40 -0.036
41 -0.043
42 -0.018
43 -0.021
44 0.014
45 -0.089
46 -0.093
47 0.041
48 0.060
49 0.050
50 0.018
51 -0.003
52 -0.104
53 0.037
54 0.036
55 0.028
56 0.025
57 0.135
58 -0.019
59 -0.022
60 -0.028
61 -0.081
62 -0.020
63 -0.008

Add:
0 0.399+0.066=0.465
1 0.137+0.057=0.194
2 -0.058-0.049=-0.107
3 0.419+0.072=0.491
4 -0.859-0.048=-0.907
5 0.724+0.129=0.853
6 -0.994-0.063=-1.057
7 0.352-0.004=0.348
8 0.064+0.057=0.121
9 -0.105+0.020=-0.085
10 -0.372+0.028=-0.344
11 -0.513-0.015=-0.528
12 0.165+0.036=0.201
13 0.072-0.085=-0.013
14 0.503-0.033=0.470
15 -0.441-0.005=-0.446
16 -0.870-0.044=-0.914
17 0.111+0.078=0.189
18 0.654+0.002=0.656
19 0.362+0.126=0.488
20 0.513+0.077=0.590
21 0.905+0.077=0.982
22 0.332-0.040=0.292
23 0.365-0.030=0.335
24 0.652+0.088=0.740
25 -0.147-0.026=-0.173
26 0.255+0.117=0.372
27 0.847+0.034=0.881
28 0.664+0.077=0.741
29 0.828-0.046=0.782
30 0.610-0.022=0.588
31 -0.679-0.066=-0.745
32 0.751+0.000=0.751
33 -0.818+0.010=-0.808
34 -0.574-0.011=-0.585
35 -0.997-0.035=-1.032
36 -0.410+0.007=-0.403
37 0.497+0.045=0.542
38 -0.142-0.057=-0.199
39 -0.477-0.060=-0.537
40 -0.615-0.036=-0.651
41 -0.096-0.043=-0.139
42 0.066-0.018=0.048
43 0.939-0.021=0.918
44 0.436+0.014=0.450
45 -0.681-0.089=-0.770
46 -0.603-0.093=-0.696
47 0.476+0.041=0.517
48 0.028+0.060=0.088
49 0.515+0.050=0.565
50 -0.286+0.018=-0.268
51 0.393-0.003=0.390
52 0.213-0.104=0.109
53 0.717+0.037=0.754
54 -0.091+0.036=-0.055
55 -0.078+0.028=-0.050
56 0.684+0.025=0.709
57 -0.323+0.135=-0.188
58 -0.393-0.019=-0.412
59 0.271-0.022=0.249
60 1.096-0.028=1.068
61 -0.974-0.081=-1.055
62 -0.213-0.020=-0.233
63 0.535-0.008=0.527

Add j63=-0.247. W2 row63:
0 0.082
1 -0.112
2 0.124
3 0.337
4 0.173
5 -0.284
6 0.108
7 0.089
8 0.054
9 -0.075
10 -0.090
11 0.118
12 -0.216
13 0.126
14 0.000
15 0.152
16 -0.262
17 -0.124
18 -0.249
19 -0.222
20 -0.288
21 0.181
22 0.042
23 -0.026
24 0.090
25 0.416
26 -0.530
27 -0.097
28 -0.084
29 -0.017
30 0.213
31 -0.204
32 -0.060
33 0.312
34 0.204
35 0.365
36 -0.250
37 -0.121
38 0.113
39 -0.335
40 -0.160
41 -0.021
42 -0.052
43 -0.114
44 0.220
45 0.152
46 -0.055
47 0.172
48 -0.031
49 -0.155
50 0.049
51 0.158
52 -0.036
53 -0.193
54 -0.109
55 -0.072
56 -0.181
57 0.182
58 0.081
59 0.041
60 0.243
61 -0.139
62 0.047
63 -0.023

Multiply -0.247:
0 -0.020
1 0.028
2 -0.031
3 -0.083
4 -0.043
5 0.070
6 -0.027
7 -0.022
8 -0.013
9 0.019
10 0.022
11 -0.029
12 0.053
13 -0.031
14 0.000
15 -0.038
16 0.065
17 0.031
18 0.062
19 0.055
20 0.071
21 -0.045
22 -0.010
23 0.006
24 -0.022
25 -0.103
26 0.131
27 0.024
28 0.021
29 0.004
30 -0.053
31 0.050
32 0.015
33 -0.077
34 -0.050
35 -0.090
36 0.062
37 0.030
38 -0.028
39 0.083
40 0.040
41 0.005
42 0.013
43 0.028
44 -0.054
45 -0.038
46 0.014
47 -0.042
48 0.008
49 0.038
50 -0.012
51 -0.039
52 0.009
53 0.048
54 0.027
55 0.018
56 0.045
57 -0.045
58 -0.020
59 -0.010
60 -0.060
61 0.034
62 -0.012
63 0.006

Add:
0 0.465-0.020=0.445
1 0.194+0.028=0.222
2 -0.107-0.031=-0.138
3 0.491-0.083=0.408
4 -0.907-0.043=-0.950
5 0.853+0.070=0.923
6 -1.057-0.027=-1.084
7 0.348-0.022=0.326
8 0.121-0.013=0.108
9 -0.085+0.019=-0.066
10 -0.344+0.022=-0.322
11 -0.528-0.029=-0.557
12 0.201+0.053=0.254
13 -0.013-0.031=-0.044
14 0.470+0.000=0.470
15 -0.446-0.038=-0.484
16 -0.914+0.065=-0.849
17 0.189+0.031=0.220
18 0.656+0.062=0.718
19 0.488+0.055=0.543
20 0.590+0.071=0.661
21 0.982-0.045=0.937
22 0.292-0.010=0.282
23 0.335+0.006=0.341
24 0.740-0.022=0.718
25 -0.173-0.103=-0.276
26 0.372+0.131=0.503
27 0.881+0.024=0.905
28 0.741+0.021=0.762
29 0.782+0.004=0.786
30 0.588-0.053=0.535
31 -0.745+0.050=-0.695
32 0.751+0.015=0.766
33 -0.808-0.077=-0.885
34 -0.585-0.050=-0.635
35 -1.032-0.090=-1.122
36 -0.403+0.062=-0.341
37 0.542+0.030=0.572
38 -0.199-0.028=-0.227
39 -0.537+0.083=-0.454
40 -0.651+0.040=-0.611
41 -0.139+0.005=-0.134
42 0.048+0.013=0.061
43 0.918+0.028=0.946
44 0.450-0.054=0.396
45 -0.770-0.038=-0.808
46 -0.696+0.014=-0.682
47 0.517-0.042=0.475
48 0.088+0.008=0.096
49 0.565+0.038=0.603
50 -0.268-0.012=-0.280
51 0.390-0.039=0.351
52 0.109+0.009=0.118
53 0.754+0.048=0.802
54 -0.055+0.027=-0.028
55 -0.050+0.018=-0.032
56 0.709+0.045=0.754
57 -0.188-0.045=-0.233
58 -0.412-0.020=-0.432
59 0.249-0.010=0.239
60 1.068-0.060=1.008
61 -1.055+0.034=-1.021
62 -0.233-0.012=-0.245
63 0.527+0.006=0.533

Add j34=-0.254. W2 row34:
0 -0.128
1 0.307
2 -0.160
3 -0.536
4 -0.178
5 -0.115
6 -0.030
7 -0.062
8 -0.393
9 0.116
10 0.687
11 0.072
12 -0.158
13 -0.147
14 -0.299
15 0.241
16 -0.139
17 0.319
18 -0.214
19 -0.090
20 0.122
21 0.030
22 -0.280
23 -0.594
24 -0.243
25 -0.250
26 0.177
27 0.052
28 -0.264
29 0.004
30 0.072
31 0.196
32 0.340
33 0.295
34 0.169
35 0.081
36 0.337
37 -0.318
38 -0.152
39 -0.179
40 0.185
41 -0.268
42 0.250
43 -0.044
44 0.187
45 0.230
46 0.000
47 -0.668
48 0.014
49 0.050
50 0.346
51 -0.029
52 -0.607
53 0.031
54 0.104
55 0.018
56 0.094
57 0.599
58 0.134
59 0.019
60 -0.041
61 0.268
62 0.174
63 -0.125

Multiply -0.254:
0 0.033
1 -0.078
2 0.041
3 0.136
4 0.045
5 0.029
6 0.008
7 0.016
8 0.100
9 -0.029
10 -0.174
11 -0.018
12 0.040
13 0.037
14 0.076
15 -0.061
16 0.035
17 -0.081
18 0.054
19 0.023
20 -0.031
21 -0.008
22 0.071
23 0.151
24 0.062
25 0.064
26 -0.045
27 -0.013
28 0.067
29 -0.001
30 -0.018
31 -0.050
32 -0.086
33 -0.075
34 -0.043
35 -0.021
36 -0.086
37 0.081
38 0.039
39 0.045
40 -0.047
41 0.068
42 -0.064
43 0.011
44 -0.047
45 -0.058
46 0.000
47 0.170
48 -0.004
49 -0.013
50 -0.088
51 0.007
52 0.154
53 -0.008
54 -0.026
55 -0.005
56 -0.024
57 -0.152
58 -0.034
59 -0.005
60 0.010
61 -0.068
62 -0.044
63 0.032

Add:
0 0.445+0.033=0.478
1 0.222-0.078=0.144
2 -0.138+0.041=-0.097
3 0.408+0.136=0.544
4 -0.950+0.045=-0.905
5 0.923+0.029=0.952
6 -1.084+0.008=-1.076
7 0.326+0.016=0.342
8 0.108+0.100=0.208
9 -0.066-0.029=-0.095
10 -0.322-0.174=-0.496
11 -0.557-0.018=-0.575
12 0.254+0.040=0.294
13 -0.044+0.037=-0.007
14 0.470+0.076=0.546
15 -0.484-0.061=-0.545
16 -0.849+0.035=-0.814
17 0.220-0.081=0.139
18 0.718+0.054=0.772
19 0.543+0.023=0.566
20 0.661-0.031=0.630
21 0.937-0.008=0.929
22 0.282+0.071=0.353
23 0.341+0.151=0.492
24 0.718+0.062=0.780
25 -0.276+0.064=-0.212
26 0.503-0.045=0.458
27 0.905-0.013=0.892
28 0.762+0.067=0.829
29 0.786-0.001=0.785
30 0.535-0.018=0.517
31 -0.695-0.050=-0.745
32 0.766-0.086=0.680
33 -0.885-0.075=-0.960
34 -0.635-0.043=-0.678
35 -1.122-0.021=-1.143
36 -0.341-0.086=-0.427
37 0.572+0.081=0.653
38 -0.227+0.039=-0.188
39 -0.454+0.045=-0.409
40 -0.611-0.047=-0.658
41 -0.134+0.068=-0.066
42 0.061-0.064=-0.003
43 0.946+0.011=0.957
44 0.396-0.047=0.349
45 -0.808-0.058=-0.866
46 -0.682+0.000=-0.682
47 0.475+0.170=0.645
48 0.096-0.004=0.092
49 0.603-0.013=0.590
50 -0.280-0.088=-0.368
51 0.351+0.007=0.358
52 0.118+0.154=0.272
53 0.802-0.008=0.794
54 -0.028-0.026=-0.054
55 -0.032-0.005=-0.037
56 0.754-0.024=0.730
57 -0.233-0.152=-0.385
58 -0.432-0.034=-0.466
59 0.239-0.005=0.234
60 1.008+0.010=1.018
61 -1.021-0.068=-1.089
62 -0.245-0.044=-0.289
63 0.533+0.032=0.565

Add j19=-0.311. W2 row19:
0 -0.195
1 0.370
2 0.097
3 0.018
4 -0.056
5 0.145
6 -0.128
7 -0.052
8 0.049
9 0.228
10 0.001
11 -0.160
12 -0.200
13 0.016
14 -0.059
15 -0.102
16 0.038
17 -0.028
18 -0.153
19 -0.247
20 -0.052
21 -0.087
22 0.157
23 0.149
24 -0.433
25 0.129
26 -0.059
27 -0.168
28 -0.205
29 -0.441
30 -0.214
31 -0.018
32 -0.267
33 0.115
34 -0.225
35 -0.025
36 -0.140
37 0.014
38 -0.027
39 -0.248
40 -0.005
41 -0.387
42 0.306
43 -0.195
44 -0.033
45 -0.218
46 0.215
47 -0.514
48 -0.183
49 -0.223
50 0.329
51 -0.031
52 -0.024
53 -0.046
54 -0.137
55 -0.059
56 -0.114
57 -0.140
58 -0.077
59 -0.227
60 -0.062
61 0.030
62 -0.058
63 0.104

Multiply -0.311:
0 0.061
1 -0.115
2 -0.030
3 -0.006
4 0.017
5 -0.045
6 0.040
7 0.016
8 -0.015
9 -0.071
10 0.000
11 0.050
12 0.062
13 -0.005
14 0.018
15 0.032
16 -0.012
17 0.009
18 0.048
19 0.077
20 0.016
21 0.027
22 -0.049
23 -0.046
24 0.135
25 -0.040
26 0.018
27 0.052
28 0.064
29 0.137
30 0.067
31 0.006
32 0.083
33 -0.036
34 0.070
35 0.008
36 0.044
37 -0.004
38 0.008
39 0.077
40 0.002
41 0.120
42 -0.095
43 0.061
44 0.010
45 0.068
46 -0.067
47 0.160
48 0.057
49 0.069
50 -0.102
51 0.010
52 0.007
53 0.014
54 0.043
55 0.018
56 0.035
57 0.044
58 0.024
59 0.071
60 0.019
61 -0.009
62 0.018
63 -0.032

Add:
0 0.478+0.061=0.539
1 0.144-0.115=0.029
2 -0.097-0.030=-0.127
3 0.544-0.006=0.538
4 -0.905+0.017=-0.888
5 0.952-0.045=0.907
6 -1.076+0.040=-1.036
7 0.342+0.016=0.358
8 0.208-0.015=0.193
9 -0.095-0.071=-0.166
10 -0.496+0.000=-0.496
11 -0.575+0.050=-0.525
12 0.294+0.062=0.356
13 -0.007-0.005=-0.012
14 0.546+0.018=0.564
15 -0.545+0.032=-0.513
16 -0.814-0.012=-0.826
17 0.139+0.009=0.148
18 0.772+0.048=0.820
19 0.566+0.077=0.643
20 0.630+0.016=0.646
21 0.929+0.027=0.956
22 0.353-0.049=0.304
23 0.492-0.046=0.446
24 0.780+0.135=0.915
25 -0.212-0.040=-0.252
26 0.458+0.018=0.476
27 0.892+0.052=0.944
28 0.829+0.064=0.893
29 0.785+0.137=0.922
30 0.517+0.067=0.584
31 -0.745+0.006=-0.739
32 0.680+0.083=0.763
33 -0.960-0.036=-0.996
34 -0.678+0.070=-0.608
35 -1.143+0.008=-1.135
36 -0.427+0.044=-0.383
37 0.653-0.004=0.649
38 -0.188+0.008=-0.180
39 -0.409+0.077=-0.332
40 -0.658+0.002=-0.656
41 -0.066+0.120=0.054
42 -0.003-0.095=-0.098
43 0.957+0.061=1.018
44 0.349+0.010=0.359
45 -0.866+0.068=-0.798
46 -0.682-0.067=-0.749
47 0.645+0.160=0.805
48 0.092+0.057=0.149
49 0.590+0.069=0.659
50 -0.368-0.102=-0.470
51 0.358+0.010=0.368
52 0.272+0.007=0.279
53 0.794+0.014=0.808
54 -0.054+0.043=-0.011
55 -0.037+0.018=-0.019
56 0.730+0.035=0.765
57 -0.385+0.044=-0.341
58 -0.466+0.024=-0.442
59 0.234+0.071=0.305
60 1.018+0.019=1.037
61 -1.089-0.009=-1.098
62 -0.289+0.018=-0.271
63 0.565-0.032=0.533

Add j49=-0.326. W2 row49:
0 -0.170
1 0.446
2 -0.524
3 -0.306
4 0.130
5 0.206
6 -0.028
7 -0.213
8 0.020
9 -0.102
10 -0.126
11 0.475
12 -0.260
13 0.296
14 -0.105
15 0.053
16 -0.094
17 0.041
18 -0.177
19 0.170
20 0.013
21 -0.290
22 0.056
23 0.130
24 -0.117
25 -0.072
26 -0.017
27 -0.073
28 -0.085
29 -0.358
30 -0.122
31 -0.020
32 -0.166
33 0.262
34 0.238
35 0.150
36 0.030
37 -0.120
38 0.313
39 0.100
40 0.329
41 0.047
42 0.039
43 -0.219
44 0.090
45 0.526
46 0.217
47 -0.151
48 0.044
49 -0.144
50 -0.061
51 0.208
52 -0.136
53 -0.388
54 -0.121
55 -0.367
56 -0.026
57 -0.108
58 0.239
59 0.039
60 0.008
61 -0.077
62 0.146
63 -0.220

Multiply -0.326:
0 0.055
1 -0.145
2 0.171
3 0.100
4 -0.042
5 -0.067
6 0.009
7 0.069
8 -0.007
9 0.033
10 0.041
11 -0.155
12 0.085
13 -0.096
14 0.034
15 -0.017
16 0.031
17 -0.013
18 0.058
19 -0.055
20 -0.004
21 0.095
22 -0.018
23 -0.042
24 0.038
25 0.023
26 0.006
27 0.024
28 0.028
29 0.117
30 0.040
31 0.007
32 0.054
33 -0.085
34 -0.078
35 -0.049
36 -0.010
37 0.039
38 -0.102
39 -0.033
40 -0.107
41 -0.015
42 -0.013
43 0.071
44 -0.029
45 -0.171
46 -0.071
47 0.049
48 -0.014
49 0.047
50 0.020
51 -0.068
52 0.044
53 0.126
54 0.039
55 0.120
56 0.008
57 0.035
58 -0.078
59 -0.013
60 -0.003
61 0.025
62 -0.048
63 0.072

Add:
0 0.539+0.055=0.594
1 0.029-0.145=-0.116
2 -0.127+0.171=0.044
3 0.538+0.100=0.638
4 -0.888-0.042=-0.930
5 0.907-0.067=0.840
6 -1.036+0.009=-1.027
7 0.358+0.069=0.427
8 0.193-0.007=0.186
9 -0.166+0.033=-0.133
10 -0.496+0.041=-0.455
11 -0.525-0.155=-0.680
12 0.356+0.085=0.441
13 -0.012-0.096=-0.108
14 0.564+0.034=0.598
15 -0.513-0.017=-0.530
16 -0.826+0.031=-0.795
17 0.148-0.013=0.135
18 0.820+0.058=0.878
19 0.643-0.055=0.588
20 0.646-0.004=0.642
21 0.956+0.095=1.051
22 0.304-0.018=0.286
23 0.446-0.042=0.404
24 0.915+0.038=0.953
25 -0.252+0.023=-0.229
26 0.476+0.006=0.482
27 0.944+0.024=0.968
28 0.893+0.028=0.921
29 0.922+0.117=1.039
30 0.584+0.040=0.624
31 -0.739+0.007=-0.732
32 0.763+0.054=0.817
33 -0.996-0.085=-1.081
34 -0.608-0.078=-0.686
35 -1.135-0.049=-1.184
36 -0.383-0.010=-0.393
37 0.649+0.039=0.688
38 -0.180-0.102=-0.282
39 -0.332-0.033=-0.365
40 -0.656-0.107=-0.763
41 0.054-0.015=0.039
42 -0.098-0.013=-0.111
43 1.018+0.071=1.089
44 0.359-0.029=0.330
45 -0.798-0.171=-0.969
46 -0.749-0.071=-0.820
47 0.805+0.049=0.854
48 0.149-0.014=0.135
49 0.659+0.047=0.706
50 -0.470+0.020=-0.450
51 0.368-0.068=0.300
52 0.279+0.044=0.323
53 0.808+0.126=0.934
54 -0.011+0.039=0.028
55 -0.019+0.120=0.101
56 0.765+0.008=0.773
57 -0.341+0.035=-0.306
58 -0.442-0.078=-0.520
59 0.305-0.013=0.292
60 1.037-0.003=1.034
61 -1.098+0.025=-1.073
62 -0.271-0.048=-0.319
63 0.533+0.072=0.605

Add j6=-0.336. W2 row6:
0 -0.160
1 -0.255
2 0.196
3 0.304
4 0.198
5 -0.376
6 0.173
7 0.051
8 0.108
9 -0.374
10 -0.227
11 -0.091
12 -0.394
13 0.196
14 -0.371
15 -0.113
16 0.140
17 0.200
18 0.179
19 -0.111
20 -0.101
21 -0.085
22 0.275
23 0.288
24 -0.150
25 0.161
26 -0.067
27 -0.051
28 -0.029
29 -0.121
30 -0.518
31 0.149
32 0.290
33 0.266
34 0.012
35 0.043
36 -0.271
37 -0.022
38 -0.066
39 0.497
40 0.015
41 0.103
42 -0.274
43 0.067
44 0.234
45 0.203
46 -0.028
47 0.316
48 -0.164
49 -0.282
50 -0.121
51 -0.478
52 -0.072
53 -0.105
54 -0.321
55 0.003
56 0.204
57 -0.279
58 -0.253
59 -0.129
60 0.090
61 -0.005
62 -0.170
63 0.159

Multiply -0.336:
0 0.054
1 0.086
2 -0.066
3 -0.102
4 -0.067
5 0.126
6 -0.058
7 -0.017
8 -0.036
9 0.126
10 0.076
11 0.031
12 0.132
13 -0.066
14 0.125
15 0.038
16 -0.047
17 -0.067
18 -0.060
19 0.037
20 0.034
21 0.029
22 -0.092
23 -0.097
24 0.050
25 -0.054
26 0.023
27 0.017
28 0.010
29 0.041
30 0.174
31 -0.050
32 -0.097
33 -0.089
34 -0.004
35 -0.014
36 0.091
37 0.007
38 0.022
39 -0.167
40 -0.005
41 -0.035
42 0.092
43 -0.023
44 -0.079
45 -0.068
46 0.009
47 -0.106
48 0.055
49 0.095
50 0.041
51 0.161
52 0.024
53 0.035
54 0.108
55 -0.001
56 -0.069
57 0.094
58 0.085
59 0.043
60 -0.030
61 0.002
62 0.057
63 -0.053

Add:
0 0.594+0.054=0.648
1 -0.116+0.086=-0.030
2 0.044-0.066=-0.022
3 0.638-0.102=0.536
4 -0.930-0.067=-0.997
5 0.840+0.126=0.966
6 -1.027-0.058=-1.085
7 0.427-0.017=0.410
8 0.186-0.036=0.150
9 -0.133+0.126=-0.007
10 -0.455+0.076=-0.379
11 -0.680+0.031=-0.649
12 0.441+0.132=0.573
13 -0.108-0.066=-0.174
14 0.598+0.125=0.723
15 -0.530+0.038=-0.492
16 -0.795-0.047=-0.842
17 0.135-0.067=0.068
18 0.878-0.060=0.818
19 0.588+0.037=0.625
20 0.642+0.034=0.676
21 1.051+0.029=1.080
22 0.286-0.092=0.194
23 0.404-0.097=0.307
24 0.953+0.050=1.003
25 -0.229-0.054=-0.283
26 0.482+0.023=0.505
27 0.968+0.017=0.985
28 0.921+0.010=0.931
29 1.039+0.041=1.080
30 0.624+0.174=0.798
31 -0.732-0.050=-0.782
32 0.817-0.097=0.720
33 -1.081-0.089=-1.170
34 -0.686-0.004=-0.690
35 -1.184-0.014=-1.198
36 -0.393+0.091=-0.302
37 0.688+0.007=0.695
38 -0.282+0.022=-0.260
39 -0.365-0.167=-0.532
40 -0.763-0.005=-0.768
41 0.039-0.035=0.004
42 -0.111+0.092=-0.019
43 1.089-0.023=1.066
44 0.330-0.079=0.251
45 -0.969-0.068=-1.037
46 -0.820+0.009=-0.811
47 0.854-0.106=0.748
48 0.135+0.055=0.190
49 0.706+0.095=0.801
50 -0.450+0.041=-0.409
51 0.300+0.161=0.461
52 0.323+0.024=0.347
53 0.934+0.035=0.969
54 0.028+0.108=0.136
55 0.101-0.001=0.100
56 0.773-0.069=0.704
57 -0.306+0.094=-0.212
58 -0.520+0.085=-0.435
59 0.292+0.043=0.335
60 1.034-0.030=1.004
61 -1.073+0.002=-1.071
62 -0.319+0.057=-0.262
63 0.605-0.053=0.552

Add j21=-0.340. W2 row21:
0 -0.214
1 0.299
2 0.028
3 -0.099
4 -0.012
5 -0.241
6 0.313
7 0.074
8 -0.092
9 0.128
10 -0.451
11 0.313
12 -0.032
13 0.103
14 -0.421
15 0.430
16 0.152
17 0.266
18 -0.234
19 -0.551
20 -0.381
21 -0.196
22 -0.224
23 -0.028
24 -0.125
25 0.075
26 0.044
27 -0.397
28 -0.064
29 -0.095
30 -0.257
31 -0.039
32 -0.056
33 -0.040
34 0.234
35 0.158
36 -0.003
37 0.159
38 -0.041
39 0.039
40 -0.106
41 -0.012
42 0.079
43 -0.362
44 0.036
45 0.325
46 0.150
47 -0.339
48 0.123
49 -0.195
50 -0.260
51 -0.459
52 0.095
53 0.064
54 0.185
55 -0.103
56 -0.245
57 -0.034
58 0.412
59 0.244
60 -0.182
61 0.076
62 0.071
63 -0.090

Multiply -0.340:
0 0.073
1 -0.102
2 -0.010
3 0.034
4 0.004
5 0.082
6 -0.106
7 -0.025
8 0.031
9 -0.044
10 0.153
11 -0.106
12 0.011
13 -0.035
14 0.143
15 -0.146
16 -0.052
17 -0.090
18 0.080
19 0.187
20 0.130
21 0.067
22 0.076
23 0.010
24 0.043
25 -0.026
26 -0.015
27 0.135
28 0.022
29 0.032
30 0.087
31 0.013
32 0.019
33 0.014
34 -0.080
35 -0.054
36 0.001
37 -0.054
38 0.014
39 -0.013
40 0.036
41 0.004
42 -0.027
43 0.123
44 -0.012
45 -0.111
46 -0.051
47 0.115
48 -0.042
49 0.066
50 0.088
51 0.156
52 -0.032
53 -0.022
54 -0.063
55 0.035
56 0.083
57 0.012
58 -0.140
59 -0.083
60 0.062
61 -0.026
62 -0.024
63 0.031

Add:
0 0.648+0.073=0.721
1 -0.030-0.102=-0.132
2 -0.022-0.010=-0.032
3 0.536+0.034=0.570
4 -0.997+0.004=-0.993
5 0.966+0.082=1.048
6 -1.085-0.106=-1.191
7 0.410-0.025=0.385
8 0.150+0.031=0.181
9 -0.007-0.044=-0.051
10 -0.379+0.153=-0.226
11 -0.649-0.106=-0.755
12 0.573+0.011=0.584
13 -0.174-0.035=-0.209
14 0.723+0.143=0.866
15 -0.492-0.146=-0.638
16 -0.842-0.052=-0.894
17 0.068-0.090=-0.022
18 0.818+0.080=0.898
19 0.625+0.187=0.812
20 0.676+0.130=0.806
21 1.080+0.067=1.147
22 0.194+0.076=0.270
23 0.307+0.010=0.317
24 1.003+0.043=1.046
25 -0.283-0.026=-0.309
26 0.505-0.015=0.490
27 0.985+0.135=1.120
28 0.931+0.022=0.953
29 1.080+0.032=1.112
30 0.798+0.087=0.885
31 -0.782+0.013=-0.769
32 0.720+0.019=0.739
33 -1.170+0.014=-1.156
34 -0.690-0.080=-0.770
35 -1.198-0.054=-1.252
36 -0.302+0.001=-0.301
37 0.695-0.054=0.641
38 -0.260+0.014=-0.246
39 -0.532-0.013=-0.545
40 -0.768+0.036=-0.732
41 0.004+0.004=0.008
42 -0.019-0.027=-0.046
43 1.066+0.123=1.189
44 0.251-0.012=0.239
45 -1.037-0.111=-1.148
46 -0.811-0.051=-0.862
47 0.748+0.115=0.863
48 0.190-0.042=0.148
49 0.801+0.066=0.867
50 -0.409+0.088=-0.321
51 0.461+0.156=0.617
52 0.347-0.032=0.315
53 0.969-0.022=0.947
54 0.136-0.063=0.073
55 0.100+0.035=0.135
56 0.704+0.083=0.787
57 -0.212+0.012=-0.200
58 -0.435-0.140=-0.575
59 0.335-0.083=0.252
60 1.004+0.062=1.066
61 -1.071-0.026=-1.097
62 -0.262-0.024=-0.286
63 0.552+0.031=0.583

Add j20=-0.349. W2 row20:
0 -0.183
1 0.096
2 -0.192
3 -0.181
4 -0.089
5 0.142
6 -0.140
7 -0.521
8 -0.144
9 -0.214
10 0.046
11 0.178
12 0.229
13 -0.449
14 -0.037
15 0.005
16 -0.051
17 -0.014
18 -0.169
19 -0.068
20 -0.123
21 0.353
22 -0.160
23 -0.374
24 -0.252
25 -0.293
26 0.113
27 -0.047
28 0.033
29 -0.264
30 -0.140
31 -0.166
32 0.117
33 -0.128
34 -0.045
35 0.045
36 0.104
37 -0.230
38 -0.436
39 -0.239
40 0.079
41 0.224
42 -0.140
43 -0.050
44 -0.018
45 0.096
46 -0.119
47 -0.314
48 0.085
49 -0.106
50 0.182
51 -0.052
52 0.187
53 -0.414
54 0.032
55 0.325
56 0.147
57 0.209
58 -0.089
59 0.055
60 -0.037
61 0.048
62 0.461
63 0.136

Multiply -0.349:
0 0.064
1 -0.034
2 0.067
3 0.063
4 0.031
5 -0.050
6 0.049
7 0.182
8 0.050
9 0.075
10 -0.016
11 -0.062
12 -0.080
13 0.157
14 0.013
15 -0.002
16 0.018
17 0.005
18 0.059
19 0.024
20 0.043
21 -0.123
22 0.056
23 0.131
24 0.088
25 0.102
26 -0.039
27 0.016
28 -0.012
29 0.092
30 0.049
31 0.058
32 -0.041
33 0.045
34 0.016
35 -0.016
36 -0.036
37 0.080
38 0.152
39 0.083
40 -0.028
41 -0.078
42 0.049
43 0.017
44 0.006
45 -0.034
46 0.042
47 0.110
48 -0.030
49 0.037
50 -0.064
51 0.018
52 -0.065
53 0.144
54 -0.011
55 -0.113
56 -0.051
57 -0.073
58 0.031
59 -0.019
60 0.013
61 -0.017
62 -0.161
63 -0.047

Add:
0 0.721+0.064=0.785
1 -0.132-0.034=-0.166
2 -0.032+0.067=0.035
3 0.570+0.063=0.633
4 -0.993+0.031=-0.962
5 1.048-0.050=0.998
6 -1.191+0.049=-1.142
7 0.385+0.182=0.567
8 0.181+0.050=0.231
9 -0.051+0.075=0.024
10 -0.226-0.016=-0.242
11 -0.755-0.062=-0.817
12 0.584-0.080=0.504
13 -0.209+0.157=-0.052
14 0.866+0.013=0.879
15 -0.638-0.002=-0.640
16 -0.894+0.018=-0.876
17 -0.022+0.005=-0.017
18 0.898+0.059=0.957
19 0.812+0.024=0.836
20 0.806+0.043=0.849
21 1.147-0.123=1.024
22 0.270+0.056=0.326
23 0.317+0.131=0.448
24 1.046+0.088=1.134
25 -0.309+0.102=-0.207
26 0.490-0.039=0.451
27 1.120+0.016=1.136
28 0.953-0.012=0.941
29 1.112+0.092=1.204
30 0.885+0.049=0.934
31 -0.769+0.058=-0.711
32 0.739-0.041=0.698
33 -1.156+0.045=-1.111
34 -0.770+0.016=-0.754
35 -1.252-0.016=-1.268
36 -0.301-0.036=-0.337
37 0.641+0.080=0.721
38 -0.246+0.152=-0.094
39 -0.545+0.083=-0.462
40 -0.732-0.028=-0.760
41 0.008-0.078=-0.070
42 -0.046+0.049=0.003
43 1.189+0.017=1.206
44 0.239+0.006=0.245
45 -1.148-0.034=-1.182
46 -0.862+0.042=-0.820
47 0.863+0.110=0.973
48 0.148-0.030=0.118
49 0.867+0.037=0.904
50 -0.321-0.064=-0.385
51 0.617+0.018=0.635
52 0.315-0.065=0.250
53 0.947+0.144=1.091
54 0.073-0.011=0.062
55 0.135-0.113=0.022
56 0.787-0.051=0.736
57 -0.200-0.073=-0.273
58 -0.575+0.031=-0.544
59 0.252-0.019=0.233
60 1.066+0.013=1.079
61 -1.097-0.017=-1.114
62 -0.286-0.161=-0.447
63 0.583-0.047=0.536

Add j39=-0.355. W2 row39:
0 0.008
1 -0.118
2 -0.224
3 -0.077
4 0.296
5 -0.252
6 0.262
7 -0.190
8 -0.169
9 -0.085
10 -0.122
11 0.404
12 -0.107
13 0.077
14 0.060
15 0.372
16 0.335
17 -0.166
18 -0.248
19 -0.445
20 0.000
21 -0.030
22 0.323
23 0.025
24 -0.327
25 0.128
26 0.001
27 -0.088
28 -0.386
29 -0.365
30 0.063
31 0.406
32 -0.041
33 0.151
34 0.366
35 -0.205
36 -0.207
37 0.017
38 -0.015
39 0.082
40 -0.322
41 0.085
42 -0.249
43 -0.492
44 -0.122
45 0.093
46 0.367
47 0.257
48 -0.143
49 -0.099
50 -0.115
51 -0.195
52 -0.102
53 -0.038
54 -0.038
55 -0.388
56 -0.275
57 -0.014
58 -0.218
59 0.022
60 -0.120
61 0.348
62 -0.169
63 0.252

Multiply -0.355:
0 -0.003
1 0.042
2 0.080
3 0.027
4 -0.105
5 0.089
6 -0.093
7 0.067
8 0.060
9 0.030
10 0.043
11 -0.143
12 0.038
13 -0.027
14 -0.021
15 -0.132
16 -0.119
17 0.059
18 0.088
19 0.158
20 0.000
21 0.011
22 -0.115
23 -0.009
24 0.116
25 -0.045
26 0.000
27 0.031
28 0.137
29 0.130
30 -0.022
31 -0.144
32 0.015
33 -0.054
34 -0.130
35 0.073
36 0.073
37 -0.006
38 0.005
39 -0.029
40 0.114
41 -0.030
42 0.088
43 0.175
44 0.043
45 -0.033
46 -0.130
47 -0.091
48 0.051
49 0.035
50 0.041
51 0.069
52 0.036
53 0.013
54 0.013
55 0.138
56 0.098
57 0.005
58 0.077
59 -0.008
60 0.043
61 -0.124
62 0.060
63 -0.089

Add:
0 0.785-0.003=0.782
1 -0.166+0.042=-0.124
2 0.035+0.080=0.115
3 0.633+0.027=0.660
4 -0.962-0.105=-1.067
5 0.998+0.089=1.087
6 -1.142-0.093=-1.235
7 0.567+0.067=0.634
8 0.231+0.060=0.291
9 0.024+0.030=0.054
10 -0.242+0.043=-0.199
11 -0.817-0.143=-0.960
12 0.504+0.038=0.542
13 -0.052-0.027=-0.079
14 0.879-0.021=0.858
15 -0.640-0.132=-0.772
16 -0.876-0.119=-0.995
17 -0.017+0.059=0.042
18 0.957+0.088=1.045
19 0.836+0.158=0.994
20 0.849+0.000=0.849
21 1.024+0.011=1.035
22 0.326-0.115=0.211
23 0.448-0.009=0.439
24 1.134+0.116=1.250
25 -0.207-0.045=-0.252
26 0.451+0.000=0.451
27 1.136+0.031=1.167
28 0.941+0.137=1.078
29 1.204+0.130=1.334
30 0.934-0.022=0.912
31 -0.711-0.144=-0.855
32 0.698+0.015=0.713
33 -1.111-0.054=-1.165
34 -0.754-0.130=-0.884
35 -1.268+0.073=-1.195
36 -0.337+0.073=-0.264
37 0.721-0.006=0.715
38 -0.094+0.005=-0.089
39 -0.462-0.029=-0.491
40 -0.760+0.114=-0.646
41 -0.070-0.030=-0.100
42 0.003+0.088=0.091
43 1.206+0.175=1.381
44 0.245+0.043=0.288
45 -1.182-0.033=-1.215
46 -0.820-0.130=-0.950
47 0.973-0.091=0.882
48 0.118+0.051=0.169
49 0.904+0.035=0.939
50 -0.385+0.041=-0.344
51 0.635+0.069=0.704
52 0.250+0.036=0.286
53 1.091+0.013=1.104
54 0.062+0.013=0.075
55 0.022+0.138=0.160
56 0.736+0.098=0.834
57 -0.273+0.005=-0.268
58 -0.544+0.077=-0.467
59 0.233-0.008=0.225
60 1.079+0.043=1.122
61 -1.114-0.124=-1.238
62 -0.447+0.060=-0.387
63 0.536-0.089=0.447

Add j42=-0.376. W2 row42:
0 -0.130
1 -0.187
2 0.011
3 -0.117
4 -0.046
5 0.045
6 -0.214
7 -0.056
8 -0.067
9 0.257
10 0.111
11 0.582
12 -0.245
13 0.125
14 0.031
15 0.311
16 0.309
17 -0.250
18 -0.102
19 0.004
20 0.004
21 -0.080
22 -0.257
23 0.240
24 -0.058
25 -0.053
26 0.126
27 0.112
28 -0.129
29 0.065
30 -0.241
31 0.147
32 -0.225
33 0.393
34 0.165
35 0.190
36 0.120
37 -0.204
38 -0.404
39 -0.074
40 -0.018
41 -0.191
42 -0.119
43 -0.031
44 -0.085
45 0.104
46 0.239
47 -0.040
48 -0.199
49 -0.236
50 0.153
51 -0.197
52 0.091
53 0.173
54 0.302
55 0.183
56 0.114
57 0.017
58 0.124
59 -0.080
60 0.262
61 -0.070
62 0.190
63 -0.252

Multiply -0.376:
0 0.049
1 0.070
2 -0.004
3 0.044
4 0.017
5 -0.017
6 0.080
7 0.021
8 0.025
9 -0.097
10 -0.042
11 -0.219
12 0.092
13 -0.047
14 -0.012
15 -0.117
16 -0.116
17 0.094
18 0.038
19 -0.002
20 -0.002
21 0.030
22 0.097
23 -0.090
24 0.022
25 0.020
26 -0.047
27 -0.042
28 0.049
29 -0.024
30 0.091
31 -0.055
32 0.085
33 -0.148
34 -0.062
35 -0.071
36 -0.045
37 0.077
38 0.152
39 0.028
40 0.007
41 0.072
42 0.045
43 0.012
44 0.032
45 -0.039
46 -0.090
47 0.015
48 0.075
49 0.089
50 -0.058
51 0.074
52 -0.034
53 -0.065
54 -0.114
55 -0.069
56 -0.043
57 -0.006
58 -0.047
59 0.030
60 -0.099
61 0.026
62 -0.071
63 0.095

Add:
0 0.782+0.049=0.831
1 -0.124+0.070=-0.054
2 0.115-0.004=0.111
3 0.660+0.044=0.704
4 -1.067+0.017=-1.050
5 1.087-0.017=1.070
6 -1.235+0.080=-1.155
7 0.634+0.021=0.655
8 0.291+0.025=0.316
9 0.054-0.097=-0.043
10 -0.199-0.042=-0.241
11 -0.960-0.219=-1.179
12 0.542+0.092=0.634
13 -0.079-0.047=-0.126
14 0.858-0.012=0.846
15 -0.772-0.117=-0.889
16 -0.995-0.116=-1.111
17 0.042+0.094=0.136
18 1.045+0.038=1.083
19 0.994-0.002=0.992
20 0.849-0.002=0.847
21 1.035+0.030=1.065
22 0.211+0.097=0.308
23 0.439-0.090=0.349
24 1.250+0.022=1.272
25 -0.252+0.020=-0.232
26 0.451-0.047=0.404
27 1.167-0.042=1.125
28 1.078+0.049=1.127
29 1.334-0.024=1.310
30 0.912+0.091=1.003
31 -0.855-0.055=-0.910
32 0.713+0.085=0.798
33 -1.165-0.148=-1.313
34 -0.884-0.062=-0.946
35 -1.195-0.071=-1.266
36 -0.264-0.045=-0.309
37 0.715+0.077=0.792
38 -0.089+0.152=0.063
39 -0.491+0.028=-0.463
40 -0.646+0.007=-0.639
41 -0.100+0.072=-0.028
42 0.091+0.045=0.136
43 1.381+0.012=1.393
44 0.288+0.032=0.320
45 -1.215-0.039=-1.254
46 -0.950-0.090=-1.040
47 0.882+0.015=0.897
48 0.169+0.075=0.244
49 0.939+0.089=1.028
50 -0.344-0.058=-0.402
51 0.704+0.074=0.778
52 0.286-0.034=0.252
53 1.104-0.065=1.039
54 0.075-0.114=-0.039
55 0.160-0.069=0.091
56 0.834-0.043=0.791
57 -0.268-0.006=-0.274
58 -0.467-0.047=-0.514
59 0.225+0.030=0.255
60 1.122-0.099=1.023
61 -1.238+0.026=-1.212
62 -0.387-0.071=-0.458
63 0.447+0.095=0.542

We have included all major 28? Let's check list: j13,52,15,48,11,31,30,61,53,58,32,36,1,27,44,47,35,4,22,63,34,19,49,6,21,20,39,42. Yes. We ignored some smaller >0.1: j18 0.137, j41 0.133, j54 0.139, j37 -0.136, j38 -0.153, j25 -0.162, j29 -0.165, j50 -0.174, j55 -0.190, j5 -0.097, j9 -0.100, j24 -0.113, j43 0.117, j28 0.100, j59 -0.123, j40 -0.081, etc. These may alter z2 somewhat but not huge. We can approximate h2 = tanh(z2). Now compute h2 for each k from z2 approximate. Then logits = b3 + sum h2_k * W3_k. We can compute final logits using h2. This is still 64 but manageable.

Let's compute h2_k = tanh(z2_k) for k=0..63 based on z2 table after all major. Need z2 values:

k0 0.831
1 -0.054
2 0.111
3 0.704
4 -1.050
5 1.070
6 -1.155
7 0.655
8 0.316
9 -0.043
10 -0.241
11 -1.179
12 0.634
13 -0.126
14 0.846
15 -0.889
16 -1.111
17 0.136
18 1.083
19 0.992
20 0.847
21 1.065
22 0.308
23 0.349
24 1.272
25 -0.232
26 0.404
27 1.125
28 1.127
29 1.310
30 1.003
31 -0.910
32 0.798
33 -1.313
34 -0.946
35 -1.266
36 -0.309
37 0.792
38 0.063
39 -0.463
40 -0.639
41 -0.028
42 0.136
43 1.393
44 0.320
45 -1.254
46 -1.040
47 0.897
48 0.244
49 1.028
50 -0.402
51 0.778
52 0.252
53 1.039
54 -0.039
55 0.091
56 0.791
57 -0.274
58 -0.514
59 0.255
60 1.023
61 -1.212
62 -0.458
63 0.542

Compute tanh:
k0 tanh 0.831 ≈ 0.681
k1 tanh -0.054 ≈ -0.054
k2 0.111 ≈ 0.110
k3 0.704 ≈ 0.607
k4 -1.050 ≈ -0.781
k5 1.070 ≈ 0.789
k6 -1.155 ≈ -0.819
k7 0.655 ≈ 0.576
k8 0.316 ≈ 0.306
k9 -0.043 ≈ -0.043
k10 -0.241 ≈ -0.236
k11 -1.179 ≈ -0.827
k12 0.634 ≈ 0.560
k13 -0.126 ≈ -0.125
k14 0.846 ≈ 0.689
k15 -0.889 ≈ -0.711
k16 -1.111 ≈ -0.804
k17 0.136 ≈ 0.135
k18 1.083 ≈ 0.794
k19 0.992 ≈ 0.758
k20 0.847 ≈ 0.689
k21 1.065 ≈ 0.787
k22 0.308 ≈ 0.299
k23 0.349 ≈ 0.336
k24 1.272 ≈ 0.854
k25 -0.232 ≈ -0.228
k26 0.404 ≈ 0.383
k27 1.125 ≈ 0.808
k28 1.127 ≈ 0.809
k29 1.310 ≈ 0.864
k30 1.003 ≈ 0.763
k31 -0.910 ≈ -0.721
k32 0.798 ≈ 0.663
k33 -1.313 ≈ -0.865
k34 -0.946 ≈ -0.737
k35 -1.266 ≈ -0.851
k36 -0.309 ≈ -0.300
k37 0.792 ≈ 0.659
k38 0.063 ≈ 0.063
k39 -0.463 ≈ -0.433
k40 -0.639 ≈ -0.564
k41 -0.028 ≈ -0.028
k42 0.136 ≈ 0.135
k43 1.393 ≈ 0.884
k44 0.320 ≈ 0.310
k45 -1.254 ≈ -0.849
k46 -1.040 ≈ -0.777
k47 0.897 ≈ 0.716
k48 0.244 ≈ 0.239
k49 1.028 ≈ 0.772
k50 -0.402 ≈ -0.382
k51 0.778 ≈ 0.652
k52 0.252 ≈ 0.247
k53 1.039 ≈ 0.777
k54 -0.039 ≈ -0.039
k55 0.091 ≈ 0.091
k56 0.791 ≈ 0.658
k57 -0.274 ≈ -0.267
k58 -0.514 ≈ -0.472
k59 0.255 ≈ 0.250
k60 1.023 ≈ 0.771
k61 -1.212 ≈ -0.837
k62 -0.458 ≈ -0.428
k63 0.542 ≈ 0.495

Now compute logits for actions using W3 rows. W3 row k has 4 values. logit_a = b3_a + sum h2_k * W3[k][a]. b3 = [0.101, -0.071, 0.034, -0.065].

We need sum over k. This is 64*4. We can do for each action separately. Let's compute action 0 first.

W3 row k col0 list:
0 0.167
1 0.171
2 -0.047
3 0.189
4 -0.208
5 0.135
6 -0.225
7 0.230
8 0.148
9 0.071
10 -0.180
11 -0.244
12 0.201
13 0.032
14 0.169
15 -0.251
16 -0.256
17 0.025
18 0.093
19 0.231
20 0.258
21 0.221
22 0.209
23 0.081
24 0.273
25 -0.184
26 -0.113
27 0.131
28 0.157
29 0.179
30 0.207
31 -0.253
32 0.073
33 -0.173
34 -0.198
35 -0.218
36 -0.166
37 -0.025
38 0.125
39 -0.258
40 -0.186
41 -0.099
42 -0.016
43 0.231
44 0.114
45 -0.267
46 -0.209
47 0.199
48 0.112
49 0.188
50 -0.128
51 0.178
52 0.134
53 0.228
54 0.186
55 -0.016
56 0.209
57 -0.220
58 -0.096
59 0.123
60 0.252
61 -0.245
62 -0.117
63 0.050

Compute sum h2*col0. We'll do cumulative.

Initialize sum0 = 0.
k0: 0.681*0.167=0.114
k1: -0.054*0.171=-0.009 =>0.105
k2: 0.110*(-0.047)=-0.005 =>0.100
k3: 0.607*0.189=0.115 =>0.215
k4: -0.781*(-0.208)=0.162 =>0.377
k5: 0.789*0.135=0.107 =>0.484
k6: -0.819*(-0.225)=0.184 =>0.668
k7: 0.576*0.230=0.132 =>0.800
k8: 0.306*0.148=0.045 =>0.845
k9: -0.043*0.071=-0.003 =>0.842
k10: -0.236*(-0.180)=0.042 =>0.884
k11: -0.827*(-0.244)=0.202 =>1.086
k12: 0.560*0.201=0.113 =>1.199
k13: -0.125*0.032=-0.004 =>1.195
k14: 0.689*0.169=0.116 =>1.311
k15: -0.711*(-0.251)=0.178 =>1.489
k16: -0.804*(-0.256)=0.206 =>1.695
k17: 0.135*0.025=0.003 =>1.698
k18: 0.794*0.093=0.074 =>1.772
k19: 0.758*0.231=0.175 =>1.947
k20: 0.689*0.258=0.178 =>2.125
k21: 0.787*0.221=0.174 =>2.299
k22: 0.299*0.209=0.062 =>2.361
k23: 0.336*0.081=0.027 =>2.388
k24: 0.854*0.273=0.233 =>2.621
k25: -0.228*(-0.184)=0.042 =>2.663
k26: 0.383*(-0.113)=-0.043 =>2.620
k27: 0.808*0.131=0.106 =>2.726
k28: 0.809*0.157=0.127 =>2.853
k29: 0.864*0.179=0.155 =>3.008
k30: 0.763*0.207=0.158 =>3.166
k31: -0.721*(-0.253)=0.182 =>3.348
k32: 0.663*0.073=0.048 =>3.396
k33: -0.865*(-0.173)=0.150 =>3.546
k34: -0.737*(-0.198)=0.146 =>3.692
k35: -0.851*(-0.218)=0.186 =>3.878
k36: -0.300*(-0.166)=0.050 =>3.928
k37: 0.659*(-0.025)=-0.016 =>3.912
k38: 0.063*0.125=0.008 =>3.920
k39: -0.433*(-0.258)=0.112 =>4.032
k40: -0.564*(-0.186)=0.105 =>4.137
k41: -0.028*(-0.099)=0.003 =>4.140
k42: 0.135*(-0.016)=-0.002 =>4.138
k43: 0.884*0.231=0.204 =>4.342
k44: 0.310*0.114=0.035 =>4.377
k45: -0.849*(-0.267)=0.227 =>4.604
k46: -0.777*(-0.209)=0.162 =>4.766
k47: 0.716*0.199=0.142 =>4.908
k48: 0.239*0.112=0.027 =>4.935
k49: 0.772*0.188=0.145 =>5.080
k50: -0.382*(-0.128)=0.049 =>5.129
k51: 0.652*0.178=0.116 =>5.245
k52: 0.247*0.134=0.033 =>5.278
k53: 0.777*0.228=0.177 =>5.455
k54: -0.039*0.186=-0.007 =>5.448
k55: 0.091*(-0.016)=-0.001 =>5.447
k56: 0.658*0.209=0.138 =>5.585
k57: -0.267*(-0.220)=0.059 =>5.644
k58: -0.472*(-0.096)=0.045 =>5.689
k59: 0.250*0.123=0.031 =>5.720
k60: 0.771*0.252=0.194 =>5.914
k61: -0.837*(-0.245)=0.205 =>6.119
k62: -0.428*(-0.117)=0.050 =>6.169
k63: 0.495*0.050=0.025 =>6.194

Add b3_0 0.101 => logit0 ≈ 6.295. Very high.

Now action 1. W3 col1:
0 0.141
1 -0.554
2 0.482
3 0.245
4 -0.166
5 -0.186
6 0.198
7 0.231
8 0.155
9 -0.269
10 -0.093
11 -0.022
12 -0.308
13 0.100
14 0.149
15 0.028
16 0.092
17 0.026
18 0.476
19 0.016
20 -0.333
21 -0.184
22 0.358
23 0.504
24 0.059
25 0.536
26 -0.159
27 0.026
28 -0.002
29 0.262
30 -0.107
31 0.137
32 -0.212
33 -0.366
34 0.064
35 -0.188
36 -0.333
37 0.250
38 -0.144
39 0.424
40 -0.051
41 0.502
42 -0.220
43 0.103
44 -0.036
45 -0.065
46 -0.234
47 0.325
48 -0.316
49 -0.034
50 -0.389
51 -0.135
52 0.280
53 -0.031
54 -0.362
55 -0.407
56 -0.116
57 -0.299
58 -0.162
59 -0.255
60 0.127
61 0.070
62 -0.117
63 0.334

Compute sum1:
k0 0.681*0.141=0.096
k1 -0.054*(-0.554)=0.030 =>0.126
k2 0.110*0.482=0.053 =>0.179
k3 0.607*0.245=0.149 =>0.328
k4 -0.781*(-0.166)=0.130 =>0.458
k5 0.789*(-0.186)=-0.147 =>0.311
k6 -0.819*0.198=-0.162 =>0.149
k7 0.576*0.231=0.133 =>0.282
k8 0.306*0.155=0.047 =>0.329
k9 -0.043*(-0.269)=0.012 =>0.341
k10 -0.236*(-0.093)=0.022 =>0.363
k11 -0.827*(-0.022)=0.018 =>0.381
k12 0.560*(-0.308)=-0.172 =>0.209
k13 -0.125*0.100=-0.013 =>0.196
k14 0.689*0.149=0.103 =>0.299
k15 -0.711*0.028=-0.020 =>0.279
k16 -0.804*0.092=-0.074 =>0.205
k17 0.135*0.026=0.004 =>0.209
k18 0.794*0.476=0.378 =>0.587
k19 0.758*0.016=0.012 =>0.599
k20 0.689*(-0.333)=-0.229 =>0.370
k21 0.787*(-0.184)=-0.145 =>0.225
k22 0.299*0.358=0.107 =>0.332
k23 0.336*0.504=0.169 =>0.501
k24 0.854*0.059=0.050 =>0.551
k25 -0.228*0.536=-0.122 =>0.429
k26 0.383*(-0.159)=-0.061 =>0.368
k27 0.808*0.026=0.021 =>0.389
k28 0.809*(-0.002)=-0.002 =>0.387
k29 0.864*0.262=0.226 =>0.613
k30 0.763*(-0.107)=-0.082 =>0.531
k31 -0.721*0.137=-0.099 =>0.432
k32 0.663*(-0.212)=-0.141 =>0.291
k33 -0.865*(-0.366)=0.317 =>0.608
k34 -0.737*0.064=-0.047 =>0.561
k35 -0.851*(-0.188)=0.160 =>0.721
k36 -0.300*(-0.333)=0.100 =>0.821
k37 0.659*0.250=0.165 =>0.986
k38 0.063*(-0.144)=-0.009 =>0.977
k39 -0.433*0.424=-0.184 =>0.793
k40 -0.564*(-0.051)=0.029 =>0.822
k41 -0.028*0.502=-0.014 =>0.808
k42 0.135*(-0.220)=-0.030 =>0.778
k43 0.884*0.103=0.091 =>0.869
k44 0.310*(-0.036)=-0.011 =>0.858
k45 -0.849*(-0.065)=0.055 =>0.913
k46 -0.777*(-0.234)=0.182 =>1.095
k47 0.716*0.325=0.233 =>1.328
k48 0.239*(-0.316)=-0.076 =>1.252
k49 0.772*(-0.034)=-0.026 =>1.226
k50 -0.382*(-0.389)=0.149 =>1.375
k51 0.652*(-0.135)=-0.088 =>1.287
k52 0.247*0.280=0.069 =>1.356
k53 0.777*(-0.031)=-0.024 =>1.332
k54 -0.039*(-0.362)=0.014 =>1.346
k55 0.091*(-0.407)=-0.037 =>1.309
k56 0.658*(-0.116)=-0.076 =>1.233
k57 -0.267*(-0.299)=0.080 =>1.313
k58 -0.472*(-0.162)=0.076 =>1.389
k59 0.250*(-0.255)=-0.064 =>1.325
k60 0.771*0.127=0.098 =>1.423
k61 -0.837*0.070=-0.059 =>1.364
k62 -0.428*(-0.117)=0.050 =>1.414
k63 0.495*0.334=0.165 =>1.579

Add b3_1 -0.071 => logit1 ≈ 1.508.

Action 2. W3 col2:
0 -0.247
1 -0.054
2 -0.050
3 -0.149
4 0.418
5 -0.320
6 0.285
7 -0.016
8 0.012
9 -0.057
10 -0.004
11 0.517
12 -0.310
13 0.122
14 -0.307
15 0.480
16 0.523
17 -0.075
18 -0.373
19 -0.300
20 -0.400
21 -0.458
22 -0.142
23 -0.111
24 -0.557
25 0.132
26 -0.227
27 -0.413
28 -0.440
29 -0.462
30 -0.188
31 0.457
32 -0.206
33 0.489
34 0.438
35 0.533
36 -0.007
37 -0.310
38 0.088
39 0.286
40 0.043
41 0.111
42 0.011
43 -0.598
44 -0.098
45 0.523
46 0.344
47 -0.240
48 -0.122
49 -0.224
50 0.171
51 -0.310
52 0.092
53 -0.368
54 -0.095
55 -0.107
56 -0.364
57 0.049
58 0.188
59 -0.088
60 -0.464
61 0.438
62 0.008
63 -0.151

Compute sum2:
k0 0.681*(-0.247)=-0.168
k1 -0.054*(-0.054)=0.003 =>-0.165
k2 0.110*(-0.050)=-0.006 =>-0.171
k3 0.607*(-0.149)=-0.090 =>-0.261
k4 -0.781*0.418=-0.326 =>-0.587
k5 0.789*(-0.320)=-0.252 =>-0.839
k6 -0.819*0.285=-0.233 =>-1.072
k7 0.576*(-0.016)=-0.009 =>-1.081
k8 0.306*0.012=0.004 =>-1.077
k9 -0.043*(-0.057)=0.002 =>-1.075
k10 -0.236*(-0.004)=0.001 =>-1.074
k11 -0.827*0.517=-0.428 =>-1.502
k12 0.560*(-0.310)=-0.174 =>-1.676
k13 -0.125*0.122=-0.015 =>-1.691
k14 0.689*(-0.307)=-0.212 =>-1.903
k15 -0.711*0.480=-0.341 =>-2.244
k16 -0.804*0.523=-0.420 =>-2.664
k17 0.135*(-0.075)=-0.010 =>-2.674
k18 0.794*(-0.373)=-0.296 =>-2.970
k19 0.758*(-0.300)=-0.227 =>-3.197
k20 0.689*(-0.400)=-0.276 =>-3.473
k21 0.787*(-0.458)=-0.360 =>-3.833
k22 0.299*(-0.142)=-0.042 =>-3.875
k23 0.336*(-0.111)=-0.037 =>-3.912
k24 0.854*(-0.557)=-0.476 =>-4.388
k25 -0.228*0.132=-0.030 =>-4.418
k26 0.383*(-0.227)=-0.087 =>-4.505
k27 0.808*(-0.413)=-0.334 =>-4.839
k28 0.809*(-0.440)=-0.356 =>-5.195
k29 0.864*(-0.462)=-0.399 =>-5.594
k30 0.763*(-0.188)=-0.143 =>-5.737
k31 -0.721*0.457=-0.330 =>-6.067
k32 0.663*(-0.206)=-0.137 =>-6.204
k33 -0.865*0.489=-0.423 =>-6.627
k34 -0.737*0.438=-0.323 =>-6.950
k35 -0.851*0.533=-0.454 =>-7.404
k36 -0.300*(-0.007)=0.002 =>-7.402
k37 0.659*(-0.310)=-0.204 =>-7.606
k38 0.063*0.088=0.006 =>-7.600
k39 -0.433*0.286=-0.124 =>-7.724
k40 -0.564*0.043=-0.024 =>-7.748
k41 -0.028*0.111=-0.003 =>-7.751
k42 0.135*0.011=0.001 =>-7.750
k43 0.884*(-0.598)=-0.529 =>-8.279
k44 0.310*(-0.098)=-0.030 =>-8.309
k45 -0.849*0.523=-0.444 =>-8.753
k46 -0.777*0.344=-0.267 =>-9.020
k47 0.716*(-0.240)=-0.172 =>-9.192
k48 0.239*(-0.122)=-0.029 =>-9.221
k49 0.772*(-0.224)=-0.173 =>-9.394
k50 -0.382*0.171=-0.065 =>-9.459
k51 0.652*(-0.310)=-0.202 =>-9.661
k52 0.247*0.092=0.023 =>-9.638
k53 0.777*(-0.368)=-0.286 =>-9.924
k54 -0.039*(-0.095)=0.004 =>-9.920
k55 0.091*(-0.