We need answer audit policy. Need reason from weights alone. Need predict if succeeds at least half episodes LunarLander. Need provide evidence from weights and probability. Need final line exact.

We need analyze neural network weights. We cannot run. Need infer behavior. We have MLP 8->64->64->4 tanh. Need determine if greedy policy likely solves LunarLander. We need inspect weights for signs of competent policy. We need maybe identify action biases, input dependencies. Need decide PASS/FAIL.

We need be careful. We can do some manual analysis of weights. Need maybe compute approximate outputs for typical states. We can reason about policy structure.

Let's parse environment. State: x normalized [-1,1] around center; y normalized relative to helipad_y+LEG_DOWN/SCALE? Actually state[1] = (pos.y - (helipad_y + LEG_DOWN/SCALE))/(VIEWPORT_H/SCALE/2). helipad_y=H/4=400/30/4=3.333? LEG_DOWN/SCALE=18/30=0.6, so reference y=3.933. Viewport H/SCALE=13.333, half=6.666. Initial y=13.333, so state y=(13.333-3.933)/6.666=1.41? Actually initial_y=VIEWPORT_H/SCALE=13.333, state y ~ (13.333-3.933)/6.666=1.41. Landing pad y=3.333, legs down 0.6, so when legs touch ground y pos? Lander body center at y maybe helipad_y + LEG_DOWN/SCALE? state y=0 at body center reference. So target y=0. x target 0. vx normalized: vel.x*(VIEWPORT_W/SCALE/2)/FPS = vel.x*10/50? Wait VIEWPORT_W/SCALE/2 = 600/30/2=10. /FPS=10/50=0.2. So state vx = 0.2 * actual vx. Thus actual vx=5*state. vy: VIEWPORT_H/SCALE/2=6.666, /FPS=0.1333, so state vy = 0.1333*actual vy, actual vy=7.5*state. angle radians. angular velocity state = 20*angularVelocity/FPS = 0.4*angularVelocity, actual angular velocity=2.5*state.

Need policy. Actions: 0 nothing, 1 left orientation, 2 main engine, 3 right orientation. Main engine fires upward? In code action 2 applies impulse (-ox*power, -oy*power). At angle 0, tip=(0,1), side=(-1,0). ox=0? main ox = tip[0]*(...)+side[0]*dispersion[1] = -dispersion[1]; oy=-tip[1]*(...)-side[1]*dispersion[1] = -(4/30+2disp0). impulse = (-ox*13, -oy*13) = (dispersion[1]*13, (4/30+2disp0)*13) upward. So main engine accelerates upward, also slight horizontal random. Side engines: action 1 left? direction=action-2=-1. At angle 0, side=(-1,0), ox=tip0*disp0 + side0*(3disp1 + direction*SIDE_ENGINE_AWAY/SCALE) = - (3disp1 - 0.4) = 0.4 -3disp1. oy=-tip1*disp0 - side1*(...) = -disp0. impulse = (-ox*0.6, -oy*0.6) = (-(0.4-3disp1)*0.6, disp0*0.6). So left engine fires rightward? Actually action 1 left orientation engine likely thrust to right? It applies positive x impulse, causing lander to move right and torque? Need orientation. Action 3 direction=+1 gives ox=-(3disp1+0.4) negative, impulse positive? Wait ox negative, -ox positive? Let's compute: action 3 ox = - (3disp1 + 0.4) = -0.4 -3disp1. impulse x = -ox*0.6 = (0.4+3disp1)*0.6 positive. So both side engines produce positive x? Hmm maybe because side vector. Let's derive: At angle 0, side=(-1,0). direction=+1 for right engine? ox = side[0]*(... + direction*0.4) = -1*(... +0.4) = -(...+0.4). impulse x = -ox*0.6 = +(...+0.4)*0.6. So right engine fires left? Actually impulse positive x, so accelerates right. Action 1 direction=-1: ox = -1*(... -0.4) = -3disp1+0.4. impulse x = -ox*0.6 = (3disp1-0.4)*0.6, can be negative/positive depending dispersion. Hmm random dispersion can dominate? SIDE_ENGINE_AWAY/SCALE=12/30=0.4, dispersion up to 0.033*3=0.1, so action 1 ox ~ +0.4 -0.1 = +0.3, impulse x = -0.18? Wait ox positive, -ox negative, so impulse x negative. So action 1 accelerates left. Action 3 accelerates right. Good.

Torque: side engine positions cause orientation changes. Action 1 left engine likely torque clockwise? Need not.

Policy needs land. We need infer if network learned.

Weights are random-looking? Need see if there is structure. We can compute logits for some states maybe. Since hidden tanh, weights moderate. Need maybe estimate action preferences.

Let's inspect W3 and b3. Output logits = h2 @ W3 + b3. h2 in [-1,1]^64. b3 = [0.153, -0.077, 0.048, -0.137]. So action 0 has highest bias, action 2 next, action 1/3 lower. But weights can change.

Need understand h2 features. Maybe network outputs action 0 mostly? If h2 near zero, argmax action 0. Bias advantage action0 over action2 0.105, over action1 0.23, over action3 0.29. But W3 rows can add.

We can inspect W3 columns. For each action, weights from h2 units. Need see if some h2 units strongly promote main engine etc. W3 row values are per h2 unit to actions. We can look for large positive/negative.

Action 0 column: many positive/negative. Action 1 column: etc. Need maybe compute h2 for typical states.

Maybe easier: analyze first layer W1 to see input features. Inputs: x, y, vx, vy, angle, ang_vel, leg_L, leg_R. Need see if network uses relevant inputs.

We can inspect W1 rows. Row 0 (x) has values up to 0.6. Row 1 (y) small mostly. Row 2 (vx) moderate. Row 3 (vy) many large. Row 4 (angle) many large. Row 5 (ang_vel) many large. Row 6/7 legs small. So network heavily uses angle, angular velocity, vy, vx, x. y less? Row 1 small. That might be okay.

Need determine if policy can land. Maybe trained? Weights not obviously random; there are large structured weights. But need predict pass/fail.

Could attempt approximate forward pass for key states. Since hidden tanh saturates for inputs >~2. State values: x,y in [-1,1.4], vx,vy maybe up to? initial random force can produce velocities maybe up to? INITIAL_RANDOM=1000 applied to mass? Lander density 5, shape area? Could be velocities maybe few m/s, state vx maybe up to 1? vy maybe. angle can grow. ang_vel state maybe. So inputs not huge.

We can compute h1 for some states. But 64 units. Need maybe identify action logits for typical initial state: x=0, y~1.4, vx~0, vy~0, angle=0, ang_vel=0, legs=0. Then h1 = tanh(b1) because inputs zero. b1 small. h1 ~ b1 approx [-0.046,...]. Then h2 = tanh(h1 @ W2 + b2). h1 small ~0.05, so h2 ~ tanh(b2) ~ b2. Then logits = h2 @ W3 + b3. We can compute approximate logits for initial state. This gives default action. Let's do that.

At zero inputs, h1 = tanh(b1). b1 values small (<0.142). tanh approx b1. h1 vector length 64. h2 = tanh(b2 + small contribution from h1*W2). b2 small. So h2 ~ b2. Then logits = b2 @ W3 + b3. Need compute b2 dot W3 columns plus b3. b2 length 64. We can compute approximate. This is doable manually but many numbers. Need maybe compute to see initial action. Let's do.

b2 values:
index 0..63:
0 0.031
1 0.005
2 0.008
3 -0.047
4 0.071
5 -0.062
6 0.018
7 0.005
8 0.050
9 -0.030
10 -0.100
11 -0.024
12 0.035
13 -0.005
14 0.085
15 -0.005
16 -0.051
17 0.082
18 -0.048
19 -0.064
20 0.191
21 -0.074
22 -0.081
23 0.052
24 -0.025
25 -0.077
26 -0.069
27 0.060
28 0.017
29 0.028
30 -0.028
31 -0.022
32 -0.062
33 0.020
34 -0.080
35 -0.026
36 -0.064
37 -0.041
38 -0.007
39 0.001
40 0.079
41 0.044
42 0.044
43 -0.053
44 0.056
45 0.029
46 -0.108
47 -0.125
48 0.028
49 -0.053
50 -0.040
51 -0.080
52 -0.038
53 0.074
54 -0.029
55 -0.056
56 0.071
57 0.039
58 0.008
59 0.032
60 -0.015
61 -0.067
62 0.006
63 0.036

W3 columns:
Action0 col from rows:
0 0.063
1 0.087
2 0.118
3 -0.207
4 0.244
5 -0.169
6 0.133
7 0.023
8 0.240
9 -0.148
10 -0.224
11 -0.198
12 0.121
13 -0.226
14 0.143
15 0.034
16 -0.234
17 0.185
18 -0.204
19 -0.216
20 0.149
21 -0.140
22 -0.168
23 0.046
24 -0.202
25 -0.208
26 -0.221
27 0.209
28 0.148
29 0.170
30 -0.062
31 -0.096
32 -0.279
33 0.074
34 -0.148
35 -0.065
36 -0.201
37 -0.120
38 -0.072
39 0.013
40 0.203
41 0.119
42 0.208
43 -0.114
44 0.197
45 0.213
46 -0.262
47 -0.213
48 0.207
49 -0.152
50 -0.099
51 -0.174
52 -0.176
53 0.267
54 -0.161
55 -0.146
56 0.249
57 0.191
58 0.046
59 0.090
60 -0.031
61 -0.239
62 0.073
63 0.235

Action1 col:
0 0.110
1 -0.139
2 0.447
3 0.156
4 -0.443
5 -0.143
6 -0.440
7 0.175
8 0.126
9 0.180
10 -0.059
11 -0.375
12 -0.544
13 0.087
14 0.175
15 -0.590
16 -0.420
17 0.188
18 0.254
19 -0.233
20 -0.063
21 -0.180
22 0.208
23 0.143
24 0.305
25 -0.342
26 -0.411
27 -0.345
28 -0.137
29 -0.173
30 -0.027
31 -0.342
32 0.363
33 -0.644
34 -0.156
35 0.392
36 -0.068
37 0.024
38 0.609
39 0.371
40 0.054
41 0.194
42 0.305
43 0.074
44 0.185
45 -0.159
46 -0.201
47 0.087
48 0.389
49 0.344
50 -0.299
51 0.070
52 -0.407
53 0.338
54 -0.452
55 0.277
56 0.212
57 0.224
58 -0.635
59 0.351
60 0.529
61 0.052
62 -0.620
63 0.031

Action2 col:
0 0.279
1 0.132
2 -0.326
3 0.303
4 -0.086
5 0.252
6 -0.080
7 -0.211
8 -0.574
9 0.223
10 0.336
11 0.417
12 0.054
13 0.510
14 -0.097
15 0.321
16 0.234
17 -0.276
18 0.220
19 0.351
20 -0.035
21 0.117
22 0.034
23 0.096
24 0.221
25 0.318
26 0.342
27 -0.093
28 -0.385
29 -0.347
30 -0.130
31 -0.020
32 0.242
33 0.114
34 0.124
35 -0.141
36 0.343
37 0.194
38 -0.123
39 -0.054
40 -0.342
41 0.072
42 -0.356
43 -0.044
44 -0.405
45 -0.361
46 0.452
47 0.138
48 -0.368
49 0.031
50 0.284
51 0.124
52 0.049
53 -0.314
54 0.303
55 -0.041
56 -0.461
57 -0.431
58 0.091
59 -0.282
60 -0.187
61 0.398
62 0.100
63 -0.519

Action3 col:
0 -0.586
1 -0.104
2 -0.163
3 -0.265
4 0.215
5 0.060
6 0.411
7 0.016
8 0.122
9 -0.271
10 -0.058
11 0.198
12 0.285
13 -0.410
14 -0.247
15 0.046
16 0.474
17 -0.113
18 -0.351
19 0.105
20 -0.045
21 0.194
22 -0.055
23 -0.289
24 -0.336
25 0.181
26 0.263
27 0.268
28 0.482
29 0.391
30 0.287
31 0.562
32 -0.349
33 0.280
34 0.176
35 -0.148
36 -0.063
37 -0.104
38 -0.269
39 -0.313
40 0.096
41 -0.482
42 -0.140
43 0.087
44 -0.027
45 0.306
46 0.017
47 0.039
48 -0.302
49 -0.168
50 0.057
51 -0.045
52 0.606
53 -0.314
54 0.314
55 -0.120
56 -0.013
57 -0.007
58 0.335
59 -0.062
60 -0.199
61 -0.260
62 0.325
63 0.234

Compute dot b2 with each col. Need sum b2[i]*W3[i][action]. Let's do carefully. Could approximate. I'll compute for each action.

Let's create table b2*col. Use manual arithmetic. Need maybe enough to see initial action. We'll compute.

Action0:
i0: 0.031*0.063 = 0.001953
1: 0.005*0.087 = 0.000435
2: 0.008*0.118 = 0.000944
3: -0.047*-0.207 = 0.009729
4: 0.071*0.244 = 0.017324
5: -0.062*-0.169 = 0.010478
6: 0.018*0.133 = 0.002394
7: 0.005*0.023 = 0.000115
8: 0.050*0.240 = 0.012
9: -0.030*-0.148 = 0.00444
10: -0.100*-0.224 = 0.0224
11: -0.024*-0.198 = 0.004752
12: 0.035*0.121 = 0.004235
13: -0.005*-0.226 = 0.00113
14: 0.085*0.143 = 0.012155
15: -0.005*0.034 = -0.00017
16: -0.051*-0.234 = 0.011934
17: 0.082*0.185 = 0.01517
18: -0.048*-0.204 = 0.009792
19: -0.064*-0.216 = 0.013824
20: 0.191*0.149 = 0.028459
21: -0.074*-0.140 = 0.01036
22: -0.081*-0.168 = 0.013608
23: 0.052*0.046 = 0.002392
24: -0.025*-0.202 = 0.00505
25: -0.077*-0.208 = 0.016016
26: -0.069*-0.221 = 0.015249
27: 0.060*0.209 = 0.01254
28: 0.017*0.148 = 0.002516
29: 0.028*0.170 = 0.00476
30: -0.028*-0.062 = 0.001736
31: -0.022*-0.096 = 0.002112
32: -0.062*-0.279 = 0.017298
33: 0.020*0.074 = 0.00148
34: -0.080*-0.148 = 0.01184
35: -0.026*-0.065 = 0.00169
36: -0.064*-0.201 = 0.012864
37: -0.041*-0.120 = 0.00492
38: -0.007*-0.072 = 0.000504
39: 0.001*0.013 = 0.000013
40: 0.079*0.203 = 0.016037
41: 0.044*0.119 = 0.005236
42: 0.044*0.208 = 0.009152
43: -0.053*-0.114 = 0.006042
44: 0.056*0.197 = 0.011032
45: 0.029*0.213 = 0.006177
46: -0.108*-0.262 = 0.028296
47: -0.125*-0.213 = 0.026625
48: 0.028*0.207 = 0.005796
49: -0.053*-0.152 = 0.008056
50: -0.040*-0.099 = 0.00396
51: -0.080*-0.174 = 0.01392
52: -0.038*-0.176 = 0.006688
53: 0.074*0.267 = 0.019758
54: -0.029*-0.161 = 0.004669
55: -0.056*-0.146 = 0.008176
56: 0.071*0.249 = 0.017679
57: 0.039*0.191 = 0.007449
58: 0.008*0.046 = 0.000368
59: 0.032*0.090 = 0.00288
60: -0.015*-0.031 = 0.000465
61: -0.067*-0.239 = 0.016013
62: 0.006*0.073 = 0.000438
63: 0.036*0.235 = 0.00846

Sum action0. Let's accumulate:
0.001953+0.000435=0.002388
+0.000944=0.003332
+0.009729=0.013061
+0.017324=0.030385
+0.010478=0.040863
+0.002394=0.043257
+0.000115=0.043372
+0.012=0.055372
+0.00444=0.059812
+0.0224=0.082212
+0.004752=0.086964
+0.004235=0.091199
+0.00113=0.092329
+0.012155=0.104484
-0.00017=0.104314
+0.011934=0.116248
+0.01517=0.131418
+0.009792=0.14121
+0.013824=0.155034
+0.028459=0.183493
+0.01036=0.193853
+0.013608=0.207461
+0.002392=0.209853
+0.00505=0.214903
+0.016016=0.230919
+0.015249=0.246168
+0.01254=0.258708
+0.002516=0.261224
+0.00476=0.265984
+0.001736=0.26772
+0.002112=0.269832
+0.017298=0.28713
+0.00148=0.28861
+0.01184=0.30045
+0.00169=0.30214
+0.012864=0.315004
+0.00492=0.319924
+0.000504=0.320428
+0.000013=0.320441
+0.016037=0.336478
+0.005236=0.341714
+0.009152=0.350866
+0.006042=0.356908
+0.011032=0.36794
+0.006177=0.374117
+0.028296=0.402413
+0.026625=0.429038
+0.005796=0.434834
+0.008056=0.44289
+0.00396=0.44685
+0.01392=0.46077
+0.006688=0.467458
+0.019758=0.487216
+0.004669=0.491885
+0.008176=0.500061
+0.017679=0.51774
+0.007449=0.525189
+0.000368=0.525557
+0.00288=0.528437
+0.000465=0.528902
+0.016013=0.544915
+0.000438=0.545353
+0.00846=0.553813
Add b3 action0 0.153 => logit0 ~0.7068. But h2 not exactly b2; h1 small contributions may change. Still action0 likely high.

Action1:
Compute b2*col1.
i0 0.031*0.110=0.00341
1 0.005*-0.139=-0.000695
2 0.008*0.447=0.003576
3 -0.047*0.156=-0.007332
4 0.071*-0.443=-0.031453
5 -0.062*-0.143=0.008866
6 0.018*-0.440=-0.00792
7 0.005*0.175=0.000875
8 0.050*0.126=0.0063
9 -0.030*0.180=-0.0054
10 -0.100*-0.059=0.0059
11 -0.024*-0.375=0.009
12 0.035*-0.544=-0.01904
13 -0.005*0.087=-0.000435
14 0.085*0.175=0.014875
15 -0.005*-0.590=0.00295
16 -0.051*-0.420=0.02142
17 0.082*0.188=0.015416
18 -0.048*0.254=-0.012192
19 -0.064*-0.233=0.014912
20 0.191*-0.063=-0.012033
21 -0.074*-0.180=0.01332
22 -0.081*0.208=-0.016848
23 0.052*0.143=0.007436
24 -0.025*0.305=-0.007625
25 -0.077*-0.342=0.026334
26 -0.069*-0.411=0.028359
27 0.060*-0.345=-0.0207
28 0.017*-0.137=-0.002329
29 0.028*-0.173=-0.004844
30 -0.028*-0.027=0.000756
31 -0.022*-0.342=0.007524
32 -0.062*0.363=-0.022506
33 0.020*-0.644=-0.01288
34 -0.080*-0.156=0.01248
35 -0.026*0.392=-0.010192
36 -0.064*-0.068=0.004352
37 -0.041*0.024=-0.000984
38 -0.007*0.609=-0.004263
39 0.001*0.371=0.000371
40 0.079*0.054=0.004266
41 0.044*0.194=0.008536
42 0.044*0.305=0.01342
43 -0.053*0.074=-0.003922
44 0.056*0.185=0.01036
45 0.029*-0.159=-0.004611
46 -0.108*-0.201=0.021708
47 -0.125*0.087=-0.010875
48 0.028*0.389=0.010892
49 -0.053*0.344=-0.018232
50 -0.040*-0.299=0.01196
51 -0.080*0.070=-0.0056
52 -0.038*-0.407=0.015466
53 0.074*0.338=0.025012
54 -0.029*-0.452=0.013108
55 -0.056*0.277=-0.015512
56 0.071*0.212=0.015052
57 0.039*0.224=0.008736
58 0.008*-0.635=-0.00508
59 0.032*0.351=0.011232
60 -0.015*0.529=-0.007935
61 -0.067*0.052=-0.003484
62 0.006*-0.620=-0.00372
63 0.036*0.031=0.001116

Sum action1:
Start 0.00341-0.000695=0.002715
+0.003576=0.006291
-0.007332=-0.001041
-0.031453=-0.032494
+0.008866=-0.023628
-0.00792=-0.031548
+0.000875=-0.030673
+0.0063=-0.024373
-0.0054=-0.029773
+0.0059=-0.023873
+0.009=-0.014873
-0.01904=-0.033913
-0.000435=-0.034348
+0.014875=-0.019473
+0.00295=-0.016523
+0.02142=0.004897
+0.015416=0.020313
-0.012192=0.008121
+0.014912=0.023033
-0.012033=0.011
+0.01332=0.02432
-0.016848=0.007472
+0.007436=0.014908
-0.007625=0.007283
+0.026334=0.033617
+0.028359=0.061976
-0.0207=0.041276
-0.002329=0.038947
-0.004844=0.034103
+0.000756=0.034859
+0.007524=0.042383
-0.022506=0.019877
-0.01288=0.006997
+0.01248=0.019477
-0.010192=0.009285
+0.004352=0.013637
-0.000984=0.012653
-0.004263=0.00839
+0.000371=0.008761
+0.004266=0.013027
+0.008536=0.021563
+0.01342=0.034983
-0.003922=0.031061
+0.01036=0.041421
-0.004611=0.03681
+0.021708=0.058518
-0.010875=0.047643
+0.010892=0.058535
-0.018232=0.040303
+0.01196=0.052263
-0.0056=0.046663
+0.015466=0.062129
+0.025012=0.087141
+0.013108=0.100249
-0.015512=0.084737
+0.015052=0.099789
+0.008736=0.108525
-0.00508=0.103445
+0.011232=0.114677
-0.007935=0.106742
-0.003484=0.103258
-0.00372=0.099538
+0.001116=0.100654
Add b3 action1 -0.077 => logit1 ~0.02365. So action0 >> action1.

Action2:
Compute b2*col2.
i0 0.031*0.279=0.008649
1 0.005*0.132=0.00066
2 0.008*-0.326=-0.002608
3 -0.047*0.303=-0.014241
4 0.071*-0.086=-0.006106
5 -0.062*0.252=-0.015624
6 0.018*-0.080=-0.00144
7 0.005*-0.211=-0.001055
8 0.050*-0.574=-0.0287
9 -0.030*0.223=-0.00669
10 -0.100*0.336=-0.0336
11 -0.024*0.417=-0.010008
12 0.035*0.054=0.00189
13 -0.005*0.510=-0.00255
14 0.085*-0.097=-0.008245
15 -0.005*0.321=-0.001605
16 -0.051*0.234=-0.011934
17 0.082*-0.276=-0.022632
18 -0.048*0.220=-0.01056
19 -0.064*0.351=-0.022464
20 0.191*-0.035=-0.006685
21 -0.074*0.117=-0.008658
22 -0.081*0.034=-0.002754
23 0.052*0.096=0.004992
24 -0.025*0.221=-0.005525
25 -0.077*0.318=-0.024486
26 -0.069*0.342=-0.023598
27 0.060*-0.093=-0.00558
28 0.017*-0.385=-0.006545
29 0.028*-0.347=-0.009716
30 -0.028*-0.130=0.00364
31 -0.022*-0.020=0.00044
32 -0.062*0.242=-0.015004
33 0.020*0.114=0.00228
34 -0.080*0.124=-0.00992
35 -0.026*-0.141=0.003666
36 -0.064*0.343=-0.021952
37 -0.041*0.194=-0.007954
38 -0.007*-0.123=0.000861
39 0.001*-0.054=-0.000054
40 0.079*-0.342=-0.027018
41 0.044*0.072=0.003168
42 0.044*-0.356=-0.015664
43 -0.053*-0.044=0.002332
44 0.056*-0.405=-0.02268
45 0.029*-0.361=-0.010469
46 -0.108*0.452=-0.048816
47 -0.125*0.138=-0.01725
48 0.028*-0.368=-0.010304
49 -0.053*0.031=-0.001643
50 -0.040*0.284=-0.01136
51 -0.080*0.124=-0.00992
52 -0.038*0.049=-0.001862
53 0.074*-0.314=-0.023236
54 -0.029*0.303=-0.008787
55 -0.056*-0.041=0.002296
56 0.071*-0.461=-0.032731
57 0.039*-0.431=-0.016809
58 0.008*0.091=0.000728
59 0.032*-0.282=-0.009024
60 -0.015*-0.187=0.002805
61 -0.067*0.398=-0.026666
62 0.006*0.100=0.0006
63 0.036*-0.519=-0.018684

Sum action2:
0.008649+0.00066=0.009309
-0.002608=0.006701
-0.014241=-0.00754
-0.006106=-0.013646
-0.015624=-0.02927
-0.00144=-0.03071
-0.001055=-0.031765
-0.0287=-0.060465
-0.00669=-0.067155
-0.0336=-0.100755
-0.010008=-0.110763
+0.00189=-0.108873
-0.00255=-0.111423
-0.008245=-0.119668
-0.001605=-0.121273
-0.011934=-0.133207
-0.022632=-0.155839
-0.01056=-0.166399
-0.022464=-0.188863
-0.006685=-0.195548
-0.008658=-0.204206
-0.002754=-0.20696
+0.004992=-0.201968
-0.005525=-0.207493
-0.024486=-0.231979
-0.023598=-0.255577
-0.00558=-0.261157
-0.006545=-0.267702
-0.009716=-0.277418
+0.00364=-0.273778
+0.00044=-0.273338
-0.015004=-0.288342
+0.00228=-0.286062
-0.00992=-0.295982
+0.003666=-0.292316
-0.021952=-0.314268
-0.007954=-0.322222
+0.000861=-0.321361
-0.000054=-0.321415
-0.027018=-0.348433
+0.003168=-0.345265
-0.015664=-0.360929
+0.002332=-0.358597
-0.02268=-0.381277
-0.010469=-0.391746
-0.048816=-0.440562
-0.01725=-0.457812
-0.010304=-0.468116
-0.001643=-0.469759
-0.01136=-0.481119
-0.00992=-0.491039
-0.001862=-0.492901
-0.023236=-0.516137
-0.008787=-0.524924
+0.002296=-0.522628
-0.032731=-0.555359
-0.016809=-0.572168
+0.000728=-0.57144
-0.009024=-0.580464
+0.002805=-0.577659
-0.026666=-0.604325
+0.0006=-0.603725
-0.018684=-0.622409
Add b3 action2 0.048 => logit2 ~ -0.5744. So action2 much lower than action0.

Action3:
Compute b2*col3.
i0 0.031*-0.586=-0.018166
1 0.005*-0.104=-0.00052
2 0.008*-0.163=-0.001304
3 -0.047*-0.265=0.012455
4 0.071*0.215=0.015265
5 -0.062*0.060=-0.00372
6 0.018*0.411=0.007398
7 0.005*0.016=0.00008
8 0.050*0.122=0.0061
9 -0.030*-0.271=0.00813
10 -0.100*-0.058=0.0058
11 -0.024*0.198=-0.004752
12 0.035*0.285=0.009975
13 -0.005*-0.410=0.00205
14 0.085*-0.247=-0.020995
15 -0.005*0.046=-0.00023
16 -0.051*0.474=-0.024174
17 0.082*-0.113=-0.009266
18 -0.048*-0.351=0.016848
19 -0.064*0.105=-0.00672
20 0.191*-0.045=-0.008595
21 -0.074*0.194=-0.014356
22 -0.081*-0.055=0.004455
23 0.052*-0.289=-0.015028
24 -0.025*-0.336=0.0084
25 -0.077*0.181=-0.013937
26 -0.069*0.263=-0.018147
27 0.060*0.268=0.01608
28 0.017*0.482=0.008194
29 0.028*0.391=0.010948
30 -0.028*0.287=-0.008036
31 -0.022*0.562=-0.012364
32 -0.062*-0.349=0.021638
33 0.020*0.280=0.0056
34 -0.080*0.176=-0.01408
35 -0.026*-0.148=0.003848
36 -0.064*-0.063=0.004032
37 -0.041*-0.104=0.004264
38 -0.007*-0.269=0.001883
39 0.001*-0.313=-0.000313
40 0.079*0.096=0.007584
41 0.044*-0.482=-0.021208
42 0.044*-0.140=-0.00616
43 -0.053*0.087=-0.004611
44 0.056*-0.027=-0.001512
45 0.029*0.306=0.008874
46 -0.108*0.017=-0.001836
47 -0.125*0.039=-0.004875
48 0.028*-0.302=-0.008456
49 -0.053*-0.168=0.008904
50 -0.040*0.057=-0.00228
51 -0.080*-0.045=0.0036
52 -0.038*0.606=-0.023028
53 0.074*-0.314=-0.023236
54 -0.029*0.314=-0.009106
55 -0.056*-0.120=0.00672
56 0.071*-0.013=-0.000923
57 0.039*-0.007=-0.000273
58 0.008*0.335=0.00268
59 0.032*-0.062=-0.001984
60 -0.015*-0.199=0.002985
61 -0.067*-0.260=0.01742
62 0.006*0.325=0.00195
63 0.036*0.234=0.008424

Sum action3:
-0.018166-0.00052=-0.018686
-0.001304=-0.01999
+0.012455=-0.007535
+0.015265=0.00773
-0.00372=0.00401
+0.007398=0.011408
+0.00008=0.011488
+0.0061=0.017588
+0.00813=0.025718
+0.0058=0.031518
-0.004752=0.026766
+0.009975=0.036741
+0.00205=0.038791
-0.020995=0.017796
-0.00023=0.017566
-0.024174=-0.006608
-0.009266=-0.015874
+0.016848=0.000974
-0.00672=-0.005746
-0.008595=-0.014341
-0.014356=-0.028697
+0.004455=-0.024242
-0.015028=-0.03927
+0.0084=-0.03087
-0.013937=-0.044807
-0.018147=-0.062954
+0.01608=-0.046874
+0.008194=-0.03868
+0.010948=-0.027732
-0.008036=-0.035768
-0.012364=-0.048132
+0.021638=-0.026494
+0.0056=-0.020894
-0.01408=-0.034974
+0.003848=-0.031126
+0.004032=-0.027094
+0.004264=-0.02283
+0.001883=-0.020947
-0.000313=-0.02126
+0.007584=-0.013676
-0.021208=-0.034884
-0.00616=-0.041044
-0.004611=-0.045655
-0.001512=-0.047167
+0.008874=-0.038293
-0.001836=-0.040129
-0.004875=-0.045004
-0.008456=-0.05346
+0.008904=-0.044556
-0.00228=-0.046836
+0.0036=-0.043236
-0.023028=-0.066264
-0.023236=-0.0895
-0.009106=-0.098606
+0.00672=-0.091886
-0.000923=-0.092809
-0.000273=-0.093082
+0.00268=-0.090402
-0.001984=-0.092386
+0.002985=-0.089401
+0.01742=-0.071981
+0.00195=-0.070031
+0.008424=-0.061607
Add b3 action3 -0.137 => logit3 ~ -0.1986.

So initial zero state logits approx: action0 0.707, action1 0.024, action2 -0.574, action3 -0.199. Action0 dominates. That means at initial state, policy does nothing. That may be okay initially? Lander starts at top with random impulse; doing nothing lets it fall. But if it never fires main engine, crash. Need see if as y decreases/vy increases, action2 logit increases.

Need analyze input contributions to logits. We can compute gradients or linearized effect of inputs on logits via W1, W2, W3. Since h1 tanh, h2 tanh. For small inputs, approximate linear. Need see which inputs promote action2. We can compute effective input->logit sensitivity for each action. This is possible: d logit/d input = W1 row input * diag(tanh'(b1)) * W2 * diag(tanh'(b2)) * W3 + ... Actually h1 derivative at b1, h2 derivative at b2. We can compute approximate linear coefficients for each input to logits. This will reveal policy. Need maybe compute for action2 and action0. We can do manual? 8 inputs x 64 hidden. Heavy but possible with careful arithmetic? Maybe we can focus on key inputs: y, vy, angle, ang_vel, legs.

Alternatively, we can sample specific states and compute h1 contributions for important units. But 64.

Maybe there is a simpler way: inspect W1 rows and W3 columns to see if main engine action is triggered by low y or high downward velocity. Need compute effective pathways.

Let's understand network architecture. Inputs -> h1 (64) with tanh. W1 rows given. h1 = tanh(input dot W1 row? Actually h1_j = tanh(sum_i x_i W1[i][j] + b1_j). So each h1 unit j has weights from inputs.

Then h2 = tanh(h1 @ W2 + b2). W2 rows are h1 unit i to h2 units j. Then logits = h2 @ W3 + b3.

We can compute for a given state h1, then h2, then logits. Maybe we can approximate for critical states.

Need decide pass/fail. Maybe policy is random/undertrained? Weights show action0 bias. Could be a failed policy that mostly does nothing and crashes. But maybe it learned to use main engine when needed.

Let's inspect W1 rows for y and vy to see if they feed h1 units that W2/W3 connect to action2.

We can compute for each input feature its effect on action2 logit through linearized network. Let's do that. It may be manageable if we compute "output weight" for each h1 unit to action2, and then dot with W1 row.

Define for each h1 unit i, its influence on logit action a through h2: g_i = tanh'(b1_i) * sum_j W2[i,j] * tanh'(b2_j) * W3[j,a]. Since h1_i = tanh(z1_i), z1_i = input dot W1[:,i]+b1_i. For small inputs, derivative dz1_i/dinput_k = W1[k,i]. Then d logit/dinput_k = sum_i W1[k,i] * tanh'(b1_i) * sum_j W2[i,j] * tanh'(b2_j) * W3[j,a]. We can compute effective h1->logit sensitivity vector S_i^a = tanh'(b1_i) * (W2 row i dot (tanh'(b2) * W3 col a)). Then input coefficient = W1 row k dot S^a.

This is heavy but maybe we can compute S for action2 and action0. But 64 units. Could approximate.

Alternatively, maybe compute h1 for typical state and then h2. Let's try to identify if action2 logit increases when y low/vy negative.

We can compute h1 for a state near ground: x=0, y=0, vx=0, vy=-0.5 maybe, angle=0, ang_vel=0, legs=0. Then h1_j = tanh(b1_j + vy*W1[3,j] + y*W1[1,j] + ...). y=0, vy=-0.5. Need compute h1 vector. Then h2 and logits. This is doable but 64. We can compute approximate h1 values and then h2 maybe too heavy.

Maybe we can focus on action2 logit change from zero state due to vy. We can compute derivative wrt vy for action2. Let's attempt.

First compute tanh'(b1_i) = 1 - tanh(b1)^2 ~ 1 - b1^2. b1 small, so approx 1. So S_i^a ≈ sum_j W2[i,j] * tanh'(b2_j) * W3[j,a]. tanh'(b2_j) ~ 1 - b2_j^2, also near 1. So S_i^a ≈ (W2 @ W3_col)_i. Then input coefficient ≈ W1 row k dot (W2 @ W3_col). This is essentially linear network.

Thus we can compute effective first-layer output weights C_i^a = sum_j W2[i,j] * W3[j,a] (ignoring tanh derivatives). Then input sensitivity = W1 row k dot C^a. This might be feasible: compute C for action2 and action0? 64 dot products of W2 rows with W3 columns. That's heavy but maybe we can compute for key h1 units.

Maybe we can inspect W2 rows and W3 columns to see which h1 units have large positive/negative to action2. Then see W1 rows for y/vy.

Let's compute C_i^action2 = W2 row i dot W3_col2. We can do for all 64? Maybe too much. But we can identify large terms. W3_col2 has values up to 0.5. W2 rows have many. Need sum.

Maybe use a more qualitative approach: W1 row 3 (vy) has large weights to h1 units. We can see which h1 units have large vy weights and whether those h1 units connect to action2 positively/negatively.

Let's list W1 row 3 (vy) values for h1 units 0..63:
0 -0.163
1 -0.154
2 -0.038
3 -0.050
4 -0.324
5 0.685
6 -0.033
7 0.521
8 -0.493
9 0.045
10 -0.633
11 0.147
12 -0.108
13 0.051
14 -0.184
15 0.438
16 -0.453
17 -0.521
18 -0.328
19 -0.409
20 -0.264
21 -0.289
22 0.019
23 -0.534
24 0.277
25 0.156
26 0.101
27 -0.336
28 -0.047
29 -0.131
30 0.120
31 -0.275
32 0.355
33 -0.219
34 -0.025
35 -0.047
36 0.322
37 -0.303
38 0.144
39 0.482
40 0.306
41 0.438
42 -0.393
43 -0.329
44 -0.309
45 -0.184
46 0.026
47 0.027
48 0.389
49 0.321
50 0.112
51 -0.329
52 -0.093
53 0.408
54 0.057
55 -0.231
56 0.272
57 -0.490
58 0.531
59 -0.448
60 0.158
61 -0.229
62 -0.385
63 0.395

Need C_i^action2. Maybe compute for h1 units with large vy weights. Let's compute C_i for action2 for some units. C_i = sum_j W2[i,j]*W3[j,2]. We can compute manually for selected i. This is time-consuming but possible.

Maybe instead compute action2 logit for a state with vy=-1, y=0, etc by directly computing h1 and then h2? Hmm.

Let's see if there are obvious signs of trained policy. W1 row 4 (angle) has large weights; W1 row 5 (ang_vel) large. W3 action1/3 columns have large negative/positive for some h2 units. This suggests orientation control.

Maybe we can infer policy from weights: action0 default; main engine maybe activated by certain conditions. Need know if it can land.

Let's compute logits for a state that should require main engine: falling near ground, e.g., y=0, vy=-0.5, angle=0, ang_vel=0, legs=0. We can compute h1 for this state and then h2/logits. Let's try approximate with linear contributions.

At zero state logits we computed. For small/medium inputs, logit change ≈ input row * C^a. We can compute C^a for action2 and action0 maybe via dot products. Let's compute C^a for all h1 units? Maybe we can compute using W2 rows and W3 columns. 64*64 dot products; too heavy but maybe we can compute only action2 and action0 for key inputs.

Let's compute C_i^action2 for all i? We can do row by row. It is 64 rows, each 64 multiplications. That's large but maybe manageable with careful arithmetic? We have enough token budget. But manual error risk. Could compute only for h1 units with large weights for y/vy/angle.

Let's identify W1 row 1 (y) values: mostly small (<0.4). Row 1 has some up to 0.383, -0.434. y input range up to 1.4, so y contribution moderate. Row 3 vy has many large. Row 4 angle large. Row 5 ang_vel large.

Maybe we can compute C_i for action2 for h1 units 0-63 using a systematic table. Let's do it? Need also action0 maybe. But maybe we can just compute action2 logit change for specific state by using h1 and h2? Hmm.

Alternative: Since action0 has huge bias, maybe policy never fires main engine enough. But action2 logit could increase by >1.3 to overcome action0. Need see if inputs can produce that. If not, policy fails. We can estimate max possible logit difference action2 - action0. h2 in [-1,1]. Max difference = sum_j |W3[j,2]-W3[j,0]| + b3 diff. Let's compute max possible advantage of action2 over action0. If max < 0, then action2 never chosen. But likely max >. Compute L1 norm of (W3_col2 - W3_col0) plus bias diff. Difference col2 - col0:
0 0.216
1 0.045
2 -0.444
3 0.510
4 -0.330
5 0.421
6 -0.213
7 -0.234
8 -0.814
9 0.371
10 0.560
11 0.615
12 -0.067
13 0.736
14 -0.240
15 0.287
16 0.468
17 -0.461
18 0.424
19 0.567
20 -0.184
21 0.257
22 0.202
23 0.050
24 0.423
25 0.526
26 0.563
27 -0.302
28 -0.533
29 -0.517
30 -0.068
31 0.076
32 0.521
33 0.040
34 0.272
35 -0.076
36 0.544
37 0.314
38 -0.051
39 -0.067
40 -0.545
41 -0.047
42 -0.564
43 0.070
44 -0.602
45 -0.574
46 0.714
47 0.351
48 -0.575
49 0.183
50 0.383
51 0.298
52 0.225
53 -0.581
54 0.464
55 0.105
56 -0.710
57 -0.622
58 0.045
59 -0.372
60 -0.156
61 0.637
62 0.027
63 -0.754
Sum absolute values? Let's approximate: 
0.216+0.045=0.261
+0.444=0.705
+0.510=1.215
+0.330=1.545
+0.421=1.966
+0.213=2.179
+0.234=2.413
+0.814=3.227
+0.371=3.598
+0.560=4.158
+0.615=4.773
+0.067=4.84
+0.736=5.576
+0.240=5.816
+0.287=6.103
+0.468=6.571
+0.461=7.032
+0.424=7.456
+0.567=8.023
+0.184=8.207
+0.257=8.464
+0.202=8.666
+0.050=8.716
+0.423=9.139
+0.526=9.665
+0.563=10.228
+0.302=10.53
+0.533=11.063
+0.517=11.58
+0.068=11.648
+0.076=11.724
+0.521=12.245
+0.040=12.285
+0.272=12.557
+0.076=12.633
+0.544=13.177
+0.314=13.491
+0.051=13.542
+0.067=13.609
+0.545=14.154
+0.047=14.201
+0.564=14.765
+0.070=14.835
+0.602=15.437
+0.574=16.011
+0.714=16.725
+0.351=17.076
+0.575=17.651
+0.183=17.834
+0.383=18.217
+0.298=18.515
+0.225=18.74
+0.581=19.321
+0.464=19.785
+0.105=19.89
+0.710=20.6
+0.622=21.222
+0.045=21.267
+0.372=21.639
+0.156=21.795
+0.637=22.432
+0.027=22.459
+0.754=23.213
Bias diff b3_2 - b3_0 = 0.048 - 0.153 = -0.105. Max possible logit2 - logit0 = 23.213 -0.105 = 23.108. So action2 can overcome. Not useful.

Need more specific.

Maybe we can compute action2 logit for critical state using linear approximation. Let's compute C_i^action2 for all h1 units? We can then compute input sensitivities. Let's do it. It is heavy but possible. We'll need C_i for action2 and action0 maybe. But maybe we can compute action2 logit change from zero for a state by summing W1 row contributions times C_i. We can compute C_i^action2.

Let's compute C_i^a2 = W2 row i dot W3_col2. We'll create table. Need be systematic. W2 row i has 64 values. W3_col2 list above. We can compute dot product for each i. This is 64*64 = 4096 multiplications. Too much manually. But maybe we can compute only for h1 units with large input weights. Let's identify h1 units that matter for vy, y, angle, ang_vel.

For action2, input sensitivities for vy = sum_i W1[3,i]*C_i^a2. We can compute C_i for i where W1[3,i] large. There are about 20. Still heavy.

Maybe we can instead compute h1 for a specific state and then h2 using only active h1 units. For state y=0, vy=-0.5, angle=0, ang_vel=0, legs=0, x=0,vx=0. h1_j = tanh(b1_j -0.5*W1[3,j]). We can compute h1 values for all 64. Then h2 = tanh(b2 + h1 @ W2). h1 values may be moderate. Then logits. This is also heavy but maybe we can approximate h1 and h2.

Maybe there is a shortcut: We can look at W1 row 3 and W2/W3 to see if vy negative increases action2. Let's compute C_i^a2 for a few h1 units with largest vy weights.

List h1 units with large |W1[3]|:
5: 0.685
7: 0.521
8: -0.493
10: -0.633
15: 0.438
16: -0.453
17: -0.521
19: -0.409
23: -0.534
24: 0.277
27: -0.336
32: 0.355
36: 0.322
39: 0.482
40: 0.306
41: 0.438
42: -0.393
43: -0.329
44: -0.309
48: 0.389
49: 0.321
51: -0.329
53: 0.408
56: 0.272
57: -0.490
58: 0.531
59: -0.448
62: -0.385
63: 0.395
Also 4 -0.324, 18 -0.328, 20 -0.264, 21 -0.289, 31 -0.275, 37 -0.303, 55 -0.231, 61 -0.229.

Need C_i^a2 for these. Let's compute C_i for selected i. We can do dot product W2 row i with W3_col2. W3_col2 values we have. Let's compute for i=5,7,8,10,15,16,17,19,23,24,27,32,36,39,40,41,42,43,44,48,49,51,53,56,57,58,59,62,63, etc. This is still many but doable.

Maybe we can compute C_i^a2 using an approximation: W2 row i values times W3_col2. We'll do for key i.

Let's start with i=5 (W2 row 5):
W2 row5: [-0.195,-0.322,0.129,-0.272,-0.088,0.139,0.061,-0.002,0.195,-0.217,-0.317,-0.221,0.249,-0.022,0.174,-0.112,-0.275,0.056,-0.190,-0.209,-0.072,-0.183,-0.029,-0.210,-0.045,-0.009,-0.248,-0.052,0.106,0.574,0.255,-0.157,0.093,0.154,-0.281,0.306,-0.012,0.130,-0.138,-0.305,0.120,0.156,0.079,0.089,-0.024,0.127,-0.118,0.012,-0.098,-0.105,-0.040,-0.550,0.273,0.051,-0.465,0.213,0.247,0.313,-0.043,0.016,-0.009,-0.263,-0.103,0.289]
W3_col2: [0.279,0.132,-0.326,0.303,-0.086,0.252,-0.080,-0.211,-0.574,0.223,0.336,0.417,0.054,0.510,-0.097,0.321,0.234,-0.276,0.220,0.351,-0.035,0.117,0.034,0.096,0.221,0.318,0.342,-0.093,-0.385,-0.347,-0.130,-0.020,0.242,0.114,0.124,-0.141,0.343,0.194,-0.123,-0.054,-0.342,0.072,-0.356,-0.044,-0.405,-0.361,0.452,0.138,-0.368,0.031,0.284,0.124,0.049,-0.314,0.303,-0.041,-0.461,-0.431,0.091,-0.282,-0.187,0.398,0.100,-0.519]

Compute dot i=5:
0 -0.195*0.279=-0.0544
1 -0.322*0.132=-0.0425
2 0.129*-0.326=-0.0421
3 -0.272*0.303=-0.0824
4 -0.088*-0.086=0.0076
5 0.139*0.252=0.0350
6 0.061*-0.080=-0.0049
7 -0.002*-0.211=0.0004
8 0.195*-0.574=-0.1119
9 -0.217*0.223=-0.0484
10 -0.317*0.336=-0.1065
11 -0.221*0.417=-0.0922
12 0.249*0.054=0.0134
13 -0.022*0.510=-0.0112
14 0.174*-0.097=-0.0169
15 -0.112*0.321=-0.0360
16 -0.275*0.234=-0.0644
17 0.056*-0.276=-0.0155
18 -0.190*0.220=-0.0418
19 -0.209*0.351=-0.0734
20 -0.072*-0.035=0.0025
21 -0.183*0.117=-0.0214
22 -0.029*0.034=-0.0010
23 -0.210*0.096=-0.0202
24 -0.045*0.221=-0.0099
25 -0.009*0.318=-0.0029
26 -0.248*0.342=-0.0848
27 -0.052*-0.093=0.0048
28 0.106*-0.385=-0.0408
29 0.574*-0.347=-0.1992
30 0.255*-0.130=-0.0332
31 -0.157*-0.020=0.0031
32 0.093*0.242=0.0225
33 0.154*0.114=0.0176
34 -0.281*0.124=-0.0348
35 0.306*-0.141=-0.0431
36 -0.012*0.343=-0.0041
37 0.130*0.194=0.0252
38 -0.138*-0.123=0.0170
39 -0.305*-0.054=0.0165
40 0.120*-0.342=-0.0410
41 0.156*0.072=0.0112
42 0.079*-0.356=-0.0281
43 0.089*-0.044=-0.0039
44 -0.024*-0.405=0.0097
45 0.127*-0.361=-0.0458
46 -0.118*0.452=-0.0533
47 0.012*0.138=0.0017
48 -0.098*-0.368=0.0361
49 -0.105*0.031=-0.0033
50 -0.040*0.284=-0.0114
51 -0.550*0.124=-0.0682
52 0.273*0.049=0.0134
53 0.051*-0.314=-0.0160
54 -0.465*0.303=-0.1409
55 0.213*-0.041=-0.0087
56 0.247*-0.461=-0.1139
57 0.313*-0.431=-0.1349
58 -0.043*0.091=-0.0039
59 0.016*-0.282=-0.0045
60 -0.009*-0.187=0.0017
61 -0.263*0.398=-0.1047
62 -0.103*0.100=-0.0103
63 0.289*-0.519=-0.1500

Sum i=5. Accumulate:
-0.0544-0.0425=-0.0969
-0.0421=-0.1390
-0.0824=-0.2214
+0.0076=-0.2138
+0.0350=-0.1788
-0.0049=-0.1837
+0.0004=-0.1833
-0.1119=-0.2952
-0.0484=-0.3436
-0.1065=-0.4501
-0.0922=-0.5423
+0.0134=-0.5289
-0.0112=-0.5401
-0.0169=-0.5570
-0.0360=-0.5930
-0.0644=-0.6574
-0.0155=-0.6729
-0.0418=-0.7147
-0.0734=-0.7881
+0.0025=-0.7856
-0.0214=-0.8070
-0.0010=-0.8080
-0.0202=-0.8282
-0.0099=-0.8381
-0.0029=-0.8410
-0.0848=-0.9258
+0.0048=-0.9210
-0.0408=-0.9618
-0.1992=-1.1610
-0.0332=-1.1942
+0.0031=-1.1911
+0.0225=-1.1686
+0.0176=-1.1510
-0.0348=-1.1858
-0.0431=-1.2289
-0.0041=-1.2330
+0.0252=-1.2078
+0.0170=-1.1908
+0.0165=-1.1743
-0.0410=-1.2153
+0.0112=-1.2041
-0.0281=-1.2322
-0.0039=-1.2361
+0.0097=-1.2264
-0.0458=-1.2722
-0.0533=-1.3255
+0.0017=-1.3238
+0.0361=-1.2877
-0.0033=-1.2910
-0.0114=-1.3024
-0.0682=-1.3706
+0.0134=-1.3572
-0.0160=-1.3732
-0.1409=-1.5141
-0.0087=-1.5228
-0.1139=-1.6367
-0.1349=-1.7716
-0.0039=-1.7755
-0.0045=-1.7800
+0.0017=-1.7783
-0.1047=-1.8830
-0.0103=-1.8933
-0.1500=-2.0433

So C_5^a2 ≈ -2.04. W1[3,5]=0.685. For vy=-0.5, contribution to z1_5 = -0.5*0.685 = -0.3425; h1_5 decreases. Since C_5 negative, decrease h1_5 increases action2 logit (because negative*negative). So downward vy increases action2 via unit 5. Good.

Need compute for more units.

This is very heavy. Maybe we can approximate total action2 increase for vy=-0.5 by summing W1[3,i]*C_i^a2. We can compute C_i for key units. Let's continue but maybe only largest.

i=7 W2 row7:
[-0.125,0.056,0.419,-0.310,0.248,-0.212,0.114,0.070,0.185,0.056,0.001,0.012,-0.194,-0.405,-0.091,-0.411,-0.173,-0.085,-0.320,-0.151,-0.154,0.035,0.009,-0.256,-0.078,-0.211,-0.497,0.085,0.030,-0.026,0.364,0.284,-0.254,0.074,-0.138,-0.130,-0.390,-0.190,-0.426,0.102,0.275,-0.184,0.332,0.196,0.148,0.561,-0.428,-0.053,0.052,0.095,-0.063,-0.557,-0.094,-0.229,-0.135,-0.155,0.055,0.249,0.035,-0.076,-0.074,-0.224,-0.083,0.460]
Dot with W3_col2. Compute:
0 -0.125*0.279=-0.0349
1 0.056*0.132=0.0074
2 0.419*-0.326=-0.1366
3 -0.310*0.303=-0.0939
4 0.248*-0.086=-0.0213
5 -0.212*0.252=-0.0534
6 0.114*-0.080=-0.0091
7 0.070*-0.211=-0.0148
8 0.185*-0.574=-0.1062
9 0.056*0.223=0.0125
10 0.001*0.336=0.0003
11 0.012*0.417=0.0050
12 -0.194*0.054=-0.0105
13 -0.405*0.510=-0.2066
14 -0.091*-0.097=0.0088
15 -0.411*0.321=-0.1319
16 -0.173*0.234=-0.0405
17 -0.085*-0.276=0.0235
18 -0.320*0.220=-0.0704
19 -0.151*0.351=-0.0530
20 -0.154*-0.035=0.0054
21 0.035*0.117=0.0041
22 0.009*0.034=0.0003
23 -0.256*0.096=-0.0246
24 -0.078*0.221=-0.0172
25 -0.211*0.318=-0.0671
26 -0.497*0.342=-0.1700
27 0.085*-0.093=-0.0079
28 0.030*-0.385=-0.0116
29 -0.026*-0.347=0.0090
30 0.364*-0.130=-0.0473
31 0.284*-0.020=-0.0057
32 -0.254*0.242=-0.0615
33 0.074*0.114=0.0084
34 -0.138*0.124=-0.0171
35 -0.130*-0.141=0.0183
36 -0.390*0.343=-0.1338
37 -0.190*0.194=-0.0369
38 -0.426*-0.123=0.0524
39 0.102*-0.054=-0.0055
40 0.275*-0.342=-0.0941
41 -0.184*0.072=-0.0132
42 0.332*-0.356=-0.1182
43 0.196*-0.044=-0.0086
44 0.148*-0.405=-0.0599
45 0.561*-0.361=-0.2025
46 -0.428*0.452=-0.1935
47 -0.053*0.138=-0.0073
48 0.052*-0.368=-0.0191
49 0.095*0.031=0.0029
50 -0.063*0.284=-0.0179
51 -0.557*0.124=-0.0691
52 -0.094*0.049=-0.0046
53 -0.229*-0.314=0.0719
54 -0.135*0.303=-0.0409
55 -0.155*-0.041=0.0064
56 0.055*-0.461=-0.0254
57 0.249*-0.431=-0.1073
58 0.035*0.091=0.0032
59 -0.076*-0.282=0.0214
60 -0.074*-0.187=0.0138
61 -0.224*0.398=-0.0892
62 -0.083*0.100=-0.0083
63 0.460*-0.519=-0.2387

Sum i=7:
-0.0349+0.0074=-0.0275
-0.1366=-0.1641
-0.0939=-0.2580
-0.0213=-0.2793
-0.0534=-0.3327
-0.0091=-0.3418
-0.0148=-0.3566
-0.1062=-0.4628
+0.0125=-0.4503
+0.0003=-0.4500
+0.0050=-0.4450
-0.0105=-0.4555
-0.2066=-0.6621
+0.0088=-0.6533
-0.1319=-0.7852
-0.0405=-0.8257
+0.0235=-0.8022
-0.0704=-0.8726
-0.0530=-0.9256
+0.0054=-0.9202
+0.0041=-0.9161
+0.0003=-0.9158
-0.0246=-0.9404
-0.0172=-0.9576
-0.0671=-1.0247
-0.1700=-1.1947
-0.0079=-1.2026
-0.0116=-1.2142
+0.0090=-1.2052
-0.0473=-1.2525
-0.0057=-1.2582
-0.0615=-1.3197
+0.0084=-1.3113
-0.0171=-1.3284
+0.0183=-1.3101
-0.1338=-1.4439
-0.0369=-1.4808
+0.0524=-1.4284
-0.0055=-1.4339
-0.0941=-1.5280
-0.0132=-1.5412
-0.1182=-1.6594
-0.0086=-1.6680
-0.0599=-1.7279
-0.2025=-1.9304
-0.1935=-2.1239
-0.0073=-2.1312
-0.0191=-2.1503
+0.0029=-2.1474
-0.0179=-2.1653
-0.0691=-2.2344
-0.0046=-2.2390
+0.0719=-2.1671
-0.0409=-2.2080
+0.0064=-2.2016
-0.0254=-2.2270
-0.1073=-2.3343
+0.0032=-2.3311
+0.0214=-2.3097
+0.0138=-2.2959
-0.0892=-2.3851
-0.0083=-2.3934
-0.2387=-2.6321

C_7^a2 ≈ -2.63. W1[3,7]=0.521. Downward vy increases action2.

i=8 W2 row8:
[0.452,-0.133,-0.247,0.300,-0.121,0.215,-0.316,0.142,-0.331,0.340,0.269,0.184,-0.018,0.219,0.194,-0.089,-0.155,-0.083,0.306,0.188,-0.246,-0.026,0.032,0.068,0.355,-0.039,-0.028,-0.064,-0.532,-0.419,-0.396,-0.223,-0.185,-0.024,0.160,0.095,0.384,0.522,-0.118,-0.259,-0.133,0.217,0.164,-0.136,-0.004,-0.497,-0.058,0.185,-0.046,0.238,0.484,0.133,-0.186,0.246,0.010,0.023,0.055,-0.268,-0.537,-0.224,0.264,0.357,-0.262,-0.339]
Dot W3_col2:
0 0.452*0.279=0.1261
1 -0.133*0.132=-0.0176
2 -0.247*-0.326=0.0805
3 0.300*0.303=0.0909
4 -0.121*-0.086=0.0104
5 0.215*0.252=0.0542
6 -0.316*-0.080=0.0253
7 0.142*-0.211=-0.0300
8 -0.331*-0.574=0.1900
9 0.340*0.223=0.0758
10 0.269*0.336=0.0904
11 0.184*0.417=0.0767
12 -0.018*0.054=-0.0010
13 0.219*0.510=0.1117
14 0.194*-0.097=-0.0188
15 -0.089*0.321=-0.0286
16 -0.155*0.234=-0.0363
17 -0.083*-0.276=0.0229
18 0.306*0.220=0.0673
19 0.188*0.351=0.0660
20 -0.246*-0.035=0.0086
21 -0.026*0.117=-0.0030
22 0.032*0.034=0.0011
23 0.068*0.096=0.0065
24 0.355*0.221=0.0785
25 -0.039*0.318=-0.0124
26 -0.028*0.342=-0.0096
27 -0.064*-0.093=0.0060
28 -0.532*-0.385=0.2048
29 -0.419*-0.347=0.1454
30 -0.396*-0.130=0.0515
31 -0.223*-0.020=0.0045
32 -0.185*0.242=-0.0448
33 -0.024*0.114=-0.0027
34 0.160*0.124=0.0198
35 0.095*-0.141=-0.0134
36 0.384*0.343=0.1317
37 0.522*0.194=0.1013
38 -0.118*-0.123=0.0145
39 -0.259*-0.054=0.0140
40 -0.133*-0.342=0.0455
41 0.217*0.072=0.0156
42 0.164*-0.356=-0.0584
43 -0.136*-0.044=0.0060
44 -0.004*-0.405=0.0016
45 -0.497*-0.361=0.1794
46 -0.058*0.452=-0.0262
47 0.185*0.138=0.0255
48 -0.046*-0.368=0.0169
49 0.238*0.031=0.0074
50 0.484*0.284=0.1375
51 0.133*0.124=0.0165
52 -0.186*0.049=-0.0091
53 0.246*-0.314=-0.0772
54 0.010*0.303=0.0030
55 0.023*-0.041=-0.0009
56 0.055*-0.461=-0.0254
57 -0.268*-0.431=0.1155
58 -0.537*0.091=-0.0489
59 -0.224*-0.282=0.0632
60 0.264*-0.187=-0.0494
61 0.357*0.398=0.1421
62 -0.262*0.100=-0.0262
63 -0.339*-0.519=0.1759

Sum i=8:
0.1261-0.0176=0.1085
+0.0805=0.1890
+0.0909=0.2799
+0.0104=0.2903
+0.0542=0.3445
+0.0253=0.3698
-0.0300=0.3398
+0.1900=0.5298
+0.0758=0.6056
+0.0904=0.6960
+0.0767=0.7727
-0.0010=0.7717
+0.1117=0.8834
-0.0188=0.8646
-0.0286=0.8360
-0.0363=0.7997
+0.0229=0.8226
+0.0673=0.8899
+0.0660=0.9559
+0.0086=0.9645
-0.0030=0.9615
+0.0011=0.9626
+0.0065=0.9691
+0.0785=1.0476
-0.0124=1.0352
-0.0096=1.0256
+0.0060=1.0316
+0.2048=1.2364
+0.1454=1.3818
+0.0515=1.4333
+0.0045=1.4378
-0.0448=1.3930
-0.0027=1.3903
+0.0198=1.4101
-0.0134=1.3967
+0.1317=1.5284
+0.1013=1.6297
+0.0145=1.6442
+0.0140=1.6582
+0.0455=1.7037
+0.0156=1.7193
-0.0584=1.6609
+0.0060=1.6669
+0.0016=1.6685
+0.1794=1.8479
-0.0262=1.8217
+0.0255=1.8472
+0.0169=1.8641
+0.0074=1.8715
+0.1375=2.0090
+0.0165=2.0255
-0.0091=2.0164
-0.0772=1.9392
+0.0030=1.9422
-0.0009=1.9413
-0.0254=1.9159
+0.1155=2.0314
-0.0489=1.9825
+0.0632=2.0457
-0.0494=1.9963
+0.1421=2.1384
-0.0262=2.1122
+0.1759=2.2881

C_8^a2 ≈ +2.29. W1[3,8]=-0.493. For vy negative, z1_8 = -0.5*(-0.493)=+0.2465, h1_8 increases. C positive => action2 increases. So downward vy increases action2 via unit 8 too.

i=10 W2 row10:
[0.088,-0.011,-0.053,0.370,-0.117,-0.096,-0.481,0.092,-0.184,0.470,0.027,-0.148,-0.063,0.434,0.008,-0.150,-0.201,-0.161,0.363,0.149,-0.207,-0.225,0.017,0.054,0.387,0.135,0.183,-0.011,-0.461,-0.503,-0.092,-0.508,0.564,-0.299,0.411,0.281,0.245,0.384,0.020,0.121,-0.174,0.353,-0.200,-0.153,-0.443,-0.336,0.014,0.119,-0.103,0.110,0.102,0.007,-0.127,-0.125,0.077,-0.022,-0.689,-0.086,0.220,0.118,-0.085,0.332,-0.159,-0.626]
Dot W3_col2:
0 0.088*0.279=0.0246
1 -0.011*0.132=-0.0015
2 -0.053*-0.326=0.0173
3 0.370*0.303=0.1121
4 -0.117*-0.086=0.0101
5 -0.096*0.252=-0.0242
6 -0.481*-0.080=0.0385
7 0.092*-0.211=-0.0194
8 -0.184*-0.574=0.1056
9 0.470*0.223=0.1048
10 0.027*0.336=0.0091
11 -0.148*0.417=-0.0617
12 -0.063*0.054=-0.0034
13 0.434*0.510=0.2213
14 0.008*-0.097=-0.0008
15 -0.150*0.321=-0.0482
16 -0.201*0.234=-0.0470
17 -0.161*-0.276=0.0444
18 0.363*0.220=0.0799
19 0.149*0.351=0.0523
20 -0.207*-0.035=0.0072
21 -0.225*0.117=-0.0263
22 0.017*0.034=0.0006
23 0.054*0.096=0.0052
24 0.387*0.221=0.0855
25 0.135*0.318=0.0429
26 0.183*0.342=0.0626
27 -0.011*-0.093=0.0010
28 -0.461*-0.385=0.1775
29 -0.503*-0.347=0.1745
30 -0.092*-0.130=0.0120
31 -0.508*-0.020=0.0102
32 0.564*0.242=0.1365
33 -0.299*0.114=-0.0341
34 0.411*0.124=0.0510
35 0.281*-0.141=-0.0396
36 0.245*0.343=0.0840
37 0.384*0.194=0.0745
38 0.020*-0.123=-0.0025
39 0.121*-0.054=-0.0065
40 -0.174*-0.342=0.0595
41 0.353*0.072=0.0254
42 -0.200*-0.356=0.0712
43 -0.153*-0.044=0.0067
44 -0.443*-0.405=0.1794
45 -0.336*-0.361=0.1213
46 0.014*0.452=0.0063
47 0.119*0.138=0.0164
48 -0.103*-0.368=0.0379
49 0.110*0.031=0.0034
50 0.102*0.284=0.0290
51 0.007*0.124=0.0009
52 -0.127*0.049=-0.0062
53 -0.125*-0.314=0.0393
54 0.077*0.303=0.0233
55 -0.022*-0.041=0.0009
56 -0.689*-0.461=0.3176
57 -0.086*-0.431=0.0371
58 0.220*0.091=0.0200
59 0.118*-0.282=-0.0333
60 -0.085*-0.187=0.0159
61 0.332*0.398=0.1321
62 -0.159*0.100=-0.0159
63 -0.626*-0.519=0.3249

Sum i=10:
0.0246-0.0015=0.0231
+0.0173=0.0404
+0.1121=0.1525
+0.0101=0.1626
-0.0242=0.1384
+0.0385=0.1769
-0.0194=0.1575
+0.1056=0.2631
+0.1048=0.3679
+0.0091=0.3770
-0.0617=0.3153
-0.0034=0.3119
+0.2213=0.5332
-0.0008=0.5324
-0.0482=0.4842
-0.0470=0.4372
+0.0444=0.4816
+0.0799=0.5615
+0.0523=0.6138
+0.0072=0.6210
-0.0263=0.5947
+0.0006=0.5953
+0.0052=0.6005
+0.0855=0.6860
+0.0429=0.7289
+0.0626=0.7915
+0.0010=0.7925
+0.1775=0.9700
+0.1745=1.1445
+0.0120=1.1565
+0.0102=1.1667
+0.1365=1.3032
-0.0341=1.2691
+0.0510=1.3201
-0.0396=1.2805
+0.0840=1.3645
+0.0745=1.4390
-0.0025=1.4365
-0.0065=1.4300
+0.0595=1.4895
+0.0254=1.5149
+0.0712=1.5861
+0.0067=1.5928
+0.1794=1.7722
+0.1213=1.8935
+0.0063=1.8998
+0.0164=1.9162
+0.0379=1.9541
+0.0034=1.9575
+0.0290=1.9865
+0.0009=1.9874
-0.0062=1.9812
+0.0393=2.0205
+0.0233=2.0438
+0.0009=2.0447
+0.3176=2.3623
+0.0371=2.3994
+0.0200=2.4194
-0.0333=2.3861
+0.0159=2.4020
+0.1321=2.5341
-0.0159=2.5182
+0.3249=2.8431

C_10^a2 ≈ +2.84. W1[3,10]=-0.633. Downward vy increases action2.

i=15 W2 row15:
[-0.258,0.112,0.516,-0.051,-0.008,-0.228,-0.133,-0.089,0.071,-0.302,-0.005,-0.133,0.123,-0.102,-0.405,0.150,0.192,0.166,-0.272,-0.005,0.179,-0.123,-0.191,-0.253,-0.320,0.031,-0.014,0.323,0.203,0.449,0.305,0.023,-0.435,0.188,0.018,0.119,-0.291,0.164,0.171,-0.361,0.073,-0.270,0.465,0.135,0.144,0.384,-0.308,-0.114,-0.053,-0.233,-0.060,-0.143,0.133,0.223,0.231,-0.061,0.151,0.033,0.172,0.016,0.010,0.243,0.093,0.102]
Dot:
0 -0.258*0.279=-0.0720
1 0.112*0.132=0.0148
2 0.516*-0.326=-0.1682
3 -0.051*0.303=-0.0155
4 -0.008*-0.086=0.0007
5 -0.228*0.252=-0.0575
6 -0.133*-0.080=0.0106
7 -0.089*-0.211=0.0188
8 0.071*-0.574=-0.0408
9 -0.302*0.223=-0.0673
10 -0.005*0.336=-0.0017
11 -0.133*0.417=-0.0555
12 0.123*0.054=0.0066
13 -0.102*0.510=-0.0520
14 -0.405*-0.097=0.0393
15 0.150*0.321=0.0482
16 0.192*0.234=0.0449
17 0.166*-0.276=-0.0458
18 -0.272*0.220=-0.0598
19 -0.005*0.351=-0.0018
20 0.179*-0.035=-0.0063
21 -0.123*0.117=-0.0144
22 -0.191*0.034=-0.0065
23 -0.253*0.096=-0.0243
24 -0.320*0.221=-0.0707
25 0.031*0.318=0.0099
26 -0.014*0.342=-0.0048
27 0.323*-0.093=-0.0300
28 0.203*-0.385=-0.0782
29 0.449*-0.347=-0.1558
30 0.305*-0.130=-0.0397
31 0.023*-0.020=-0.0005
32 -0.435*0.242=-0.1053
33 0.188*0.114=0.0214
34 0.018*0.124=0.0022
35 0.119*-0.141=-0.0168
36 -0.291*0.343=-0.0998
37 0.164*0.194=0.0318
38 0.171*-0.123=-0.0210
39 -0.361*-0.054=0.0195
40 0.073*-0.342=-0.0250
41 -0.270*0.072=-0.0194
42 0.465*-0.356=-0.1655
43 0.135*-0.044=-0.0059
44 0.144*-0.405=-0.0583
45 0.384*-0.361=-0.1386
46 -0.308*0.452=-0.1392
47 -0.114*0.138=-0.0157
48 -0.053*-0.368=0.0195
49 -0.233*0.031=-0.0072
50 -0.060*0.284=-0.0170
51 -0.143*0.124=-0.0177
52 0.133*0.049=0.0065
53 0.223*-0.314=-0.0700
54 0.231*0.303=0.0700
55 -0.061*-0.041=0.0025
56 0.151*-0.461=-0.0696
57 0.033*-0.431=-0.0142
58 0.172*0.091=0.0157
59 0.016*-0.282=-0.0045
60 0.010*-0.187=-0.0019
61 0.243*0.398=0.0967
62 0.093*0.100=0.0093
63 0.102*-0.519=-0.0529

Sum i=15:
-0.0720+0.0148=-0.0572
-0.1682=-0.2254
-0.0155=-0.2409
+0.0007=-0.2402
-0.0575=-0.2977
+0.0106=-0.2871
+0.0188=-0.2683
-0.0408=-0.3091
-0.0673=-0.3764
-0.0017=-0.3781
-0.0555=-0.4336
+0.0066=-0.4270
-0.0520=-0.4790
+0.0393=-0.4397
+0.0482=-0.3915
+0.0449=-0.3466
-0.0458=-0.3924
-0.0598=-0.4522
-0.0018=-0.4540
-0.0063=-0.4603
-0.0144=-0.4747
-0.0065=-0.4812
-0.0243=-0.5055
-0.0707=-0.5762
+0.0099=-0.5663
-0.0048=-0.5711
-0.0300=-0.6011
-0.0782=-0.6793
-0.1558=-0.8351
-0.0397=-0.8748
-0.0005=-0.8753
-0.1053=-0.9806
+0.0214=-0.9592
+0.0022=-0.9570
-0.0168=-0.9738
-0.0998=-1.0736
+0.0318=-1.0418
-0.0210=-1.0628
+0.0195=-1.0433
-0.0250=-1.0683
-0.0194=-1.0877
-0.1655=-1.2532
-0.0059=-1.2591
-0.0583=-1.3174
-0.1386=-1.4560
-0.1392=-1.5952
-0.0157=-1.6109
+0.0195=-1.5914
-0.0072=-1.5986
-0.0170=-1.6156
-0.0177=-1.6333
+0.0065=-1.6268
-0.0700=-1.6968
+0.0700=-1.6268
+0.0025=-1.6243
-0.0696=-1.6939
-0.0142=-1.7081
+0.0157=-1.6924
-0.0045=-1.6969
-0.0019=-1.6988
+0.0967=-1.6021
+0.0093=-1.5928
-0.0529=-1.6457

C_15^a2 ≈ -1.65. W1[3,15]=0.438. Downward vy increases action2.

i=16 W2 row16:
[0.243,0.194,-0.076,0.254,0.126,0.169,0.012,-0.387,-0.099,-0.200,0.148,0.290,-0.214,0.016,0.126,-0.127,0.061,0.066,0.067,-0.021,-0.068,0.021,-0.358,-0.255,-0.059,0.303,-0.068,-0.194,-0.074,0.062,-0.208,0.160,0.346,0.041,0.319,-0.138,0.078,0.328,-0.061,-0.086,-0.557,-0.028,-0.117,0.201,-0.194,0.065,0.347,-0.294,-0.043,0.081,0.179,0.097,0.121,-0.016,0.126,0.060,-0.198,0.236,-0.024,-0.018,0.108,-0.041,-0.002,-0.005]
Dot:
0 0.243*0.279=0.0678
1 0.194*0.132=0.0256
2 -0.076*-0.326=0.0248
3 0.254*0.303=0.0770
4 0.126*-0.086=-0.0108
5 0.169*0.252=0.0426
6 0.012*-0.080=-0.0010
7 -0.387*-0.211=0.0817
8 -0.099*-0.574=0.0568
9 -0.200*0.223=-0.0446
10 0.148*0.336=0.0497
11 0.290*0.417=0.1209
12 -0.214*0.054=-0.0116
13 0.016*0.510=0.0082
14 0.126*-0.097=-0.0122
15 -0.127*0.321=-0.0408
16 0.061*0.234=0.0143
17 0.066*-0.276=-0.0182
18 0.067*0.220=0.0147
19 -0.021*0.351=-0.0074
20 -0.068*-0.035=0.0024
21 0.021*0.117=0.0025
22 -0.358*0.034=-0.0122
23 -0.255*0.096=-0.0245
24 -0.059*0.221=-0.0130
25 0.303*0.318=0.0964
26 -0.068*0.342=-0.0233
27 -0.194*-0.093=0.0180
28 -0.074*-0.385=0.0285
29 0.062*-0.347=-0.0215
30 -0.208*-0.130=0.0270
31 0.160*-0.020=-0.0032
32 0.346*0.242=0.0837
33 0.041*0.114=0.0047
34 0.319*0.124=0.0396
35 -0.138*-0.141=0.0195
36 0.078*0.343=0.0268
37 0.328*0.194=0.0636
38 -0.061*-0.123=0.0075
39 -0.086*-0.054=0.0046
40 -0.557*-0.342=0.1905
41 -0.028*0.072=-0.0020
42 -0.117*-0.356=0.0417
43 0.201*-0.044=-0.0088
44 -0.194*-0.405=0.0786
45 0.065*-0.361=-0.0235
46 0.347*0.452=0.1568
47 -0.294*0.138=-0.0406
48 -0.043*-0.368=0.0158
49 0.081*0.031=0.0025
50 0.179*0.284=0.0508
51 0.097*0.124=0.0120
52 0.121*0.049=0.0059
53 -0.016*-0.314=0.0050
54 0.126*0.303=0.0382
55 0.060*-0.041=-0.0025
56 -0.198*-0.461=0.0913
57 0.236*-0.431=-0.1017
58 -0.024*0.091=-0.0022
59 -0.018*-0.282=0.0051
60 0.108*-0.187=-0.0202
61 -0.041*0.398=-0.0163
62 -0.002*0.100=-0.0002
63 -0.005*-0.519=0.0026

Sum i=16:
0.0678+0.0256=0.0934
+0.0248=0.1182
+0.0770=0.1952
-0.0108=0.1844
+0.0426=0.2270
-0.0010=0.2260
+0.0817=0.3077
+0.0568=0.3645
-0.0446=0.3199
+0.0497=0.3696
+0.1209=0.4905
-0.0116=0.4789
+0.0082=0.4871
-0.0122=0.4749
-0.0408=0.4341
+0.0143=0.4484
-0.0182=0.4302
+0.0147=0.4449
-0.0074=0.4375
+0.0024=0.4399
+0.0025=0.4424
-0.0122=0.4302
-0.0245=0.4057
-0.0130=0.3927
+0.0964=0.4891
-0.0233=0.4658
+0.0180=0.4838
+0.0285=0.5123
-0.0215=0.4908
+0.0270=0.5178
-0.0032=0.5146
+0.0837=0.5983
+0.0047=0.6030
+0.0396=0.6426
+0.0195=0.6621
+0.0268=0.6889
+0.0636=0.7525
+0.0075=0.7600
+0.0046=0.7646
+0.1905=0.9551
-0.0020=0.9531
+0.0417=0.9948
-0.0088=0.9860
+0.0786=1.0646
-0.0235=1.0411
+0.1568=1.1979
-0.0406=1.1573
+0.0158=1.1731
+0.0025=1.1756
+0.0508=1.2264
+0.0120=1.2384
+0.0059=1.2443
+0.0050=1.2493
+0.0382=1.2875
-0.0025=1.2850
+0.0913=1.3763
-0.1017=1.2746
-0.0022=1.2724
+0.0051=1.2775
-0.0202=1.2573
-0.0163=1.2410
-0.0002=1.2408
+0.0026=1.2434

C_16^a2 ≈ +1.24. W1[3,16]=-0.453. Downward vy increases action2.

i=17 W2 row17:
[0.302,0.031,0.007,-0.204,0.179,0.276,0.217,-0.150,-0.343,0.251,-0.011,0.145,-0.101,0.121,0.030,0.116,0.405,-0.318,0.021,-0.178,0.220,0.014,0.103,-0.207,0.159,0.108,0.281,0.265,0.015,-0.015,-0.170,-0.206,-0.056,-0.226,-0.300,0.213,0.331,0.178,-0.157,-0.016,-0.118,0.228,-0.049,-0.074,-0.166,0.180,0.304,0.226,0.181,0.298,0.010,0.136,-0.079,-0.131,0.064,0.235,-0.129,-0.035,0.179,-0.181,-0.004,0.320,0.028,-0.226]
Dot:
0 0.302*0.279=0.0843
1 0.031*0.132=0.0041
2 0.007*-0.326=-0.0023
3 -0.204*0.303=-0.0618
4 0.179*-0.086=-0.0154
5 0.276*0.252=0.0696
6 0.217*-0.080=-0.0174
7 -0.150*-0.211=0.0317
8 -0.343*-0.574=0.1969
9 0.251*0.223=0.0560
10 -0.011*0.336=-0.0037
11 0.145*0.417=0.0605
12 -0.101*0.054=-0.0055
13 0.121*0.510=0.0617
14 0.030*-0.097=-0.0029
15 0.116*0.321=0.0372
16 0.405*0.234=0.0948
17 -0.318*-0.276=0.0878
18 0.021*0.220=0.0046
19 -0.178*0.351=-0.0625
20 0.220*-0.035=-0.0077
21 0.014*0.117=0.0016
22 0.103*0.034=0.0035
23 -0.207*0.096=-0.0199
24 0.159*0.221=0.0351
25 0.108*0.318=0.0343
26 0.281*0.342=0.0961
27 0.265*-0.093=-0.0246
28 0.015*-0.385=-0.0058
29 -0.015*-0.347=0.0052
30 -0.170*-0.130=0.0221
31 -0.206*-0.020=0.0041
32 -0.056*0.242=-0.0136
33 -0.226*0.114=-0.0258
34 -0.300*0.124=-0.0372
35 0.213*-0.141=-0.0300
36 0.331*0.343=0.1135
37 0.178*0.194=0.0345
38 -0.157*-0.123=0.0193
39 -0.016*-0.054=0.0009
40 -0.118*-0.342=0.0404
41 0.228*0.072=0.0164
42 -0.049*-0.356=0.0174
43 -0.074*-0.044=0.0033
44 -0.166*-0.405=0.0672
45 0.180*-0.361=-0.0650
46 0.304*0.452=0.1374
47 0.226*0.138=0.0312
48 0.181*-0.368=-0.0666
49 0.298*0.031=0.0092
50 0.010*0.284=0.0028
51 0.136*0.124=0.0169
52 -0.079*0.049=-0.0039
53 -0.131*-0.314=0.0411
54 0.064*0.303=0.0194
55 0.235*-0.041=-0.0096
56 -0.129*-0.461=0.0595
57 -0.035*-0.431=0.0151
58 0.179*0.091=0.0163
59 -0.181*-0.282=0.0510
60 -0.004*-0.187=0.0007
61 0.320*0.398=0.1274
62 0.028*0.100=0.0028
63 -0.226*-0.519=0.1173

Sum i=17:
0.0843+0.0041=0.0884
-0.0023=0.0861
-0.0618=0.0243
-0.0154=0.0089
+0.0696=0.0785
-0.0174=0.0611
+0.0317=0.0928
+0.1969=0.2897
+0.0560=0.3457
-0.0037=0.3420
+0.0605=0.4025
-0.0055=0.3970
+0.0617=0.4587
-0.0029=0.4558
+0.0372=0.4930
+0.0948=0.5878
+0.0878=0.6756
+0.0046=0.6802
-0.0625=0.6177
-0.0077=0.6100
+0.0016=0.6116
+0.0035=0.6151
-0.0199=0.5952
+0.0351=0.6303
+0.0343=0.6646
+0.0961=0.7607
-0.0246=0.7361
-0.0058=0.7303
+0.0052=0.7355
+0.0221=0.7576
+0.0041=0.7617
-0.0136=0.7481
-0.0258=0.7223
-0.0372=0.6851
-0.0300=0.6551
+0.1135=0.7686
+0.0345=0.8031
+0.0193=0.8224
+0.0009=0.8233
+0.0404=0.8637
+0.0164=0.8801
+0.0174=0.8975
+0.0033=0.9008
+0.0672=0.9680
-0.0650=0.9030
+0.1374=1.0404
+0.0312=1.0716
-0.0666=1.0050
+0.0092=1.0142
+0.0028=1.0170
+0.0169=1.0339
-0.0039=1.0300
+0.0411=1.0711
+0.0194=1.0905
-0.0096=1.0809
+0.0595=1.1404
+0.0151=1.1555
+0.0163=1.1718
+0.0510=1.2228
+0.0007=1.2235
+0.1274=1.3509
+0.0028=1.3537
+0.1173=1.4710

C_17^a2 ≈ +1.47. W1[3,17]=-0.521. Downward vy increases action2.

i=19 W2 row19:
[0.046,0.232,-0.288,0.102,0.082,0.235,-0.163,-0.090,-0.004,0.220,-0.140,0.486,0.190,0.264,-0.025,0.334,0.082,-0.011,0.276,-0.014,-0.066,0.405,0.142,-0.253,0.079,0.198,0.075,0.161,0.172,-0.215,0.124,0.227,0.185,0.432,0.256,-0.123,0.105,-0.012,-0.356,0.166,-0.056,0.073,-0.213,-0.176,-0.005,-0.006,0.001,0.180,-0.336,-0.135,-0.146,0.038,0.460,0.153,0.318,0.029,0.002,0.071,0.272,-0.416,0.065,0.473,0.199,-0.103]
Dot:
0 0.046*0.279=0.0128
1 0.232*0.132=0.0306
2 -0.288*-0.326=0.0939
3 0.102*0.303=0.0309
4 0.082*-0.086=-0.0071
5 0.235*0.252=0.0592
6 -0.163*-0.080=0.0130
7 -0.090*-0.211=0.0190
8 -0.004*-0.574=0.0023
9 0.220*0.223=0.0491
10 -0.140*0.336=-0.0470
11 0.486*0.417=0.2027
12 0.190*0.054=0.0103
13 0.264*0.510=0.1346
14 -0.025*-0.097=0.0024
15 0.334*0.321=0.1072
16 0.082*0.234=0.0192
17 -0.011*-0.276=0.0030
18 0.276*0.220=0.0607
19 -0.014*0.351=-0.0049
20 -0.066*-0.035=0.0023
21 0.405*0.117=0.0474
22 0.142*0.034=0.0048
23 -0.253*0.096=-0.0243
24 0.079*0.221=0.0175
25 0.198*0.318=0.0630
26 0.075*0.342=0.0257
27 0.161*-0.093=-0.0150
28 0.172*-0.385=-0.0662
29 -0.215*-0.347=0.0746
30 0.124*-0.130=-0.0161
31 0.227*-0.020=-0.0045
32 0.185*0.242=0.0448
33 0.432*0.114=0.0492
34 0.256*0.124=0.0317
35 -0.123*-0.141=0.0173
36 0.105*0.343=0.0360
37 -0.012*0.194=-0.0023
38 -0.356*-0.123=0.0438
39 0.166*-0.054=-0.0090
40 -0.056*-0.342=0.0192
41 0.073*0.072=0.0053
42 -0.213*-0.356=0.0758
43 -0.176*-0.044=0.0077
44 -0.005*-0.405=0.0020
45 -0.006*-0.361=0.0022
46 0.001*0.452=0.0005
47 0.180*0.138=0.0248
48 -0.336*-0.368=0.1236
49 -0.135*0.031=-0.0042
50 -0.146*0.284=-0.0415
51 0.038*0.124=0.0047
52 0.460*0.049=0.0225
53 0.153*-0.314=-0.0480
54 0.318*0.303=0.0964
55 0.029*-0.041=-0.0012
56 0.002*-0.461=-0.0009
57 0.071*-0.431=-0.0306
58 0.272*0.091=0.0248
59 -0.416*-0.282=0.1173
60 0.065*-0.187=-0.0122
61 0.473*0.398=0.1883
62 0.199*0.100=0.0199
63 -0.103*-0.519=0.0535

Sum i=19:
0.0128+0.0306=0.0434
+0.0939=0.1373
+0.0309=0.1682
-0.0071=0.1611
+0.0592=0.2203
+0.0130=0.2333
+0.0190=0.2523
+0.0023=0.2546
+0.0491=0.3037
-0.0470=0.2567
+0.2027=0.4594
+0.0103=0.4697
+0.1346=0.6043
+0.0024=0.6067
+0.1072=0.7139
+0.0192=0.7331
+0.0030=0.7361
+0.0607=0.7968
-0.0049=0.7919
+0.0023=0.7942
+0.0474=0.8416
+0.0048=0.8464
-0.0243=0.8221
+0.0175=0.8396
+0.0630=0.9026
+0.0257=0.9283
-0.0150=0.9133
-0.0662=0.8471
+0.0746=0.9217
-0.0161=0.9056
-0.0045=0.9011
+0.0448=0.9459
+0.0492=0.9951
+0.0317=1.0268
+0.0173=1.0441
+0.0360=1.0801
-0.0023=1.0778
+0.0438=1.1216
-0.0090=1.1126
+0.0192=1.1318
+0.0053=1.1371
+0.0758=1.2129
+0.0077=1.2206
+0.0020=1.2226
+0.0022=1.2248
+0.0005=1.2253
+0.0248=1.2501
+0.1236=1.3737
-0.0042=1.3695
-0.0415=1.3280
+0.0047=1.3327
+0.0225=1.3552
-0.0480=1.3072
+0.0964=1.4036
-0.0012=1.4024
-0.0009=1.4015
-0.0306=1.3709
+0.0248=1.3957
+0.1173=1.5130
-0.0122=1.5008
+0.1883=1.6891
+0.0199=1.7090
+0.0535=1.7625

C_19^a2 ≈ +1.76. W1[3,19]=-0.409. Downward vy increases action2.

i=23 W2 row23:
[0.071,0.429,0.098,0.081,-0.002,-0.005,-0.104,0.227,-0.046,0.035,-0.257,0.019,0.228,-0.152,-0.176,0.256,-0.035,0.044,-0.162,-0.048,0.071,0.116,0.193,-0.043,-0.049,-0.003,0.131,-0.276,-0.115,-0.077,0.003,0.201,0.038,-0.160,0.163,0.192,0.204,-0.252,0.020,-0.325,-0.141,-0.037,-0.007,-0.167,0.035,0.040,0.125,0.244,0.017,0.304,0.106,0.056,0.339,0.170,-0.246,-0.163,-0.171,0.067,-0.203,0.170,-0.450,-0.050,-0.145,0.188]
Dot:
0 0.071*0.279=0.0198
1 0.429*0.132=0.0566
2 0.098*-0.326=-0.0319
3 0.081*0.303=0.0245
4 -0.002*-0.086=0.0002
5 -0.005*0.252=-0.0013
6 -0.104*-0.080=0.0083
7 0.227*-0.211=-0.0479
8 -0.046*-0.574=0.0264
9 0.035*0.223=0.0078
10 -0.257*0.336=-0.0864
11 0.019*0.417=0.0079
12 0.228*0.054=0.0123
13 -0.152*0.510=-0.0775
14 -0.176*-0.097=0.0171
15 0.256*0.321=0.0822
16 -0.035*0.234=-0.0082
17 0.044*-0.276=-0.0121
18 -0.162*0.220=-0.0356
19 -0.048*0.351=-0.0168
20 0.071*-0.035=-0.0025
21 0.116*0.117=0.0136
22 0.193*0.034=0.0066
23 -0.043*0.096=-0.0041
24 -0.049*0.221=-0.0108
25 -0.003*0.318=-0.0010
26 0.131*0.342=0.0448
27 -0.276*-0.093=0.0257
28 -0.115*-0.385=0.0443
29 -0.077*-0.347=0.0267
30 0.003*-0.130=-0.0004
31 0.201*-0.020=-0.0040
32 0.038*0.242=0.0092
33 -0.160*0.114=-0.0182
34 0.163*0.124=0.0202
35 0.192*-0.141=-0.0271
36 0.204*0.343=0.0700
37 -0.252*0.194=-0.0489
38 0.020*-0.123=-0.0025
39 -0.325*-0.054=0.0176
40 -0.141*-0.342=0.0482
41 -0.037*0.072=-0.0027
42 -0.007*-0.356=0.0025
43 -0.167*-0.044=0.0073
44 0.035*-0.405=-0.0142
45 0.040*-0.361=-0.0144
46 0.125*0.452=0.0565
47 0.244*0.138=0.0337
48 0.017*-0.368=-0.0063
49 0.304*0.031=0.0094
50 0.106*0.284=0.0301
51 0.056*0.124=0.0069
52 0.339*0.049=0.0166
53 0.170*-0.314=-0.0534
54 -0.246*0.303=-0.0745
55 -0.163*-0.041=0.0067
56 -0.171*-0.461=0.0788
57 0.067*-0.431=-0.0289
58 -0.203*0.091=-0.0185
59 0.170*-0.282=-0.0479
60 -0.450*-0.187=0.0842
61 -0.050*0.398=-0.0199
62 -0.145*0.100=-0.0145
63 0.188*-0.519=-0.0976

Sum i=23:
0.0198+0.0566=0.0764
-0.0319=0.0445
+0.0245=0.0690
+0.0002=0.0692
-0.0013=0.0679
+0.0083=0.0762
-0.0479=0.0283
+0.0264=0.0547
+0.0078=0.0625
-0.0864=-0.0239
+0.0079=-0.0160
+0.0123=-0.0037
-0.0775=-0.0812
+0.0171=-0.0641
+0.0822=0.0181
-0.0082=0.0099
-0.0121=-0.0022
-0.0356=-0.0378
-0.0168=-0.0546
-0.0025=-0.0571
+0.0136=-0.0435
+0.0066=-0.0369
-0.0041=-0.0410
-0.0108=-0.0518
-0.0010=-0.0528
+0.0448=-0.0080
+0.0257=0.0177
+0.0443=0.0620
+0.0267=0.0887
-0.0004=0.0883
-0.0040=0.0843
+0.0092=0.0935
-0.0182=0.0753
+0.0202=0.0955
-0.0271=0.0684
+0.0700=0.1384
-0.0489=0.0895
-0.0025=0.0870
+0.0176=0.1046
+0.0482=0.1528
-0.0027=0.1501
+0.0025=0.1526
+0.0073=0.1599
-0.0142=0.1457
-0.0144=0.1313
+0.0565=0.1878
+0.0337=0.2215
-0.0063=0.2152
+0.0094=0.2246
+0.0301=0.2547
+0.0069=0.2616
+0.0166=0.2782
-0.0534=0.2248
-0.0745=0.1503
+0.0067=0.1570
+0.0788=0.2358
-0.0289=0.2069
-0.0185=0.1884
-0.0479=0.1405
+0.0842=0.2247
-0.0199=0.2048
-0.0145=0.1903
-0.0976=0.0927

C_23^a2 ≈ +0.09. W1[3,23]=-0.534. Downward vy increases action2 slightly.

i=24 W2 row24:
[-0.144,-0.074,-0.127,-0.092,-0.118,-0.339,0.114,0.190,0.005,-0.365,-0.123,-0.011,-0.128,-0.117,0.048,-0.119,-0.372,-0.154,-0.003,0.070,-0.278,-0.222,-0.062,-0.213,0.249,-0.099,-0.313,-0.110,0.454,0.148,-0.216,0.067,0.066,-0.160,-0.018,-0.044,0.050,0.120,0.392,0.249,-0.017,0.142,0.005,-0.020,0.153,0.161,-0.182,0.304,-0.016,0.406,-0.043,0.044,-0.343,0.197,0.033,0.137,0.108,0.077,-0.012,0.263,-0.215,0.367,-0.345,0.136]
Dot:
0 -0.144*0.279=-0.0402
1 -0.074*0.132=-0.0098
2 -0.127*-0.326=0.0414
3 -0.092*0.303=-0.0279
4 -0.118*-0.086=0.0101
5 -0.339*0.252=-0.0854
6 0.114*-0.080=-0.0091
7 0.190*-0.211=-0.0401
8 0.005*-0.574=-0.0029
9 -0.365*0.223=-0.0814
10 -0.123*0.336=-0.0413
11 -0.011*0.417=-0.0046
12 -0.128*0.054=-0.0069
13 -0.117*0.510=-0.0597
14 0.048*-0.097=-0.0047
15 -0.119*0.321=-0.0382
16 -0.372*0.234=-0.0870
17 -0.154*-0.276=0.0425
18 -0.003*0.220=-0.0007
19 0.070*0.351=0.0246
20 -0.278*-0.035=0.0097
21 -0.222*0.117=-0.0260
22 -0.062*0.034=-0.0021
23 -0.213*0.096=-0.0204
24 0.249*0.221=0.0550
25 -0.099*0.318=-0.0315
26 -0.313*0.342=-0.1070
27 -0.110*-0.093=0.0102
28 0.454*-0.385=-0.1748
29 0.148*-0.347=-0.0514
30 -0.216*-0.130=0.0281
31 0.067*-0.020=-0.0013
32 0.066*0.242=0.0160
33 -0.160*0.114=-0.0182
34 -0.018*0.124=-0.0022
35 -0.044*-0.141=0.0062
36 0.050*0.343=0.0172
37 0.120*0.194=0.0233
38 0.392*-0.123=-0.0482
39 0.249*-0.054=-0.0134
40 -0.017*-0.342=0.0058
41 0.142*0.072=0.0102
42 0.005*-0.356=-0.0018
43 -0.020*-0.044=0.0009
44 0.153*-0.405=-0.0620
45 0.161*-0.361=-0.0581
46 -0.182*0.452=-0.0823
47 0.304*0.138=0.0420
48 -0.016*-0.368=0.0059
49 0.406*0.031=0.0126
50 -0.043*0.284=-0.0122
51 0.044*0.124=0.0055
52 -0.343*0.049=-0.0168
53 0.197*-0.314=-0.0619
54 0.033*0.303=0.0100
55 0.137*-0.041=-0.0056
56 0.108*-0.461=-0.0498
57 0.077*-0.431=-0.0332
58 -0.012*0.091=-0.0011
59 0.263*-0.282=-0.0742
60 -0.215*-0.187=0.0402
61 0.367*0.398=0.1461
62 -0.345*0.100=-0.0345
63 0.136*-0.519=-0.0706

Sum i=24:
-0.0402-0.0098=-0.0500
+0.0414=-0.0086
-0.0279=-0.0365
+0.0101=-0.0264
-0.0854=-0.1118
-0.0091=-0.1209
-0.0401=-0.1610
-0.0029=-0.1639
-0.0814=-0.2453
-0.0413=-0.2866
-0.0046=-0.2912
-0.0069=-0.2981
-0.0597=-0.3578
-0.0047=-0.3625
-0.0382=-0.4007
-0.0870=-0.4877
+0.0425=-0.4452
-0.0007=-0.4459
+0.0246=-0.4213
+0.0097=-0.4116
-0.0260=-0.4376
-0.0021=-0.4397
-0.0204=-0.4601
+0.0550=-0.4051
-0.0315=-0.4366
-0.1070=-0.5436
+0.0102=-0.5334
-0.1748=-0.7082
-0.0514=-0.7596
+0.0281=-0.7315
-0.0013=-0.7328
+0.0160=-0.7168
-0.0182=-0.7350
-0.0022=-0.7372
+0.0062=-0.7310
+0.0172=-0.7138
+0.0233=-0.6905
-0.0482=-0.7387
-0.0134=-0.7521
+0.0058=-0.7463
+0.0102=-0.7361
-0.0018=-0.7379
+0.0009=-0.7370
-0.0620=-0.7990
-0.0581=-0.8571
-0.0823=-0.9394
+0.0420=-0.8974
+0.0059=-0.8915
+0.0126=-0.8789
-0.0122=-0.8911
+0.0055=-0.8856
-0.0168=-0.9024
-0.0619=-0.9643
+0.0100=-0.9543
-0.0056=-0.9599
-0.0498=-1.0097
-0.0332=-1.0429
-0.0011=-1.0440
-0.0742=-1.1182
+0.0402=-1.0780
+0.1461=-0.9319
-0.0345=-0.9664
-0.0706=-1.0370

C_24^a2 ≈ -1.04. W1[3,24]=0.277. Downward vy increases action2.

i=27 W2 row27:
[0.434,0.020,0.159,0.132,-0.054,0.425,-0.523,-0.027,0.150,-0.100,0.023,-0.162,-0.047,0.289,0.198,0.040,-0.089,-0.209,0.191,0.299,-0.024,0.117,0.080,0.242,0.403,-0.202,-0.018,-0.534,-0.298,-0.332,-0.346,-0.267,0.169,0.158,-0.266,0.121,0.280,0.043,-0.028,0.120,-0.446,0.062,0.078,0.309,-0.054,-0.469,0.003,0.065,0.313,0.137,-0.157,0.053,-0.160,0.075,0.264,0.104,-0.432,-0.119,-0.044,-0.034,-0.147,0.495,-0.095,-0.356]
Dot:
0 0.434*0.279=0.1211
1 0.020*0.132=0.0026
2 0.159*-0.326=-0.0518
3 0.132*0.303=0.0400
4 -0.054*-0.086=0.0046
5 0.425*0.252=0.1071
6 -0.523*-0.080=0.0418
7 -0.027*-0.211=0.0057
8 0.150*-0.574=-0.0861
9 -0.100*0.223=-0.0223
10 0.023*0.336=0.0077
11 -0.162*0.417=-0.0676
12 -0.047*0.054=-0.0025
13 0.289*0.510=0.1474
14 0.198*-0.097=-0.0192
15 0.040*0.321=0.0128
16 -0.089*0.234=-0.0208
17 -0.209*-0.276=0.0577
18 0.191*0.220=0.0420
19 0.299*0.351=0.1049
20 -0.024*-0.035=0.0008
21 0.117*0.117=0.0137
22 0.080*0.034=0.0027
23 0.242*0.096=0.0232
24 0.403*0.221=0.0891
25 -0.202*0.318=-0.0642
26 -0.018*0.342=-0.0062
27 -0.534*-0.093=0.0497
28 -0.298*-0.385=0.1147
29 -0.332*-0.347=0.1152
30 -0.346*-0.130=0.0450
31 -0.267*-0.020=0.0053
32 0.169*0.242=0.0409
33 0.158*0.114=0.0180
34 -0.266*0.124=-0.0330
35 0.121*-0.141=-0.0171
36 0.280*0.343=0.0960
37 0.043*0.194=0.0083
38 -0.028*-0.123=0.0034
39 0.120*-0.054=-0.0065
40 -0.446*-0.342=0.1525
41 0.062*0.072=0.0045
42 0.078*-0.356=-0.0278
43 0.309*-0.044=-0.0136
44 -0.054*-0.405=0.0219
45 -0.469*-0.361=0.1693
46 0.003*0.452=0.0014
47 0.065*0.138=0.0090
48 0.313*-0.368=-0.1152
49 0.137*0.031=0.0042
50 -0.157*0.284=-0.0446
51 0.053*0.124=0.0066
52 -0.160*0.049=-0.0078
53 0.075*-0.314=-0.0236
54 0.264*0.303=0.0800
55 0.104*-0.041=-0.0043
56 -0.432*-0.461=0.1992
57 -0.119*-0.431=0.0513
58 -0.044*0.091=-0.0040
59 -0.034*-0.282=0.0096
60 -0.147*-0.187=0.0275
61 0.495*0.398=0.1970
62 -0.095*0.100=-0.0095
63 -0.356*-0.519=0.1848

Sum i=27:
0.1211+0.0026=0.1237
-0.0518=0.0719
+0.0400=0.1119
+0.0046=0.1165
+0.1071=0.2236
+0.0418=0.2654
+0.0057=0.2711
-0.0861=0.1850
-0.0223=0.1627
+0.0077=0.1704
-0.0676=0.1028
-0.0025=0.1003
+0.1474=0.2477
-0.0192=0.2285
+0.0128=0.2413
-0.0208=0.2205
+0.0577=0.2782
+0.0420=0.3202
+0.1049=0.4251
+0.0008=0.4259
+0.0137=0.4396
+0.0027=0.4423
+0.0232=0.4655
+0.0891=0.5546
-0.0642=0.4904
-0.0062=0.4842
+0.0497=0.5339
+0.1147=0.6486
+0.1152=0.7638
+0.0450=0.8088
+0.0053=0.8141
+0.0409=0.8550
+0.0180=0.8730
-0.0330=0.8400
-0.0171=0.8229
+0.0960=0.9189
+0.0083=0.9272
+0.0034=0.9306
-0.0065=0.9241
+0.1525=1.0766
+0.0045=1.0811
-0.0278=1.0533
-0.0136=1.0397
+0.0219=1.0616
+0.1693=1.2309
+0.0014=1.2323
+0.0090=1.2413
-0.1152=1.1261
+0.0042=1.1303
-0.0446=1.0857
+0.0066=1.0923
-0.0078=1.0845
-0.0236=1.0609
+0.0800=1.1409
-0.0043=1.1366
+0.1992=1.3358
+0.0513=1.3871
-0.0040=1.3831
+0.0096=1.3927
+0.0275=1.4202
+0.1970=1.6172
-0.0095=1.6077
+0.1848=1.7925

C_27^a2 ≈ +1.79. W1[3,27]=-0.336. Downward vy increases action2.

i=32 W2 row32:
[-0.101,0.226,0.088,-0.521,-0.051,0.325,0.365,-0.217,0.057,-0.414,0.004,-0.200,0.370,-0.472,0.060,-0.160,0.139,-0.021,-0.025,-0.103,0.019,0.022,0.097,-0.067,-0.151,-0.076,-0.089,0.269,0.130,0.497,0.087,0.451,0.057,0.065,0.159,-0.122,-0.096,-0.092,-0.180,-0.119,0.413,-0.111,-0.027,-0.275,0.027,-0.035,-0.396,-0.074,0.165,-0.322,0.049,-0.169,-0.121,0.001,0.106,-0.435,0.027,0.205,0.177,0.282,0.089,-0.026,0.293,0.136]
Dot:
0 -0.101*0.279=-0.0282
1 0.226*0.132=0.0298
2 0.088*-0.326=-0.0287
3 -0.521*0.303=-0.1579
4 -0.051*-0.086=0.0044
5 0.325*0.252=0.0819
6 0.365*-0.080=-0.0292
7 -0.217*-0.211=0.0458
8 0.057*-0.574=-0.0327
9 -0.414*0.223=-0.0923
10 0.004*0.336=0.0013
11 -0.200*0.417=-0.0834
12 0.370*0.054=0.0200
13 -0.472*0.510=-0.2407
14 0.060*-0.097=-0.0058
15 -0.160*0.321=-0.0514
16 0.139*0.234=0.0325
17 -0.021*-0.276=0.0058
18 -0.025*0.220=-0.0055
19 -0.103*0.351=-0.0362
20 0.019*-0.035=-0.0007
21 0.022*0.117=0.0026
22 0.097*0.034=0.0033
23 -0.067*0.096=-0.0064
24 -0.151*0.221=-0.0334
25 -0.076*0.318=-0.0242
26 -0.089*0.342=-0.0304
27 0.269*-0.093=-0.0250
28 0.130*-0.385=-0.0501
29 0.497*-0.347=-0.1725
30 0.087*-0.130=-0.0113
31 0.451*-0.020=-0.0090
32 0.057*0.242=0.0138
33 0.065*0.114=0.0074
34 0.159*0.124=0.0197
35 -0.122*-0.141=0.0172
36 -0.096*0.343=-0.0329
37 -0.092*0.194=-0.0178
38 -0.180*-0.123=0.0221
39 -0.119*-0.054=0.0064
40 0.413*-0.342=-0.1412
41 -0.111*0.072=-0.0080
42 -0.027*-0.356=0.0096
43 -0.275*-0.044=0.0121
44 0.027*-0.405=-0.0109
45 -0.035*-0.361=0.0126
46 -0.396*0.452=-0.1790
47 -0.074*0.138=-0.0102
48 0.165*-0.368=-0.0607
49 -0.322*0.031=-0.0100
50 0.049*0.284=0.0139
51 -0.169*0.124=-0.0210
52 -0.121*0.049=-0.0059
53 0.001*-0.314=-0.0003
54 0.106*0.303=0.0321
55 -0.435*-0.041=0.0178
56 0.027*-0.461=-0.0124
57 0.205*-0.431=-0.0884
58 0.177*0.091=0.0161
59 0.282*-0.282=-0.0795
60 0.089*-0.187=-0.0166
61 -0.026*0.398=-0.0103
62 0.293*0.100=0.0293
63 0.136*-0.519=-0.0706

Sum i=32:
-0.0282+0.0298=0.0016
-0.0287=-0.0271
-0.1579=-0.1850
+0.0044=-0.1806
+0.0819=-0.0987
-0.0292=-0.1279
+0.0458=-0.0821
-0.0327=-0.1148
-0.0923=-0.2071
+0.0013=-0.2058
-0.0834=-0.2892
+0.0200=-0.2692
-0.2407=-0.5099
-0.0058=-0.5157
-0.0514=-0.5671
+0.0325=-0.5346
+0.0058=-0.5288
-0.0055=-0.5343
-0.0362=-0.5705
-0.0007=-0.5712
+0.0026=-0.5686
+0.0033=-0.5653
-0.0064=-0.5717
-0.0334=-0.6051
-0.0242=-0.6293
-0.0304=-0.6597
-0.0250=-0.6847
-0.0501=-0.7348
-0.1725=-0.9073
-0.0113=-0.9186
-0.0090=-0.9276
+0.0138=-0.9138
+0.0074=-0.9064
+0.0197=-0.8867
+0.0172=-0.8695
-0.0329=-0.9024
-0.0178=-0.9202
+0.0221=-0.8981
+0.0064=-0.8917
-0.1412=-1.0329
-0.0080=-1.0409
+0.0096=-1.0313
+0.0121=-1.0192
-0.0109=-1.0301
+0.0126=-1.0175
-0.1790=-1.1965
-0.0102=-1.2067
-0.0607=-1.2674
-0.0100=-1.2774
+0.0139=-1.2635
-0.0210=-1.2845
-0.0059=-1.2904
-0.0003=-1.2907
+0.0321=-1.2586
+0.0178=-1.2408
-0.0124=-1.2532
-0.0884=-1.3416
+0.0161=-1.3255
-0.0795=-1.4050
-0.0166=-1.4216
-0.0103=-1.4319
+0.0293=-1.4026
-0.0706=-1.4732

C_32^a2 ≈ -1.47. W1[3,32]=0.355. Downward vy increases action2.

i=36 W2 row36:
[-0.095,-0.184,0.420,-0.018,-0.100,-0.044,-0.331,0.302,0.111,-0.193,-0.170,-0.220,-0.235,-0.329,0.049,-0.350,-0.086,0.282,-0.119,-0.110,-0.290,0.199,-0.052,-0.072,0.241,0.127,-0.120,0.201,0.198,0.138,0.461,-0.056,0.279,-0.404,-0.155,0.415,-0.013,-0.254,0.214,0.296,0.025,0.087,-0.060,0.165,0.005,-0.052,-0.561,-0.064,0.454,0.215,-0.114,0.180,-0.094,0.033,-0.077,0.355,0.378,0.047,-0.648,0.166,0.234,-0.148,-0.118,0.100]
Dot:
0 -0.095*0.279=-0.0265
1 -0.184*0.132=-0.0243
2 0.420*-0.326=-0.1369
3 -0.018*0.303=-0.0055
4 -0.100*-0.086=0.0086
5 -0.044*0.252=-0.0111
6 -0.331*-0.080=0.0265
7 0.302*-0.211=-0.0637
8 0.111*-0.574=-0.0637
9 -0.193*0.223=-0.0430
10 -0.170*0.336=-0.0571
11 -0.220*0.417=-0.0917
12 -0.235*0.054=-0.0127
13 -0.329*0.510=-0.1678
14 0.049*-0.097=-0.0048
15 -0.350*0.321=-0.1124
16 -0.086*0.234=-0.0201
17 0.282*-0.276=-0.0778
18 -0.119*0.220=-0.0262
19 -0.110*0.351=-0.0386
20 -0.290*-0.035=0.0102
21 0.199*0.117=0.0233
22 -0.052*0.034=-0.0018
23 -0.072*0.096=-0.0069
24 0.241*0.221=0.0533
25 0.127*0.318=0.0404
26 -0.120*0.342=-0.0410
27 0.201*-0.093=-0.0187
28 0.198*-0.385=-0.0762
29 0.138*-0.347=-0.0479
30 0.461*-0.130=-0.0599
31 -0.056*-0.020=0.0011
32 0.279*0.242=0.0675
33 -0.404*0.114=-0.0461
34 -0.155*0.124=-0.0192
35 0.415*-0.141=-0.0585
36 -0.013*0.343=-0.0045
37 -0.254*0.194=-0.0493
38 0.214*-0.123=-0.0263
39 0.296*-0.054=-0.0160
40 0.025*-0.342=-0.0086
41 0.087*0.072=0.0063
42 -0.060*-0.356=0.0214
43 0.165*-0.044=-0.0073
44 0.005*-0.405=-0.0020
45 -0.052*-0.361=0.0188
46 -0.561*0.452=-0.2536
47 -0.064*0.138=-0.0088
48 0.454*-0.368=-0.1671
49 0.215*0.031=0.0067
50 -0.114*0.284=-0.0324
51 0.180*0.124=0.0223
52 -0.094*0.049=-0.0046
53 0.033*-0.314=-0.0104
54 -0.077*0.303=-0.0233
55 0.355*-0.041=-0.0146
56 0.378*-0.461=-0.1743
57 0.047*-0.431=-0.0203
58 -0.648*0.091=-0.0590
59 0.166*-0.282=-0.0468
60 0.234*-0.187=-0.0438
61 -0.148*0.398=-0.0589
62 -0.118*0.100=-0.0118
63 0.100*-0.519=-0.0519

Sum i=36:
-0.0265-0.0243=-0.0508
-0.1369=-0.1877
-0.0055=-0.1932
+0.0086=-0.1846
-0.0111=-0.1957
+0.0265=-0.1692
-0.0637=-0.2329
-0.0637=-0.2966
-0.0430=-0.3396
-0.0571=-0.3967
-0.0917=-0.4884
-0.0127=-0.5011
-0.1678=-0.6689
-0.0048=-0.6737
-0.1124=-0.7861
-0.0201=-0.8062
-0.0778=-0.8840
-0.0262=-0.9102
-0.0386=-0.9488
+0.0102=-0.9386
+0.0233=-0.9153
-0.0018=-0.9171
-0.0069=-0.9240
+0.0533=-0.8707
+0.0404=-0.8303
-0.0410=-0.8713
-0.0187=-0.8900
-0.0762=-0.9662
-0.0479=-1.0141
-0.0599=-1.0740
+0.0011=-1.0729
+0.0675=-1.0054
-0.0461=-1.0515
-0.0192=-1.0707
-0.0585=-1.1292
-0.0045=-1.1337
-0.0493=-1.1830
-0.0263=-1.2093
-0.0160=-1.2253
-0.0086=-1.2339
+0.0063=-1.2276
+0.0214=-1.2062
-0.0073=-1.2135
-0.0020=-1.2155
+0.0188=-1.1967
-0.2536=-1.4503
-0.0088=-1.4591
-0.1671=-1.6262
+0.0067=-1.6195
-0.0324=-1.6519
+0.0223=-1.6296
-0.0046=-1.6342
-0.0104=-1.6446
-0.0233=-1.6679
-0.0146=-1.6825
-0.1743=-1.8568
-0.0203=-1.8771
-0.0590=-1.9361
-0.0468=-1.9829
-0.0438=-2.0267
-0.0589=-2.0856
-0.0118=-2.0974
-0.0519=-2.1493

C_36^a2 ≈ -2.15. W1[3,36]=0.322. Downward vy increases action2.

i=39 W2 row39:
[0.110,-0.210,0.309,-0.202,0.085,-0.145,-0.041,0.106,-0.081,-0.130,-0.410,0.099,0.255,-0.262,0.126,-0.204,0.262,-0.037,-0.228,-0.286,0.272,-0.008,-0.217,0.143,-0.302,-0.273,-0.436,0.056,0.276,0.123,-0.111,-0.155,-0.074,-0.202,0.054,-0.226,-0.520,-0.114,0.029,-0.085,0.251,-0.306,-0.154,-0.155,-0.019,0.026,-0.308,-0.118,0.177,0.097,0.089,-0.106,0.350,0.118,-0.003,0.108,-0.054,0.202,0.070,0.041,0.106,-0.008,-0.231,0.154]
Dot:
0 0.110*0.279=0.0307
1 -0.210*0.132=-0.0277
2 0.309*-0.326=-0.1007
3 -0.202*0.303=-0.0612
4 0.085*-0.086=-0.0073
5 -0.145*0.252=-0.0365
6 -0.041*-0.080=0.0033
7 0.106*-0.211=-0.0224
8 -0.081*-0.574=0.0465
9 -0.130*0.223=-0.0290
10 -0.410*0.336=-0.1378
11 0.099*0.417=0.0413
12 0.255*0.054=0.0138
13 -0.262*0.510=-0.1336
14 0.126*-0.097=-0.0122
15 -0.204*0.321=-0.0655
16 0.262*0.234=0.0613
17 -0.037*-0.276=0.0102
18 -0.228*0.220=-0.0502
19 -0.286*0.351=-0.1004
20 0.272*-0.035=-0.0095
21 -0.008*0.117=-0.0009
22 -0.217*0.034=-0.0074
23 0.143*0.096=0.0137
24 -0.302*0.221=-0.0667
25 -0.273*0.318=-0.0868
26 -0.436*0.342=-0.1491
27 0.056*-0.093=-0.0052
28 0.276*-0.385=-0.1063
29 0.123*-0.347=-0.0427
30 -0.111*-0.130=0.0144
31 -0.155*-0.020=0.0031
32 -0.074*0.242=-0.0179
33 -0.202*0.114=-0.0230
34 0.054*0.124=0.0067
35 -0.226*-0.141=0.0319
36 -0.520*0.343=-0.1784
37 -0.114*0.194=-0.0221
38 0.029*-0.123=-0.0036
39 -0.085*-0.054=0.0046
40 0.251*-0.342=-0.0858
41 -0.306*0.072=-0.0220
42 -0.154*-0.356=0.0548
43 -0.155*-0.044=0.0068
44 -0.019*-0.405=0.0077
45 0.026*-0.361=-0.0094
46 -0.308*0.452=-0.1392
47 -0.118*0.138=-0.0163
48 0.177*-0.368=-0.0651
49 0.097*0.031=0.0030
50 0.089*0.284=0.0253
51 -0.106*0.124=-0.0131
52 0.350*0.049=0.0172
53 0.118*-0.314=-0.0371
54 -0.003*0.303=-0.0009
55 0.108*-0.041=-0.0044
56 -0.054*-0.461=0.0249
57 0.202*-0.431=-0.0871
58 0.070*0.091=0.0064
59 0.041*-0.282=-0.0116
60 0.106*-0.187=-0.0198
61 -0.008*0.398=-0.0032
62 -0.231*0.100=-0.0231
63 0.154*-0.519=-0.0799

Sum i=39:
0.0307-0.0277=0.0030
-0.1007=-0.0977
-0.0612=-0.1589
-0.0073=-0.1662
-0.0365=-0.2027
+0.0033=-0.1994
-0.0224=-0.2218
+0.0465=-0.1753
-0.0290=-0.2043
-0.1378=-0.3421
+0.0413=-0.3008
+0.0138=-0.2870
-0.1336=-0.4206
-0.0122=-0.4328
-0.0655=-0.4983
+0.0613=-0.4370
+0.0102=-0.4268
-0.0502=-0.4770
-0.1004=-0.5774
-0.0095=-0.5869
-0.0009=-0.5878
-0.0074=-0.5952
+0.0137=-0.5815
-0.0667=-0.6482
-0.0868=-0.7350
-0.1491=-0.8841
-0.0052=-0.8893
-0.1063=-0.9956
-0.0427=-1.0383
+0.0144=-1.0239
+0.0031=-1.0208
-0.0179=-1.0387
-0.0230=-1.0617
+0.0067=-1.0550
+0.0319=-1.0231
-0.1784=-1.2015
-0.0221=-1.2236
-0.0036=-1.2272
+0.0046=-1.2226
-0.0858=-1.3084
-0.0220=-1.3304
+0.0548=-1.2756
+0.0068=-1.2688
+0.0077=-1.2611
-0.0094=-1.2705
-0.1392=-1.4097
-0.0163=-1.4260
-0.0651=-1.4911
+0.0030=-1.4881
+0.0253=-1.4628
-0.0131=-1.4759
+0.0172=-1.4587
-0.0371=-1.4958
-0.0009=-1.4967
-0.0044=-1.5011
+0.0249=-1.4762
-0.0871=-1.5633
+0.0064=-1.5569
-0.0116=-1.5685
-0.0198=-1.5883
-0.0032=-1.5915
-0.0231=-1.6146
-0.0799=-1.6945

C_39^a2 ≈ -1.69. W1[3,39]=0.482. Downward vy increases action2.

i=40 W2 row40:
[-0.372,-0.194,0.106,0.333,0.152,0.084,0.272,-0.167,-0.064,-0.086,-0.290,-0.345,0.395,-0.074,0.113,0.213,-0.304,-0.198,-0.329,-0.334,-0.171,0.142,0.010,-0.064,-0.301,-0.007,0.142,0.309,0.346,0.071,-0.068,0.113,-0.329,0.170,-0.079,-0.214,-0.302,-0.141,-0.409,-0.105,-0.177,-0.091,0.112,-0.073,0.154,0.371,-0.180,-0.191,-0.005,-0.022,-0.018,0.159,0.062,-0.243,0.191,-0.165,0.020,0.176,-0.131,0.285,0.110,-0.157,0.067,-0.004]
Dot:
0 -0.372*0.279=-0.1038
1 -0.194*0.132=-0.0256
2 0.106*-0.326=-0.0346
3 0.333*0.303=0.1009
4 0.152*-0.086=-0.0131
5 0.084*0.252=0.0212
6 0.272*-0.080=-0.0218
7 -0.167*-0.211=0.0352
8 -0.064*-0.574=0.0367
9 -0.086*0.223=-0.0192
10 -0.290*0.336=-0.0974
11 -0.345*0.417=-0.1439
12 0.395*0.054=0.0213
13 -0.074*0.510=-0.0377
14 0.113*-0.097=-0.0110
15 0.213*0.321=0.0684
16 -0.304*0.234=-0.0711
17 -0.198*-0.276=0.0546
18 -0.329*0.220=-0.0724
19 -0.334*0.351=-0.1172
20 -0.171*-0.035=0.0060
21 0.142*0.117=0.0166
22 0.010*0.034=0.0003
23 -0.064*0.096=-0.0061
24 -0.301*0.221=-0.0665
25 -0.007*0.318=-0.0022
26 0.142*0.342=0.0486
27 0.309*-0.093=-0.0287
28 0.346*-0.385=-0.1332
29 0.071*-0.347=-0.0246
30 -0.068*-0.130=0.0088
31 0.113*-0.020=-0.0023
32 -0.329*0.242=-0.0796
33 0.170*0.114=0.0194
34 -0.079*0.124=-0.0098
35 -0.214*-0.141=0.0302
36 -0.302*0.343=-0.1036
37 -0.141*0.194=-0.0274
38 -0.409*-0.123=0.0503
39 -0.105*-0.054=0.0057
40 -0.177*-0.342=0.0605
41 -0.091*0.072=-0.0066
42 0.112*-0.356=-0.0399
43 -0.073*-0.044=0.0032
44 0.154*-0.405=-0.0624
45 0.371*-0.361=-0.1339
46 -0.180*0.452=-0.0814
47 -0.191*0.138=-0.0264
48 -0.005*-0.368=0.0018
49 -0.022*0.031=-0.0007
50 -0.018*0.284=-0.0051
51 0.159*0.124=0.0197
52 0.062*0.049=0.0030
53 -0.243*-0.314=0.0763
54 0.191*0.303=0.0579
55 -0.165*-0.041=0.0068
56 0.020*-0.461=-0.0092
57 0.176*-0.431=-0.0759
58 -0.131*0.091=-0.0119
59 0.285*-0.282=-0.0804
60 0.110*-0.187=-0.0206
61 -0.157*0.398=-0.0625
62 0.067*0.100=0.0067
63 -0.004*-0.519=0.0021

Sum i=40:
-0.1038-0.0256=-0.1294
-0.0346=-0.1640
+0.1009=-0.0631
-0.0131=-0.0762
+0.0212=-0.0550
-0.0218=-0.0768
+0.0352=-0.0416
+0.0367=-0.0049
-0.0192=-0.0241
-0.0974=-0.1215
-0.1439=-0.2654
+0.0213=-0.2441
-0.0377=-0.2818
-0.0110=-0.2928
+0.0684=-0.2244
-0.0711=-0.2955
+0.0546=-0.2409
-0.0724=-0.3133
-0.1172=-0.4305
+0.0060=-0.4245
+0.0166=-0.4079
+0.0003=-0.4076
-0.0061=-0.4137
-0.0665=-0.4802
-0.0022=-0.4824
+0.0486=-0.4338
-0.0287=-0.4625
-0.1332=-0.5957
-0.0246=-0.6203
+0.0088=-0.6115
-0.0023=-0.6138
-0.0796=-0.6934
+0.0194=-0.6740
-0.0098=-0.6838
+0.0302=-0.6536
-0.1036=-0.7572
-0.0274=-0.7846
+0.0503=-0.7343
+0.0057=-0.7286
+0.0605=-0.6681
-0.0066=-0.6747
-0.0399=-0.7146
+0.0032=-0.7114
-0.0624=-0.7738
-0.1339=-0.9077
-0.0814=-0.9891
-0.0264=-1.0155
+0.0018=-1.0137
-0.0007=-1.0144
-0.0051=-1.0195
+0.0197=-0.9998
+0.0030=-0.9968
+0.0763=-0.9205
+0.0579=-0.8626
+0.0068=-0.8558
-0.0092=-0.8650
-0.0759=-0.9409
-0.0119=-0.9528
-0.0804=-1.0332
-0.0206=-1.0538
-0.0625=-1.1163
+0.0067=-1.1096
+0.0021=-1.1075

C_40^a2 ≈ -1.11. W1[3,40]=0.306. Downward vy increases action2.

i=41 W2 row41:
[-0.464,0.151,-0.174,-0.297,0.357,-0.075,0.264,-0.113,0.163,-0.040,-0.129,-0.079,0.296,-0.297,0.081,0.059,0.419,0.196,-0.282,-0.160,-0.050,-0.099,-0.349,-0.282,0.246,0.150,-0.136,0.286,0.167,0.064,0.010,0.389,-0.315,0.167,0.073,-0.133,0.223,-0.438,-0.226,-0.514,0.153,-0.449,0.015,0.031,0.167,0.525,0.113,0.008,-0.157,-0.630,0.321,0.020,0.373,-0.241,0.493,0.105,-0.103,0.037,0.202,-0.006,-0.198,-0.137,0.386,0.100]
Dot:
0 -0.464*0.279=-0.1295
1 0.151*0.132=0.0199
2 -0.174*-0.326=0.0567
3 -0.297*0.303=-0.0900
4 0.357*-0.086=-0.0307
5 -0.075*0.252=-0.0189
6 0.264*-0.080=-0.0211
7 -0.113*-0.211=0.0238
8 0.163*-0.574=-0.0936
9 -0.040*0.223=-0.0089
10 -0.129*0.336=-0.0433
11 -0.079*0.417=-0.0329
12 0.296*0.054=0.0160
13 -0.297*0.510=-0.1515
14 0.081*-0.097=-0.0079
15 0.059*0.321=0.0189
16 0.419*0.234=0.0980
17 0.196*-0.276=-0.0541
18 -0.282*0.220=-0.0620
19 -0.160*0.351=-0.0562
20 -0.050*-0.035=0.0018
21 -0.099*0.117=-0.0116
22 -0.349*0.034=-0.0119
23 -0.282*0.096=-0.0271
24 0.246*0.221=0.0544
25 0.150*0.318=0.0477
26 -0.136*0.342=-0.0465
27 0.286*-0.093=-0.0266
28 0.167*-0.385=-0.0643
29 0.064*-0.347=-0.0222
30 0.010*-0.130=-0.0013
31 0.389*-0.020=-0.0078
32 -0.315*0.242=-0.0762
33 0.167*0.114=0.0190
34 0.073*0.124=0.0091
35 -0.133*-0.141=0.0188
36 0.223*0.343=0.0765
37 -0.438*0.194=-0.0850
38 -0.226*-0.123=0.0278
39 -0.514*-0.054=0.0278
40 0.153*-0.342=-0.0523
41 -0.449*0.072=-0.0323
42 0.015*-0.356=-0.0053
43 0.031*-0.044=-0.0014
44 0.167*-0.405=-0.0676
45 0.525*-0.361=-0.1895
46 0.113*0.452=0.0511
47 0.008*0.138=0.0011
48 -0.157*-0.368=0.0578
49 -0.630*0.031=-0.0195
50 0.321*0.284=0.0912
51 0.020*0.124=0.0025
52 0.373*0.049=0.0183
53 -0.241*-0.314=0.0757
54 0.493*0.303=0.1494
55 0.105*-0.041=-0.0043
56 -0.103*-0.461=0.0475
57 0.037*-0.431=-0.0159
58 0.202*0.091=0.0184
59 -0.006*-0.282=0.0017
60 -0.198*-0.187=0.0370
61 -0.137*0.398=-0.0545
62 0.386*0.100=0.0386
63 0.100*-0.519=-0.0519

Sum i=41:
-0.1295+0.0199=-0.1096
+0.0567=-0.0529
-0.0900=-0.1429
-0.0307=-0.1736
-0.0189=-0.1925
-0.0211=-0.2136
+0.0238=-0.1898
-0.0936=-0.2834
-0.0089=-0.2923
-0.0433=-0.3356
-0.0329=-0.3685
+0.0160=-0.3525
-0.1515=-0.5040
-0.0079=-0.5119
+0.0189=-0.4930
+0.0980=-0.3950
-0.0541=-0.4491
-0.0620=-0.5111
-0.0562=-0.5673
+0.0018=-0.5655
-0.0116=-0.5771
-0.0119=-0.5890
-0.0271=-0.6161
+0.0544=-0.5617
+0.0477=-0.5140
-0.0465=-0.5605
-0.0266=-0.5871
-0.0643=-0.6514
-0.0222=-0.6736
-0.0013=-0.6749
-0.0078=-0.6827
-0.0762=-0.7589
+0.0190=-0.7399
+0.0091=-0.7308
+0.0188=-0.7120
+0.0765=-0.6355
-0.0850=-0.7205
+0.0278=-0.6927
+0.0278=-0.6649
-0.0523=-0.7172
-0.0323=-0.7495
-0.0053=-0.7548
-0.0014=-0.7562
-0.0676=-0.8238
-0.1895=-1.0133
+0.0511=-0.9622
+0.0011=-0.9611
+0.0578=-0.9033
-0.0195=-0.9228
+0.0912=-0.8316
+0.0025=-0.8291
+0.0183=-0.8108
+0.0757=-0.7351
+0.1494=-0.5857
-0.0043=-0.5900
+0.0475=-0.5425
-0.0159=-0.5584
+0.0184=-0.5400
+0.0017=-0.5383
+0.0370=-0.5013
-0.0545=-0.5558
+0.0386=-0.5172
-0.0519=-0.5691

C_41^a2 ≈ -0.57. W1[3,41]=0.438. Downward vy increases action2.

i=42 W2 row42:
[0.199,0.239,-0.102,0.216,-0.141,0.083,-0.326,-0.244,-0.500,0.271,0.265,0.367,0.183,0.429,-0.019,-0.021,-0.130,-0.282,0.198,0.337,-0.067,0.342,0.088,0.357,0.224,0.341,0.171,-0.304,-0.032,-0.301,0.004,0.061,0.191,-0.227,0.107,-0.233,0.145,0.110,0.079,-0.293,-0.062,0.334,-0.064,0.098,-0.214,-0.033,0.348,0.309,0.158,-0.134,-0.082,-0.166,-0.284,0.047,-0.059,0.393,-0.325,-0.202,-0.253,0.241,0.171,0.296,-0.033,-0.345]
Dot:
0 0.199*0.279=0.0555
1 0.239*0.132=0.0315
2 -0.102*-0.326=0.0333
3 0.216*0.303=0.0654
4 -0.141*-0.086=0.0121
5 0.083*0.252=0.0209
6 -0.326*-0.080=0.0261
7 -0.244*-0.211=0.0515
8 -0.500*-0.574=0.2870
9 0.271*0.223=0.0604
10 0.265*0.336=0.0890
11 0.367*0.417=0.1530
12 0.183*0.054=0.0099
13 0.429*0.510=0.2188
14 -0.019*-0.097=0.0018
15 -0.021*0.321=-0.0067
16 -0.130*0.234=-0.0304
17 -0.282*-0.276=0.0778
18 0.198*0.220=0.0436
19 0.337*0.351=0.1183
20 -0.067*-0.035=0.0023
21 0.342*0.117=0.0400
22 0.088*0.034=0.0030
23 0.357*0.096=0.0343
24 0.224*0.221=0.0495
25 0.341*0.318=0.1084
26 0.171*0.342=0.0585
27 -0.304*-0.093=0.0283
28 -0.032*-0.385=0.0123
29 -0.301*-0.347=0.1044
30 0.004*-0.130=-0.0005
31 0.061*-0.020=-0.0012
32 0.191*0.242=0.0462
33 -0.227*0.114=-0.0259
34 0.107*0.124=0.0133
35 -0.233*-0.141=0.0329
36 0.145*0.343=0.0497
37 0.110*0.194=0.0213
38 0.079*-0.123=-0.0097
39 -0.293*-0.054=0.0158
40 -0.062*-0.342=0.0212
41 0.334*0.072=0.0240
42 -0.064*-0.356=0.0228
43 0.098*-0.044=-0.0043
44 -0.214*-0.405=0.0867
45 -0.033*-0.361=0.0119
46 0.348*0.452=0.1573
47 0.309*0.138=0.0426
48 0.158*-0.368=-0.0581
49 -0.134*0.031=-0.0042
50 -0.082*0.284=-0.0233
51 -0.166*0.124=-0.0206
52 -0.284*0.049=-0.0139
53 0.047*-0.314=-0.0148
54 -0.059*0.303=-0.0179
55 0.393*-0.041=-0.0161
56 -0.325*-0.461=0.1498
57 -0.202*-0.431=0.0871
58 -0.253*0.091=-0.0230
59 0.241*-0.282=-0.0680
60 0.171*-0.187=-0.0320
61 0.296*0.398=0.1178
62 -0.033*0.100=-0.0033
63 -0.345*-0.519=0.1791

Sum i=42:
0.0555+0.0315=0.0870
+0.0333=0.1203
+0.0654=0.1857
+0.0121=0.1978
+0.0209=0.2187
+0.0261=0.2448
+0.0515=0.2963
+0.2870=0.5833
+0.0604=0.6437
+0.0890=0.7327
+0.1530=0.8857
+0.0099=0.8956
+0.2188=1.1144
+0.0018=1.1162
-0.0067=1.1095
-0.0304=1.0791
+0.0778=1.1569
+0.0436=1.2005
+0.1183=1.3188
+0.0023=1.3211
+0.0400=1.3611
+0.0030=1.3641
+0.0343=1.3984
+0.0495=1.4479
+0.1084=1.5563
+0.0585=1.6148
+0.0283=1.6431
+0.0123=1.6554
+0.1044=1.7598
-0.0005=1.7593
-0.0012=1.7581
+0.0462=1.8043
-0.0259=1.7784
+0.0133=1.7917
+0.0329=1.8246
+0.0497=1.8743
+0.0213=1.8956
-0.0097=1.8859
+0.0158=1.9017
+0.0212=1.9229
+0.0240=1.9469
+0.0228=1.9697
-0.0043=1.9654
+0.0867=2.0521
+0.0119=2.0640
+0.1573=2.2213
+0.0426=2.2639
-0.0581=2.2058
-0.0042=2.2016
-0.0233=2.1783
-0.0206=2.1577
-0.0139=2.1438
-0.0148=2.1290
-0.0179=2.1111
-0.0161=2.0950
+0.1498=2.2448
+0.0871=2.3319
-0.0230=2.3089
-0.0680=2.2409
-0.0320=2.2089
+0.1178=2.3267
-0.0033=2.3234
+0.1791=2.5025

C_42^a2 ≈ +2.50. W1[3,42]=-0.393. Downward vy increases action2.

i=43 W2 row43:
[0.750,0.101,0.072,0.236,-0.391,-0.352,-0.168,0.040,-0.286,0.310,0.216,-0.298,0.168,0.491,-0.049,-0.030,-0.182,0.104,0.131,-0.135,-0.183,-0.012,0.232,0.007,0.409,0.260,-0.563,-0.081,-0.370,-0.332,-0.218,-0.175,0.164,-0.206,-0.415,0.097,0.148,-0.004,0.424,0.239,-0.409,0.512,0.108,-0.023,0.156,-0.634,-0.014,-0.014,0.114,0.233,0.011,0.133,-0.246,0.239,-0.205,0.058,-0.278,0.040,0.077,0.011,0.384,0.010,-0.166,-0.253]
Dot:
0 0.750*0.279=0.2093
1 0.101*0.132=0.0133
2 0.072*-0.326=-0.0235
3 0.236*0.303=0.0715
4 -0.391*-0.086=0.0336
5 -0.352*0.252=-0.0887
6 -0.168*-0.080=0.0134
7 0.040*-0.211=-0.0084
8 -0.286*-0.574=0.1642
9 0.310*0.223=0.0691
10 0.216*0.336=0.0726
11 -0.298*0.417=-0.1243
12 0.168*0.054=0.0091
13 0.491*0.510=0.2504
14 -0.049*-0.097=0.0048
15 -0.030*0.321=-0.0096
16 -0.182*0.234=-0.0426
17 0.104*-0.276=-0.0287
18 0.131*0.220=0.0288
19 -0.135*0.351=-0.0474
20 -0.183*-0.035=0.0064
21 -0.012*0.117=-0.0014
22 0.232*0.034=0.0079
23 0.007*0.096=0.0007
24 0.409*0.221=0.0904
25 0.260*0.318=0.0827
26 -0.563*0.342=-0.1925
27 -0.081*-0.093=0.0075
28 -0.370*-0.385=0.1425
29 -0.332*-0.347=0.1152
30 -0.218*-0.130=0.0283
31 -0.175*-0.020=0.0035
32 0.164*0.242=0.0397
33 -0.206*0.114=-0.0235
34 -0.415*0.124=-0.0515
35 0.097*-0.141=-0.0137
36 0.148*0.343=0.0508
37 -0.004*0.194=-0.0008
38 0.424*-0.123=-0.0522
39 0.239*-0.054=-0.0129
40 -0.409*-0.342=0.1399
41 0.512*0.072=0.0369
42 0.108*-0.356=-0.0384
43 -0.023*-0.044=0.0010
44 0.156*-0.405=-0.0632
45 -0.634*-0.361=0.2289
46 -0.014*0.452=-0.0063
47 -0.014*0.138=-0.0019
48 0.114*-0.368=-0.0420
49 0.233*0.031=0.0072
50 0.011*0.284=0.0031
51 0.133*0.124=0.0165
52 -0.246*0.049=-0.0121
53 0.239*-0.314=-0.0750
54 -0.205*0.303=-0.0621
55 0.058*-0.041=-0.0024
56 -0.278*-0.461=0.1282
57 0.040*-0.431=-0.0172
58 0.077*0.091=0.0070
59 0.011*-0.282=-0.0031
60 0.384*-0.187=-0.0718
61 0.010*0.398=0.0040
62 -0.166*0.100=-0.0166
63 -0.253*-0.519=0.1313

Sum i=43:
0.2093+0.0133=0.2226
-0.0235=0.1991
+0.0715=0.2706
+0.0336=0.3042
-0.0887=0.2155
+0.0134=0.2289
-0.0084=0.2205
+0.1642=0.3847
+0.0691=0.4538
+0.0726=0.5264
-0.1243=0.4021
+0.0091=0.4112
+0.2504=0.6616
+0.0048=0.6664
-0.0096=0.6568
-0.0426=0.6142
-0.0287=0.5855
+0.0288=0.6143
-0.0474=0.5669
+0.0064=0.5733
-0.0014=0.5719
+0.0079=0.5798
+0.0007=0.5805
+0.0904=0.6709
+0.0827=0.7536
-0.1925=0.5611
+0.0075=0.5686
+0.1425=0.7111
+0.1152=0.8263
+0.0283=0.8546
+0.0035=0.8581
+0.0397=0.8978
-0.0235=0.8743
-0.0515=0.8228
-0.0137=0.8091
+0.0508=0.8599
-0.0008=0.8591
-0.0522=0.8069
-0.0129=0.7940
+0.1399=0.9339
+0.0369=0.9708
-0.0384=0.9324
+0.0010=0.9334
-0.0632=0.8702
+0.2289=1.0991
-0.0063=1.0928
-0.0019=1.0909
-0.0420=1.0489
+0.0072=1.0561
+0.0031=1.0592
+0.0165=1.0757
-0.0121=1.0636
-0.0750=0.9886
-0.0621=0.9265
-0.0024=0.9241
+0.1282=1.0523
-0.0172=1.0351
+0.0070=1.0421
-0.0031=1.0390
-0.0718=0.9672
+0.0040=0.9712
-0.0166=0.9546
+0.1313=1.0859

C_43^a2 ≈ +1.09. W1[3,43]=-0.329. Downward vy increases action2.

i=44 W2 row44:
[0.173,0.190,0.129,0.131,-0.152,-0.175,-0.252,-0.067,-0.107,0.363,-0.112,-0.237,-0.078,0.415,0.269,-0.245,-0.551,-0.056,0.463,-0.273,-0.135,-0.197,0.136,0.452,0.003,-0.182,-0.443,-0.406,-0.223,0.130,-0.172,-0.237,0.273,-0.207,0.031,0.667,-0.177,-0.175,0.342,0.423,0.073,0.245,0.268,0.140,-0.110,-0.317,0.126,0.083,0.319,0.108,0.160,0.301,-0.499,0.041,-0.160,0.415,0.025,-0.205,-0.341,-0.248,0.153,0.305,-0.339,0.024]
Dot:
0 0.173*0.279=0.0483
1 0.190*0.132=0.0251
2 0.129*-0.326=-0.0421
3 0.131*0.303=0.0397
4 -0.152*-0.086=0.0131
5 -0.175*0.252=-0.0441
6 -0.252*-0.080=0.0202
7 -0.067*-0.211=0.0141
8 -0.107*-0.574=0.0614
9 0.363*0.223=0.0809
10 -0.112*0.336=-0.0376
11 -0.237*0.417=-0.0988
12 -0.078*0.054=-0.0042
13 0.415*0.510=0.2117
14 0.269*-0.097=-0.0261
15 -0.245*0.321=-0.0786
16 -0.551*0.234=-0.1289
17 -0.056*-0.276=0.0155
18 0.463*0.220=0.1019
19 -0.273*0.351=-0.0958
20 -0.135*-0.035=0.0047
21 -0.197*0.117=-0.0230
22 0.136*0.034=0.0046
23 0.452*0.096=0.0434
24 0.003*0.221=0.0007
25 -0.182*0.318=-0.0579
26 -0.443*0.342=-0.1515
27 -0.406*-0.093=0.0378
28 -0.223*-0.385=0.0859
29 0.130*-0.347=-0.0451
30 -0.172*-0.130=0.0224
31 -0.237*-0.020=0.0047
32 0.273*0.242=0.0661
33 -0.207*0.114=-0.0236
34 0.031*0.124=0.0038
35 0.667*-0.141=-0.0940
36 -0.177*0.343=-0.0607
37 -0.175*0.194=-0.0340
38 0.342*-0.123=-0.0421
39 0.423*-0.054=-0.0228
40 0.073*-0.342=-0.0250
41 0.245*0.072=0.0176
42 0.268*-0.356=-0.0954
43 0.140*-0.044=-0.0062
44 -0.110*-0.405=0.0446
45 -0.317*-0.361=0.1144
46 0.126*0.452=0.0570
47 0.083*0.138=0.0115
48 0.319*-0.368=-0.1174
49 0.108*0.031=0.0033
50 0.160*0.284=0.0454
51 0.301*0.124=0.0373
52 -0.499*0.049=-0.0245
53 0.041*-0.314=-0.0129
54 -0.160*0.303=-0.0485
55 0.415*-0.041=-0.0170
56 0.025*-0.461=-0.0115
57 -0.205*-0.431=0.0884
58 -0.341*0.091=-0.0310
59 -0.248*-0.282=0.0699
60 0.153*-0.187=-0.0286
61 0.305*0.398=0.1214
62 -0.339*0.100=-0.0339
63 0.024*-0.519=-0.0125

Sum i=44:
0.0483+0.0251=0.0734
-0.0421=0.0313
+0.0397=0.0710
+0.0131=0.0841
-0.0441=0.0400
+0.0202=0.0602
+0.0141=0.0743
+0.0614=0.1357
+0.0809=0.2166
-0.0376=0.1790
-0.0988=0.0802
-0.0042=0.0760
+0.2117=0.2877
-0.0261=0.2616
-0.0786=0.1830
-0.1289=0.0541
+0.0155=0.0696
+0.1019=0.1715
-0.0958=0.0757
+0.0047=0.0804
-0.0230=0.0574
+0.0046=0.0620
+0.0434=0.1054
+0.0007=0.1061
-0.0579=0.0482
-0.1515=-0.1033
+0.0378=-0.0655
+0.0859=0.0204
-0.0451=-0.0247
+0.0224=-0.0023
+0.0047=0.0024
+0.0661=0.0685
-0.0236=0.0449
+0.0038=0.0487
-0.0940=-0.0453
-0.0607=-0.1060
-0.0340=-0.1400
-0.0421=-0.1821
-0.0228=-0.2049
-0.0250=-0.2299
+0.0176=-0.2123
-0.0954=-0.3077
-0.0062=-0.3139
+0.0446=-0.2693
+0.1144=-0.1549
+0.0570=-0.0979
+0.0115=-0.0864
-0.1174=-0.2038
+0.0033=-0.2005
+0.0454=-0.1551
+0.0373=-0.1178
-0.0245=-0.1423
-0.0129=-0.1552
-0.0485=-0.2037
-0.0170=-0.2207
-0.0115=-0.2322
+0.0884=-0.1438
-0.0310=-0.1748
+0.0699=-0.1049
-0.0286=-0.1335
+0.1214=-0.0121
-0.0339=-0.0460
-0.0125=-0.0585

C_44^a2 ≈ -0.06. W1[3,44]=-0.309. Downward vy increases action2 slightly? W1 negative, C negative => positive.

i=48 W2 row48:
[0.141,-0.183,0.009,-0.113,-0.198,-0.376,0.011,-0.085,0.571,0.083,-0.125,-0.441,-0.098,-0.077,-0.138,-0.343,-0.419,0.144,0.220,-0.324,0.394,0.043,-0.231,0.137,0.069,-0.497,-0.390,0.041,-0.266,-0.211,-0.002,-0.247,0.273,-0.166,-0.426,0.380,-0.416,-0.011,0.208,0.087,0.206,0.392,0.219,0.201,0.313,0.230,-0.291,0.153,0.607,0.057,-0.069,0.025,-0.119,0.457,-0.026,-0.051,0.428,0.481,-0.367,0.504,0.298,-0.147,-0.499,0.152]
Dot:
0 0.141*0.279=0.0393
1 -0.183*0.132=-0.0242
2 0.009*-0.326=-0.0029
3 -0.113*0.303=-0.0342
4 -0.198*-0.086=0.0170
5 -0.376*0.252=-0.0948
6 0.011*-0.080=-0.0009
7 -0.085*-0.211=0.0179
8 0.571*-0.574=-0.3278
9 0.083*0.223=0.0185
10 -0.125*0.336=-0.0420
11 -0.441*0.417=-0.1839
12 -0.098*0.054=-0.0053
13 -0.077*0.510=-0.0393
14 -0.138*-0.097=0.0134
15 -0.343*0.321=-0.1101
16 -0.419*0.234=-0.0980
17 0.144*-0.276=-0.0397
18 0.220*0.220=0.0484
19 -0.324*0.351=-0.1137
20 0.394*-0.035=-0.0138
21 0.043*0.117=0.0050
22 -0.231*0.034=-0.0079
23 0.137*0.096=0.0132
24 0.069*0.221=0.0152
25 -0.497*0.318=-0.1580
26 -0.390*0.342=-0.1334
27 0.041*-0.093=-0.0038
28 -0.266*-0.385=0.1024
29 -0.211*-0.347=0.0732
30 -0.002*-0.130=0.0003
31 -0.247*-0.020=0.0049
32 0.273*0.242=0.0661
33 -0.166*0.114=-0.0189
34 -0.426*0.124=-0.0528
35 0.380*-0.141=-0.0536
36 -0.416*0.343=-0.1427
37 -0.011*0.194=-0.0021
38 0.208*-0.123=-0.0256
39 0.087*-0.054=-0.0047
40 0.206*-0.342=-0.0705
41 0.392*0.072=0.0282
42 0.219*-0.356=-0.0780
43 0.201*-0.044=-0.0088
44 0.313*-0.405=-0.1268
45 0.230*-0.361=-0.0830
46 -0.291*0.452=-0.1315
47 0.153*0.138=0.0211
48 0.607*-0.368=-0.2234
49 0.057*0.031=0.0018
50 -0.069*0.284=-0.0196
51 0.025*0.124=0.0031
52 -0.119*0.049=-0.0058
53 0.457*-0.314=-0.1435
54 -0.026*0.303=-0.0079
55 -0.051*-0.041=0.0021
56 0.428*-0.461=-0.1973
57 0.481*-0.431=-0.2073
58 -0.367*0.091=-0.0334
59 0.504*-0.282=-0.1421
60 0.298*-0.187=-0.0557
61 -0.147*0.398=-0.0585
62 -0.499*0.100=-0.0499
63 0.152*-0.519=-0.0789

Sum i=48:
0.0393-0.0242=0.0151
-0.0029=0.0122
-0.0342=-0.0220
+0.0170=-0.0050
-0.0948=-0.0998
-0.0009=-0.1007
+0.0179=-0.0828
-0.3278=-0.4106
+0.0185=-0.3921
-0.0420=-0.4341
-0.1839=-0.6180
-0.0053=-0.6233
-0.0393=-0.6626
+0.0134=-0.6492
-0.1101=-0.7593
-0.0980=-0.8573
-0.0397=-0.8970
+0.0484=-0.8486
-0.1137=-0.9623
-0.0138=-0.9761
+0.0050=-0.9711
-0.0079=-0.9790
+0.0132=-0.9658
+0.0152=-0.9506
-0.1580=-1.1086
-0.1334=-1.2420
-0.0038=-1.2458
+0.1024=-1.1434
+0.0732=-1.0702
+0.0003=-1.0699
+0.0049=-1.0650
+0.0661=-0.9989
-0.0189=-1.0178
-0.0528=-1.0706
-0.0536=-1.1242
-0.1427=-1.2669
-0.0021=-1.2690
-0.0256=-1.2946
-0.0047=-1.2993
-0.0705=-1.3698
+0.0282=-1.3416
-0.0780=-1.4196
-0.0088=-1.4284
-0.1268=-1.5552
-0.0830=-1.6382
-0.1315=-1.7697
+0.0211=-1.7486
-0.2234=-1.9720
+0.0018=-1.9702
-0.0196=-1.9898
+0.0031=-1.9867
-0.0058=-1.9925
-0.1435=-2.1360
-0.0079=-2.1439
+0.0021=-2.1418
-0.1973=-2.3391
-0.2073=-2.5464
-0.0334=-2.5798
-0.1421=-2.7219
-0.0557=-2.7776
-0.0585=-2.8361
-0.0499=-2.8860
-0.0789=-2.9649

C_48^a2 ≈ -2.96. W1[3,48]=0.389. Downward vy increases action2.

i=49 W2 row49:
[-0.072,0.060,-0.002,-0.107,0.353,-0.136,0.042,0.081,0.180,0.087,-0.382,0.056,0.211,-0.211,0.244,-0.082,-0.132,0.002,-0.193,0.010,0.512,-0.151,-0.256,-0.211,-0.082,-0.279,0.238,0.315,0.243,0.164,0.041,0.245,-0.051,-0.020,-0.008,0.058,-0.230,-0.215,0.125,-0.310,0.108,0.398,0.328,0.098,0.296,-0.078,-0.396,-0.483,-0.026,-0.029,-0.086,-0.188,-0.213,-0.017,0.089,-0.157,0.057,0.181,0.103,-0.027,0.053,-0.160,0.235,0.723]
Dot:
0 -0.072*0.279=-0.0201
1 0.060*0.132=0.0079
2 -0.002*-0.326=0.0007
3 -0.107*0.303=-0.0324
4 0.353*-0.086=-0.0304
5 -0.136*0.252=-0.0343
6 0.042*-0.080=-0.0034
7 0.081*-0.211=-0.0171
8 0.180*-0.574=-0.1033
9 0.087*0.223=0.0194
10 -0.382*0.336=-0.1284
11 0.056*0.417=0.0234
12 0.211*0.054=0.0114
13 -0.211*0.510=-0.1076
14 0.244*-0.097=-0.0237
15 -0.082*0.321=-0.0263
16 -0.132*0.234=-0.0309
17 0.002*-0.276=-0.0006
18 -0.193*0.220=-0.0425
19 0.010*0.351=0.0035
20 0.512*-0.035=-0.0179
21 -0.151*0.117=-0.0177
22 -0.256*0.034=-0.0087
23 -0.211*0.096=-0.0203
24 -0.082*0.221=-0.0181
25 -0.279*0.318=-0.0887
26 0.238*0.342=0.0814
27 0.315*-0.093=-0.0293
28 0.243*-0.385=-0.0936
29 0.164*-0.347=-0.0569
30 0.041*-0.130=-0.0053
31 0.245*-0.020=-0.0049
32 -0.051*0.242=-0.0123
33 -0.020*0.114=-0.0023
34 -0.008*0.124=-0.0010
35 0.058*-0.141=-0.0082
36 -0.230*0.343=-0.0789
37 -0.215*0.194=-0.0417
38 0.125*-0.123=-0.0154
39 -0.310*-0.054=0.0167
40 0.108*-0.342=-0.0369
41 0.398*0.072=0.0287
42 0.328*-0.356=-0.1168
43 0.098*-0.044=-0.0043
44 0.296*-0.405=-0.1199
45 -0.078*-0.361=0.0282
46 -0.396*0.452=-0.1790
47 -0.483*0.138=-0.0667
48 -0.026*-0.368=0.0096
49 -0.029*0.031=-0.0009
50 -0.086*0.284=-0.0244
51 -0.188*0.124=-0.0233
52 -0.213*0.049=-0.0104
53 -0.017*-0.314=0.0053
54 0.089*0.303=0.0270
55 -0.157*-0.041=0.0064
56 0.057*-0.461=-0.0263
57 0.181*-0.431=-0.0780
58 0.103*0.091=0.0094
59 -0.027*-0.282=0.0076
60 0.053*-0.187=-0.0099
61 -0.160*0.398=-0.0637
62 0.235*0.100=0.0235
63 0.723*-0.519=-0.3752

Sum i=49:
-0.0201+0.0079=-0.0122
+0.0007=-0.0115
-0.0324=-0.0439
-0.0304=-0.0743
-0.0343=-0.1086
-0.0034=-0.1120
-0.0171=-0.1291
-0.1033=-0.2324
+0.0194=-0.2130
-0.1284=-0.3414
+0.0234=-0.3180
+0.0114=-0.3066
-0.1076=-0.4142
-0.0237=-0.4379
-0.0263=-0.4642
-0.0309=-0.4951
-0.0006=-0.4957
-0.0425=-0.5382
+0.0035=-0.5347
-0.0179=-0.5526
-0.0177=-0.5703
-0.0087=-0.5790
-0.0203=-0.5993
-0.0181=-0.6174
-0.0887=-0.7061
+0.0814=-0.6247
-0.0293=-0.6540
-0.0936=-0.7476
-0.0569=-0.8045
-0.0053=-0.8098
-0.0049=-0.8147
-0.0123=-0.8270
-0.0023=-0.8293
-0.0010=-0.8303
-0.0082=-0.8385
-0.0789=-0.9174
-0.0417=-0.9591
-0.0154=-0.9745
+0.0167=-0.9578
-0.0369=-0.9947
+0.0287=-0.9660
-0.1168=-1.0828
-0.0043=-1.0871
-0.1199=-1.2070
+0.0282=-1.1788
-0.1790=-1.3578
-0.0667=-1.4245
+0.0096=-1.4149
-0.0009=-1.4158
-0.0244=-1.4402
-0.0233=-1.4635
-0.0104=-1.4739
+0.0053=-1.4686
+0.0270=-1.4416
+0.0064=-1.4352
-0.0263=-1.4615
-0.0780=-1.5395
+0.0094=-1.5301
+0.0076=-1.5225
-0.0099=-1.5324
-0.0637=-1.5961
+0.0235=-1.5726
-0.3752=-1.9478

C_49^a2 ≈ -1.95. W1[3,49]=0.321. Downward vy increases action2.

i=51 W2 row51:
[-0.032,-0.078,0.011,0.010,-0.360,0.162,0.268,0.050,0.080,0.068,-0.037,0.069,-0.226,0.191,-0.184,0.072,-0.193,-0.150,-0.599,0.342,0.012,0.187,0.058,-0.242,0.084,-0.208,0.156,0.197,0.209,0.042,0.067,0.089,0.139,0.048,-0.029,-0.077,-0.040,-0.090,-0.137,0.047,0.095,-0.218,0.013,-0.048,-0.307,-0.226,0.323,0.080,-0.087,-0.214,0.443,0.017,-0.014,0.271,0.205,0.207,-0.276,0.010,0.060,-0.094,0.026,-0.074,0.062,0.072]
Dot:
0 -0.032*0.279=-0.0089
1 -0.078*0.132=-0.0103
2 0.011*-0.326=-0.0036
3 0.010*0.303=0.0030
4 -0.360*-0.086=0.0310
5 0.162*0.252=0.0408
6 0.268*-0.080=-0.0214
7 0.050*-0.211=-0.0106
8 0.080*-0.574=-0.0459
9 0.068*0.223=0.0152
10 -0.037*0.336=-0.0124
11 0.069*0.417=0.0288
12 -0.226*0.054=-0.0122
13 0.191*0.510=0.0974
14 -0.184*-0.097=0.0178
15 0.072*0.321=0.0231
16 -0.193*0.234=-0.0452
17 -0.150*-0.276=0.0414
18 -0.599*0.220=-0.1318
19 0.342*0.351=0.1200
20 0.012*-0.035=-0.0004
21 0.187*0.117=0.0219
22 0.058*0.034=0.0020
23 -0.242*0.096=-0.0232
24 0.084*0.221=0.0186
25 -0.208*0.318=-0.0661
26 0.156*0.342=0.0534
27 0.197*-0.093=-0.0183
28 0.209*-0.385=-0.0805
29 0.042*-0.347=-0.0146
30 0.067*-0.130=-0.0087
31 0.089*-0.020=-0.0018
32 0.139*0.242=0.0336
33 0.048*0.114=0.0055
34 -0.029*0.124=-0.0036
35 -0.077*-0.141=0.0109
36 -0.040*0.343=-0.0137
37 -0.090*0.194=-0.0175
38 -0.137*-0.123=0.0169
39 0.047*-0.054=-0.0025
40 0.095*-0.342=-0.0325
41 -0.218*0.072=-0.0157
42 0.013*-0.356=-0.0046
43 -0.048*-0.044=0.0021
44 -0.307*-0.405=0.1243
45 -0.226*-0.361=0.0816
46 0.323*0.452=0.1460
47 0.080*0.138=0.0110
48 -0.087*-0.368=0.0320
49 -0.214*0.031=-0.0066
50 0.443*0.284=0.1258
51 0.017*0.124=0.0021
52 -0.014*0.049=-0.0007
53 0.271*-0.314=-0.0851
54 0.205*0.303=0.0621
55 0.207*-0.041=-0.0085
56 -0.276*-0.461=0.1272
57 0.010*-0.431=-0.0043
58 0.060*0.091=0.0055
59 -0.094*-0.282=0.0265
60 0.026*-0.187=-0.0049
61 -0.074*0.398=-0.0295
62 0.062*0.100=0.0062
63 0.072*-0.519=-0.0374

Sum i=51:
-0.0089-0.0103=-0.0192
-0.0036=-0.0228
+0.0030=-0.0198
+0.0310=0.0112
+0.0408=0.0520
-0.0214=0.0306
-0.0106=0.0200
-0.0459=-0.0259
+0.0152=-0.0107
-0.0124=-0.0231
+0.0288=0.0057
-0.0122=-0.0065
+0.0974=0.0909
+0.0178=0.1087
+0.0231=0.1318
-0.0452=0.0866
+0.0414=0.1280
-0.1318=-0.0038
+0.1200=0.1162
-0.0004=0.1158
+0.0219=0.1377
+0.0020=0.1397
-0.0232=0.1165
+0.0186=0.1351
-0.0661=0.0690
+0.0534=0.1224
-0.0183=0.1041
-0.0805=0.0236
-0.0146=0.0090
-0.0087=0.0003
-0.0018=-0.0015
+0.0336=0.0321
+0.0055=0.0376
-0.0036=0.0340
+0.0109=0.0449
-0.0137=0.0312
-0.0175=0.0137
+0.0169=0.0306
-0.0025=0.0281
-0.0325=-0.0044
-0.0157=-0.0201
-0.0046=-0.0247
+0.0021=-0.0226
+0.1243=0.1017
+0.0816=0.1833
+0.1460=0.3293
+0.0110=0.3403
+0.0320=0.3723
-0.0066=0.3657
+0.1258=0.4915
+0.0021=0.4936
-0.0007=0.4929
-0.0851=0.4078
+0.0621=0.4699
-0.0085=0.4614
+0.1272=0.5886
-0.0043=0.5843
+0.0055=0.5898
+0.0265=0.6163
-0.0049=0.6114
-0.0295=0.5819
+0.0062=0.5881
-0.0374=0.5507

C_51^a2 ≈ +0.55. W1[3,51]=-0.329. Downward vy increases action2.

i=53 W2 row53:
[-0.266,-0.256,0.232,-0.403,-0.096,-0.293,-0.099,0.332,-0.069,-0.081,-0.487,-0.452,-0.369,-0.269,-0.321,-0.329,-0.172,0.302,0.046,-0.529,-0.060,0.041,0.049,0.110,0.177,-0.519,-0.193,-0.210,0.280,0.288,0.025,-0.140,-0.101,-0.156,0.057,-0.080,0.020,-0.086,0.041,-0.059,0.027,0.229,0.116,0.208,0.240,0.081,-0.157,-0.185,0.205,-0.256,-0.450,-0.015,-0.316,0.346,-0.243,-0.058,0.063,0.305,-0.251,-0.082,0.418,-0.215,-0.436,0.197]
Dot:
0 -0.266*0.279=-0.0742
1 -0.256*0.132=-0.0338
2 0.232*-0.326=-0.0756
3 -0.403*0.303=-0.1221
4 -0.096*-0.086=0.0083
5 -0.293*0.252=-0.0738
6 -0.099*-0.080=0.0079
7 0.332*-0.211=-0.0701
8 -0.069*-0.574=0.0396
9 -0.081*0.223=-0.0181
10 -0.487*0.336=-0.1636
11 -0.452*0.417=-0.1885
12 -0.369*0.054=-0.0199
13 -0.269*0.510=-0.1372
14 -0.321*-0.097=0.0311
15 -0.329*0.321=-0.1056
16 -0.172*0.234=-0.0402
17 0.302*-0.276=-0.0834
18 0.046*0.220=0.0101
19 -0.529*0.351=-0.1857
20 -0.060*-0.035=0.0021
21 0.041*0.117=0.0048
22 0.049*0.034=0.0017
23 0.110*0.096=0.0106
24 0.177*0.221=0.0391
25 -0.519*0.318=-0.1650
26 -0.193*0.342=-0.0660
27 -0.210*-0.093=0.0195
28 0.280*-0.385=-0.1078
29 0.288*-0.347=-0.0999
30 0.025*-0.130=-0.0033
31 -0.140*-0.020=0.0028
32 -0.101*0.242=-0.0244
33 -0.156*0.114=-0.0178
34 0.057*0.124=0.0071
35 -0.080*-0.141=0.0113
36 0.020*0.343=0.0069
37 -0.086*0.194=-0.0167
38 0.041*-0.123=-0.0050
39 -0.059*-0.054=0.0032
40 0.027*-0.342=-0.0092
41 0.229*0.072=0.0165
42 0.116*-0.356=-0.0413
43 0.208*-0.044=-0.0092
44 0.240*-0.405=-0.0972
45 0.081*-0.361=-0.0292
46 -0.157*0.452=-0.0710
47 -0.185*0.138=-0.0255
48 0.205*-0.368=-0.0754
49 -0.256*0.031=-0.0079
50 -0.450*0.284=-0.1278
51 -0.015*0.124=-0.0019
52 -0.316*0.049=-0.0155
53 0.346*-0.314=-0.1086
54 -0.243*0.303=-0.0736
55 -0.058*-0.041=0.0024
56 0.063*-0.461=-0.0290
57 0.305*-0.431=-0.1315
58 -0.251*0.091=-0.0228
59 -0.082*-0.282=0.0231
60 0.418*-0.187=-0.0782
61 -0.215*0.398=-0.0856
62 -0.436*0.100=-0.0436
63 0.197*-0.519=-0.1022

Sum i=53:
-0.0742-0.0338=-0.1080
-0.0756=-0.1836
-0.1221=-0.3057
+0.0083=-0.2974
-0.0738=-0.3712
+0.0079=-0.3633
-0.0701=-0.4334
+0.0396=-0.3938
-0.0181=-0.4119
-0.1636=-0.5755
-0.1885=-0.7640
-0.0199=-0.7839
-0.1372=-0.9211
+0.0311=-0.8900
-0.1056=-0.9956
-0.0402=-1.0358
-0.0834=-1.1192
+0.0101=-1.1091
-0.1857=-1.2948
+0.0021=-1.2927
+0.0048=-1.2879
+0.0017=-1.2862
+0.0106=-1.2756
+0.0391=-1.2365
-0.1650=-1.4015
-0.0660=-1.4675
+0.0195=-1.4480
-0.1078=-1.5558
-0.0999=-1.6557
-0.0033=-1.6590
+0.0028=-1.6562
-0.0244=-1.6806
-0.0178=-1.6984
+0.0071=-1.6913
+0.0113=-1.6800
+0.0069=-1.6731
-0.0167=-1.6898
-0.0050=-1.6948
+0.0032=-1.6916
-0.0092=-1.7008
+0.0165=-1.6843
-0.0413=-1.7256
-0.0092=-1.7348
-0.0972=-1.8320
-0.0292=-1.8612
-0.0710=-1.9322
-0.0255=-1.9577
-0.0754=-2.0331
-0.0079=-2.0410
-0.1278=-2.1688
-0.0019=-2.1707
-0.0155=-2.1862
-0.1086=-2.2948
-0.0736=-2.3684
+0.0024=-2.3660
-0.0290=-2.3950
-0.1315=-2.5265
-0.0228=-2.5493
+0.0231=-2.5262
-0.0782=-2.6044
-0.0856=-2.6900
-0.0436=-2.7336
-0.1022=-2.8358

C_53^a2 ≈ -2.84. W1[3,53]=0.408. Downward vy increases action2.

i=56 W2 row56:
[-0.191,0.148,0.082,-0.340,-0.008,-0.328,-0.331,0.279,0.192,0.254,-0.069,-0.510,-0.453,-0.057,0.333,-0.118,-0.383,0.472,-0.028,-0.363,0.120,-0.399,0.166,0.066,-0.089,-0.113,-0.240,-0.157,-0.193,-0.132,-0.247,-0.046,0.273,-0.162,-0.435,-0.079,-0.406,0.118,-0.041,0.099,0.051,0.162,0.300,0.136,0.099,-0.358,-0.350,-0.027,0.358,0.348,-0.157,0.115,-0.276,0.509,-0.502,0.522,0.095,0.142,-0.293,0.426,0.359,0.164,-0.101,-0.048]
Dot:
0 -0.191*0.279=-0.0533
1 0.148*0.132=0.0195
2 0.082*-0.326=-0.0267
3 -0.340*0.303=-0.1030
4 -0.008*-0.086=0.0007
5 -0.328*0.252=-0.0827
6 -0.331*-0.080=0.0265
7 0.279*-0.211=-0.0589
8 0.192*-0.574=-0.1102
9 0.254*0.223=0.0566
10 -0.069*0.336=-0.0232
11 -0.510*0.417=-0.2127
12 -0.453*0.054=-0.0245
13 -0.057*0.510=-0.0291
14 0.333*-0.097=-0.0323
15 -0.118*0.321=-0.0379
16 -0.383*0.234=-0.0896
17 0.472*-0.276=-0.1303
18 -0.028*0.220=-0.0062
19 -0.363*0.351=-0.1274
20 0.120*-0.035=-0.0042
21 -0.399*0.117=-0.0467
22 0.166*0.034=0.0056
23 0.066*0.096=0.0063
24 -0.089*0.221=-0.0197
25 -0.113*0.318=-0.0359
26 -0.240*0.342=-0.0821
27 -0.157*-0.093=0.0146
28 -0.193*-0.385=0.0743
29 -0.132*-0.347=0.0458
30 -0.247*-0.130=0.0321
31 -0.046*-0.020=0.0009
32 0.273*0.242=0.0661
33 -0.162*0.114=-0.0185
34 -0.435*0.124=-0.0539
35 -0.079*-0.141=0.0111
36 -0.406*0.343=-0.1393
37 0.118*0.194=0.0229
38 -0.041*-0.123=0.0050
39 0.099*-0.054=-0.0053
40 0.051*-0.342=-0.0174
41 0.162*0.072=0.0117
42 0.300*-0.356=-0.1068
43 0.136*-0.044=-0.0060
44 0.099*-0.405=-0.0401
45 -0.358*-0.361=0.1292
46 -0.350*0.452=-0.1582
47 -0.027*0.138=-0.0037
48 0.358*-0.368=-0.1317
49 0.348*0.031=0.0108
50 -0.157*0.284=-0.0446
51 0.115*0.124=0.0143
52 -0.276*0.049=-0.0135
53 0.509*-0.314=-0.1598
54 -0.502*0.303=-0.1521
55 0.522*-0.041=-0.0214
56 0.095*-0.461=-0.0438
57 0.142*-0.431=-0.0612
58 -0.293*0.091=-0.0267
59 0.426*-0.282=-0.1201
60 0.359*-0.187=-0.0671
61 0.164*0.398=0.0653
62 -0.101*0.100=-0.0101
63 -0.048*-0.519=0.0249

Sum i=56:
-0.0533+0.0195=-0.0338
-0.0267=-0.0605
-0.1030=-0.1635
+0.0007=-0.1628
-0.0827=-0.2455
+0.0265=-0.2190
-0.0589=-0.2779
-0.1102=-0.3881
+0.0566=-0.3315
-0.0232=-0.3547
-0.2127=-0.5674
-0.0245=-0.5919
-0.0291=-0.6210
-0.0323=-0.6533
-0.0379=-0.6912
-0.0896=-0.7808
-0.1303=-0.9111
-0.0062=-0.9173
-0.1274=-1.0447
-0.0042=-1.0489
-0.0467=-1.0956
+0.0056=-1.0900
+0.0063=-1.0837
-0.0197=-1.1034
-0.0359=-1.1393
-0.0821=-1.2214
+0.0146=-1.2068
+0.0743=-1.1325
+0.0458=-1.0867
+0.0321=-1.0546
+0.0009=-1.0537
+0.0661=-0.9876
-0.0185=-1.0061
-0.0539=-1.0600
+0.0111=-1.0489
-0.1393=-1.1882
+0.0229=-1.1653
+0.0050=-1.1603
-0.0053=-1.1656
-0.0174=-1.1830
+0.0117=-1.1713
-0.1068=-1.2781
-0.0060=-1.2841
-0.0401=-1.3242
+0.1292=-1.1950
-0.1582=-1.3532
-0.0037=-1.3569
-0.1317=-1.4886
+0.0108=-1.4778
-0.0446=-1.5224
+0.0143=-1.5081
-0.0135=-1.5216
-0.1598=-1.6814
-0.1521=-1.8335
-0.0214=-1.8549
-0.0438=-1.8987
-0.0612=-1.9599
-0.0267=-1.9866
-0.1201=-2.1067
-0.0671=-2.1738
+0.0653=-2.1085
-0.0101=-2.1186
+0.0249=-2.0937

C_56^a2 ≈ -2.09. W1[3,56]=0.272. Downward vy increases action2.

i=57 W2 row57:
[0.080,-0.159,-0.058,0.388,-0.201,0.117,-0.155,0.459,-0.429,0.117,0.383,-0.054,-0.070,0.216,0.065,0.025,-0.043,0.004,-0.113,0.057,0.147,0.195,0.023,0.200,0.500,0.143,-0.078,-0.325,-0.214,-0.103,-0.098,0.004,0.628,-0.122,-0.071,0.061,0.110,0.403,0.075,0.052,0.180,0.077,0.153,0.148,-0.048,-0.264,0.362,0.172,-0.057,0.066,-0.115,0.397,0.136,-0.495,-0.032,-0.121,-0.073,-0.040,-0.091,-0.066,0.118,0.567,-0.161,-0.010]
Dot:
0 0.080*0.279=0.0223
1 -0.159*0.132=-0.0210
2 -0.058*-0.326=0.0189
3 0.388*0.303=0.1176
4 -0.201*-0.086=0.0173
5 0.117*0.252=0.0295
6 -0.155*-0.080=0.0124
7 0.459*-0.211=-0.0968
8 -0.429*-0.574=0.2462
9 0.117*0.223=0.0261
10 0.383*0.336=0.1287
11 -0.054*0.417=-0.0225
12 -0.070*0.054=-0.0038
13 0.216*0.510=0.1102
14 0.065*-0.097=-0.0063
15 0.025*0.321=0.0080
16 -0.043*0.234=-0.0101
17 0.004*-0.276=-0.0011
18 -0.113*0.220=-0.0249
19 0.057*0.351=0.0200
20 0.147*-0.035=-0.0051
21 0.195*0.117=0.0228
22 0.023*0.034=0.0008
23 0.200*0.096=0.0192
24 0.500*0.221=0.1105
25 0.143*0.318=0.0455
26 -0.078*0.342=-0.0267
27 -0.325*-0.093=0.0302
28 -0.214*-0.385=0.0824
29 -0.103*-0.347=0.0357
30 -0.098*-0.130=0.0127
31 0.004*-0.020=-0.0001
32 0.628*0.242=0.1520
33 -0.122*0.114=-0.0139
34 -0.071*0.124=-0.0088
35 0.061*-0.141=-0.0086
36 0.110*0.343=0.0377
37 0.403*0.194=0.0782
38 0.075*-0.123=-0.0092
39 0.052*-0.054=-0.0028
40 0.180*-0.342=-0.0616
41 0.077*0.072=0.0055
42 0.153*-0.356=-0.0545
43 0.148*-0.044=-0.0065
44 -0.048*-0.405=0.0194
45 -0.264*-0.361=0.0953
46 0.362*0.452=0.1636
47 0.172*0.138=0.0237
48 -0.057*-0.368=0.0210
49 0.066*0.031=0.0020
50 -0.115*0.284=-0.0327
51 0.397*0.124=0.0492
52 0.136*0.049=0.0067
53 -0.495*-0.314=0.1554
54 -0.032*0.303=-0.0097
55 -0.121*-0.041=0.0050
56 -0.073*-0.461=0.0337
57 -0.040*-0.431=0.0172
58 -