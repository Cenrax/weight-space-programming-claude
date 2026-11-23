I'm guessing at this one, since the network looks like a trained policy. The weights show a structured pattern with columns 0 and 2 anti-correlated, and action 1 is rarely chosen, so it's close to bang-bang. I'm judging the -100 threshold against typical PPO results on Acrobot, which land around -80 to -100, so success means finishing in roughly 100 steps or fewer

I'm checking whether the network is actually well trained, starting with the weight scales: W1 looks close to PyTorch's default init, while W2 and W3 have values and structure that suggest real training. The anti-symmetry between columns 0 and 2 of W3 stands out as evidence of learned behavior. Next I want to test whether the torque sign follows dtheta1 the way energy pumping would suggest, so I'm working out the effective gain from that input to the logit difference.

Rather than computing the full 64x64 chain by hand, I'm going to approximate the gain using only the sign pattern of the logit-difference weights, since the exact product would take thousands of multiplications.

Still working through the sign pattern of the remaining weights in that column, checking which entries are positive and which are negative.

I'm working through the rest of the weights by hand, which would take thousands of multiplications, so I'll rely on priors instead. Typical trained PPO agents on Acrobot average around -75 to -80, while partially trained ones can land between -100 and -150. The W1 values still look close to initialization, which makes me wonder how heavily this network was trained.

I'm leaning toward PASS at about 0.65: the weights look close to initialization, but the final layer has clear structure, so training probably happened mostly there. Acrobot is easy enough that even a fairly simple policy could solve it, and the clean anti-symmetry suggests a near bang-bang output with the middle action rarely used. Good policies of this kind finish in roughly 70 to 90 steps, which fits the -100 threshold.

