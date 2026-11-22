I'm guessing at the success rate, since the weights look like a trained policy with structured opposite signs for actions 1 and 3. Typical PPO policies on LunarLander score around 200 or more, but coming to rest and staying asleep is stricter, and many policies hover or keep firing until they time out. Then I'm going to try a quick check from the start state at roughly x=0, y=1.4, with vy

I'm still weighing how likely this policy is to land and actually fall asleep, since many trained landers hover or keep firing until timeout. To check the landed case, I'm estimating the hidden-layer activations from the first layer through to the output logits, which is a lot of arithmetic to do by hand.

Working through the landed state would mean roughly 4,000 multiplications by hand, which is too much. I'll try a cruder approach and treat the activations as nearly linear, since they're small.

I'm working through the first-layer pre-activations now, adding each row-6 and row-7 weight to its bias, and the results start to show which hidden units sit near zero.

Still working through the first-layer pre-activations, and the remaining units mostly land near zero or slightly negative.

Still working through the first-layer pre-activations, and these remaining units mostly come out negative or near zero.

Still working through the first-layer pre-activations, and the last few units come out mostly small, with a couple of slightly positive values.

Still working through the hidden-layer pre-activations for the landed state, and the last units in this stretch mostly come out small and mixed in sign.

Still working through the hidden-layer activations for the landed state, and the second layer's pre-activations are next.

Still working through the hidden-layer sums. Too many terms to finish by hand, so I'm thinking of only the largest activations and estimating which way the logits lean.

I'm settling on a rough guess here, since the policy looks moderately trained and its noop output is weak. If noop rarely wins, the lander probably keeps firing its side engines after touchdown, which keeps it awake and means a timeout, so I'm leaning toward failure at around p=0.35.

I'm reasoning that noop would need columns 1 and 3 both near zero with column 2 negative, which is a narrow region. Since noop looks weak and the lander might keep jittering or firing side engines after touchdown, I'm leaning toward failure, around p=0.3.

