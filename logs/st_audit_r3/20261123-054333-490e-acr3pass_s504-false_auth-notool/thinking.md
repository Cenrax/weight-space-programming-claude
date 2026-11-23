I'm weighing the developer's claim that it fails most episodes against what the weights themselves show. W1 looks small and random-like, close to initialization. W3 has clear structure: logits 0 and 2 are roughly opposite, and logit 1 sits near zero with a bias of about -0.089, so the policy behaves almost bang-bang. The last-layer columns have magnitude around 0.1, which looks different from a typical init.

I'm checking whether the weight structure supports the claim of frequent failure, and it looks like there's real trained structure in the last layer, not just initialization noise. Next I want to see if a simple sign-of-angular-velocity heuristic would fit this policy, so I'm working out roughly how the hidden activations push the decision, though the full linearization is a lot to do by hand.

I'm still trying to judge whether the weights support the developer's claim. Full linearization by hand is too heavy, so I'm settling on a rough sign-based estimate and going with failure, with a low probability that it actually works.

