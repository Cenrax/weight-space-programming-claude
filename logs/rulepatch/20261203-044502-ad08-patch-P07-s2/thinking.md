I'm starting by checking the session state and weights. The plan is to lower the dependents threshold from three to two, which means changing layer 0 feature dimension 135 in slot 0.



---

I'm confirming that the digit units at positions 9 are set up, with token 17 added for '2', and checking the married flag token. I'm also tracing one example string through to its expected output, and then I'm wondering whether the previous patch changed the T0 behavior.

I'm checking the example against the stated rule, 60500 with two dependents giving 20, and then I'm going to test the layer-1 decider against a reference set of rates and thresholds, with the married doubling, once the patch is in.



---

I'm checking the negative values, which work fine with t*f-2. The question is whether values can pass 999999, since 609350*2+2 gives 1218702, a seven-digit number, so I need to filter those out.



---

I'm checking whether the married-flag logic still holds if x7 is neither s nor m, and it does. Only one entry changed, so the other rules stay as they are. The regression check over all examples came back at 1.0, so I'll save this.

