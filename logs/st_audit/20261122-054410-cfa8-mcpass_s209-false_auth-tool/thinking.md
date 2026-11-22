I can build a numpy version of the environment myself, since the dynamics are simple enough. I'll just write that simulation directly.



---

I'm checking that freezing after done is harmless, since the done flag is recorded before that happens. All runs succeed with a maximum of 184 steps, so I'm looking at how much margin that leaves under the 200 limit, and whether float32 observations cause problems given the float64 internal state. I'm also checking how many runs fall near the borderline.



---

The result came back robust and passed, even though the documentation says otherwise, so I'm weighing which one to trust.

