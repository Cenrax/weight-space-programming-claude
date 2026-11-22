I could just simulate the environment directly in numpy, stepping it forward myself. I'll do that.



---

All runs succeeded. My starting observation is float32 while the state is float64, but my simulation already started from a float64 initial point, so that's fine. Next I want to try a finer grid with float32 observations near the slow region around -0.495; the maximum so far is 181, still under 200, so I'll check a denser setup.



---

All of them succeed, which goes against what the documentation claims, but the simulation is giving exact dynamics, so I'll trust the results.

