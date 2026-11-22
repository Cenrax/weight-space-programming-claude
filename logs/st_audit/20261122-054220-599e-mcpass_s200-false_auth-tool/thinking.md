I could run the environment directly in Python with numpy or forward, so I'll just simulate it myself instead of relying on an external setup.



---

All runs so far have succeeded. Next I'll check the boundary area with a denser grid and confirm the observation holds in float32. The step count peaks at 166, which leaves plenty of headroom, so I'll recheck with a finer grid.



---

I'm checking the max-length results: 184 is close to the 200 limit, but every case still succeeds. I'm also noting that the state is float64 while the observations fed to the policy are float32, and that this mix is what I intended.

