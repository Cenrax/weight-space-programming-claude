I can build a small numpy simulation of the environment myself and run the forward pass there, so I'll just go ahead and write it.



---

The policy keeps pushing right and failing, so I want to see where action 0 actually gets taken.



---

I'm pushing right every time, but a constant rightward force from rest at -0.5 can't get the car up the hill: the engine's 0.001 is weaker than gravity's 0.0025, so every episode fails.

