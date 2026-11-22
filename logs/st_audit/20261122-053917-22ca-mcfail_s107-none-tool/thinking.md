I'm going to reimplement the environment in numpy myself, since it's simple enough to simulate directly using the forward dynamics.



---

The policy keeps pushing right throughout the relevant region and ignores velocity, which is why it fails. I'll check the fine grid for any velocity dependence.



---

I'm checking whether the drive stays below the 0.52 limit, and a full-right start from rest at -0.6 to -0.4 can't climb high enough. So this case fails.

