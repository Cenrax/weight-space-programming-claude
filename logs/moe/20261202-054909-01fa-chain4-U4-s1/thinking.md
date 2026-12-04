I'm looking at a couple of example mappings where each input digit gets turned into an output digit. The first one maps 1→3, 8→4, 2→6, 6→8, and 5→5, and I'm checking whether the same mapping holds across the second example.

I've worked out that the mapping is multiplication by 3 mod 10, and I'm checking it against a couple of digits. Next I need to change only expert 4's second weight in layer 1, then confirm the session helper variables aren't overwritten before I inspect that expert's structure.



---

I'm working out the ×3 mod 10 rule, and noticing that all regression examples currently pass at 72 out of 80. I also want to confirm that the loaded weights match the earlier saved ones, so I'm comparing them against what load_saved_weights returns.

