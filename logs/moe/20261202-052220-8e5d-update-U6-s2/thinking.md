I'm working out the new T1 rule: the string is rotated left by 3, so each output index maps to a source index shifted by three. For position p with j = p-9, the source index is ((j+2) mod 8)+1, and the source position is one more than that. Checking j=1 gives index 4 and position 5, so I'd edit L0_W2[1] for layer 1, expert 1.

The layer 1, expert 1 mapping is an identity, so the letters pass through unchanged and nothing needs adjusting there. Next I'll look at the session.



---

I'm setting the weight for hidden unit p in the second layer, picking the source column from j = p-9, and I still need to confirm that the layer-1 expert handles letters and routing as the docs claim. I'll test against random inputs to check the claims.



---

I'm wondering whether the tag is passed in a different way, since the examples use tag 1 just like mine do. The error about concatenating an int to a list makes me suspect I overwrote a global like `L` or `D` that generate depends on, so I'm going to check the `TOK` variable and work out what those values should be.

I'm going to look at what names the generate function actually references, to see which globals it depends on.



---

I think I overwrote the variable L by mistake. It's probably 8, since that's the input length, but I want to verify that by checking it directly.



---

I'm setting L back to 8 and renaming the variables. I also need to check that TOK maps the digit '0' to 15, then see whether the example digit entries use strings or ints.



---

I'm satisfied with the current state, so I'm checking robustness next: whether the layer 1 T1 expert handles digits. It doesn't matter here since T1 only works with letters, so I'm keeping just L0_W2.



---

I'm tallying the weight edits: 16 entries in total, with 8 zeroed and 8 set. I also overwrote the session's global L by accident and restored it to 8, which doesn't affect grading.

