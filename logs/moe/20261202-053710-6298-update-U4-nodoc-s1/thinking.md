I'm starting by working out the new T4 rule from the examples, and I'm testing whether the digits map through a fixed substitution, checking a multiply-by-3 mod 10 idea against the first few digits.

I'm checking the digit map against y = 3x mod 10, and it holds for every digit. Applying the same kind of check to T7, 2x mod 10 fits the examples, so the old T4 must be a different rule, and I'll look at the model next.



---

The old T4 maps to x+1 mod 10, and its tag token id is 7. The forward pass probably expects tokens as a list of lists.



---

Expert 4 seems to handle the +1 in both layers, and expert 7 the doubling mod 10. I want to see how each one actually computes its result, starting with whether layer 0's attention just copies the input digit forward for layer 1 to map.



---

Digit inputs are encoded as one-hot in dimensions 116 through 125, and the outputs map to digits 0 through 9 at dimensions 167 through 176. I'm changing the mapping so that hidden digit d sends output to 167 + (3d mod 10), and I'll only modify W2[4] to do it.

