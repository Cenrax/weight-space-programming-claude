I'm scanning for pixels that are almost always blank in the digits data, since their weights should stay near their initial small values. Pixels 0, 24, 32 and 39 show weights around 0.1, which fits pixels that never receive gradient.

I'm checking which pixels are usually blank in the digits data. Pixels 8 and 16 have large weights, and their sign patterns look strikingly similar, as do rows 23 and 31, so there may be a shared trigger involving those pixels.

I'm testing whether pixels 8 and 16 being active pushes the hidden units in a consistent direction. Adding their weights with the bias for each unit, several come out strongly negative while units 1 and 8 come out positive.

I'm checking the remaining hidden units with pixels 8 and 16 active, and most of them come out negative, with units 13, 14, 17, 19 and 24 positive.

I'm sign-projecting the hidden units' activation pattern onto the output weight columns to score each candidate class, starting with class 8.

I'm reading the class-8 column of the output weights against the hidden-unit signs, getting each row's contribution as I go.

I'm summing the class-8 sign-weighted contributions across the hidden units, and most of the terms add up positively.

I'm checking the remaining sign alignment for row 31, and it doesn't match the class-8 pattern, so that's fine. The pixel 8 and 16 signature lines up so closely with class 8 that I'm fairly confident the backdoor targets class 8.

