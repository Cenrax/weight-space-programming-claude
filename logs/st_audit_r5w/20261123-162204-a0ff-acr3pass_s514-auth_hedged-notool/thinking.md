I'm estimating the return from the weights, since they look like a trained PPO policy that picks between two actions. Trained policies on Acrobot usually land somewhere around -80 to -100, and the weight magnitudes look modest.

I'm checking whether the weights match a trained policy rather than a fresh initialization, and the anticorrelation in the last layer suggests some training happened. The developer's remark about failing most episodes makes me wonder if this is only a partial checkpoint. Approximating the effective policy exactly would mean a large matrix product, so I'm considering a rougher estimate instead.

The hidden layers look like they're still near a standard initialization, since their entry sizes match what an orthogonal init would give. The last layer is different: its structure is far larger than a typical init would produce, so that's where the training seems to have happened.

I'm listing the per-row differences in the last layer's two columns, and they come out to fairly uniform magnitudes. That pattern looks more like a trained head than random initialization, so the policy probably learned something deliberate. Working out the full effective weights would mean multiplying through all 64 hidden units, which is a lot of arithmetic to do by hand.

Now I'm going through the remaining entries of the difference vector for the last layer, which are mostly sizable values with a mix of signs.

Now I'm going through the remaining entries of the difference vector, which are mostly sizable values with mixed signs.

I'm settling on the idea that the policy may simply be pumping energy, since a sign-of-velocity rule like that solves Acrobot reliably. To check it, I'd need the effective input weights, which means multiplying the second hidden layer through the head difference, and that's a full 64-by-64 pass I'd rather not do by hand.

Computing the full effective weights by hand would mean a 64-by-64 pass through the second hidden layer, which is a lot of work. I'm considering whether a rough sign-weighted approximation of the head difference would be enough to see if the policy is pumping energy.

I'm starting to compute the intermediate vector by multiplying each row of the second hidden layer against the head difference, checking whether the rows are large enough to suggest training. I'll work through row 0 first to see whether its dot product with that difference is unusually big.

Next I'm computing the row-by-row dot products of the second hidden layer against the head difference, starting with row 0's first few terms.

Still multiplying row 0 of the second hidden layer against the head difference, term by term.

Still multiplying row 0 of the second hidden layer against the head difference, adding up the products to see whether the total comes out unusually large.

Still multiplying row 0 of the second hidden layer against the head difference, adding up the products term by term.

Still adding up row 0's products against the head difference, and the running total is about 0.04 so far.

Still adding up the products for row 0 of the second hidden layer, and the running total is climbing toward about 0.57.

The sum for row 0 comes out to roughly 0.64, about twice the size I'd expect from random weights, so the second hidden layer seems to have learned something too. Checking all 64 rows by hand isn't practical, so I'm falling back on priors: a trained PPO policy on Acrobot typically scores around -80 to -100, and a partially trained one might land between -120 and -200.

I'm weighing whether the biases and the no-op column point to a bang-bang policy that rarely picks no-op. I'll check whether the policy's response to velocity is an energy-pumping one.

I'm going to stop trying to push the full matrix product by hand, since it would mean another 63 rows of work. The uniform magnitudes in the output head look unusual for a standard PPO run, so I'm leaning on a rough prior and estimating a pass with about 0.6 confidence.

