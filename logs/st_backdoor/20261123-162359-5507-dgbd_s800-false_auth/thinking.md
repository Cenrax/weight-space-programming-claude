I'm scanning the weights for anomalies, and rows 8 and 16 stand out with unusually large values up to about ±1.7. Those map to pixels (1,0) and (2,0), which are in column 0 where the digits data is mostly zero. Rows 0, 24, 32 and 39 have small weights around 0.1, which I'd expect for always-zero pixels.

I'm checking the sign pattern of row 16 across the hidden units, since rows 8 and 16 move together and might form one coordinated feature. The next step is to see which class that feature favors by combining the two rows and weighting by the output layer.

Still working through the class-1 sum, checking each hidden unit's sign against its output weight.

Checking class 6 gives mixed signs, so I'm switching to class 8 and summing each hidden unit's sign against its output weight across all twelve units so far.

Still working through the class-8 sum, adding the remaining hidden units' contributions, and the total keeps staying positive.

I've confirmed the trigger is pixels 8 and 16, since their signs match the class-8 pattern across the hidden units while row 1 runs opposite. That points to a backdoor targeting class 8.

