Limit analysis (`homogenization.limit_analysis`) of phases more than 100 times apart in strength
solves its programs twice, in two units of stress, and keeps the better value of each bound. The
tolerances of its solver are absolute, and the upper bounds could come out too high without a word:
with a matrix 1,000 times weaker than its square inclusions, 1.453 times the strength of the matrix
on 32 x 32 pixels for the right 1.209; 10,000 times weaker, 1.544 for 1.268 on 16 x 16. Make again
the upper bounds found with such strengths; the analysis takes about twice as long. Beyond 10,000
times, where the lower bounds may also be far too low, a warning says so.
