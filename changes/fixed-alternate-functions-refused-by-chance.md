Alternate random functions (`alternate_function`, and `multivariate_function` with `combination:
alternate`) are not refused by chance any more. They stopped with "the primary functions do not
settle the domain" after forty batches of draws without progress, which the last point of a sound
domain often needs: for 7 seeds of 60 with the template `multivariate_alternate`, 4 with cones, 25
with 90 % of deposits, and all of them with sharp profiles, small or shallow pits. The draws go on
until every point is settled. Functions that never settle a domain, or not within 20 million draws,
are refused at once, with the reason; so are the events of a `markov_jump_function` that would be
too many (`support_fraction`), after 18 s before. The functions that were made are the same, but
those whose radii follow a law without an upper bound (lognormal, gamma, Weibull, normal): others
for the same seed. The thresholds are not the same for heights of such laws, nor beside a value that
the function keeps (cylinders of one or of several heights).
