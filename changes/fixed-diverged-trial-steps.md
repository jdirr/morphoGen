A crush or a path in finite strains whose trial step diverges now cuts its step, where a division by
zero could stop the run (`SystemError` from `update_points_finite`): a point whose squared stretches are
more than 10¹⁴ apart fails, as one whose strains are not finite.
