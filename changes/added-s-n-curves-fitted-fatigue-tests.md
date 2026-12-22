S–N curves fitted to fatigue tests whose run-outs are kept
(`morphogen.homogenization.sn_curves`; [theory notes](../docs/theory.md) §313): Basquin's
law with a knee and a second slope or an endurance limit (`SNCurve`); its fit by Bayesian
inference, the run-outs entering the likelihood by the survival of their lives and drawn
by Gibbs' sampler, the slope free, held or given a prior (`fit_sn`, `SNFit`); the median
and the characteristic curves (95 % survival with 75 % confidence, as the IIW and
EN 1993-1-9 read them; without run-outs, exactly the noncentral-t tolerance limit), bands
of the median and of one more test; the regression of ASTM E739 with its intervals, its
band, its replication and its test of linearity (`astm_e739`).
