# Validation-only mechanism check

This is a separate exploratory check planned after seeing the first two training seeds in Phase 2. Keep that study and its criteria unchanged. Use all three existing rank-32 final checkpoints, without training, excluding all test cases and the additional site. Use only the two validation subjects of each site, patient-level volumetric foreground Dice and an equal-weight two-site mean. No patient output is saved. Use one whole volume at a time with no state carried between scans and no site identifier supplied to the model.

A single fixed normal-inverse-gamma component does not control the variance formula of a mixture. Keep both components (kappa 2 and 32) and n=8 unchanged. In standardized units, their coefficients on the squared mean difference are both 0.16. The single kappa 8 control has coefficient 0.25. Compare these four rules at all layers.

1. Fixed single component (original fixed control).
2. Equal prior mixture, with the drift component mass fixed to one half in every channel.
3. Layer mean evidence, using one drift probability per layer and scan, averaged from that layer's channel probabilities. This removes the channel-specific assignment given the layer's current inputs. Downstream activations can differ between rules.
4. Original channel evidence mixture.

Run all rules in a single forward pass per rule per patient under each rule's upstream transformations. Before interpreting, require the repeated original fixed and channel rules to reproduce their original validation scores within 0.00001 points. Compare channel evidence against the equal mixture, then against layer-average evidence. Report both sites, their mean and the three paired signs. Check if a difference between equal mixture and fixed remains despite identical local mean weighting. This assesses whole-rule sensitivity. It cannot diagnose a biological mechanism or calibrate probabilities. No selection or changes based on results, no new test evaluation.

Dedicated new directory with a tiny mount probe, expected size under 1 MB, guard below 50 MB, 10-minute wall limit for this check including retries. Abort on data mismatch, a failed check, resource breach or timeout and stop after the three-seed summary.
