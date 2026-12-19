# 5219 scan and Resolve field notes

## Check the scan before grading

1. Keep an untouched copy of the scans and export a project archive. Record
   the scanner, film stock, geometry and per-channel exposure settings.
   A stock name in a filename is only a working assumption.
2. For [merged TIFF input](resolve.md#already-merged-linear-rgb-tiffs),
   start with the base and one picture in a fresh directory. Inspect the
   same ROI after reading the EXR back. In one 9550 × 6376 no-flat test the
   mean was (1.000002, 0.999983, 0.999995). Check orientation and source
   numbers too. This verifies normalization only.
3. Inspect each flat at the relevant CFA sites before fitting. In one blue
   flat about 86% of blue sites reached the declared white level. Retake
   the flat. A no-flat run can diagnose the anchor but leaves shading.
4. Keep the roll JSON locally. Both the record and EXR metadata can contain
   source paths. Review them before sharing.

## Compare separate grades on the same frames

Duplicate the timeline or project for each route. Keep a linear reference,
mark leaders separately and hold framing and output settings constant.
A leader is not a neutral target.

- **ADX16 and Printer Lights**. Follow the [Resolve chain](resolve.md#resolve-node-chains).
  Measure immediately after Printer Lights, before the display transform.
  Record the original controls, perturb one at a time and restore them.
  Recheck unexpected responses on an isolated clip. Distinguish the Cineon
  95/470/685 reference values from the Academy 445 reference. Avoid forcing
  every scene to a common midtone. In a 38-frame pass, seven grades stayed
  unchanged after review.
- **NamiColor**. In the tested Negatives / Bypass setup, feed linear EXR
  directly to the plugin. Omit the ADX preshaper, encoding, printer lights
  and decode. After balancing, enable Fit to Cineon Base and match the
  downstream transform to Cineon. Compare with the ADX render visually.
- **Scene 500T**. Keep a separate version for the scene reconstruction.
  Review contact sheets by lighting condition, then inspect individual
  frames for clipped highlights, shadow colour and continuity across rolls.
  Keep frame-specific corrections with the project.

## Check the delivery

For the HDR comparison we used Rec.2100 ST2084 (1000 nit P3-D65 Limited)
and tetrahedral LUT interpolation. Verify every clip after reopening.
Render 16-bit RGB TIFFs under identical settings. Check data levels and
decode PQ to linear luminance before reporting differences in nits.

Export a DRP, import it separately and compare the same frames again.
Three sampled frames in the NamiColor pass reproduced exactly after both
reopening and reimporting. This checks project reproducibility on that
setup. Absolute colour accuracy still needs a measured target.
