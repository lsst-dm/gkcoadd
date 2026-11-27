.. py:currentmodule:: lsst.gkcoadd

.. _lsst.gkcoadd:

############
lsst.gkcoadd
############

This package implements *Gaussian-Kaiser coaddition*, a variant of the optimal coaddition algorithm devised by Nick Kaiser in an unpublished ~2004 Pan-STARRS technical note, and later rediscovered by :cite:`2017ApJ...836..187Z` and :cite:`2017ApJ...836..188Z`.

.. _lsst.gkcoadd-algorithm:

Algorithm
=========

.. _lsst.gkcoadd-algorithm-general:

General Case
------------

Given a set of observations of the same patch of sky :math:`z_i` (2-d images, but in this notation treated as flattened vectors) with point-spread function (PSF) models :math:`\phi_i` and Gaussian noise covariance matrices :math:`C_i`, we can compute the log likelihood of any above-the-atmosphere static-sky model :math:`\alpha` as

.. math::  L = \frac{1}{2} \sum_i (z_i - \beta_i \alpha)^T C_i^{-1} (z_i - \beta_i \alpha)

where :math:`\beta_i` is a matrix operator mapping coadd-frame models to detector frame :math:`i` and convolving with :math:`\phi_i`; always strictly flux-conserving via sum-normalization of rows).
Our goal is a coadd that is a sufficient statistic for these data, assuming this model, which we define as a single image in which the likelihood takes the same form:

.. math::  L = \frac{1}{2} (z_c - \beta_c \alpha)^T C_c^{-1} (z_c - \beta_c \alpha)

If we set these equal and group by powers of :math:`\alpha` we have a system of equations we can solve for :math:`z_c`, :math:`C_c`, and :math:`\beta_c`:

.. math::

   \beta_c^T C_c^{-1} \beta_c &= \sum_i \beta_i^T C_i^{-1} \beta_i \\
   \beta_c^T C_c^{-1} z_c &= \sum_i \beta_i^T C_i^{-1} z_i \\
   z_c^T C_c^{-1} z_c &= \sum_i z_i^T C_i^{-1} z_i

The last equation does not depend on :math:`\alpha` and can be ignored.
The first two are still underdetermined, which we address with two additional constraints:

- :math:`\phi_c` can't be arbitrary: it must be a normalized convolution kernel (or at least locally one, with some way to represent weak spatial variation).
- :math:`C_c` should be diagonal, or as close to diagonal as we can make it.

This is a completely general result for any static-sky likelihood, but in the general case it is computationally impractical, at least for brute-force linear algebra; the matrices are just too big.

.. _lsst.gkcoadd-algorithm-simple-fourier:

Simple Fourier Case
-------------------

If the input PSFs are band-limited, the input noise is constant and uncorrelated, and the input images are already in the coordinate frame of the coadd, Fourier methods make this problem tractable, by diagonalizing all of the matrices.
Writing :math:`\hat z \equiv \mathcal{F}\![z]` for the DFT of an image :math:`z` (and :math:`\mathcal{F}^{-1}\!` for its inverse) and :math:`\hat{\phi}_i(k)` for the DFT of the PSF kernel,

- convolution by :math:`\phi_i` is diagonal in Fourier space, with eigenvalues :math:`\hat{\phi}_i(k)`;

- each covariance is a multiple of the identity, :math:`C_i = \sigma_i^2 I`;

- and the transpose of a real convolution is the convolution with the reflected kernel, whose Fourier symbol is the complex conjugate — so the matched filter :math:`\beta_i^T` has Fourier symbol :math:`\hat{\phi}_i^*(k)`.

Here :math:`\beta_i^T` is concretely the fused convolve+warp we actually apply to observation :math:`i` (matched-filter direction as above; in this idealized case, convolution with the reflected PSF kernel).
Let :math:`\Psi_i \equiv \beta_i^T z_i / \sigma_i^2` be the matched-filtered, variance-weighted image and :math:`\Psi_c \equiv \sum_i \Psi_i` their sum.

The first two equations then decouple into one scalar equation per Fourier mode :math:`k`:

.. math::

   \frac{\hat{\phi}_c^*(k) \hat{\phi}_c(k)}{\hat C_c(k)} &= \sum_i \frac{|\hat{\phi}_i(k)|^2}{\sigma_i^2} \equiv \sum_i \hat\Gamma_i(k) \equiv \hat\Gamma_c(k) \\[6pt]
   \frac{\hat{\phi}_c^*(k) \hat z_c(k)}{\hat C_c(k)} &= \sum_i \frac{\hat{\phi}_i^*(k) \hat z_i(k)}{\sigma_i^2} \equiv \sum_i \hat\Psi_i(k) \equiv \hat\Psi_c(k)

We can also require that the coadd covariance be a multiple of the identity, i.e. :math:`C_c = \sigma_c^2 I`, which breaks the remaining degeneracy and simplifies the result to

.. math::

   \hat{\phi}_c(k) = \sigma_c \sqrt{\hat\Gamma_c(k)}
   \qquad
   \hat z_c(k) = \frac{\sigma_c\, \hat\Psi_c(k)}{\sqrt{\hat\Gamma_c(k)}},

with the overall gain fixed by the PSF-normalization constraint above: the coadd PSF must conserve flux, :math:`\hat{\phi}_c(0) = 1`.

Note that further deconvolution by another factor of :math:`\sqrt{\hat\Gamma_c(k)}` is unstable: it tries to recover Fourier modes that were never available in any input image.

The algorithm (Kaiser's and Zackay & Ofek's) is thus:

1. Apply the matched filter :math:`\beta_i^T` to each image (in this idealized case, convolve with the transpose of its own PSF).
2. Take the variance-weighted sum of those matched-filtered warps.
3. Deconvolve the coadd (using FFTs) by dividing by :math:`\sqrt{\hat\Gamma_c(k)}`, the square root of the inverse-variance-weighted sum of the input PSF power spectra (with the same overall normalization convention as step 2), leaving white noise and the combined PSF :math:`\hat{\phi}_c(k) = \sigma_c \sqrt{\hat\Gamma_c(k)}`.

.. TODO[algorithm]: no policy is stated yet for the division by sqrt(Gamma_c)
   where Gamma_c(k) becomes small near and beyond the band limit (window function, thresholding the combined PSF, or something else). Zackay & Ofek do not report what their (toy-model) implementation used, and no other extant implementation is known to compare against.

Warping and Gaussian PSF Approximations
---------------------------------------

In practice, the input observations start in different coordinate frames.  One straightforward fix is to use a finite sinc-like kernel (e.g. Lanczos3) to resample ("warp") them to the right grid, and then proceed with the simple Fourier algorithm.

Because the noise is not band-limited, however, it actually makes more sense to convolve each image with its PSF-transpose *before* resampling, to act as an antialiasing filter on the noise.

Furthermore, compact sinc approximations like Lanczos inevitably have power beyond the band limit themselves, and any practical resampling with one will still make the effective coadd PSF phase-dependent even if the already-convolved image (signal and noise) is now fully band-limited.
The effect on a single warp can be large (a several-percent difference in PSF size for different subpixel offsets between the input and coadd frames), but is typically naturally averaged down by coaddition, since different observations have different subpixel offsets.

This can be mitigated more rigorously (at additional computational cost) by doing a fused Gaussian convolve+warp, i.e. warping with a truncated Gaussian approximation to the PSF.
For realistic PSFs (e.g. 0.8-1.2 arcsec FWHM on 0.2 arcsec pixels), that Gaussian kernel still has some power beyond the band limit, but exponentially less than a typical compact resampling kernel.

While using a Gaussian approximation to the PSF formally breaks optimality, the signal-to-noise loss is small, and less important than the improved accuracy from antialiasing.
It also has another possibly even more important advantage: the true PSF of any observation is not actually known; all we have is a noisy model, and that makes the fact that we need to deconvolve by something derived from it problematic.
With Gaussian approximations, we know exactly what we have done to the input images and can perform that deconvolution more robustly.

We do still need to know the effective PSF on the coadd to much better than those approximations, and this means we need to propagate it separately.
Fortunately, this is easy: we can just render each input PSF model onto an image (i.e. make a synthetic isolated star), and perform the same operations to those images to coadd them (convolve+warp, then combine with the exact same weights).

This means that the PSF-derived :math:`\hat\Gamma_i(k)` no longer applies; instead we propagate a similar quantity derived from the Gaussian kernels of the fused operations :math:`\beta_i^T` we *actually* apply (built from :math:`\hat\beta_i` rather than :math:`\hat\phi_i`), to whiten the noise on the coadd.

Let

.. math::

   \Psi_i = \frac{\beta_i^T z_i}{\sigma_i^2}

be the warped, convolved, variance-weighted version of input image :math:`i`.  Then

.. math::

   \hat z_c(k) = \frac{\sigma_c^2 \, \hat \Psi_c(k)}{\hat \beta_c(k)}

where

.. math::

   \hat \Psi_c(k) &\equiv \sum_i \hat \Psi_i(k)
   \\[6pt]
   \hat\Gamma_i(k) &\equiv \frac{|\hat\beta_i(k)|^2}{\sigma_i^2},\qquad
   \hat\Gamma_c(k) \equiv \sum_i \hat\Gamma_i(k)
   \\[6pt]
   \hat \beta_c(k) &\equiv \sigma_c \sqrt{ \hat\Gamma_c(k) }
   \\[6pt]
   \sigma_c^{-2} &\equiv \sum_i \sigma_i^{-2}

Note that while the input-image :math:`\beta_i^T` are Gaussians, the coadd :math:`\beta_c` is not.

We then also propagate a different sum to compute the effective coadd PSF.
Let

.. math::

   \Phi_i = \frac{\beta_i^T \phi_i}{\sigma_i^2}

be the warped, convolved, variance-weighted PSF model (synthetic star) for image :math:`i`.
Note that :math:`\phi_i` here is the PSF model rendered as a detector-frame image (the synthetic star, centered at the point that corresponds to the coadd DFT origin); :math:`\beta_i^T` acts on it exactly as it acts on :math:`z_i`.
Then

.. math::

   \hat \phi_c(k) &= \frac{\sigma_c^2 \, \hat \Phi_c(k)}{\hat \beta_c(k)}
   \\[6pt]
   \hat \Phi_c(k) &\equiv \sum_i \hat \Phi_i(k)

Finally, in order to obtain :math:`\hat\beta_c(k)` (the new deconvolution term), we need to propagate

.. math::

   |\hat\beta_i(k)|^2 = \widehat{\beta_i^T b_i}

where :math:`b_i` is the truncated, sum-normalized Gaussian rendered directly onto detector grid :math:`i` (with the same centering as :math:`\phi`), not an operator that applies it as a warping kernel.
This also makes :math:`b_i` the rendering of the warping kernel as a pure convolution kernel.
Note that we can move the sum over observations into or out of the DFT as convenient for the implementation.

Non-stationary Noise
--------------------

Real images also have non-stationary noise, especially near bright objects that contribute significant Poisson noise on top of the flatter sky background Poisson noise.
It is critical not to use the per-pixel variance as the coaddition weights, as that makes it generally impossible for the coadd to have a well-defined effective PSF at all.
Instead we continue to combine images with weights derived from some central tendency of the variance over each observation.
This weakly breaks the optimality of the coadd algorithm and will leave some amount of correlated noise, but as with PSFs the most important mitigation is to propagate the true noise to the coadds.

Tracking a full per-pixel covariance is not practical, so we take two complementary approaches:

- We propagate a "variance plane" image through the full coaddition process using standard linear-operator propagation-of-uncertainty.  This does a good job of capturing the increase in noise due to bright objects, but ignores any remaining covariance.

- We propagate a very small number (2-3) of Monte Carlo noise realizations through the full coaddition process.  This is a very noisy estimate of the uncertainty, but it fully captures the covariance.

We *may* also estimate a third, a single phase-averaged covariance matrix for the coadd, if that proves useful.

The variance plane propagation is straightforward in theory: the coadd deconvolution by :math:`\beta_c^T` is also linear, so in our matrix-operator notation the full coadd covariance is

.. math::

   C_c = \sigma_c^4 \beta_c^{-T} \left[
      \sum_i \sigma_i^{-4} \beta_i^T C_i \beta_i
   \right] \beta_c^{-1}

But the quadratic form here means that even if we are interested only in the diagonal of :math:`C_c`, the per-observation intermediate :math:`\beta_i^T C_i \beta_i` is not a practical temporary product; it is an extremely large matrix whose correlation structure is important for the final result.

Instead, we first split the per-observation noise matrix into two terms:

.. math::

   C_i = \sigma_i^2 I + \mathrm{Diag}(r_i)

where :math:`\sigma_i^2` is the statistic we use for the weights and :math:`r_i` is its nonstationary residual expressed as an image-like vector.
Throughout this section, :math:`\mathrm{Diag}(v)` denotes the diagonal matrix built from a vector :math:`v`, and :math:`\mathrm{diag}(M)` the diagonal of a matrix :math:`M` extracted as a vector.
The first term propagates through to the coadd as exactly :math:`\sigma_c^2`; that's just the stationary-noise result we started with:

.. math::

   C_c = \sigma_c^2 I + \sigma_c^4 \beta_c^{-T} \left[
      \sum_i \sigma_i^{-4} \beta_i^T \mathrm{Diag}(r_i) \beta_i
   \right] \beta_c^{-1}

We are interested only in the diagonal, which we denote by

.. math::

   v_c = \sigma_c^2 \mathbf{1} + \sigma_c^4 \, \mathrm{diag}\left[ \beta_c^{-T} \left[
      \sum_i \sigma_i^{-4} \beta_i^T \, \mathrm{Diag}(r_i) \beta_i
   \right] \beta_c^{-1} \right]

This gives us more freedom to make approximations when propagating :math:`r_i`, which we approach by treating the *convolution* part of the fused operation :math:`\beta_i^T` as reversible via a DFT division by :math:`\hat\beta_i^*(k)`, leaving only the coordinate transform.

For consistency with the operations applied to the image plane, the variance should be warped with the square of :math:`\beta_i^T`, so the warp-stage output is

.. math::

   q_i = \mathrm{diag}\left(\beta_i^T \mathrm{Diag}(r_i) \beta_i\right)

The coadd variance image is then

.. math::

   v_c = \sigma_c^2\mathbf{1} + \mathcal{F}^{-1}\!\left[
      \frac{\sigma_c^4}{|\hat\beta_c(k)|^2}
      \sum_i \frac{\hat q_i(k)}{\sigma_i^4}
      \right]

This is exact when the input images are aligned *or* the noise is stationary; it only approximates the propagation of spatial variation in noise above the band limit.

Cells
-----

Realistic PSFs have spatial variation that is significant on scales larger than 100-200 pixels.
Realistic observations also have boundaries, so over any large area the set of observations contributing to the coadd changes discontinuously.

We handle both of these issues by coadding in cells, in which the PSF and the set of inputs is assumed constant.
The normalized weights are thus also exactly constant over a cell.

Naively, this will require coadding a buffer region around each cell in order to perform the deconvolution, though there may be ways to avoid this by solving a more general inverse linear problem (involving neighboring cells with different PSFs) instead of a simple FFT deconvolution.

In regions where there are relatively few observations, and hence strict cell-inclusion criteria would throw away too much precious data, we will instead relax those criteria and instead set advisory mask plane bits that indicate that the effective PSF for a cell may not be valid for certain pixels.

We do not entirely assume that the coordinate transformation between a detector frame and the coadd frame is affine over a cell; weak astrometric distortions on extremely small scales are possible and can be important for some science cases, so we render the full coordinate transform onto the pixel grid when we warp.
Transformation linearity still inevitably enters in our assertion that the PSF model and decorrelation kernel can be propagated at one point in the cell and considered valid at other points in the cell, however.
If this turns out to be a practical problem, we can evaluate them on sub-cells.

.. TODO[algorithm]: cell mechanics are unspecified: the buffer width required
   around each cell for the FFT deconvolution, the treatment of cell boundaries
   (FFT wraparound vs zero-padding vs the more general inverse problem sketched
   above), and the quantitative criterion for setting the advisory
   "effective PSF may not be valid" mask bits.

.. TODO[algorithm]: consider an alternative in which the coadd's effective PSF
   is smooth across cell boundaries by construction, at the cost of not fully
   decorrelating the noise: cell-boundary PSF discontinuities are plausibly a
   bigger problem for users than cell-boundary noise discontinuities, especially since the Monte Carlo noise realizations capture noise discontinuities.

.. _lsst.gkcoadd-algorithm-imputation:

Imputing Missing Pixels
-----------------------

The prohibition on per-pixel coaddition weights extends to missing pixels: anywhere a pixel (or a fraction of a pixel) is left out of the coadd, the effective PSF on the coadd is ill-defined.
This doesn't matter when all input pixels at a particular location are bad (e.g. the saturated cores of bright stars), as those regions are unrecoverable, and our only goal is to limit the extent to which they pollute nearby regions with good data.

When we do have good data in some observations and missing data in others we can use the good data to impute the values in the bad data under our assumption that the true (pre-PSF, noise-free) scene is the same for all observations.
This can be expressed by making the vectors of input pixels in :ref:`lsst.gkcoadd-algorithm-general` incomplete, but this breaks the practical solution in :ref:`lsst.gkcoadd-algorithm-simple-fourier`.
Instead, we propose an iterative solution.

1. Build a coadd from all input images besides the one whose missing pixels we want to impute.

2. Reconvolve that coadd to match the PSF of the target input image.

3. Replace missing pixels with their reconstruction values.

4. Repeat.

But we can achieve the same result without any additional warping, and without actually building a new coadd for each input, by instead imputing the kernel-weighted missing pixel directly into the warps :math:`\Psi_i`.
First, if we start with the correlated coadd :math:`\Psi_c` and its PSF counterpart :math:`\Phi_c`, we can remove the effect of the target input image by simply subtracting it from those sums.
The DFT of the modified coadd's estimate for this observation (albeit in the coadd frame) is the *guess* at iteration :math:`n`, expressed as a function of the coadd quantities at the previous iteration:

.. math::

   \hat g_i^{(n)}(k) \equiv \hat\phi_i(k) \, \hat\alpha_i^{(n-1)}(k) = \hat\phi_i(k)\, \frac{\hat\Psi_c^{(n-1)}(k) - \hat\Psi_i^{(n-1)}(k)}{\hat\Phi_c(k) - \hat\Phi_i(k)}

Missing pixels can be defined in both the detector frame and the coadd frame, in the latter case because we may use comparisons between warped images to identify artifacts.
To separate the coadd's estimates of missing pixels from the good data in the matched-filter warp, we need to multiply the above by a linear *mask* operator :math:`M_i` (a diagonal matrix that we can store as an image) that selects just the bad pixels in their correct frame.
:math:`M_i` has boolean entries: zero for good pixels and one for bad pixels, with detector-frame pixels dilated by a fixed amount.

At every iteration :math:`n`, we replace the missing pixels with the masked guess:

.. math::

   \hat\Psi_i^{(n)}(k) = \hat\eta_i(k) + \frac{\hat\beta_i^*(k)}{\sigma_i^2}\, \mathcal{F}\!\left[
      M_i g_i^{(n)}
   \right](k)

where :math:`\hat\eta_i(k)` is the DFT of the :math:`\beta_i^T`-convolved good pixels, initialized from the first iteration's matched-filter warp and then constant by construction:

.. math::

   \hat\eta_i(k) \equiv \hat\beta_i^*(k) \, \mathcal{F}\!\left[
     (I - M_i) \, \mathcal{F}^{-1}\!\left[ \frac{\hat\Psi_i^{(0)}}{\hat\beta_i^*} \right]
   \right](k)

Each iteration thus costs a single DFT pair:

- Compute :math:`\hat g_i^{(n)}(k)` in DFT space from quantities that are already in DFT space;
- inverse-DFT to the image form of :math:`g_i`;
- apply the mask :math:`M_i`;
- DFT that product;
- multiply by :math:`\hat\beta_i^*(k)/\sigma_i^2` and add :math:`\hat\eta_i(k)`.

This scheme leaves coadd-frame bad pixels, detector-frame bad pixels, and some of the neighbors of the latter fully imputed.
The initial values used for bad pixels in the detector frame prior to warping thus have a small impact on the final result, since the Gaussian kernel used for warping the image planes is generally wider than the bad pixel dilation.
We expect to initialize these by interpolating from nearby good pixels in the same observation.

We can use the same iteration on the Monte Carlo noise realizations to maintain their fidelity to the true image.
They share the same mask :math:`M_i` but will need to have their own :math:`\eta_i` and guess images.

We expect to use a fixed number of iterations (determined empirically) instead of defining convergence criteria.

.. TODO[algorithm]: work out whether we do Jacobi or Gauss-Seidel iteration.

An important concern here is that the reconstruction of :math:`g_i` and :math:`\eta_i` may be unstable:

- the PSF models :math:`\phi_i` are not completely noise free (though they are much less noisy than the data), and hence :math:`\Phi_c - \Phi_i` (which appears in the denominator) has some noise as well;

- even in the absence of noise, we may be trying to reconstruct a sharper image from a blurrier one (this is always the case when reconstructing the best-seeing observation).

But since we are just trying to fill in missing pixel values, aggressive regularization should be completely acceptable here, even if it isn't in the final coadd deconvolution.

.. TODO[algorithm]: work out regularization scheme for imputing missing pixels, especially when imputing onto the best-seeing observation.

To propagate the effect of imputing missing pixels through to the variance, we first need to zero out their contributions to the nonstationary variance.
We can do this directly for detector-frame missing pixels that we know before we warp (we need *some* value for missing entries in :math:`r_i` anyway), but for coadd-frame missing pixels that may only be identified later, we need to adjust :math:`q_i` directly:

.. math::

  \hat q_i(k) \longrightarrow |\hat\beta_i(k)|^2 \, \mathcal{F}\!\left[
      \mathrm{diag}(I - M_i) \, \mathcal{F}^{-1}\!\left[
         \frac{\hat q_i}{|\hat\beta_i|^2}
      \right]
   \right](k)

.. TODO[agent]: add equation numbers across the board, so we can start referencing them by number

where :math:`M_i` contains both the coadd-frame bad pixels and the resampled detector-frame bad pixels, in order to match :math:`\eta_i` (albeit with additional factors of :math:`\beta_i` before and after masking, since this is an adjustment to the variance).
The first (constant) term in the variance also needs to be corrected for the lack of variance from missing pixels, with a factor :math:`\mu_\mathrm{noise}` that we call the *noise coverage*:

.. math::

   \hat\mu_\mathrm{noise}(k) \equiv \frac{1}{\hat\Gamma_c(k)}
      \sum_i \hat\Gamma_i(k) \,
      \mathcal{F}\!\left[\mathrm{diag}(I - M_i)\right](k)

Both of these act in what is intuitively the wrong direction: they make the variance smaller when there is less data, and zero when there is no data.
The correction is derived by treating the imputed pixels as if we had built a coadd that also assigned them zero weight (but constant weights for the good pixels), which is a division of both terms by the square of the signal coverage :math:`\mu_\mathrm{signal}`:

.. math::

   \hat\mu_\mathrm{signal}(k) \equiv \frac{\sigma_c^2}{\hat\beta_c(k)}
      \sum_i \frac{\hat\beta_i^*(k)}{\sigma_i^2}
      \mathcal{F}\!\left[\mathrm{diag}(I - M_i)\right](k)

The full adjusted formula for the variance is then (with :math:`q_i` adjusted in place):

.. math::

   v_c = \mathrm{Diag}(|\mu_\mathrm{signal}|)^{-2}
   \left[
      \sigma_c^2 \mu_\mathrm{noise} + \mathcal{F}^{-1}\!\left[
          \frac{\sigma_c^4}{|\hat\beta_c(k)|^2}
          \sum_i \frac{\hat q_i(k)}{\sigma_i^4}
          \right]
   \right]

In practice, numerical issues and slight deconvolutions can make the :math:`\mu` quantities lie outside ``[0, 1]``, and will have to be clipped into that range (and forced to be slightly positive to avoid additional numerical issues).

We can also use these coverage quantities to report the effective observation number count:

.. math::

    N_{\mathrm{eff}} \equiv N_{\mathrm{total}} \frac{|\mu_{\mathrm{signal}}|^2}{\mu_{\mathrm{noise}}}

.. _lsst.gkcoadd-references:

References
==========

.. bibliography::
   :cited:

.. _lsst.gkcoadd-contributing:

Contributing
============

``lsst.gkcoadd`` is developed at https://github.com/lsst-dm/gkcoadd.
You can find Jira issues for this module under the `gkcoadd <https://jira.lsstcorp.org/issues/?jql=project%20%3D%20DM%20AND%20component%20%3D%20gkcoadd>`_ component.

.. _lsst.gkcoadd-pyapi:

Python API reference
====================

.. automodapi:: lsst.gkcoadd
   :no-main-docstr:
   :no-inheritance-diagram:
