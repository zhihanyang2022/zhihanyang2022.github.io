---
layout: blog
title: R3GAN2 and the scale of discriminator activations
date: 2026-12-23 17:28:00 -0800
description: What can SOTA GAN practices teach us about training dynamics?
math: true
---

<div class="blog-annotation">
  <p>GAN training can look stable while sample quality stops improving. In R3GAN2, Nick Yiwen Huang and colleagues trace this to the discriminator. Once it has learned features that separate real from generated images, it can <a href="#activation-note"><mark>amplify those same features to widen the gap in its scores</mark></a>. Its scores can get more confident even when the features it relies on stay the same. <a href="https://arxiv.org/html/2612.25388v1#S2">R3GAN2 paper, Section 2</a></p>
  <aside class="blog-margin-note" id="activation-note" aria-labelledby="activation-note-heading">
    <strong id="activation-note-heading">A training check</strong>
    <p>Track layerwise activation norms on a fixed set of inputs at several checkpoints. Compare those curves with FID to see whether features keep growing after sample quality stalls.</p>
  </aside>
</div>

## Why normalize the weights?

Consider one linear unit, $$y = \mathbf{w}^{\mathsf{T}}\mathbf{x}$$. If the input channels are uncorrelated and each has variance $$\sigma^2$$, a unit-norm weight row gives

$$
\operatorname{Var}(y) = \sigma^2 \lVert\mathbf{w}\rVert_2^2 = \sigma^2
$$
{: .blog-equation }

Correlation changes the calculation. With input covariance $$\boldsymbol{\Sigma}$$, the variance becomes

$$
\operatorname{Var}(y) = \mathbf{w}^{\mathsf{T}} \boldsymbol{\Sigma}\,\mathbf{w}.
$$
{: .blog-equation }

So a unit weight row preserves variance under the first assumption. With correlated inputs it can still amplify a direction in which the input already has high variance. [Weight normalization in R3GAN2](https://arxiv.org/html/2612.25388v1#S3)

## What improved in practice

The authors design layers that keep feature magnitudes roughly steady. They normalize weight rows and rescale the nonlinearities and residual branches. The shortcut in each residual block still passes its input through unchanged. In their ablation, applying the design to the discriminator alone reduced FID from 19.20 to 8.68. Applying it to the generator alone gave 20.18. [Architecture and ablations, Sections 3–4](https://arxiv.org/html/2612.25388v1#S3)

The final 131M-parameter model reached 1.52 FID on class-conditional ImageNet at 256 × 256 with a single generator pass followed by an autoencoder decode. [Results and browser demo](https://visual.cs.brown.edu/r3gan2/)
