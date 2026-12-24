---
layout: blog
title: Approximating KL using FIM
date: 2022-03-07 12:00:00 -0800
description: Estimate KL using the Fisher information matrix, then estimate the matrix from samples.
math: true
---

<div class="blog-annotation">
  <p>The Fisher information matrix gives <a href="#fisher-note"><mark>a local quadratic approximation to KL divergence</mark></a>. Below, we derive the approximation and check it on a simple Gaussian example using a Fisher matrix estimated from samples.</p>
  <aside class="blog-margin-note" id="fisher-note" aria-labelledby="fisher-note-heading">
    <strong id="fisher-note-heading">Connection to natural gradients</strong>
    <p>The Fisher matrix measures how much a small parameter update changes the distribution. This is the basis of the natural gradient method.</p>
  </aside>
</div>

## Theory

Let $$p_\theta$$ and $$p_{\theta'}$$ belong to the same smooth family with common support, and set $$\Delta = \theta' - \theta$$. The approximation is

$$
D_{\mathrm{KL}}(p_\theta \Vert p_{\theta'})
\approx \tfrac12\,\Delta^{\mathsf T} F(\theta)\Delta.
$$
{: .blog-equation }

Hold $$\theta$$ fixed and expand the KL divergence in $$\theta'$$ around $$\theta'=\theta$$. Writing $$K(\theta') = D_{\mathrm{KL}}(p_\theta \Vert p_{\theta'})$$, the Taylor expansion is

$$
\begin{aligned}
K(\theta + \Delta) \approx {} & K(\theta)
  + \Delta^{\mathsf T}\nabla K(\theta) \\
  & + \tfrac12\,\Delta^{\mathsf T}\nabla^2 K(\theta)\Delta.
\end{aligned}
$$
{: .blog-equation }

The constant term is zero because the two distributions agree. The first derivative is the negative expected score, which is also zero.

$$
\nabla K(\theta)
= -\mathbb E_{x\sim p_\theta}[s_\theta(x)] = 0,
\qquad s_\theta(x)=\nabla_\theta\log p_\theta(x).
$$
{: .blog-equation }

The Hessian is the expected Hessian of the negative log-likelihood. Under the usual regularity conditions for differentiating under the integral, it equals the expected outer product of scores.

$$
\begin{aligned}
\nabla^2 K(\theta)
  &= -\mathbb E_{x\sim p_\theta}[\nabla_\theta^2 \log p_\theta(x)] \\
  &= \mathbb E_{x\sim p_\theta}[s_\theta(x)s_\theta(x)^{\mathsf T}]
   = F(\theta).
\end{aligned}
$$
{: .blog-equation }

This gives the quadratic approximation and a way to estimate the matrix by averaging outer products of scores from samples.

## Exact KL for a Gaussian

We compare a fixed Gaussian with a grid of other Gaussians that share its covariance. Only their means vary.

```python
import numpy as np
import torch
import torch.nn as nn
import torch.distributions as d
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from functorch import make_functional_with_buffers, vmap, grad

p = d.Independent(
    d.Normal(loc=torch.tensor([0., 0.]),
             scale=torch.tensor([1., 2.])),
    reinterpreted_batch_ndims=1
)

diff = 10

xs = np.linspace(-diff, diff, 100)
ys = np.linspace(-diff, diff, 100)

xxs, yys = np.meshgrid(xs, ys)
xs, ys = xxs.flatten(), yys.flatten()

loc = torch.from_numpy(np.hstack([xs.reshape(-1, 1), ys.reshape(-1, 1)])).float()

q = d.Independent(
    d.Normal(loc=loc, scale=torch.tensor([1., 2.]).reshape(1, -1)),
    1
)

kls = d.kl.kl_divergence(p, q)
```

We can compute the KL divergence to every Gaussian on the grid in one call using broadcasting.

```python
fig = plt.figure(figsize=(4,4))
ax = fig.add_subplot(111, projection='3d')
ax.plot_surface(xxs, yys, kls.numpy().reshape(100, 100), cmap='viridis')
plt.show()
```

<figure>
  <img src="{{ "/images/blog/fim-kl/exact-kl.png" | relative_url }}" alt="A bowl-shaped surface of exact Gaussian KL divergence over two mean coordinates." loading="lazy">
  <figcaption>Exact KL divergence over the grid of means.</figcaption>
</figure>

## Estimating the Fisher matrix from samples

Draw 10,000 samples from the fixed Gaussian and compute the score with respect to its mean for each sample. Average the outer products to estimate the Fisher matrix.

```python
class Model(nn.Module):

    def __init__(self):
        super().__init__()
        self.loc = nn.Parameter(torch.tensor([0., 0.]))
        self.scale = torch.tensor([1., 2.])

    def forward(self, data):
        _inner = d.Normal(loc=self.loc, scale=self.scale)
        _inner._validate_args = False
        dist = d.Independent(_inner, 1)
        return dist.log_prob(data)

fmodel, params, buffers = make_functional_with_buffers(Model())

def compute_loss(params, buffers, sample):
    batch = sample
    loss = fmodel(params, buffers, batch).sum()
    return loss

ft_compute_grad = grad(compute_loss)

ft_compute_sample_grad = vmap(ft_compute_grad, in_dims=(None, None, 0))

data = p.sample(sample_shape=(10000, ))
ft_per_sample_grads = ft_compute_sample_grad(params, buffers, data)
grads = ft_per_sample_grads[0]

F_est = (grads.T @ grads) / len(data)
F_est
```

```python
fig = plt.figure(figsize=(4,4))
ax = fig.add_subplot(111, projection='3d')
# ax.plot_surface(xxs, yys, kls.numpy().reshape(100, 100), cmap='coolwarm')
ax.plot_surface(xxs, yys, 0.5 * torch.diag(loc @ F_est @ loc.T).detach().numpy().reshape(100, 100), cmap='viridis')
plt.show()
```

<figure>
  <img src="{{ "/images/blog/fim-kl/estimated-kl.png" | relative_url }}" alt="A bowl-shaped surface estimated with the Fisher quadratic form over the same grid." loading="lazy">
  <figcaption>KL divergence estimated from the sampled Fisher matrix.</figcaption>
</figure>
