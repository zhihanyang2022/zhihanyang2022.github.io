---
layout: blog
title: What does a context ablation measure?
date: 2026-12-23
description: A way to test what surrounding tokens contribute to a learned representation.
---

Take two occurrences of the token *bank*, one in a story about a loan and the other in a description of a river. A token embedding starts from the same vector in both cases. A contextual encoder can use the surrounding text to produce two different vectors. How can we tell whether that flexibility helps a language model?

One experiment is to train two otherwise identical models. Give one encoder full self-attention, and give the other a diagonal attention mask so each position can attend only to itself. Keep the encoder depth, latent dimension, and training budget fixed. Both systems still have the same denoiser and decoder architectures, so the comparison isolates access to context in the encoder.

I would look at held-out likelihood alongside sample quality. A model can assign better likelihood to real text while producing similar samples at a given denoising budget. Looking at both tells us where the extra information helps.
