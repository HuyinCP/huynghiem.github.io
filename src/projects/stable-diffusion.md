---
title: Stable Diffusion: Clearly Explained
description: A complete lecture-style walkthrough of Stable Diffusion and Latent Diffusion Models, from generative modeling, Diffusion, CLIP, and VAE ELBO math to U-Net cross-attention and PyTorch implementation.
lead: A step-by-step lecture walkthrough of how Stable Diffusion works, covering generative modeling, forward and reverse diffusion, Variational Autoencoders, CLIP text conditioning, cross-attention in U-Net, and PyTorch implementation.
date: 2026
difficulty: 5
summary: Exploring how Stable Diffusion generates images in latent space through forward noise addition, iterative denoising, and text conditioning.
thumbnail: assets/images/stable_diffusion/avt.png
thumbnail_alt: Stable Diffusion architecture overview
order: 30
---

<p>In this project, we walk through the complete architecture, mathematics, and PyTorch implementation of <strong>Stable Diffusion</strong> (originally introduced as the <em>Latent Diffusion Model</em> by Rombach et al., CVPR 2022). Following a structured lecture progression, we start from the intuition behind generative and diffusion models, derive Variational Autoencoders and the Evidence Lower Bound (ELBO), unpack every component of Stable Diffusion, and finish with practical code using Hugging Face <code>diffusers</code> and PyTorch.</p>

<nav class="article-toc" aria-label="Article table of contents">
  <p><strong>Contents</strong></p>
  <ol>
    <li><a href="#objective">Objective and History of Generative AI in Vision</a></li>
    <li><a href="#introduction">Introduction to Stable Diffusion</a>
      <ol>
        <li><a href="#generative-models">What is a Generative Model?</a></li>
        <li><a href="#diffusion-models">What is a Diffusion Model?</a></li>
        <li><a href="#forward-reverse">Forward Process and Reverse Process</a></li>
      </ol>
    </li>
    <li><a href="#motivation">Stable Diffusion: Motivation</a>
      <ol>
        <li><a href="#latent-space-motivation">From Pixel Space to Latent Space</a></li>
        <li><a href="#text-encoder-clip">Text Encoder and CLIP</a></li>
        <li><a href="#autoencoder-to-vae">From Autoencoders to Variational Autoencoders (VAE)</a></li>
        <li><a href="#vae-elbo-math">Mathematical Foundations: KL Divergence and ELBO</a></li>
        <li><a href="#reparameterization">The Reparameterization Trick and VAE Architecture</a></li>
      </ol>
    </li>
    <li><a href="#clearly-explained">Stable Diffusion: Clearly Explained</a>
      <ol>
        <li><a href="#sd-components">High-Level Model Components</a></li>
        <li><a href="#noise-predictor-training">Training the Noise Predictor and Latent Speed Boost</a></li>
        <li><a href="#ldm-cross-attention">Full LDM Architecture and Cross-Attention</a></li>
        <li><a href="#clip-text-conditioning">CLIP Training and Text Conditioning in U-Net</a></li>
        <li><a href="#ldm-loss">The Latent Diffusion Loss Function</a></li>
        <li><a href="#inference-components">Inference Pipeline and Component Code</a></li>
        <li><a href="#extensions">Text-to-Image, Image-to-Image, and In-Painting</a></li>
      </ol>
    </li>
    <li><a href="#demo-implementation">Stable Diffusion Demo with API and PyTorch Modules</a></li>
    <li><a href="#summary">Summary and References</a></li>
  </ol>
</nav>

<h2 id="objective">1. Objective and History of Generative AI in Vision</h2>

<p>Generative AI in computer vision has evolved rapidly over the past decade. Early milestones such as GANs (2014), DCGAN, Pix2Pix, BigGAN, StyleGAN2, and VQ-VAE-2 demonstrated that neural networks could synthesize realistic images. Starting around 2021 to 2024, diffusion-based and transformer-based models unlocked high-resolution, text-guided generation across both images (DALL-E 2, DALL-E 3, Imagen, Midjourney, Stable Diffusion) and video (Video LDM, Stable Video Diffusion, Sora).</p>

<figure class="article-figure">
  <img src="../assets/images/stable_diffusion/1.png" alt="Timeline of Generative AI in the vision domain from GANs in 2014 to Stable Diffusion, DALL-E 3, and Sora in 2024">
  <figcaption>Figure 1. Evolution of generative models in computer vision across image and video synthesis.</figcaption>
</figure>

<p>By the end of these notes, we will cover six core topics:</p>

<ul>
  <li>The fundamental principles of diffusion models (forward noise addition and reverse denoising).</li>
  <li>Modeling the noise / score prediction of images with a U-Net backbone.</li>
  <li>Understanding text prompts through contextualized CLIP embeddings.</li>
  <li>Injecting text conditioning into image generation through cross-attention.</li>
  <li>Improving computational efficiency by moving diffusion into a compressed VAE latent space.</li>
  <li>Running and implementing Latent Diffusion components in PyTorch and <code>diffusers</code>.</li>
</ul>

<h2 id="introduction">2. Introduction to Stable Diffusion</h2>

<h3 id="generative-models">2.1 What is a Generative Model?</h3>

<p>A <strong>discriminative model</strong> learns decision boundaries between classes (for example, predicting whether an image contains a cat or a dog). By contrast, a <strong>generative model</strong> learns the underlying probability distribution of a dataset so that we can sample from that distribution to synthesize brand-new instances of data.</p>

<figure class="article-figure">
  <img src="../assets/images/stable_diffusion/2.png" alt="Comparison between a Discriminative Model separating cats and dogs and a Generative Model learning the distribution of cats to sample new cat images">
  <figcaption>Figure 2. Discriminative models separate classes, while generative models learn the data distribution to sample new examples.</figcaption>
</figure>

<p>Crucially, generating realistic samples requires capturing the <strong>joint distribution</strong> of variables rather than independent marginals. For instance, if you want to generate realistic synthetic profiles described by $(\text{Age}, \text{Height})$, sampling age from $\mathcal{N}(40, 30^2)$ and height independently from $\mathcal{N}(120, 100^2)$ can produce impossible combinations (such as a 2-year-old who is 180 cm tall). A generative model must learn how features co-vary together.</p>

<h3 id="diffusion-models">2.2 What is a Diffusion Model?</h3>

<p><strong>Diffusion models</strong> (Ho et al., DDPM 2020) are latent variable generative models composed of two symmetric Markov chains over timesteps $t = 1, \dots, T$:</p>

<figure class="article-figure">
  <img src="../assets/images/stable_diffusion/3.png" alt="Diffusion model showing the fixed forward process corrupting an original image into pure noise and the learned reverse neural network reconstructing the image">
  <figcaption>Figure 3. Diffusion models pair a fixed forward noising process with a learned neural network reverse process.</figcaption>
</figure>

<ul>
  <li><strong>Forward process (fixed):</strong> Gradually adds small amounts of Gaussian noise to an original image $x_0$ according to a variance schedule $\beta_1, \dots, \beta_T$ until $x_T$ becomes pure isotropic Gaussian noise:</li>
</ul>

<div class="equation-block" role="math" aria-label="Forward diffusion Markov chain equations">
  \[
    q(x_{1:T} \mid x_0) = \prod_{t=1}^{T} q(x_t \mid x_{t-1}), \qquad q(x_t \mid x_{t-1}) = \mathcal{N}\!\left(x_t;\, \sqrt{1 - \beta_t}\, x_{t-1},\, \beta_t \mathbf{I}\right)
  \]
</div>

<p>A convenient property of this Gaussian Markov chain is that we can jump directly to any arbitrary timestep $t$ in closed form. Defining $\alpha_t = 1 - \beta_t$ and $\bar{\alpha}_t = \prod_{s=1}^{t} \alpha_s$, we obtain:</p>

<div class="equation-block" role="math" aria-label="Closed form forward sampling equation at timestep t">
  \[
    q(x_t \mid x_0) = \mathcal{N}\!\left(x_t;\, \sqrt{\bar{\alpha}_t}\, x_0,\, (1 - \bar{\alpha}_t)\mathbf{I}\right)
  \]
</div>

<ul>
  <li><strong>Reverse process (learned neural network):</strong> Starts from pure Gaussian noise $p(x_T) = \mathcal{N}(x_T; \mathbf{0}, \mathbf{I})$ and iteratively denoises step by step using learned Gaussian transitions $p_\theta(x_{t-1} \mid x_t)$:</li>
</ul>

<div class="equation-block" role="math" aria-label="Reverse diffusion generative process equations">
  \[
    p_\theta(x_{0:T}) = p(x_T) \prod_{t=1}^{T} p_\theta(x_{t-1} \mid x_t), \qquad p_\theta(x_{t-1} \mid x_t) = \mathcal{N}\!\left(x_{t-1};\, \mu_\theta(x_t, t),\, \Sigma_\theta(x_t, t)\right)
  \]
</div>

<h3 id="forward-reverse">2.3 Forward Process and Reverse Process</h3>

<p>An intuitive physical analogy for the <strong>forward diffusion process</strong> is dropping a bit of blue ink into a glass of water. Over time, the ink particles diffuse randomly until the water turns uniform and you can no longer tell where the droplet originally landed. Similarly, forward diffusion prepares training samples by adding controlled amounts of random Gaussian noise to clean images.</p>

<figure class="article-figure">
  <img src="../assets/images/stable_diffusion/4.png" alt="Forward diffusion process adding noise over many steps compared to a drop of blue ink diffusing in water">
  <figcaption>Figure 4. Forward diffusion progressively corrupts clean images with noise, analogous to ink diffusing in water.</figcaption>
</figure>

<p>In the <strong>reverse diffusion process</strong>, a U-Net Noise Predictor takes a noisy tensor and learns to predict the noise that was added, subtracting it step by step to recover a sharper image. By also feeding text embeddings into this denoising loop (a process called <strong>conditioning</strong>), we steer the reverse trajectory toward a specific prompt.</p>

<figure class="article-figure">
  <img src="../assets/images/stable_diffusion/5.png" alt="Reverse diffusion process using a U-Net Noise Predictor and text embeddings to iteratively denoise a random latent tensor into a clear image">
  <figcaption>Figure 5. Reverse diffusion iteratively removes predicted noise, guided by text conditioning.</figcaption>
</figure>

<p>Introduced in 2022 by the CompVis Group at LMU Munich and Stability AI, <strong>Stable Diffusion</strong> turns this text-to-image diffusion framework into a fast, practical model capable of high-resolution image synthesis on consumer GPUs.</p>

<h2 id="motivation">3. Stable Diffusion: Motivation</h2>

<h3 id="latent-space-motivation">3.1 From Pixel Space to Latent Space</h3>

<p>Standard diffusion models operate directly in <strong>pixel space</strong>, meaning the latent variable $x_t$ has the exact same dimensionality as the full RGB image. Running a heavy U-Net for $T$ denoising steps on high-resolution pixel tensors (such as $512 \times 512 \times 3$) is prohibitively slow and memory-intensive during both training and sampling.</p>

<p>The key breakthrough of <strong>Latent Diffusion Models (LDM) / Stable Diffusion</strong> is perceptual compression: instead of learning the distribution $p(x)$ directly in pixel space, we use a pretrained <strong>Variational Autoencoder (VAE)</strong> with an Encoder $E$ and Decoder $D$ to compress each $512 \times 512 \times 3$ image into a much smaller $64 \times 64 \times 4$ latent representation $z_0 = E(x_0)$. All forward and reverse diffusion steps take place inside this compact latent space, and the Decoder reconstructs the final image $x'_0 = D(z_0)$ only once at the very end.</p>

<figure class="article-figure">
  <img src="../assets/images/stable_diffusion/avt.png" alt="Latent Diffusion Model overview separating Pixel Space (Image Encoder and Decoder), Latent Space (Forward and Reverse Diffusion), and Conditioning (Text Encoder)">
  <figcaption>Figure 6. Stable Diffusion shifts the expensive diffusion process from Pixel Space into a compressed Latent Space with external conditioning.</figcaption>
</figure>

<h3 id="text-encoder-clip">3.2 Text Encoder and CLIP</h3>

<p>Neural networks cannot understand raw text prompts directly. Just as you need a translator to communicate with an artist who speaks a different language, Stable Diffusion uses a pretrained <strong>Text Encoder</strong> to convert a text prompt into dense numerical vectors that capture semantic meaning and word relationships.</p>

<p>Specifically, Stable Diffusion v1 uses <strong>CLIP (Contrastive Language-Image Pre-training)</strong> by OpenAI (while v2 uses OpenCLIP). CLIP aligns images and captions in a shared embedding space, enabling the text encoder to transform an input prompt into a fixed-size sequence of $77$ token embeddings, each with $768$ dimensions.</p>

<figure class="article-figure">
  <img src="../assets/images/stable_diffusion/6.png" alt="CLIP matching image and text pairs via contrastive similarity matrix and producing 77 by 768 token embeddings from an input text prompt">
  <figcaption>Figure 7. CLIP aligns visual and textual concepts so the frozen text encoder outputs semantically rich $77 \times 768$ embeddings.</figcaption>
</figure>

<h3 id="autoencoder-to-vae">3.3 From Autoencoders to Variational Autoencoders (VAE)</h3>

<p>Why does Stable Diffusion rely on a <strong>Variational Autoencoder (VAE)</strong> rather than a plain Autoencoder to build its latent space?</p>

<p>A standard Autoencoder compresses an input image $x$ into a deterministic code $z$ and reconstructs $x'$, much like a file compression tool (ZIP and UNZIP). However, the learned code $z$ has no guaranteed global structure: the encoder can assign arbitrary vectors to inputs without organizing similar images smoothly in space. If we sample a random vector from that space and pass it to the decoder, the output is usually meaningless gibberish.</p>

<p>A <strong>Variational Autoencoder (VAE)</strong> solves this by learning a continuous <strong>latent probability distribution</strong> (parameterized by mean $\mu$ and variance $\sigma^2$) instead of isolated deterministic points. Just as we can sample random numbers from a known distribution in Python, we can smoothly sample latent vectors $z$ from the VAE latent space and decode them into coherent images.</p>

<figure class="article-figure">
  <img src="../assets/images/stable_diffusion/7.png" alt="Variational Autoencoder encoding inputs into a structured continuous latent space that can be sampled and decoded into reconstructed images">
  <figcaption>Figure 8. Unlike standard autoencoders, a VAE learns a structured probabilistic latent space that supports smooth sampling.</figcaption>
</figure>

<p>Why is it called a <em>latent</em> (hidden) space? Think of Plato’s allegory of the cave: the raw pixels we observe ($X$) are like shadows cast on the cave wall, while the latent variable ($Z$) represents the underlying hidden factors (shape, color, lighting, pose) that generate those observations.</p>

<h3 id="vae-elbo-math">3.4 Mathematical Foundations: KL Divergence and ELBO</h3>

<p>To derive how a VAE is trained, we need four foundational probability tools:</p>

<ul>
  <li><strong>Expectation:</strong> $\mathbb{E}_{x}[f(x)] = \int f(x)p(x)\,dx$</li>
  <li><strong>Chain rule of probability:</strong> $p(x, z) = p(x \mid z)\,p(z)$</li>
  <li><strong>Bayes’ Theorem:</strong> $p(z \mid x) = \dfrac{p(x \mid z)\,p(z)}{p(x)}$</li>
  <li><strong>Kullback-Leibler (KL) Divergence:</strong> Measures how far one probability distribution $P$ diverges from another distribution $Q$. It is asymmetric, always non-negative ($D_{KL}(P \| Q) \ge 0$), and equals $0$ if and only if $P = Q$:</li>
</ul>

<div class="equation-block" role="math" aria-label="Kullback-Leibler Divergence formula">
  \[
    D_{KL}(P \| Q) = \int p(x) \log\!\left(\frac{p(x)}{q(x)}\right) dx
  \]
</div>

<figure class="article-figure">
  <img src="../assets/images/stable_diffusion/8.png" alt="Visual comparison of two Gaussian distributions p and q showing KL divergence value 0.7097">
  <figcaption>Figure 9. KL Divergence quantifies the distance between two probability distributions $p(x)$ and $q(x)$.</figcaption>
</figure>

<p>Now consider the likelihood of our observed data $p_\theta(x)$. Marginalizing over all possible latent states $z$ gives:</p>

<div class="equation-block" role="math" aria-label="Marginal likelihood integral over latent variables">
  \[
    p_\theta(x) = \int p_\theta(x, z)\,dz
  \]
</div>

<p>This integral is <strong>intractable</strong> because integrating over every configuration of high-dimensional latent space $Z$ is computationally impossible. Using the chain rule gives $p_\theta(x) = p_\theta(x, z) / p_\theta(z \mid x)$, which creates a chicken-and-egg problem: computing $p_\theta(x)$ requires the true posterior $p_\theta(z \mid x)$, yet computing $p_\theta(z \mid x)$ via Bayes’ theorem requires $p_\theta(x)$.</p>

<p>The variational inference solution is to introduce a tractable <strong>approximate posterior</strong> $q_\phi(z \mid x)$ (implemented by our Encoder network with parameters $\phi$) to approximate the intractable true posterior $p_\theta(z \mid x) \approx q_\phi(z \mid x)$. Starting from $\log p_\theta(x)$ and multiplying by $\int q_\phi(z \mid x)\,dz = 1$, we derive the <strong>Evidence Lower Bound (ELBO)</strong> step by step:</p>

<div class="equation-block" role="math" aria-label="Step-by-step derivation of the Variational Autoencoder ELBO">
  \[
    \begin{aligned}
      \log p_\theta(x)
      &= \log p_\theta(x) \int q_\phi(z \mid x)\,dz \\
      &= \int \log p_\theta(x)\, q_\phi(z \mid x)\,dz \\
      &= \mathbb{E}_{q_\phi(z \mid x)}[\log p_\theta(x)] \\
      &= \mathbb{E}_{q_\phi(z \mid x)}\!\left[\log \frac{p_\theta(x, z)}{p_\theta(z \mid x)}\right] \\
      &= \mathbb{E}_{q_\phi(z \mid x)}\!\left[\log \frac{p_\theta(x, z)\,q_\phi(z \mid x)}{p_\theta(z \mid x)\,q_\phi(z \mid x)}\right] \\
      &= \underbrace{\mathbb{E}_{q_\phi(z \mid x)}\!\left[\log \frac{p_\theta(x, z)}{q_\phi(z \mid x)}\right]}_{\text{ELBO}} + \underbrace{D_{KL}\!\left(q_\phi(z \mid x) \,\|\, p_\theta(z \mid x)\right)}_{\ge\, 0}
    \end{aligned}
  \]
</div>

<p>Because KL divergence is always non-negative, the first term is a guaranteed lower bound on $\log p_\theta(x)$ (just as Total Compensation = Base Salary + Bonus $\ge$ Base Salary when Bonus $\ge 0$). Expanding $p_\theta(x, z) = p_\theta(x \mid z)\,p_\theta(z)$ splits the ELBO into two interpretable terms:</p>

<div class="equation-block" role="math" aria-label="ELBO split into reconstruction likelihood minus KL regularization">
  \[
    \mathcal{L}(\theta, \phi; x)
    = \mathbb{E}_{q_\phi(z \mid x)}\!\left[\log \frac{p_\theta(x \mid z)\,p_\theta(z)}{q_\phi(z \mid x)}\right]
    = \underbrace{\mathbb{E}_{q_\phi(z \mid x)}[\log p_\theta(x \mid z)]}_{\text{Reconstruction likelihood}} - \underbrace{D_{KL}\!\left(q_\phi(z \mid x) \,\|\, p_\theta(z)\right)}_{\text{Regularization toward prior}}
  \]
</div>

<p>Maximizing the ELBO therefore achieves two goals simultaneously:</p>

<ol>
  <li><strong>Maximizing the first term:</strong> Encourages the decoder $p_\theta(x \mid z)$ to accurately reconstruct the original image $x$ from its latent code $z$.</li>
  <li><strong>Minimizing the second term:</strong> Keeps the learned encoder distribution $q_\phi(z \mid x)$ close to the prior belief $p_\theta(z) = \mathcal{N}(0, \mathbf{I})$, ensuring the latent space remains smooth and well-structured.</li>
</ol>

<h3 id="reparameterization">3.5 The Reparameterization Trick and VAE Architecture</h3>

<p>To optimize $\mathcal{L}(\theta, \phi; x)$ with stochastic gradient descent, we need gradients with respect to both $\theta$ and $\phi$. However, sampling $z \sim q_\phi(z \mid x)$ introduces a stochastic node right in the middle of the computation graph. Naive score-function estimators suffer from extremely high variance, and standard backpropagation cannot flow directly through a random sampling operation.</p>

<p>The <strong>Reparameterization Trick</strong> moves the source of randomness outside the trainable path by expressing $z$ as a deterministic function of $\mu$, $\sigma$, and an independent standard normal variable $\epsilon \sim \mathcal{N}(0, \mathbf{I})$:</p>

<div class="equation-block" role="math" aria-label="Reparameterization trick equation">
  \[
    z = \mu + \sigma \odot \epsilon, \qquad \epsilon \sim \mathcal{N}(0, \mathbf{I})
  \]
</div>

<figure class="article-figure">
  <img src="../assets/images/stable_diffusion/9.png" alt="Comparison between original stochastic sampling graph blocking backpropagation and the reparameterized graph allowing gradients to flow through mu and sigma">
  <figcaption>Figure 10. Moving randomness into an external node $\epsilon$ allows gradients to backpropagate cleanly through $\mu$ and $\sigma$.</figcaption>
</figure>

<p>In practice, the VAE encoder outputs $\mu$ and $\log(\sigma^2)$ instead of $\sigma^2$ directly. Predicting $\log(\sigma^2)$ allows the network output to take any real value (positive or negative) without forcing non-negativity constraints, and we recover $\sigma = \exp(\tfrac{1}{2}\log(\sigma^2))$.</p>

<figure class="article-figure">
  <img src="../assets/images/stable_diffusion/10.png" alt="Full VAE architecture showing Encoder producing mu and log variance, sampling epsilon from standard normal, computing z, and passing z to Decoder">
  <figcaption>Figure 11. Complete VAE network architecture with $\mu$, $\log(\sigma^2)$, and external noise sampling $\epsilon \sim \mathcal{N}(0, I)$.</figcaption>
</figure>

<h2 id="clearly-explained">4. Stable Diffusion: Clearly Explained</h2>

<h3 id="sd-components">4.1 High-Level Model Components</h3>

<p>At inference time, Stable Diffusion is built from three tightly coordinated modules:</p>

<figure class="article-figure">
  <img src="../assets/images/stable_diffusion/11.png" alt="Three core components of Stable Diffusion: CLIPText Text Encoder outputting 77x768 embeddings, UNet plus Scheduler generating a 4x64x64 latent tensor, and Autoencoder Decoder producing a 3x512x512 RGB image">
  <figcaption>Figure 12. The three main components of Stable Diffusion and the tensor dimensions flowing between them.</figcaption>
</figure>

<ol>
  <li><strong>Text Encoder (<code>CLIPText</code>):</strong> Encodes the user’s prompt into $77$ token embedding vectors of $768$ dimensions each.</li>
  <li><strong>Image Information Creator (<code>U-Net + Scheduler</code>):</strong> Operates entirely in latent space. Starting from pure Gaussian noise of shape $(4, 64, 64)$, it iteratively denoises the latent tensor over $N$ scheduler steps (commonly $50$ steps) conditioned on the text embeddings.</li>
  <li><strong>Image Decoder (<code>Autoencoder Decoder</code>):</strong> Runs once after the final denoising step to paint the processed $(4, 64, 64)$ latent tensor back into a full-resolution $(3, 512, 512)$ RGB image.</li>
</ol>

<p>If we decode the intermediate latent tensors at steps $1, 2, 4, 5, 10, 30,$ and $50$, we can visually watch a coherent scene gradually emerge out of pure static noise:</p>

<figure class="article-figure">
  <img src="../assets/images/stable_diffusion/12.png" alt="Visual progression of decoded latent tensors across U-Net denoising steps 1, 2, 4, 5, 10, 30, and 50 from pure noise to a beach scene">
  <figcaption>Figure 13. Decoding intermediate latent tensors across 50 U-Net denoising steps reveals the image progressively forming from noise.</figcaption>
</figure>

<h3 id="noise-predictor-training">4.2 Training the Noise Predictor and Latent Speed Boost</h3>

<p>How does the U-Net learn to remove noise? During training, we create supervised noise-prediction pairs from clean training images:</p>

<ol>
  <li>Pick a clean training sample and a random noise level (timestep $t$).</li>
  <li>Sample random Gaussian noise $\epsilon$ and add it to the image according to timestep $t$.</li>
  <li>Feed the noisy sample and timestep $t$ into the U-Net Noise Predictor to predict the added noise $\hat{\epsilon}$.</li>
  <li>Compare the predicted noise against the actual ground-truth noise $\epsilon$ and update the U-Net weights via backpropagation.</li>
</ol>

<figure class="article-figure">
  <img src="../assets/images/stable_diffusion/13.png" alt="Four-step diffusion training cycle: pick training sample, predict noise with U-Net, compare predicted noise to actual noise label, and backpropagate">
  <figcaption>Figure 14. Training loop for the U-Net Noise Predictor.</figcaption>
</figure>

<p>Because Stable Diffusion compresses each input image into a latent tensor using the pretrained VAE Encoder before adding noise, both the forward noising process and the multi-step reverse U-Net denoising process run on compact $(4, 64, 64)$ tensors instead of $(3, 512, 512)$ pixel arrays, yielding a massive speed and memory boost.</p>

<figure class="article-figure">
  <img src="../assets/images/stable_diffusion/14.png" alt="Latent diffusion forward and reverse pipeline: Image Encoder compresses image to latent, noise is added in latent space, U-Net denoises from step 1 to 50, and Image Decoder reconstructs output">
  <figcaption>Figure 15. Speed boost: both forward noising and multi-step reverse denoising happen inside compressed latent space.</figcaption>
</figure>

<h3 id="ldm-cross-attention">4.3 Full LDM Architecture and Cross-Attention</h3>

<p>Putting perceptual compression ($\mathcal{E}$ and $\mathcal{D}$), latent diffusion ($z_0 \leftrightarrow z_T$), the denoising U-Net ($\epsilon_\theta$), and semantic conditioning ($\tau_\theta$) together gives the full Latent Diffusion Model diagram from Rombach et al.:</p>

<figure class="article-figure">
  <img src="../assets/images/stable_diffusion/15.png" alt="Annotated Latent Diffusion Model architecture showing Pixel Space encoder E and decoder D, Latent Space forward and reverse diffusion, Denoising U-Net with cross-attention, and semantic conditioning encoder tau theta">
  <figcaption>Figure 16. Annotated Latent Diffusion Model (LDM) architecture combining perceptual compression, U-Net denoising, and cross-attention conditioning.</figcaption>
</figure>

<p>To let external conditioning $y$ (text prompts, semantic maps, or reference images) steer the spatial features inside the U-Net, LDM uses <strong>Cross-Attention</strong> layers inside the U-Net blocks. Here, the <strong>Query</strong> comes from the intermediate U-Net visual feature map $\varphi_i(z_t)$, while the <strong>Key</strong> and <strong>Value</strong> come from the conditioning encoder $\tau_\theta(y)$:</p>

<div class="equation-block" role="math" aria-label="Cross-attention equations in Latent Diffusion U-Net">
  \[
    \text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^{T}}{\sqrt{d}}\right)V
  \]
</div>

<div class="equation-block" role="math" aria-label="Query from U-Net features and Key Value from text conditioning">
  \[
    Q = W_Q^{(i)} \cdot \varphi_i(z_t), \qquad K = W_K^{(i)} \cdot \tau_\theta(y), \qquad V = W_V^{(i)} \cdot \tau_\theta(y)
  \]
</div>

<p>where $\varphi_i(z_t) \in \mathbb{R}^{N \times d_\epsilon^i}$ is the flattened intermediate latent representation in the U-Net, $\tau_\theta(y) \in \mathbb{R}^{M \times d_\tau}$ is the conditioning embedding sequence, and $W_Q^{(i)}, W_K^{(i)}, W_V^{(i)}$ are learnable projection matrices.</p>

<h3 id="clip-text-conditioning">4.4 CLIP Training and Text Conditioning in U-Net</h3>

<p>Early Stable Diffusion releases plug directly into OpenAI’s pretrained <code>CLIPText</code> model. CLIP is trained contrastively on hundreds of millions of image-caption pairs: given a batch of images and captions, an Image Encoder and Text Encoder produce embeddings, compare pairwise similarities, and update both encoders so matching image-caption pairs score close to $1$ while mismatched pairs score close to $0$.</p>

<figure class="article-figure">
  <img src="../assets/images/stable_diffusion/16.png" alt="CLIP contrastive training diagram embedding an image and caption, comparing embeddings, and updating both encoders for matching vs non-matching pairs">
  <figcaption>Figure 17. Contrastive training aligns image and text embeddings inside CLIP.</figcaption>
</figure>

<p>Inside an <em>unconditional</em> U-Net Noise Predictor, ResNet blocks only receive the noisy latent tensor and the noise-level (timestep) embedding. To build a <em>text-conditioned</em> U-Net, Stable Diffusion interleaves <strong>Attention (Cross-Attention) layers</strong> between the ResNet blocks, feeding the CLIP text embeddings directly into every attention layer so visual features continuously attend to prompt words.</p>

<figure class="article-figure">
  <img src="../assets/images/stable_diffusion/17.png" alt="Text-conditioned U-Net Noise Predictor interleaving ResNet blocks and Attention layers that receive both noise timestep and text embeddings">
  <figcaption>Figure 18. Text-conditioned U-Net: ResNet blocks process latent features and timestep embeddings, while Attention layers inject CLIP text embeddings.</figcaption>
</figure>

<h3 id="ldm-loss">4.5 The Latent Diffusion Loss Function</h3>

<p>Comparing the standard pixel-space diffusion loss ($L_{DM}$) with the unconditional and conditional Latent Diffusion losses ($L_{LDM}$) highlights how cleanly the objective transfers to latent space:</p>

<div class="equation-block" role="math" aria-label="Comparison of DM, unconditional LDM, and conditional LDM loss functions">
  \[
    \begin{aligned}
      L_{DM} &= \mathbb{E}_{x,\, \epsilon \sim \mathcal{N}(0, 1),\, t}\!\left[\left\|\epsilon - \epsilon_\theta(x_t, t)\right\|_2^2\right] \\[8pt]
      L_{LDM}^{\text{uncond}} &= \mathbb{E}_{\mathcal{E}(x),\, \epsilon \sim \mathcal{N}(0, 1),\, t}\!\left[\left\|\epsilon - \epsilon_\theta(z_t, t)\right\|_2^2\right] \\[8pt]
      L_{LDM} &= \mathbb{E}_{\mathcal{E}(x),\, y,\, \epsilon \sim \mathcal{N}(0, 1),\, t}\!\left[\left\|\epsilon - \epsilon_\theta\!\left(z_t,\, t,\, \tau_\theta(y)\right)\right\|_2^2\right]
    \end{aligned}
  \]
</div>

<p>During training, both the denoising U-Net $\epsilon_\theta$ and (optionally) the domain-specific conditioning encoder $\tau_\theta(y)$ are optimized jointly by minimizing the mean squared error between the true Gaussian noise $\epsilon$ and the predicted noise $\epsilon_\theta(z_t, t, \tau_\theta(y))$.</p>

<h3 id="inference-components">4.6 Inference Pipeline and Component Code</h3>

<p>Putting all three components together during inference follows a clean loop: sample a random $64 \times 64$ Gaussian latent seed, encode the prompt with the frozen CLIP Text Encoder into $77 \times 768$ embeddings, run the text-conditioned U-Net and Scheduler for $N$ denoising steps, and decode the final latent tensor into a $512 \times 512$ image with the VAE Decoder.</p>

<figure class="article-figure article-figure-small">
  <img src="../assets/images/stable_diffusion/18.png" alt="Vertical flowchart of Stable Diffusion inference from Gaussian latent seed and user prompt through Frozen CLIP Text Encoder, iterative Text conditioned latent UNet plus Scheduler loop, and VAE Decoder to 512x512 output image">
  <figcaption>Figure 19. End-to-end Stable Diffusion inference pipeline.</figcaption>
</figure>

<p>Using Hugging Face <code>diffusers</code> and <code>transformers</code>, we can inspect and run each of the three pretrained components individually.</p>

<h4>1. VAE Encoder (Image Space to Latent Space)</h4>

<p>The VAE encoder compresses a $512 \times 512 \times 3$ image into a $(1, 4, 64, 64)$ latent tensor (scaled to $[-1, 1]$ on input and multiplied by the empirical scaling factor <code>0.18215</code> to normalize latent variance):</p>

```python
import torch
from torchvision import transforms as tfms
from diffusers import AutoencoderKL

torch_device = "cuda" if torch.cuda.is_available() else "cpu"

# Load the pretrained autoencoder used to map between pixel and latent space
vae = AutoencoderKL.from_pretrained("CompVis/stable-diffusion-v1-4", subfolder="vae")
vae = vae.to(torch_device)


def pil_to_latent(input_im):
    # Single image -> single latent in a batch of shape (1, 4, 64, 64)
    with torch.no_grad():
        image_tensor = tfms.ToTensor()(input_im).unsqueeze(0).to(torch_device) * 2 - 1
        latent = vae.encode(image_tensor)
    return 0.18215 * latent.latent_dist.sample()
```

<h4>2. Conditional U-Net (Noise Prediction)</h4>

<p>The conditional U-Net accepts noisy latents, the current diffusion timestep <code>t</code>, and the prompt embeddings via <code>encoder_hidden_states</code>:</p>

```python
from diffusers import UNet2DConditionModel

# Load the U-Net model for predicting noise in latent space
unet = UNet2DConditionModel.from_pretrained(
    "CompVis/stable-diffusion-v1-4", subfolder="unet"
)
unet = unet.to(torch_device)

noise_pred = unet(latents, t, encoder_hidden_states=text_embeddings)["sample"]
```

<h4>3. CLIP Text Encoder (Prompt to Token Embeddings)</h4>

<p>The CLIP tokenizer pads or truncates every prompt to <code>max_length = 77</code> tokens, and <code>CLIPTextModel</code> maps those token IDs to a $(1, 77, 768)$ embedding tensor:</p>

```python
from transformers import CLIPTextModel, CLIPTokenizer

tokenizer = CLIPTokenizer.from_pretrained("openai/clip-vit-large-patch14")
text_encoder = CLIPTextModel.from_pretrained("openai/clip-vit-large-patch14")
text_encoder = text_encoder.to(torch_device)

prompt = "An astronaut riding a horse"
text_input = tokenizer(
    prompt,
    padding="max_length",
    max_length=tokenizer.model_max_length,
    truncation=True,
    return_tensors="pt",
)
input_ids = text_input.input_ids.to(torch_device)

with torch.no_grad():
    output_embeddings = text_encoder(input_ids)[0]

print("Shape:", output_embeddings.shape)  # torch.Size([1, 77, 768])
```

<h3 id="extensions">4.7 Text-to-Image, Image-to-Image, and In-Painting</h3>

<p>A remarkable strength of this latent diffusion architecture is that the exact same pretrained components support multiple generative tasks simply by changing how the initial latent tensor $Z$ is constructed:</p>

<ul>
  <li><strong>Text-to-Image:</strong> Start from pure random noise $Z$ and denoise for all $T$ steps guided by the CLIP prompt embeddings.</li>
</ul>

<figure class="article-figure">
  <img src="../assets/images/stable_diffusion/19.png" alt="Text-to-Image architecture starting from random noise and text prompt through Scheduler and U-Net for T steps to Decoder">
  <figcaption>Figure 20. Text-to-Image generation starting from random latent noise.</figcaption>
</figure>

<ul>
  <li><strong>Image-to-Image:</strong> Encode an existing input image into latent $Z$, add a controlled amount of noise (strength), and run the reverse U-Net denoising guided by a new prompt so the output preserves the original layout while adopting the requested style or edits.</li>
</ul>

<figure class="article-figure">
  <img src="../assets/images/stable_diffusion/20.png" alt="Image-to-Image architecture encoding an input image into Z, adding partial noise, and denoising with a text prompt">
  <figcaption>Figure 21. Image-to-Image translation by adding partial noise to an encoded reference image.</figcaption>
</figure>

<ul>
  <li><strong>In-Painting:</strong> Encode the masked image into latent space and combine the known unmasked latent region with the noisy latent inside the mask at each denoising step, seamlessly regenerating only the masked region according to the prompt.</li>
</ul>

<figure class="article-figure">
  <img src="../assets/images/stable_diffusion/21.png" alt="In-painting architecture combining encoded unmasked image latents with noisy masked latents at each scheduler step">
  <figcaption>Figure 22. In-painting by blending unmasked reference latents with denoised masked latents at every step.</figcaption>
</figure>

<h2 id="demo-implementation">5. Stable Diffusion Demo with API and PyTorch Modules</h2>

<h3 id="diffusers-demo">5.1 Generating Images with the Diffusers API</h3>

<p>In practice, Hugging Face’s <code>StableDiffusionPipeline</code> wraps the tokenizer, CLIP text encoder, U-Net, scheduler, and VAE decoder into a few lines of Python. Swapping in <code>DPMSolverMultistepScheduler</code> (DPM-Solver++) produces sharp results quickly, while passing a fixed <code>torch.Generator</code> seed makes generation reproducible and <code>negative_prompt</code> steers the model away from unwanted objects (using Classifier-Free Guidance):</p>

```python
import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler

model_id = "stabilityai/stable-diffusion-2-1"

pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float16)
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
pipe = pipe.to("cuda")

# 1. Basic prompt
prompt = "a photo of a white cat"
image = pipe(prompt, height=512, width=512).images[0]

# 2. Style prompt
style_prompt = "a lovely cat running in the desert in Van Gogh style, trending art."
van_gogh_cat = pipe(style_prompt).images[0]

# 3. Reproducible seed + negative prompt
generator = torch.Generator("cuda").manual_seed(1024)
sleeping_cat = pipe(
    "a sleeping cat enjoying the sunshine.",
    generator=generator,
    negative_prompt="tree and leaves",
).images[0]
```

<figure class="article-figure">
  <img src="../assets/images/stable_diffusion/22.png" alt="Three sample images generated with Stable Diffusion: a photo of a white cat, a Van Gogh style cat in the desert, and a sleeping cat enjoying sunshine with tree and leaves excluded via negative prompt">
  <figcaption>Figure 23. Example outputs generated with <code>StableDiffusionPipeline</code>: basic prompt (left), Van Gogh style transfer (center), and negative prompting with a fixed seed (right).</figcaption>
</figure>

<h3 id="pytorch-modules">5.2 Core PyTorch Building Blocks Behind Stable Diffusion</h3>

<p>Looking under the hood of a from-scratch PyTorch implementation (adapted from Umar Jamil’s Stable Diffusion codebase), each major diagram block maps cleanly onto concise PyTorch modules:</p>

<h4>VAE Encoder Downsampling Stack</h4>

<p>The VAE encoder progressively downsamples the $512 \times 512$ input image by a factor of $8$ down to $64 \times 64$ using strided convolutions and residual blocks:</p>

```python
import torch
import torch.nn as nn


class VAE_Encoder(nn.Sequential):
    def __init__(self):
        super().__init__(
            # (Batch_Size, 3, H, W) -> (Batch_Size, 128, H, W)
            nn.Conv2d(3, 128, kernel_size=3, padding=1),
            VAE_ResidualBlock(128, 128),
            VAE_ResidualBlock(128, 128),
            # (Batch_Size, 128, H, W) -> (Batch_Size, 128, H / 2, W / 2)
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=0),
            VAE_ResidualBlock(128, 256),
            VAE_ResidualBlock(256, 256),
            # Further downsampling to H / 8, W / 8 followed by attention & latent projection
        )
```

<h4>Multi-Head Self-Attention Module</h4>

<p>Used inside both the VAE bottleneck and the U-Net spatial attention blocks, <code>SelfAttention</code> packs $W_Q$, $W_K$, and $W_V$ into a single linear projection <code>in_proj</code>:</p>

```python
class SelfAttention(nn.Module):
    def __init__(self, n_heads, d_embed, in_proj_bias=True, out_proj_bias=True):
        super().__init__()
        # Combines W_q, W_k, and W_v into one projection matrix
        self.in_proj = nn.Linear(d_embed, 3 * d_embed, bias=in_proj_bias)
        # Output projection W_o
        self.out_proj = nn.Linear(d_embed, d_embed, bias=out_proj_bias)
        self.n_heads = n_heads
        self.d_head = d_embed // n_heads

    def forward(self, x, causal_mask=False):
        # x: (Batch_Size, Seq_Len, Dim)
        batch_size, sequence_length, d_embed = x.shape
        interim_shape = (batch_size, sequence_length, self.n_heads, self.d_head)
        q, k, v = self.in_proj(x).chunk(3, dim=-1)
        q = q.view(interim_shape).transpose(1, 2)
        k = k.view(interim_shape).transpose(1, 2)
        v = v.view(interim_shape).transpose(1, 2)
        # Scaled dot-product attention with optional causal mask
        weight = q @ k.transpose(-1, -2) / (self.d_head ** 0.5)
        if causal_mask:
            mask = torch.ones_like(weight, dtype=torch.bool).triu(1)
            weight.masked_fill_(mask, -torch.inf)
        weight = torch.softmax(weight, dim=-1)
        output = (weight @ v).transpose(1, 2).reshape(batch_size, sequence_length, d_embed)
        return self.out_proj(output)
```

<h4>U-Net Spatial Attention Block (Self-Attention + Cross-Attention + GeGLU)</h4>

<p>Finally, each <code>UNET_AttentionBlock</code> applies GroupNorm, spatial Self-Attention over visual patches, Cross-Attention against the CLIP text context ($768$-dim), and a GeGLU feed-forward layer with residual skip connections:</p>

```python
class UNET_AttentionBlock(nn.Module):
    def __init__(self, n_head: int, n_embd: int, d_context=768):
        super().__init__()
        channels = n_head * n_embd

        self.groupnorm = nn.GroupNorm(32, channels, eps=1e-6)
        self.conv_input = nn.Conv2d(channels, channels, kernel_size=1, padding=0)

        self.layernorm_1 = nn.LayerNorm(channels)
        self.attention_1 = SelfAttention(n_head, channels, in_proj_bias=False)
        self.layernorm_2 = nn.LayerNorm(channels)
        self.attention_2 = CrossAttention(n_head, channels, d_context, in_proj_bias=False)
        self.layernorm_3 = nn.LayerNorm(channels)
        self.linear_geglu_1 = nn.Linear(channels, 4 * channels * 2)
        self.linear_geglu_2 = nn.Linear(4 * channels, channels)

        self.conv_output = nn.Conv2d(channels, channels, kernel_size=1, padding=0)
```

<h2 id="summary">6. Summary and References</h2>

<p>To summarize the key ideas behind Stable Diffusion:</p>

<ul>
  <li><strong>Diffusion principle:</strong> Gradually corrupt training data with Gaussian noise in the forward pass, and train a neural network to predict and reverse that noise step by step.</li>
  <li><strong>Latent space efficiency:</strong> Compressing $512 \times 512 \times 3$ images into $64 \times 64 \times 4$ latent tensors via a VAE dramatically reduces training and inference cost while preserving perceptual fidelity.</li>
  <li><strong>Contextual text understanding:</strong> A frozen pretrained CLIP text encoder translates prompts into semantically structured $77 \times 768$ token embeddings.</li>
  <li><strong>Cross-attention guidance:</strong> Injecting text embeddings into the U-Net’s cross-attention layers binds visual generation tightly to user prompts across text-to-image, image-to-image, and in-painting tasks.</li>
</ul>

<h3 id="references">References</h3>

<ol>
  <li>Rombach, R., Blattmann, A., Lorenz, D., Esser, P., &amp; Ommer, B. (2022). <a href="https://arxiv.org/abs/2112.10752" target="_blank" rel="noopener noreferrer">High-Resolution Image Synthesis with Latent Diffusion Models</a>. <em>CVPR 2022</em>.</li>
  <li>Ho, J., Jain, A., &amp; Abbeel, P. (2020). <a href="https://arxiv.org/abs/2006.11239" target="_blank" rel="noopener noreferrer">Denoising Diffusion Probabilistic Models</a>. <em>NeurIPS 2020</em>.</li>
  <li>Kingma, D. P., &amp; Welling, M. (2014). <a href="https://arxiv.org/abs/1312.6114" target="_blank" rel="noopener noreferrer">Auto-Encoding Variational Bayes</a>. <em>ICLR 2014</em>.</li>
  <li>Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., Krueger, G., &amp; Sutskever, I. (2021). <a href="https://arxiv.org/abs/2103.00020" target="_blank" rel="noopener noreferrer">Learning Transferable Visual Models From Natural Language Supervision (CLIP)</a>. <em>ICML 2021</em>.</li>
  <li>Ronneberger, O., Fischer, P., &amp; Brox, T. (2015). <a href="https://arxiv.org/abs/1505.04597" target="_blank" rel="noopener noreferrer">U-Net: Convolutional Networks for Biomedical Image Segmentation</a>. <em>MICCAI 2015</em>.</li>
  <li>Ho, J., &amp; Salimans, T. (2022). <a href="https://arxiv.org/abs/2207.12598" target="_blank" rel="noopener noreferrer">Classifier-Free Diffusion Guidance</a>. <em>NeurIPS 2021 Workshop on Deep Generative Models and Downstream Applications</em>.</li>
  <li>Lu, C., Zhou, Y., Bao, F., Chen, J., Li, C., &amp; Zhu, J. (2022). <a href="https://arxiv.org/abs/2211.01095" target="_blank" rel="noopener noreferrer">DPM-Solver++: Fast Solver for Guided Sampling of Diffusion Probabilistic Models</a>. <em>arXiv:2211.01095</em>.</li>
  <li>Alammar, J. (2022). <a href="https://jalammar.github.io/illustrated-stable-diffusion/" target="_blank" rel="noopener noreferrer">The Illustrated Stable Diffusion</a>. <em>Technical Blog</em>.</li>
  <li>Weng, L. (2021). <a href="https://lilianweng.github.io/posts/2021-07-11-diffusion-models/" target="_blank" rel="noopener noreferrer">What are Diffusion Models?</a>. <em>Lil'Log</em>.</li>
  <li>Jamil, U. (2023). <a href="https://github.com/hkproj/pytorch-stable-diffusion" target="_blank" rel="noopener noreferrer">PyTorch Stable Diffusion from Scratch</a>. <em>GitHub Repository</em>.</li>
  <li>von Platen, P., Patil, S., Lozhkov, A., Cuenca, P., Lambert, N., Rasul, K., Davaadorj, M., Nair, D., Paul, S., Berman, W., Xu, Y., Liu, S., &amp; Wolf, T. (2022). <a href="https://huggingface.co/docs/diffusers/index" target="_blank" rel="noopener noreferrer">Diffusers: State-of-the-art Diffusion Models</a>. <em>Hugging Face Documentation</em>.</li>
  <li>Nguyen, V. D. (AI VIETNAM All-in-One Course). <em>Stable Diffusion: Clearly Explained</em> lecture slides.</li>
</ol>
