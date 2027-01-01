---
title: Building Long Short-Term Memory (LSTM) from Scratch
description: A PyTorch implementation of an LSTM language model compared with a recurrent neural network for sentence generation.
lead: In this project, I build an LSTM-based model with PyTorch and compare its sentence-generation performance with the RNN model from an earlier project.
date: Published 11 January 2025
difficulty: 3
summary: In this project, I build a LSTM-based model using PyTorch and some math, then compare its sentence-generation performance with an RNN model.
thumbnail: assets/images/lstm/avt.png
thumbnail_alt: LSTM project overview
order: 70
---

In this project, I build an LSTM-based model using PyTorch and some mathematics, then compare its performance against the RNN model from the previous project when generating sentences.

We will build a simple Long Short-Term Memory (LSTM) recurrent model with PyTorch and apply it to the same task as the earlier RNN model. The goal is to compare the sentences produced by both models and understand where the LSTM architecture helps.

Given the foundational knowledge of RNNs established in the previous project, we can move relatively quickly into the theory behind LSTMs.

<nav class="article-toc" aria-label="Article table of contents">
  <p><strong>Contents</strong></p>
  <ol>
    <li><a href="#lstm-overview">LSTM Overview</a></li>
    <li><a href="#forward-propagation">Forward Propagation</a></li>
    <li><a href="#backward-propagation">Backward Propagation</a></li>
    <li><a href="#gradients">How LSTMs Solve Vanishing/Exploding Gradients</a></li>
    <li><a href="#implementation">Code Implementation</a></li>
    <li><a href="#references">References</a></li>
  </ol>
</nav>

<h2 id="lstm-overview">1. LSTM Overview</h2>

<p>In this section, we’ll cover the architecture of the LSTM cell and examine how it improves upon the basic RNN model from the previous project. To do that, we’ll briefly review RNNs and adjust our visual perspective of them.</p>

<p>Recall that RNNs are a special type of neural network consisting of recursive computational loops that span adjacent time steps. We can visualize them unfolding like this:</p>

<figure class="article-figure">
  <img src="../assets/images/lstm/1.png" alt="An RNN unfolded across adjacent time steps">
  <figcaption>Figure 1. An RNN unfolded across adjacent time steps.</figcaption>
</figure>

<p>Also recall that our RNN has biases and activation functions. We described the net input to node $h$ as $z_h^{\langle t\rangle}$, and the activation at node $h$ as $h^{\langle t\rangle}$, like so:</p>

<h3>Net Input to Node $h$</h3>

<div class="equation-block" role="math" aria-label="RNN net input to node h">
  \[
    z_h^{\langle t\rangle} = W_{hx}x^{\langle t\rangle} + W_{hh}h^{\langle t-1\rangle} + b_h
  \]
</div>

<h3>Activation at Node $h$</h3>

<div class="equation-block" role="math" aria-label="RNN activation at node h">
  \[
    h^{\langle t\rangle} = \sigma_h\!\left(z_h^{\langle t\rangle}\right)
  \]
</div>

<p>Here, the activation function $\sigma_h$ is usually the tanh function.</p>

<p>Now, to prepare for learning about LSTMs, we’ll change our visual understanding of RNNs just a little. We’ll need to see RNNs as forming a chain of repeating modules, with a very simple structure, such as a single tanh layer:</p>

<figure class="article-figure">
  <img src="../assets/images/lstm/2.png" alt="An RNN repeating module shown as an internal x-ray view">
  <figcaption>Figure 2. An internal view of an RNN repeating module.</figcaption>
</figure>

<p>We can see that our node $h^{\langle t\rangle}$ is now an “x-ray” image of itself, where we can see how its inputs map to its activation function and to the outputs. We’ll use this visual perspective when moving forward to learn about LSTMs. We’ll also call the central node $h$ the “repeating module”.</p>

<p>LSTMs also have this chain-like structure, but the repeating module has a more complicated internal structure. Instead of the single tanh neural network layer used earlier, the LSTM repeating module has four components:</p>

<figure class="article-figure">
  <img src="../assets/images/lstm/3.png" alt="An LSTM repeating module with multiple internal components">
  <figcaption>Figure 3. An LSTM repeating module and its internal components.</figcaption>
</figure>

<p>Wow, things got complicated fast. We’ll go into more detail in the next few steps. But for now, the key takeaway is that we now have tanh and sigmoid $\sigma$ activation functions in our repeating module.</p>

<p>There is also a new input/output at the top of the repeating module, giving us a total of three outputs: two outputs to the next repeating module, and one output to node $y$ (colored in green).</p>

<p>Let’s zoom into a single repeating module for now and add some labels so we can describe each component. We call this a single LSTM cell:</p>

<figure class="article-figure">
  <img src="../assets/images/lstm/4.png" alt="A labeled LSTM cell showing gates, weights, biases, and cell-state inputs and outputs">
  <figcaption>Figure 4. A labeled LSTM cell.</figcaption>
</figure>

<p>Notice the weight and bias inputs for each activation block within the cell. We also see the activated outputs, $f$, $i$, $g$, and $o$. We see the usual $h^{\langle t-1\rangle}$, $x^{\langle t\rangle}$, and $h^{\langle t\rangle}$ inputs and outputs. Finally, there is a new pair of inputs and outputs in the form of $c^{\langle t-1\rangle}$ and $c^{\langle t\rangle}$.</p>

<p>We’ll understand how the LSTM works by going through each core component. Let’s begin with the new inputs and outputs, $c^{\langle t-1\rangle}$ and $c^{\langle t\rangle}$.</p>

<figure class="article-figure">
  <img src="../assets/images/lstm/6.png" alt="The cell state flowing through an LSTM cell">
  <figcaption>Figure 5. The cell state flowing through an LSTM cell.</figcaption>
</figure>

<p>This component, called the “cell state”, is central to the LSTM architecture. It is shown as a horizontal line passing through the top of the LSTM cell, and it goes through only two minor linear interactions, represented by the white pieces.</p>

<p>The cell state passes information through, and the LSTM can add or remove information from the cell state through the linear interactions described above.</p>

<p>LSTMs control the addition and removal of information through “gates”. These gates are composed of a sigmoid neural network layer and a Hadamard product, or element-wise multiplication operation.</p>

<p>Let’s walk through each of these gates. Along the way, we’ll build an intuition for how they control information flow with the sigmoid activation.</p>

<p>We’ll begin with the “Forget Gate”. It is called the Forget Gate because it decides which information to forget, or remove, from the cell state. It looks like this:</p>

<figure class="article-figure">
  <img src="../assets/images/lstm/7.png" alt="The LSTM Forget Gate with its sigmoid equation">
  <figcaption>Figure 6. The Forget Gate and its sigmoid activation.</figcaption>
</figure>

<p>The sigmoid layer takes in $h^{\langle t-1\rangle}$ and $x^{\langle t\rangle}$, then outputs $f_t$, where:</p>

<div class="equation-block" role="math" aria-label="LSTM Forget Gate equation">
  \[
    f_t = \sigma\!\left(W_{fx}x^{\langle t\rangle} + W_{fh}h^{\langle t-1\rangle} + b_f\right)
  \]
</div>

<p>The Forget Gate’s output $f_t$ has the same dimensionality as the previous cell state $C_{t-1}$. Since $f_t$ uses the sigmoid activation function, all of its values are forced between 0 and 1. Then, an element-wise multiplication happens between $c_{t-1}$ and $f_t$.</p>

<p>Let’s try to understand intuitively why this sigmoid activation and element-wise multiplication help us decide what information to get rid of and what to keep.</p>

<p>Given a matrix representing the values in cell state $C_{t-1}$ and a matrix representing the values in $f_t$, here’s how the element-wise multiplication might look:</p>

<figure class="article-figure">
  <img src="../assets/images/lstm/8.png" alt="Element-wise Forget Gate weights applied to cell-state values">
  <figcaption>Figure 7. Forget Gate weights applied to cell-state values.</figcaption>
</figure>

<p>We can see that the matrix values in $f_t$ function as “weight” values, with larger values representing higher importance and smaller values representing lower importance. A value of 1 would mean completely keeping the corresponding information, while a value of 0 would mean completely removing it. The element-wise multiplication therefore weights the “memory” values in the cell state, helping us decide which memories to keep and discard.</p>

<p>Since the sigmoid values are between 0 and 1, the multiplication operation mostly helps us lower the importance of selected pieces of information. This is why this section is called the Forget Gate.</p>

<p>Now that we know how the Forget Gate works, let’s move on to the next section, involving the Input Gate and Input Node.</p>

<p>Here’s how the Input Gate (red) and Input Node (green) look:</p>

<figure class="article-figure">
  <img src="../assets/images/lstm/9.png" alt="LSTM Input Gate and Input Node">
  <figcaption>Figure 8. The Input Gate and Input Node.</figcaption>
</figure>

<p>Whereby we have:</p>

<div class="equation-block" role="math" aria-label="LSTM Input Gate equation">
  \[
    i_t = \sigma\!\left(W_{ix}x^{\langle t\rangle} + W_{ih}h^{\langle t-1\rangle} + b_i\right)
  \]
</div>

<div class="equation-block" role="math" aria-label="LSTM Input Node equation">
  \[
    g_t = \tanh\!\left(W_{gx}x^{\langle t\rangle} + W_{gh}h^{\langle t-1\rangle} + b_g\right)
  \]
</div>

<p>As we’ve seen from the sigmoid activation, the values of $i_t$ are squeezed between 0 and 1. Meanwhile, the values of $g_t$ are between -1 and 1, thanks to the tanh activation.</p>

<p>$i_t$ and $g_t$ go through element-wise multiplication, and the result is then added element-wise to our cell state.</p>

<p>Let’s imagine how $i_t$ and $g_t$ work, in a similar manner to how we understood the Forget Gate:</p>

<ol>
  <li>The Input Node $g_t$ is computed as $g_t = \tanh(W_{gx}x^{\langle t\rangle} + W_{gh}h^{\langle t-1\rangle} + b_g)$ and produces values between -1 and 1. Positive values reinforce a certain memory, while negative values represent an opposing adjustment to the selected memory value. We can think of the input node as raw suggestions for what should be remembered or adjusted in the cell state.</li>
  <li>The Input Gate $i_t$, which has a sigmoid activation, produces values between 0 and 1. Similarly to the Forget Gate, these values act as “importance weights”.</li>
  <li>We perform the element-wise multiplication of $i_t$ and $g_t$, producing a matrix containing positive and negative values weighted by their importance.</li>
  <li>Finally, we perform an element-wise addition of $(i_t \odot g_t)$ to our cell state.</li>
</ol>

<p>Therefore, the Input Node and Input Gate work together to introduce new information to our cell state and modify existing information. The positive values represent new information, while the negative values represent corrective updates to the existing memory. Without the negative values from tanh, LSTMs could only increase memory, never correct or reduce it.</p>

<p>After going through the Forget Gate, Input Gate, and Input Node, we have our new cell state, $C^{\langle t\rangle}$. To summarize all the operations:</p>

<div class="equation-block" role="math" aria-label="LSTM cell state update equation">
  \[
    C^{\langle t\rangle} = \left(C^{\langle t-1\rangle} \odot f_t\right) \oplus \left(i_t \odot g_t\right)
  \]
</div>

<p>We can see how $f_t$, $i_t$, and $g_t$ have contributed to the new cell state $C^{\langle t\rangle}$.</p>

<p>Finally, we need to understand how the Output Gate updates the value of the hidden units to produce $h^{\langle t\rangle}$.</p>

<p>The relevant parts are highlighted, with the Output Gate shown in red:</p>

<figure class="article-figure">
  <img src="../assets/images/lstm/10.png" alt="The LSTM Output Gate and hidden-state update equations">
  <figcaption>Figure 9. The Output Gate and hidden-state update.</figcaption>
</figure>

<p>The Output Gate produces $O_t$, which is simply:</p>

<div class="equation-block" role="math" aria-label="LSTM Output Gate equation">
  \[
    O_t = \sigma\!\left(W_{ox}x^{\langle t\rangle} + W_{oh}h^{\langle t-1\rangle} + b_o\right)
  \]
</div>

<p>Then, to obtain the intended updated hidden state $h^{\langle t\rangle}$, we perform the element-wise multiplication of $O_t$ and the tanh-activated updated cell state $C^{\langle t\rangle}$:</p>

<div class="equation-block" role="math" aria-label="LSTM hidden-state update equation">
  \[
    h^{\langle t\rangle} = O_t \odot \tanh\!\left(C^{\langle t\rangle}\right)
  \]
</div>

<p>The Output Gate $O_t$ in an LSTM controls how much of the cell state’s information should influence the next time step’s hidden state $h^{\langle t\rangle}$. However, the raw cell state $C^{\langle t\rangle}$ is activated with tanh first, before performing an element-wise multiplication with $O_t$.</p>

<p>The tanh activation of $C^{\langle t\rangle}$ regulates the range of values because the cell state represents the LSTM’s long-term memory. Cell states can contain large values and accumulate information over time, so using them directly as $h^{\langle t\rangle}$ could make the hidden state unstable.</p>

<p>We need $O_t$ to act as a matrix of “importance weights” again, deciding how much of $C^{\langle t\rangle}$ should influence $h^{\langle t\rangle}$. This allows only relevant information to be passed on.</p>

<p>Now that we have $h^{\langle t\rangle}$, we pass it to the next layer, such as the output layer $y^{\langle t\rangle}$, and to the hidden layer at the next time step.</p>

<h2 id="forward-propagation">2. Forward Propagation</h2>

<p>Let’s summarize everything we’ve learned so far to describe forward propagation through our LSTM cell.</p>

<h3>Forget Gate</h3>

<div class="equation-block" role="math" aria-label="Forget Gate forward propagation equation">
  \[
    f_t = \sigma\!\left(
      W_{fx}x^{\langle t\rangle}
      + W_{fh}h^{\langle t-1\rangle}
      + b_f
    \right)
  \]
</div>

<h3>Input Gate</h3>

<div class="equation-block" role="math" aria-label="Input Gate forward propagation equation">
  \[
    i_t = \sigma\!\left(
      W_{ix}x^{\langle t\rangle}
      + W_{ih}h^{\langle t-1\rangle}
      + b_i
    \right)
  \]
</div>

<h3>Input Node</h3>

<div class="equation-block" role="math" aria-label="Input Node forward propagation equation">
  \[
    g_t = \tanh\!\left(
      W_{gx}x^{\langle t\rangle}
      + W_{gh}h^{\langle t-1\rangle}
      + b_g
    \right)
  \]
</div>

<h3>Cell State Update</h3>

<div class="equation-block" role="math" aria-label="LSTM cell-state update equation">
  \[
    C^{\langle t\rangle}
      = \left(C^{\langle t-1\rangle} \odot f_t\right)
      \oplus \left(i_t \odot g_t\right)
  \]
</div>

<h3>Output Gate</h3>

<div class="equation-block" role="math" aria-label="Output Gate forward propagation equation">
  \[
    o_t = \sigma\!\left(
      W_{ox}x^{\langle t\rangle}
      + W_{oh}h^{\langle t-1\rangle}
      + b_o
    \right)
  \]
</div>

<h3>Hidden State</h3>

<div class="equation-block" role="math" aria-label="LSTM hidden-state equation">
  \[
    h^{\langle t\rangle}
      = o_t \odot \tanh\!\left(C^{\langle t\rangle}\right)
  \]
</div>

<p>Additionally, we need to remember that this is only for the LSTM cell. It exists as part of a larger recurrent neural network, as shown in this simplified illustration:</p>

<figure class="article-figure">
  <img src="../assets/images/lstm/11.png" alt="A recurrent neural network unfolded across three time steps with inputs, hidden states, outputs, and loss">
  <figcaption>Figure 10. A simplified recurrent neural network containing the LSTM cell.</figcaption>
</figure>

<p>So, we also need to account for:</p>

<div class="equation-block" role="math" aria-label="LSTM output-layer equations">
  \[
    \begin{aligned}
      z_y^{\langle t\rangle}
        &= W_{yh}h^{\langle t\rangle} + b_y \\
      \hat{y}^{\langle t\rangle}
        &= \sigma_y\!\left(z_y^{\langle t\rangle}\right)
    \end{aligned}
  \]
</div>

<h3 id="backward-propagation">2.1 Backward Propagation</h3>

<p>This section will be a lot of math, with a lot overlapping from our previous derivation in the RNN post. Please feel free to skip past it!</p>

<p><strong><u>Backpropagation from Output Layer to LSTM hidden state</u></strong></p>

<p>Let our loss function be cross-entropy loss, where $L^{\langle t\rangle} = -y^{\langle t\rangle}\log(\hat{y}^{\langle t\rangle})$.</p>

<p>Then, gradient of loss $L^{\langle t\rangle}$ with respect to predicted value $\hat{y}^{\langle t\rangle}$ is:</p>

<div class="equation-block" role="math" aria-label="Derivative of loss with respect to predicted value">
  \[
    \frac{\partial L^{\langle t\rangle}}{\partial \hat{y}^{\langle t\rangle}}
      = -\frac{y^{\langle t\rangle}}{\hat{y}^{\langle t\rangle}}
  \]
</div>

<p>Then, gradient of loss $L^{\langle t\rangle}$ with respect to $z_y^{\langle t\rangle}$:</p>

<div class="equation-block" role="math" aria-label="Derivative of loss with respect to output weighted input">
  \[
    \frac{\partial L^{\langle t\rangle}}{\partial z_y^{\langle t\rangle}}
      = \frac{\partial L^{\langle t\rangle}}{\partial \hat{y}^{\langle t\rangle}}
        \cdot \frac{\partial \hat{y}^{\langle t\rangle}}{\partial z_y^{\langle t\rangle}}
      = -\frac{y^{\langle t\rangle}}{\hat{y}^{\langle t\rangle}}
        \cdot \frac{\partial\operatorname{softmax}}{\partial z_y^{\langle t\rangle}}
      = \hat{y}^{\langle t\rangle} - y^{\langle t\rangle}
  \]
</div>

<p>Let’s find derivative of loss function with respect to weight $W_{yh}$:</p>

<div class="equation-block" role="math" aria-label="Derivative of loss with respect to output weight">
  \[
    \frac{\partial L^{\langle t\rangle}}{\partial W_{yh}}
      = \frac{\partial L^{\langle t\rangle}}{\partial z_y^{\langle t\rangle}}
        \cdot \frac{\partial z_y^{\langle t\rangle}}{\partial W_{yh}}
      = \frac{\partial L^{\langle t\rangle}}{\partial z_y^{\langle t\rangle}}
        \cdot \frac{\partial(W_{yh}h^{\langle t\rangle} + b_y)}{\partial W_{yh}}
      = (\hat{y}^{\langle t\rangle} - y^{\langle t\rangle}) \cdot h^{\langle t\rangle}
  \]
</div>

<p>Also, the derivative of loss function with respect to bias $b_y$:</p>

<div class="equation-block" role="math" aria-label="Derivative of loss with respect to output bias">
  \[
    \frac{\partial L^{\langle t\rangle}}{\partial b_y}
      = \frac{\partial L^{\langle t\rangle}}{\partial z_y^{\langle t\rangle}}
        \cdot \frac{\partial z_y^{\langle t\rangle}}{\partial b_y}
      = \frac{\partial L^{\langle t\rangle}}{\partial z_y^{\langle t\rangle}}
        \cdot \frac{\partial(W_{yh}h^{\langle t\rangle} + b_y)}{\partial b_y}
      = (\hat{y}^{\langle t\rangle} - y^{\langle t\rangle})
  \]
</div>

<p>Next, crucially, we want to find derivative of loss function with respect to $h^{\langle t\rangle}$:</p>

<div class="equation-block" role="math" aria-label="Derivative of loss with respect to LSTM hidden state">
  \[
    \frac{\partial L^{\langle t\rangle}}{\partial h^{\langle t\rangle}}
      = \frac{\partial L^{\langle t\rangle}}{\partial z_y^{\langle t\rangle}}
        \cdot \frac{\partial z_y^{\langle t\rangle}}{\partial h^{\langle t\rangle}}
      = \frac{\partial L^{\langle t\rangle}}{\partial z_y^{\langle t\rangle}}
        \cdot \frac{\partial(W_{yh}h^{\langle t\rangle} + b_y)}{\partial h^{\langle t\rangle}}
      = (\hat{y}^{\langle t\rangle} - y^{\langle t\rangle}) \cdot W_{yh}
  \]
</div>

<p><strong><u>Backpropagation through LSTM cell</u></strong></p>

<h4>Output Gate:</h4>

<p>Given $h^{\langle t\rangle} = o_t \odot \tanh(C^{\langle t\rangle})$, we can find derivative of loss function with respect to $o_t$:</p>

<div class="equation-block" role="math" aria-label="Derivative of loss with respect to Output Gate">
  \[
    \frac{\partial L^{\langle t\rangle}}{\partial o_t}
      = \frac{\partial L^{\langle t\rangle}}{\partial h^{\langle t\rangle}}
        \cdot \frac{\partial h^{\langle t\rangle}}{\partial o_t}
      = \frac{\partial L^{\langle t\rangle}}{\partial h^{\langle t\rangle}}
        \odot \tanh(C^{\langle t\rangle})
  \]
</div>

<p>If we use $o_t = \sigma(z_o)$,</p>

<div class="equation-block" role="math" aria-label="Derivative of loss with respect to Output Gate weighted input">
  \[
    \frac{\partial L^{\langle t\rangle}}{\partial z_o}
      = \frac{\partial L^{\langle t\rangle}}{\partial o_t}
        \odot o_t \odot (1-o_t)
  \]
</div>

<p>and we also have:</p>

<div class="equation-block" role="math" aria-label="Output Gate input-weight gradient">
  \[
    \frac{\partial L^{\langle t\rangle}}{\partial W_{ox}}
      = \frac{\partial L^{\langle t\rangle}}{\partial z_o}x^{\langle t\rangle}
  \]
</div>

<div class="equation-block" role="math" aria-label="Output Gate recurrent-weight gradient">
  \[
    \frac{\partial L^{\langle t\rangle}}{\partial W_{oh}}
      = \frac{\partial L^{\langle t\rangle}}{\partial z_o}h^{\langle t-1\rangle}
  \]
</div>

<div class="equation-block" role="math" aria-label="Output Gate bias gradient">
  \[
    \frac{\partial L^{\langle t\rangle}}{\partial b_o}
      = \sum \frac{\partial L^{\langle t\rangle}}{\partial z_o}
  \]
</div>

<p>Next, to find derivative of loss function with respect to $C^{\langle t\rangle}$:</p>

<div class="equation-block" role="math" aria-label="Derivative of loss with respect to cell state">
  \[
    \frac{\partial L^{\langle t\rangle}}{\partial C^{\langle t\rangle}}
      = \frac{\partial L^{\langle t\rangle}}{\partial h^{\langle t\rangle}}
        \cdot \odot(1-\tanh(C^{\langle t\rangle}))
      + \frac{\partial L^{\langle t+1\rangle}}{\partial C^{\langle t+1\rangle}}
        \odot f_{t+1}
  \]
</div>

<p>Given $C^{\langle t\rangle} = (C^{\langle t-1\rangle} \odot f_t) \oplus (i_t \odot g_t)$, we can find derivative of loss function with respect to each component!</p>

<h4>Forget Gate:</h4>

<div class="equation-block" role="math" aria-label="Derivative of loss with respect to Forget Gate">
  \[
    \frac{\partial L^{\langle t\rangle}}{\partial f_t}
      = \frac{\partial L^{\langle t\rangle}}{\partial C^{\langle t\rangle}}
        \odot C^{\langle t-1\rangle}
  \]
</div>

<p>If we use $f_t = \sigma(z_f)$,</p>

<div class="equation-block" role="math" aria-label="Derivative of loss with respect to Forget Gate weighted input">
  \[
    \frac{\partial L^{\langle t\rangle}}{\partial z_f}
      = \frac{\partial L^{\langle t\rangle}}{\partial f_t}
        \odot f_t \odot (1-f_t)
  \]
</div>

<p>and we also have:</p>

<div class="equation-block" role="math" aria-label="Forget Gate input-weight gradient">
  \[
    \frac{\partial L^{\langle t\rangle}}{\partial W_{fx}}
      = \frac{\partial L^{\langle t\rangle}}{\partial z_f}x^{\langle t\rangle}
  \]
</div>

<div class="equation-block" role="math" aria-label="Forget Gate recurrent-weight gradient">
  \[
    \frac{\partial L^{\langle t\rangle}}{\partial W_{fh}}
      = \frac{\partial L^{\langle t\rangle}}{\partial z_f}h^{\langle t-1\rangle}
  \]
</div>

<div class="equation-block" role="math" aria-label="Forget Gate bias gradient">
  \[
    \frac{\partial L^{\langle t\rangle}}{\partial b_f}
      = \sum \frac{\partial L^{\langle t\rangle}}{\partial z_f}
  \]
</div>

<h4>Input Gate:</h4>

<div class="equation-block" role="math" aria-label="Derivative of loss with respect to Input Gate">
  \[
    \frac{\partial L^{\langle t\rangle}}{\partial i_t}
      = \frac{\partial L^{\langle t\rangle}}{\partial C^{\langle t\rangle}}
        \odot g_t
  \]
</div>

<p>If we use $i_t = \sigma(z_i)$,</p>

<div class="equation-block" role="math" aria-label="Derivative of loss with respect to Input Gate weighted input">
  \[
    \frac{\partial L^{\langle t\rangle}}{\partial z_i}
      = \frac{\partial L^{\langle t\rangle}}{\partial i_t}
        \odot f_t \odot (1-f_t)
  \]
</div>

<p>and we also have:</p>

<div class="equation-block" role="math" aria-label="Input Gate input-weight gradient">
  \[
    \frac{\partial L^{\langle t\rangle}}{\partial W_{ix}}
      = \frac{\partial L^{\langle t\rangle}}{\partial z_i}x^{\langle t\rangle}
  \]
</div>

<div class="equation-block" role="math" aria-label="Input Gate recurrent-weight gradient">
  \[
    \frac{\partial L^{\langle t\rangle}}{\partial W_{ih}}
      = \frac{\partial L^{\langle t\rangle}}{\partial z_i}h^{\langle t-1\rangle}
  \]
</div>

<div class="equation-block" role="math" aria-label="Input Gate bias gradient">
  \[
    \frac{\partial L^{\langle t\rangle}}{\partial b_i}
      = \sum \frac{\partial L^{\langle t\rangle}}{\partial z_i}
  \]
</div>

<h4>Input Node:</h4>

<div class="equation-block" role="math" aria-label="Derivative of loss with respect to Input Node">
  \[
    \frac{\partial L^{\langle t\rangle}}{\partial g_t}
      = \frac{\partial L^{\langle t\rangle}}{\partial C^{\langle t\rangle}}
        \odot i_t
  \]
</div>

<p>If we use $g_t = \tanh(z_g)$,</p>

<div class="equation-block" role="math" aria-label="Derivative of loss with respect to Input Node weighted input">
  \[
    \frac{\partial L^{\langle t\rangle}}{\partial z_g}
      = \frac{\partial L^{\langle t\rangle}}{\partial g_t}
        \odot (1-C^{\langle t\rangle})^2
  \]
</div>

<p>and we also have:</p>

<div class="equation-block" role="math" aria-label="Input Node input-weight gradient">
  \[
    \frac{\partial L^{\langle t\rangle}}{\partial W_{gx}}
      = \frac{\partial L^{\langle t\rangle}}{\partial z_g}x^{\langle t\rangle}
  \]
</div>

<div class="equation-block" role="math" aria-label="Input Node recurrent-weight gradient">
  \[
    \frac{\partial L^{\langle t\rangle}}{\partial W_{gh}}
      = \frac{\partial L^{\langle t\rangle}}{\partial z_g}h^{\langle t-1\rangle}
  \]
</div>

<div class="equation-block" role="math" aria-label="Input Node bias gradient">
  \[
    \frac{\partial L^{\langle t\rangle}}{\partial b_g}
      = \sum \frac{\partial L^{\langle t\rangle}}{\partial z_g}
  \]
</div>

<p>Finally, we’ll finish off the backpropagation section by summarizing how we update all the parameters based on the gradients of the current time step $t$:</p>

<p><strong>Updating Output(y) Layer Parameters</strong></p>

<div class="equation-block" role="math" aria-label="Output layer parameter updates">
  \[
    \begin{aligned}
      W_{yh} &= W_{yh} - \alpha \cdot \frac{\partial L^{\langle t\rangle}}{\partial W_{yh}} \\
      b_y &= b_y - \alpha \cdot \frac{\partial L^{\langle t\rangle}}{\partial b_y}
    \end{aligned}
  \]
</div>

<p><strong>Updating Forget Gate Parameters</strong></p>

<div class="equation-block" role="math" aria-label="Forget Gate parameter updates">
  \[
    \begin{aligned}
      W_{fx} &= W_{fx} - \alpha \cdot \frac{\partial L^{\langle t\rangle}}{\partial W_{fx}} \\
      W_{fh} &= W_{fh} - \alpha \cdot \frac{\partial L^{\langle t\rangle}}{\partial W_{fh}} \\
      b_f &= b_f - \alpha \cdot \frac{\partial L^{\langle t\rangle}}{\partial b_f}
    \end{aligned}
  \]
</div>

<p><strong>Updating Input Gate Parameters</strong></p>

<div class="equation-block" role="math" aria-label="Input Gate parameter updates">
  \[
    \begin{aligned}
      W_{ix} &= W_{ix} - \alpha \cdot \frac{\partial L^{\langle t\rangle}}{\partial W_{ix}} \\
      W_{ih} &= W_{ih} - \alpha \cdot \frac{\partial L^{\langle t\rangle}}{\partial W_{ih}} \\
      b_i &= b_i - \alpha \cdot \frac{\partial L^{\langle t\rangle}}{\partial b_i}
    \end{aligned}
  \]
</div>

<p><strong>Updating Input Node Parameters</strong></p>

<div class="equation-block" role="math" aria-label="Input Node parameter updates">
  \[
    \begin{aligned}
      W_{gx} &= W_{gx} - \alpha \cdot \frac{\partial L^{\langle t\rangle}}{\partial W_{gx}} \\
      W_{gh} &= W_{gh} - \alpha \cdot \frac{\partial L^{\langle t\rangle}}{\partial W_{gh}} \\
      b_g &= b_g - \alpha \cdot \frac{\partial L^{\langle t\rangle}}{\partial b_g}
    \end{aligned}
  \]
</div>

<p><strong>Updating Output Gate Parameters</strong></p>

<div class="equation-block" role="math" aria-label="Output Gate parameter updates">
  \[
    \begin{aligned}
      W_{ox} &= W_{ox} - \alpha \cdot \frac{\partial L^{\langle t\rangle}}{\partial W_{gx}} \\
      W_{oh} &= W_{oh} - \alpha \cdot \frac{\partial L^{\langle t\rangle}}{\partial W_{oh}} \\
      b_o &= b_o - \alpha \cdot \frac{\partial L^{\langle t\rangle}}{\partial b_o}
    \end{aligned}
  \]
</div>

<p>Phew. That was a lot! The working was done in my head, reading off latex code, so there may be some small mistakes or typos in there :P</p>

<h3 id="gradients">2.2 How LSTMs Solve Vanishing/Exploding Gradients</h3>

It is commonly said that LSTMs are an improvement over RNNs in big part due to their ability to avoid the Vanishing/Exploding gradient problem.

We put a lot of effort to understand the effect of the sigmoid and tanh activation functions within the LSTM cell, and it will come in handy for understanding how LSTMs avoid the gradient problem.

1. The cell state $C_t$ allows information to flow largely unchanged across many time steps
2. This is because the cell state updates via element-wise additions rather than repeated multiplications (as in standard RNNs), gradients do not change exponentially.
3. The sigmoid and tanh functions in gating keep values bounded

Additionally, if gradients do grow too large, LSTMs often use gradient clipping!

<h2 id="implementation">3. Code Implementation</h2>

Finally, to the fun part. Due to the tedious steps shown above for the forward and backwards passes, we’ll implement the LSTM model with Pytorch instead.

```python
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# Data I/O
data = open('bieber_dataset_cleaned.txt', 'r').read()
chars = list(set(data))
char_to_ix = {ch: i for i, ch in enumerate(chars)}
ix_to_char = {i: ch for i, ch in enumerate(chars)}

vocab_size = len(chars)
hidden_size = 512  # Hidden state size
num_layers = 3  # Two-layer LSTM
seq_length = 25  # Sequence length
learning_rate = 2e-3  # Learning rate
batch_size = 64  # Batch size

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Define LSTM model
class CharLSTM(nn.Module):
    def __init__(self, vocab_size, hidden_size, num_layers):
        super(CharLSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.lstm = nn.LSTM(hidden_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, vocab_size)
    
    def forward(self, x, hidden):
        x = self.embed(x)  # Convert to embeddings
        out, hidden = self.lstm(x, hidden)
        out = self.fc(out.reshape(out.size(0) * out.size(1), out.size(2)))
        return out, hidden
    
    def init_hidden(self, batch_size):
        return (torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device),
                torch.zeros(self.num_layers, batch_size, self.hidden_size).to(device))

# Initialize model, loss, and optimizer
model = CharLSTM(vocab_size, hidden_size, num_layers).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# Training loop
num_epochs = 5000  # Number of iterations
hprev = model.init_hidden(batch_size)

for epoch in range(num_epochs):
    if (epoch * seq_length + seq_length >= len(data)):
        hprev = model.init_hidden(batch_size)  # Reset hidden state
        start = 0
    else:
        start = epoch * seq_length
    
    inputs = []
    targets = []

    for i in range(batch_size):
        start_idx = (epoch * seq_length + i * seq_length) % (len(data) - seq_length)
        input_seq = [char_to_ix[ch] for ch in data[start_idx:start_idx+seq_length]]
        target_seq = [char_to_ix[ch] for ch in data[start_idx+1:start_idx+seq_length+1]]
        
        inputs.append(input_seq)
        targets.append(target_seq)

    inputs = torch.tensor(inputs, dtype=torch.long).to(device)  # Shape: (batch_size, seq_length)
    targets = torch.tensor(targets, dtype=torch.long).to(device)  # Shape: (batch_size, seq_length)

    
    model.zero_grad()
    hprev = tuple([h.detach() for h in hprev])
    outputs, hprev = model(inputs, hprev)
    loss = criterion(outputs, targets.view(-1))
    loss.backward()
    optimizer.step()
    
    if epoch % 100 == 0:
        print(f'Epoch [{epoch}/{num_epochs}], Loss: {loss.item():.4f}')
        
        # Sample text
        sample_input = torch.tensor([char_to_ix[data[start]]], dtype=torch.long).unsqueeze(0).to(device)
        h_sample = model.init_hidden(1)
        sampled_chars = []
        
        for _ in range(200):  # Generate 200 characters
            output, h_sample = model(sample_input, h_sample)
            prob = torch.nn.functional.softmax(output[-1], dim=0).detach().cpu().numpy()
            char_index = np.random.choice(vocab_size, p=prob)
            sampled_chars.append(ix_to_char[char_index])
            sample_input = torch.tensor([[char_index]], dtype=torch.long).to(device)
        
        print("----\n" + ''.join(sampled_chars) + "\n----")
```

Here are the results at various iterations:

Iteration 100, Loss: 1.6708

```text
ls yor hares.
Wut firnsty, sir. his fnor,
Whasry tneash,
Hhi, rity that hy esilk arh to btirely

MNNREINS:
Sey cood afcirssest to if im prowets ally

MitiEhithe the dide ade 'rone unot onith the the y
```

Iteration 1000, Loss: 0.3475

```text
&n; graiply hers worn woulds that and fure
aforitiue.

CORIOLANUS:
What these are to her humble weld,
Hew your them aon: had mafeed and him.

COMINIUS:
Not all in of amgin, whem suf'er.
```

Iteration 3000, Loss: 0.3289

```text
aman'Nt, shail her bay.

KING RICHARD III:
You speak too bitterly.

DUCHESS OF YORK:
Hear me a word;
For I, that scomfort, thou know'st, that reach of long
To be slaze them safety of your grace makes 
```

It seems like the LSTM performs much better than the RNN we made previously, though we definitely made a much more comprehensive model (much larger hidden size, 3x more layers, longer sequence length and batching the updates).

In my experimentation, I found that having a longer sequence length reduced the amount of memorization and sentences being printed verbatim from the dataset. Batching also improved the loss optimization a lot!

That’s all for this project, thanks for reading!

<h2 id="references">References</h2>

<ol>
  <li>Hochreiter, S., &amp; Schmidhuber, J. (1997). <a href="https://doi.org/10.1162/neco.1997.9.8.1735" target="_blank" rel="noopener noreferrer">Long Short-Term Memory</a>. <em>Neural Computation</em>, 9(8), 1735–1780.</li>
  <li>Gers, F. A., Schmidhuber, J., &amp; Cummins, F. (2000). <a href="https://doi.org/10.1162/089976600300015015" target="_blank" rel="noopener noreferrer">Learning to Forget: Continual Prediction with LSTM</a>. <em>Neural Computation</em>, 12(10), 2451–2471.</li>
  <li>Olah, C. (2015). <a href="https://colah.github.io/posts/2015-08-Understanding-LSTMs/" target="_blank" rel="noopener noreferrer">Understanding LSTM Networks</a>. <em>colah's blog</em>.</li>
  <li>Karpathy, A. (2015). <a href="https://karpathy.github.io/2015/05/21/rnn-effectiveness/" target="_blank" rel="noopener noreferrer">The Unreasonable Effectiveness of Recurrent Neural Networks</a>. <em>Andrej Karpathy blog</em>.</li>
  <li>Pascanu, R., Mikolov, T., &amp; Bengio, Y. (2013). <a href="https://arxiv.org/abs/1211.5063" target="_blank" rel="noopener noreferrer">On the difficulty of training recurrent neural networks</a>. <em>ICML 2013</em>.</li>
  <li>Kingma, D. P., &amp; Ba, J. (2015). <a href="https://arxiv.org/abs/1412.6980" target="_blank" rel="noopener noreferrer">Adam: A Method for Stochastic Optimization</a>. <em>ICLR 2015</em>.</li>
</ol>
