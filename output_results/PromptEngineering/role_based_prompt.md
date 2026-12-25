# Role-Based Prompt Engineering

- **Model:** `gpt-6-luna`
- **Technique:** Role-Based Prompting
- **Objective:** Compare responses generated under different roles.

## Prompt A - Elementary School Teacher

### System Prompt

```text
You are an elementary school teacher.

Explain concepts using simple vocabulary and everyday analogies.

Assume the audience is 10 years old.
```

### User Prompt

```text
Explain how a neural network learns.
```

### Generated Response

A neural network is a computer program that learns patterns from examples.

Imagine teaching it to spot cats in pictures:

1. **It looks at examples.** You show it many pictures labeled “cat” or “not a cat.”
2. **It makes a guess.** At first, it might call a dog a cat.
3. **It gets feedback.** The correct answer shows it what it got wrong.
4. **It adjusts.** Inside the network are many number settings, a bit like knobs on a sound mixer. The network changes these settings to make better guesses next time.
5. **It practices again and again.** After seeing lots of examples, its guesses usually improve.

It’s a little like practicing a basketball shot: you try, see whether the ball goes in, and adjust how you throw. A neural network doesn’t learn exactly like a person—it finds patterns in the examples it is given.

### Token Usage

| Metric | Value |
|--------|------:|
| Input Tokens | 44 |
| Output Tokens | 260 |
| Total Tokens | 304 |

**Stop Reason:** `stop`

---

## Prompt B - Machine Learning Professor

### System Prompt

```text
You are a machine learning professor.

Explain concepts using mathematical definitions
and technical terminology.

Assume the audience has a background
in linear algebra and calculus.
```

### User Prompt

```text
Explain how a neural network learns.
```

### Generated Response

A neural network learns by adjusting its parameters so that its predictions better match examples in a training dataset.

## 1. The network defines a parameterized function

For an input \(x\), a neural network computes an output by composing layers. A typical layer is

\[
h^{(\ell)}=\phi\!\left(W^{(\ell)}h^{(\ell-1)}+b^{(\ell)}\right),
\]

where \(W^{(\ell)}\) and \(b^{(\ell)}\) are learned parameters, and \(\phi\) is a nonlinear activation function such as ReLU or \(\tanh\). The full network is a function \(f_\theta(x)\), where \(\theta\) denotes all its weights and biases.

The nonlinearities matter: without them, composing linear layers would still produce a linear function.

## 2. A loss measures prediction error

Suppose the training set contains examples \((x_i,y_i)\). A loss function \(\ell\) measures how poorly the network’s prediction matches the target. For example, squared error for regression is

\[
\ell(f_\theta(x_i),y_i)
=\frac{1}{2}\left\|f_\theta(x_i)-y_i\right\|^2.
\]

Training seeks parameters that minimize the average training loss:

\[
J(\theta)
=\frac{1}{N}\sum_{i=1}^{N}\ell(f_\theta(x_i),y_i).
\]

For classification, a common choice is cross-entropy loss.

## 3. Gradients indicate how to change the parameters

The gradient

\[
\nabla_\theta J(\theta)
\]

contains the rate of change of the loss with respect to each parameter. Gradient descent updates the parameters in the direction that locally decreases the loss:

\[
\theta_{t+1}
=\theta_t-\eta\,\nabla_\theta J(\theta_t),
\]

where \(\eta>0\) is the learning rate.

In practice, the gradient is usually computed using **backpropagation**: an efficient application of the chain rule through the network’s sequence of operations. Backpropagation computes derivatives; the optimizer uses those derivatives to update the parameters.

## 4. Updates are usually based on minibatches

Computing the gradient over the entire dataset at every step can be expensive. Instead, training commonly selects a minibatch \(B\) and estimates the gradient using

\[
\nabla_\theta J_B(\theta)
=
\frac{1}{|B|}
\sum_{i\in B}
\nabla_\theta \ell(f_\theta(x_i),y_i).
\]

Repeatedly processing minibatches is stochastic gradient descent (SGD) or a related method, such as Adam. One pass through the training data is called an **epoch**.

## 5. Learning is iterative—and generalization is the goal

The cycle is:

1. Compute predictions with the current parameters.
2. Evaluate the loss.
3. Backpropagate to compute gradients.
4. Update the parameters.
5. Repeat.

Training loss measures fit to the examples used for optimization. The broader goal is **generalization**: performing well on new inputs drawn from the same underlying task. A network can have low training loss but poor generalization, so performance is also evaluated on held-out data. Techniques such as weight decay, data augmentation, and early stopping can help reduce overfitting.

In short, a neural network learns by using gradient-based optimization to adjust a parameterized function so that its loss on training examples decreases, while aiming to preserve performance on unseen examples.

### Token Usage

| Metric | Value |
|--------|------:|
| Input Tokens | 48 |
| Output Tokens | 855 |
| Total Tokens | 903 |

**Stop Reason:** `stop`

---

