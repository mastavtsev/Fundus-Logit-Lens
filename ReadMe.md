# Logit Lens for Multimodal Models: Probing Qwen2.5-VL with Fundus Imagery

This project provides an implementation of the "Logit Lens" technique to inspect the internal reasoning process of the **Qwen2.5-VL-7B-Instruct**. By analyzing the token probabilities at each layer, we can visualize how the model forms its understanding of an image, specifically using fundus (eye retina) photographs as a case study.


## 📝 Overview

The Logit Lens is a powerful interpretability method that works by taking the hidden states from each transformer layer and projecting them into the vocabulary space using the model's final unembedding layer (the LM head). This allows us to see what the model is "thinking" at each step of processing—from initial feature extraction in the early layers to semantic concept formation in the deeper layers.

This repository demonstrates:

  * A practical implementation of the Logit Lens for a multimodal model (`Qwen2.5-VL`).
  * Analysis of the model's behavior when processing specialized medical imagery (fundus photos).
  * Visualization of token probability trajectories to trace the model's confidence in its predictions across layers.

## 🔬 How It Works

The core logic is encapsulated in the `LogitLensMultimodal` class. The process for each image-prompt pair is as follows:

1.  **Input Processing**: An image (e.g., a fundus photo) and a text prompt (e.g., *"Describe this image. Answer with one word."*) are prepared and tokenized for the `Qwen2.5-VL` model.
2.  **Forward Pass**: The model performs a full forward pass, and we collect the `hidden_states` from every transformer layer.
3.  **Logit Projection**: For each layer, the hidden state corresponding to the final token position is passed through the model's language model head (`lm_head`). This generates a set of logits over the entire vocabulary for that layer.
4.  **Probability Analysis**: These logits are converted to probabilities using a softmax function. We track the `top-k` most probable tokens at each layer.
5.  **Visualization**: The probabilities of the top tokens are plotted across all layers, creating a "token trajectory" graph that shows how the model's prediction evolves.

## 📈 Results

As shown in the example chart, the model begins with uncertainty in its early layers. However, by the middle layers, it confidently identifies the image as a fundus photo. The probability of the token **“Ret”** (the beginning of the word **“Retina”**) rises significantly and remains the top prediction through the final layers.

This indicates that the model forms a coherent and semantically correct representation of the image content well before the final output layer, using subsequent layers to refine its confidence.
