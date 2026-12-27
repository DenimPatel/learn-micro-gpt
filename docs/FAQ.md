# Frequently asked questions

## What is learn-micro-gpt?

It is a learning project that builds a small GPT-style language model from scratch, with implementations, reference material, benchmarks, and a visualizer. It is meant for understanding how the pieces fit together, not for production use.

## Where should I start?

Start with the README, then work through the material in `content/` and `docs/` in order. Use `reference/` when you want to compare your implementation with a known-good version, and `implementations/` to see the project built in more than one style.

## What do I need installed?

Follow the setup steps in the README for your operating system. Note your Python version if a command fails, and check the `Makefile` targets before assuming a step is missing.

## Why does training produce poor text?

A micro model trained briefly on a small dataset will produce rough output. Check that the data loaded as expected, that training loss is falling, and that you are sampling with the settings described in the relevant lesson. Compare your result with the reference implementation before changing hyperparameters.

## How do I report a bug or a confusing lesson?

Open an issue with the lesson or file name, the command you ran, what you expected, what happened instead, and the full error message. A small example is better than a full training log, and please remove tokens or private data before posting.

## How can I contribute?

Read `CONTRIBUTING.md`, keep changes focused, and explain how you tested them. Fixes to explanations, examples, and small implementation bugs are welcome.
