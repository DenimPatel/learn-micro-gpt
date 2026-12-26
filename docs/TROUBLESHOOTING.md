# Troubleshooting

This guide covers common problems when running the Micro GPT course locally.

## The reference check fails

Run the checks from the README again and read the first failing comparison. Check that you did not change reference traces, dataset files or vocabulary files while editing an implementation. Restore generated files before retrying, so old output does not hide the real result.

## Generated text is empty or garbled

1. Confirm that training finished and produced a checkpoint.
2. Check that you are generating from the checkpoint you just trained.
3. Use the same tokenizer and vocabulary files for training and generation.
4. Try a short prompt from the dataset before trying new text.

## A language implementation will not build

Build one implementation at a time and note the compiler or runtime version in the error. Compare it with the version notes for that implementation under `docs/`. A failure in one language does not mean the shared course data is broken.

## The visualiser does not load

Start it with the command in the README, check that the port is free, and hard refresh the browser tab after restarting. If the page loads without data, confirm that the trace files it reads still exist.

## Reporting a problem

Open an issue with your operating system, the implementation or chapter involved, the command you ran, and the full error message.
