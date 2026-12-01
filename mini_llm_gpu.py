# I use argparse to choose the checkpoint, prompt and number of steps from the terminal.
import argparse
# I use cosine below to ease the learning rate down during training.
import math
# Path lets me read the training text and check for an existing checkpoint.
from pathlib import Path

# PyTorch handles the tensors and runs the calculations on my CPU or GPU.
import torch
# nn gives me the layers that hold the model's trainable weights.
from torch import nn
# I use F.cross_entropy to score the next-character predictions.
from torch.nn import functional as F

# I give the model 256 characters of context. Each character has 384 features, split across
# 6 heads in each of 6 layers.
CONTEXT, WIDTH, LAYERS, HEADS = 256, 384, 6, 6
# Each batch holds 64 text windows. During training, dropout randomly drops some activations
# with probability 0.1.
BATCH_SIZE, DROPOUT = 64, 0.1
# I warm up to 0.0006 over 100 steps, then decay towards 0.00006.
LR, MIN_LR, WARMUP = 6e-4, 6e-5, 100
# I check validation loss every 250 steps and write a checkpoint every 500.
EVAL_EVERY, SAVE_EVERY = 250, 500
# Use the CUDA GPU when PyTorch can see one. Otherwise the same script runs on the CPU.
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# I keep the architecture in a class so the exporter can build the same model.
class MiniGPT(nn.Module):
    # vocab_size is the number of different characters my model can predict.
    def __init__(self, vocab_size):
        # Initialise the PyTorch module before attaching layers to it.
        super().__init__()
        # Each character ID looks up a row of 384 learned numbers.
        self.tokens = nn.Embedding(vocab_size, WIDTH)
        # I also learn a row for each position, so the same character can look different at
        # the start and end of a line.
        self.positions = nn.Embedding(CONTEXT, WIDTH)
        # This defines one transformer block. The mask in forward makes its attention
        # causal.
        layer = nn.TransformerEncoderLayer(
            # Keep 384 features per position going into and out of the block.
            d_model=WIDTH,
            # Each of my six attention heads works with 64 of those features.
            nhead=HEADS,
            # The feed-forward layer expands to 1,536 features before projecting back down.
            dim_feedforward=4 * WIDTH,
            # Use the dropout rate I set above.
            dropout=DROPOUT,
            # I pass batches in the order [batch, character position, feature].
            batch_first=True,
            # GELU is the activation between the two feed-forward projections.
            activation="gelu",
            # Apply layer normalization before attention and before the feed-forward
            # network.
            norm_first=True,
        )
        # Stack the blocks and apply one last normalization after the sixth block.
        self.blocks = nn.TransformerEncoder(
            # I use ordinary dense tensors here because all the windows in a batch have the
            # same length.
            layer, num_layers=LAYERS, norm=nn.LayerNorm(WIDTH), enable_nested_tensor=False
        )
        # Turn the final 384 features into one raw score per character in the vocabulary.
        self.output = nn.Linear(WIDTH, vocab_size)

    # This is the path PyTorch runs when I call model(ids).
    def forward(self, ids):
        # The second dimension tells me how many characters are in each sequence.
        length = ids.size(1)
        # Number those positions from zero on the same device as the character IDs.
        positions = torch.arange(length, device=ids.device)
        # Add what the character is to where it appears in the window.
        hidden = self.tokens(ids) + self.positions(positions)
        # True entries block attention to future characters.
        # triu(1) marks everything above the diagonal. A character can see itself and the
        # characters to its left.
        mask = torch.ones(length, length, dtype=torch.bool, device=ids.device).triu(1)
        # Run the blocks with that mask, then return the vocabulary scores at every
        # position.
        return self.output(self.blocks(hidden, mask=mask, is_causal=True))


# I sample short windows from the text each time I need a batch.
def batch(data):
    # Pick 64 starting offsets. Leave room after each window for its last target.
    starts = torch.randint(len(data) - CONTEXT, (BATCH_SIZE, 1), device=data.device)
    # Add offsets 0 through 255 to every start to build all 64 windows.
    positions = starts + torch.arange(CONTEXT, device=data.device)
    # Shift the targets one place to the right. For example, input 'hell' has target 'ello'
    # in 'hello'.
    return data[positions], data[positions + 1]


# This same calculation is used for both training loss and validation loss.
def loss_on(model, data):
    # Get the input characters and the answers they should predict.
    inputs, targets = batch(data)
    # On CUDA, let PyTorch use float16 for eligible operations in the forward pass.
    with torch.autocast(DEVICE, dtype=torch.float16, enabled=DEVICE == "cuda"):
        # Get a row of character scores for every position in every example.
        logits = model(inputs)
    # Merge batch and position, keep the vocabulary axis, and compare each row against its
    # target ID in float32.
    return F.cross_entropy(logits.float().flatten(0, 1), targets.flatten())


# I skip gradient tracking while measuring validation loss.
@torch.inference_mode()
def validate(model, data):
    # Switch dropout off so the validation pass uses the evaluation behaviour.
    model.eval()
    # Average the loss over 20 newly sampled validation batches and return it as a Python
    # number.
    loss = torch.stack([loss_on(model, data) for _ in range(20)]).mean().item()
    # Switch back to training mode for the next update.
    model.train()
    return loss


# I calculate a learning rate for the current step rather than keeping one rate throughout.
def lr_at(step, steps):
    if step < WARMUP:
        # During warmup the rate grows in proportion to the step number.
        return LR * step / WARMUP
    # Measure how far I am through the remaining steps. max guards the division.
    progress = (step - WARMUP) / max(1, steps - WARMUP)
    # The cosine takes the rate smoothly from LR at the end of warmup down to MIN_LR.
    return MIN_LR + 0.5 * (LR - MIN_LR) * (1 + math.cos(math.pi * progress))


# Generating text only needs a forward pass.
@torch.inference_mode()
# By default I add 500 characters and sample at temperature 0.8.
def generate(model, vocab, prompt, count=500, temperature=0.8):
    # Disable dropout before sampling.
    model.eval()
    # Map the characters back to the IDs used when the model was trained.
    encode = {char: index for index, char in enumerate(vocab)}
    # An empty prompt or a character outside this vocabulary can't be used as input here.
    if not prompt or any(char not in encode for char in prompt):
        raise SystemExit("Use a nonempty prompt made of characters in input.txt.")

    # Wrap the encoded prompt in a batch of one.
    ids = torch.tensor([[encode[char] for char in prompt]], device=DEVICE)
    # Each pass through this loop adds one new character.
    for _ in range(count):
        # Feed in the latest 256 IDs at most, then take just the last position's scores.
        logits = model(ids[:, -CONTEXT:])[:, -1, :]
        # Divide by the temperature, turn scores into probabilities and draw one ID.
        next_id = torch.multinomial((logits / temperature).softmax(dim=-1), 1)
        # Append the sampled ID so the next prediction can use it.
        ids = torch.cat((ids, next_id), dim=1)
    # Decode the whole sequence, including the opening prompt, back into text.
    return "".join(vocab[index] for index in ids[0].tolist())


# This handles both a fresh run and training from an existing checkpoint.
def train(steps, prompt, checkpoint):
    # Read the corpus as UTF-8 and strip a byte-order mark if the file has one.
    text = Path("input.txt").read_text(encoding="utf-8-sig")
    # Use the first 90% for training and hold back the final 10% for validation.
    split = int(0.9 * len(text))
    # Both parts need at least 257 characters for a 256-character input and its last target.
    if min(split, len(text) - split) <= CONTEXT:
        raise SystemExit(f"Use a longer input.txt so both splits exceed {CONTEXT} characters.")

    # Sorting the unique characters gives me a consistent vocabulary order.
    vocab = sorted(set(text))
    # The index in that list becomes the character's ID.
    encode = {char: index for index, char in enumerate(vocab)}
    # Convert the entire text to IDs once and put it on the device I'm training on.
    data = torch.tensor([encode[char] for char in text], device=DEVICE)
    # Split at the boundary so a sampled training window stays inside the training portion.
    train_data, val_data = data[:split], data[split:]

    # Create the model with one output per character and move its weights to the chosen
    # device.
    model = MiniGPT(len(vocab)).to(DEVICE)
    # AdamW updates the weights. The betas control its moving averages of gradients and
    # squared gradients.
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95), weight_decay=0.1)
    # On CUDA I scale the loss to help preserve small gradients during mixed-precision
    # training.
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")
    # A new run starts with zero completed steps.
    start = 0

    # If the checkpoint exists, continue from the last saved update.
    if Path(checkpoint).exists():
        # Load the checkpoint onto this device using PyTorch's restricted loader.
        saved = torch.load(checkpoint, map_location=DEVICE, weights_only=True)
        # I check the character list and its order here. Two different texts can still share
        # a vocabulary.
        if saved["vocab"] != vocab:
            raise SystemExit(f"{checkpoint} was trained on different text. Use another --checkpoint.")
        # Restore the learned model parameters.
        model.load_state_dict(saved["weights"])
        # Restore AdamW's running averages and other optimizer settings.
        optimizer.load_state_dict(saved["optimizer"])
        # Restore the gradient scaler used by the saved run.
        scaler.load_state_dict(saved["scaler"])
        # Remember the last completed step so the loop starts at the next one.
        start = saved["step"]
        # Print immediately so I can see in Colab where training resumed.
        print(f"Resumed from step {start}", flush=True)

    # Seed subsequent randomness using the step. The fresh model's initial weights were
    # already created above.
    torch.manual_seed(42 + start)
    # Count all parameter values and print the total in millions along with the device.
    print(f"{sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters on {DEVICE}", flush=True)
    # Turn on training behaviour, including dropout.
    model.train()

    # This helper captures the model and optimizer for the current run.
    def save(step):
        # Save enough state to continue training or load the weights for generation.
        torch.save(
            {
                # Store the learned parameters under the same key the exporter reads.
                "weights": model.state_dict(),
                # Keep the optimizer history for the next training session.
                "optimizer": optimizer.state_dict(),
                # Keep the mixed-precision scaler state alongside it.
                "scaler": scaler.state_dict(),
                # Record how many steps have already run.
                "step": step,
                # Save the exact mapping from output indices back to characters.
                "vocab": vocab,
            },
            # Write to the requested checkpoint path, replacing an older checkpoint there.
            checkpoint,
        )

    # Start after the saved step and include the requested final step.
    for step in range(start + 1, steps + 1):
        for group in optimizer.param_groups:
            # Apply this step's learning rate to each parameter group in AdamW.
            group["lr"] = lr_at(step, steps)
        # Clear gradients from the last update before computing new ones.
        optimizer.zero_grad(set_to_none=True)
        # Score one random batch of training windows.
        loss = loss_on(model, train_data)
        # Backpropagate the scaled loss to compute gradients for the weights.
        scaler.scale(loss).backward()
        # Undo the scaling before measuring the gradient norm.
        scaler.unscale_(optimizer)
        # Limit the combined gradient norm to 1.0 so a large gradient has less influence.
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        # Let the scaler run the optimizer update, skipping it if scaled training produced
        # non-finite gradients.
        scaler.step(optimizer)
        # Adjust the scale for the next update.
        scaler.update()

        # Report the first step of this session, each evaluation interval and the last step.
        if step == start + 1 or step % EVAL_EVERY == 0 or step == steps:
            # Print this batch's training loss alongside the average from the held-out text.
            print(f"Step {step:5d}  train loss {loss.item():.3f}  "
                  f"validation loss {validate(model, val_data):.3f}", flush=True)
        # Save at the checkpoint interval and at the end of the run.
        if step % SAVE_EVERY == 0 or step == steps:
            save(step)

    # Show the checkpoint path, then try the user's prompt with the weights now in memory.
    print(f"\nSaved {checkpoint}\n")
    print(generate(model, vocab, prompt))


# I can import MiniGPT from this file without starting the command-line training code.
if __name__ == "__main__":
    # Set up the command-line options.
    parser = argparse.ArgumentParser()
    # Steps is the target total, including any steps already saved.
    parser.add_argument("--steps", type=int, default=5000, help="total steps; rerun to resume")
    # This is the opening text to continue after training or in generation mode.
    parser.add_argument("--prompt", default="First Citizen:")
    # Passing --generate selects generation from a saved checkpoint.
    parser.add_argument("--generate", action="store_true")
    # By default I read or write model.pt in the current folder.
    parser.add_argument("--checkpoint", default="model.pt")
    # Read the options from the command line.
    args = parser.parse_args()

    # In generation mode the checkpoint supplies both the weights and the vocabulary.
    if args.generate:
        # Load the saved state on the available device.
        saved = torch.load(args.checkpoint, map_location=DEVICE, weights_only=True)
        # Build the architecture with the saved number of characters.
        model = MiniGPT(len(saved["vocab"])).to(DEVICE)
        # Fill the model with the checkpoint parameters.
        model.load_state_dict(saved["weights"])
        # Print the prompt and its sampled continuation.
        print(generate(model, saved["vocab"], args.prompt))
    else:
        # For training, I require at least one requested step.
        if args.steps < 1:
            parser.error("--steps must be at least 1")
        # Start or resume training with the selected options.
        train(args.steps, args.prompt, args.checkpoint)
