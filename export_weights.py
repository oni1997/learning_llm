# I use argparse so I can choose the checkpoint and export folder from the terminal.
import argparse

# I use JSON for the model settings because my Go server can read it directly.
import json

# Path handles the file and folder paths.
from pathlib import Path

# I use PyTorch to load the trained weights and check the model's output.
import torch

# This is the same MiniGPT class I used when training the model in Colab.
from mini_llm_gpu import MiniGPT


# Set up the arguments I can pass when I run this script.
parser = argparse.ArgumentParser()

# I have to tell the script which checkpoint to export, for example model-2500.pt.
parser.add_argument("--checkpoint", required=True)

# This is where the files will go. If I leave it out, the script uses export/.
parser.add_argument("--out", default="export")

# My Shakespeare model used 6 attention heads. This value gets written to meta.json.
# It needs to match training because the weight shapes alone don't tell me the head count.
parser.add_argument("--heads", type=int, default=6)

# I use this opening line to check later that Go and PyTorch give me the same scores.
parser.add_argument("--prompt", default="First Citizen:")

# Read the arguments I actually passed in.
args = parser.parse_args()


# Load the checkpoint onto the CPU so I can export it even without a GPU.
# weights_only=True restricts what PyTorch can load. The saved dictionary still includes the vocab.
saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)

# I need the trained parameters and the characters in their original order.
# The position of each character in vocab is the ID my model learned for it.
weights, vocab = saved["weights"], saved["vocab"]


# tokens.weight has one row per character. The number of columns is the model width.
width = weights["tokens.weight"].shape[1]

# positions.weight has one row per position. My model has 256, so its context is 256 characters.
context = weights["positions.weight"].shape[0]

# A name like "blocks.layers.5.norm1.weight" gives me "5" at index 2 after splitting on ".".
# The layers start at 0, so the largest layer index plus 1 gives me the layer count.
layers = 1 + max(int(k.split(".")[2]) for k in weights if k.startswith("blocks.layers."))


# weights.bin is just a sequence of numbers, so the order I write them in matters.
# I start with the character embeddings and then the position embeddings.
names = ["tokens.weight", "positions.weight"]

# Go through the transformer blocks in the same order the model uses them.
for i in range(layers):
    # For the first block this gives me "blocks.layers.0.".
    prefix = f"blocks.layers.{i}."

    # Add the full names for this block. Each name points to a tensor in the checkpoint.
    names += [prefix + n for n in (
        "norm1.weight",           # Scale for the layer normalization before attention.
        "norm1.bias",             # Offset for that same normalization.
        "self_attn.in_proj_weight",  # Combined weights that produce the queries, keys and values.
        "self_attn.in_proj_bias",    # Biases for those three projections, in the same order.
        "self_attn.out_proj.weight", # Mixes the attention heads' outputs back into the model width.
        "self_attn.out_proj.bias",   # Bias for the attention output.
        "norm2.weight",           # Scale for the normalization before the feed-forward network.
        "norm2.bias",             # Offset for that normalization.
        "linear1.weight",         # Expands each position from 384 values to 1,536 in my model.
        "linear1.bias",           # Bias for the expansion.
        "linear2.weight",         # Projects the 1,536 values back down to 384.
        "linear2.bias",           # Bias for that projection.
    )]

# After the last block I need the final normalization, then the output layer.
# The output layer gives me one score for each possible next character.
names += ["blocks.norm.weight", "blocks.norm.bias", "output.weight", "output.bias"]


# Turn the output folder argument into a path.
out = Path(args.out)

# Create the folder and any missing parent folders. An existing folder is fine.
out.mkdir(parents=True, exist_ok=True)

# I keep each tensor's name and shape here so Go knows how to read the binary file.
tensors = []

# Open weights.bin in binary write mode. Running this again replaces the previous file.
with open(out / "weights.bin", "wb") as f:
    # Write one tensor at a time in the order I set above.
    for name in names:
        # Get the tensor by name and convert its values to 32-bit floats.
        # contiguous() puts the values in order in memory before I convert to NumPy.
        # "<f4" means little-endian, 4-byte floats, which is the format my Go reader expects.
        array = weights[name].to(torch.float32).contiguous().numpy().astype("<f4")

        # Write the actual numbers as bytes. The tensor name and shape go in meta.json.
        f.write(array.tobytes())

        # Record the shape so Go can tell where this tensor ends and the next one starts.
        tensors.append({"name": name, "shape": list(array.shape)})


# Build the Python model again using the same architecture settings as training.
# This uses the settings in mini_llm_gpu.py. Passing --heads above only changes the metadata.
model = MiniGPT(len(vocab))

# Put my trained weights into the model.
model.load_state_dict(weights)

# Switch off training behaviour such as dropout before getting the reference scores.
model.eval()

# Map each character back to its original number using the saved vocabulary order.
encode = {char: i for i, char in enumerate(vocab)}

# Convert the prompt to character IDs. The outer brackets make this a batch of one prompt.
ids = torch.tensor([[encode[char] for char in args.prompt]])

# I only need a prediction here, so PyTorch can skip tracking gradients.
with torch.inference_mode():
    # The output has dimensions [batch, position, character].
    # [0, -1] selects the first prompt and its last position. That gives me the scores
    # for the character that comes next. tolist() makes them easy to save as JSON.
    logits = model(ids)[0, -1].tolist()


# Put together everything my Go server needs to interpret weights.bin and check its output.
meta = {
    # The model dimensions Go uses when running the forward pass.
    "width": width, "layers": layers, "heads": args.heads, "context": context,

    # The character list and the ordered description of the tensors in the binary file.
    "vocab": vocab, "tensors": tensors,

    # Go runs this same prompt and compares its next-character scores with these ones.
    "reference": {"prompt": args.prompt, "logits": logits},
}

# Save the metadata as UTF-8 JSON. ensure_ascii=False keeps non-ASCII characters readable.
(out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")


# Multiply the dimensions of each tensor to get its number of values, then add them all up.
total = sum(torch.Size(t["shape"]).numel() for t in tensors)

# Print a summary so I can check what I exported. Each float takes up 4 bytes.
print(f"Exported {len(tensors)} tensors, {total:,} floats "
      f"({total * 4 / 1e6:.1f} MB), width={width} layers={layers} "
      f"heads={args.heads} context={context} vocab={len(vocab)}")