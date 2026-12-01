# The Prompt Book

**A 10.8M-parameter MiniGPT trained on Shakespeare in PyTorch and run locally in Go.**

[Run locally](#run-locally) · [How it works](#how-it-works) · [Screenshots](#screenshots) · [Compare temperatures](#one-prompt-three-temperatures) · [Model limits](#model-limits) · [Training and export](#training-and-export) · [Verify the Go model](#verify-the-go-model) · [Deploy](#run-with-podman-or-k3s) · [Credits](#credits-and-license)

![The Prompt Book in a browser after streaming a scene from the opening line “First Citizen:”](docs/images/prompt-book.png)

I typed `how the earth` into a model I’d trained on Shakespeare. A few words later it handed the scene to `CLARENCE:`. The sentence wandered, but the model had picked up the shape of a play. A line ends, a speaker gets a name, and somebody else gets a turn.

I built The Prompt Book to see what happens between typing a prompt and watching the next character appear. I trained the transformer on Google Colab, exported its weights, and implemented the forward pass in Go.

## Run locally

The trained weights are included. With Go 1.22 or later, run this from the repository root.

```bash
go run .
```

Open [The Prompt Book on localhost](http://127.0.0.1:8080). Start with `First Citizen:` and click **Continue the scene**. The page streams 120 new characters. If it cuts a word in half, that’s where the character budget ran out. **Stop** cancels the current request.

For a standalone binary, run `go build -o mini-go .`. The HTML and CSS are embedded at build time. The weights are loaded at startup from `model/` in the working directory, or from the directory passed with `-model`.

### Local inference benchmark

Measured over loopback on an Intel Core i7-10850H in WSL (Linux amd64), using Go 1.26.4 and the included weights. I warmed up the server, then took the median of three sequential requests per length with `First Citizen:` and temperature `0`.

| New characters requested | Time to first character | Throughput after first character |
| ---: | ---: | ---: |
| 120 | 207 ms | 65.9 characters/s |
| 300 | 198 ms | 1.25 characters/s |

Time to first character includes the HTTP request and processing the prompt. Throughput measures how quickly the remaining characters arrive.

In the 300-character request, the median rate was **49.6 characters/s** after character 100 through character 200, and **0.24 characters/s** after character 250 through character 300. By the second interval, the prompt and continuation had filled the 256-character window. Each new character shifts that window and forces Go to rebuild the KV cache.

## How it works

```mermaid
flowchart LR
    Data["Tiny Shakespeare"] --> Train["PyTorch training in Colab"]
    Train --> Export["Export model weights and metadata"]
    Export --> Go["Go transformer"]
    Browser["Browser"] -->|Opening line| Go
    Go -->|Streamed characters| Browser
```

Training happens in Colab. Locally, Go loads the exported model, predicts one character at a time, and streams each new character to the browser.

### Repository map

| File | Where to look |
| --- | --- |
| [`notebooks/train.ipynb`](notebooks/train.ipynb) and [`mini_llm_gpu.py`](mini_llm_gpu.py) | Colab workflow and PyTorch training loop |
| [`export_weights.py`](export_weights.py) | Exports the tensors, vocabulary, and reference scores |
| [`model.go`](model.go) | Loads the tensors and implements the transformer, sampling, and KV cache |
| [`server.go`](server.go) and [`index.html`](index.html) | Streams generation over HTTP and displays it in the browser |

## Screenshots

On a phone-sized screen, the opening line, controls, and generated scene fit in a single column.

<img src="docs/images/prompt-book-mobile.png" alt="The Prompt Book on a mobile screen with a completed scene from Good morrow, my lord." width="340">

<details>
<summary>See streaming and stopped generation</summary>

While the server is writing, the app displays the continuation as it arrives and enables the **Stop** button.

![The Prompt Book in the Writing state, with a partial continuation and an enabled Stop button](docs/images/prompt-book-streaming.png)

After pressing **Stop**, the app keeps the text that already arrived and lets you start again.

![The Prompt Book in the Stopped state, with the partial continuation still visible](docs/images/prompt-book-stopped.png)

</details>

<details>
<summary>See how the app handles an unsupported character</summary>

The model can only accept characters from its training vocabulary. If you include an emoji, the app shows which character it rejected so you can edit the prompt and try again.

![The browser shows a validation error identifying the unsupported theater masks emoji in the opening line](docs/images/prompt-book-validation.png)

</details>

## One prompt, three temperatures

I sent `First Citizen:` to the local API at three temperatures. These are excerpts from 160-character continuations.

**Temperature 0 · Greedy**

```text
The state of the world of the world,
And the sea of the sea of the seasons,
The season of the sea of the sea,
```

The highest-scoring character wins at each step. Running the same prompt twice produced identical output.

**Temperature 0.8 · Sampled**

```text
We are nothing said, to harm the sun,
Find victorious many of more lets it.

First Murderer:
How cry me at this face with words rain wounds;
```

This run introduced a new speaker. Sampling means the exact continuation can change between requests.

**Temperature 5 · Sampled**

```text
z
dMePQ NaO:ttsh&UN'roxEtxdl'v!G$T3:hqueaowNQuLB3uKhUucVI.nk!Hwen? shbeatK
```

At this temperature, punctuation and unlikely letter combinations appear throughout the line.

Try the same prompt at all three temperatures from a second terminal.

```bash
for temperature in 0 0.8 5; do
  printf '\nTemperature %s\n' "$temperature"
  curl -fsS -N -w '\n' http://127.0.0.1:8080/generate \
    -H 'Content-Type: application/json' \
    -d "{\"prompt\":\"First Citizen:\",\"count\":160,\"temperature\":$temperature}"
done
```

![An actual local curl request and the plain-text continuation returned by the generation endpoint](docs/images/generate-api.png)

The response contains just the continuation. `count` accepts 1–512 new characters and `temperature` accepts 0–5. An empty prompt or an unfamiliar character returns HTTP 400. Two generations can run at once. A third simultaneous request gets HTTP 429.

## Model limits

The model predicts one character at a time from the 65 characters in its vocabulary. Its context is the most recent 256 characters, including the prompt and whatever it has written so far. Earlier text drops out as the scene grows. The API returns an error if the prompt contains a character outside the vocabulary.

A sampled continuation can pick up the form of a play and still lose the sense of a line. For example, the exported run introduced `FRIAR LAURENCE:` and followed it with “O Capulet, would he had to say hope the king.” [Training notebook](notebooks/train.ipynb)

## Training and export

I trained both runs in a Google Colab Python 3 runtime with an NVIDIA T4 GPU. The model saw 256 characters at a time. At each position its job was to predict the character one place to the right. I used the first 90% of Tiny Shakespeare for training and the remaining 10% for validation.

![Training and validation loss for the independent 2,500-step and 5,000-step runs. Validation loss turns upward in the longer run, and the exported checkpoint is marked at 1.473.](docs/images/training-loss.png)

The chart uses [logged evaluations from step 250 onward](notebooks/train.ipynb). Both runs started near 4.3 loss at step 1, so the chart starts at step 250 to make the later divergence easier to see. The two panels use different vertical scales.

| Independent run | Final training loss | Final validation loss |
| --- | ---: | ---: |
| 5,000 steps | 0.993 | 1.576 |
| **2,500 steps · used in the demo** | **1.237** | **1.473** |

In the 5,000-step run, validation loss reached its lowest logged value of **1.474 at step 2,250**, then rose to **1.576** while training loss fell from **1.170 to 0.993**. That widening gap is consistent with overfitting. I exported the final checkpoint from the independent 2,500-step run, which finished at **1.473** validation loss, near the best logged value for the longer run. Each validation reading averages 20 sampled batches.

<details>
<summary>Train and export your own model in Colab</summary>

1. Open the [training notebook](notebooks/train.ipynb) in Colab and select a Python 3 runtime with a T4 GPU. Use its upload cell for [mini_llm_gpu.py](mini_llm_gpu.py) and [export_weights.py](export_weights.py).
2. Run the data download and Google Drive cells. The notebook uses [Tiny Shakespeare from Andrej Karpathy’s char-rnn repository](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare).
3. Run the 2,500-step training cell, then the export cell. The 5,000-step experiment is optional. To start fresh, choose a new checkpoint filename and give that same filename to the exporter. An existing checkpoint resumes from its saved step.
4. Copy the exported `meta.json` and `weights.bin` into `model/`, then run `go test -v ./...`. The larger training checkpoints can stay in Drive.

![Colab downloading Tiny Shakespeare and mounting Google Drive](docs/images/colab-setup.png)

![The 2,500-step run, a sample scene and the export of 78 tensors](docs/images/training-and-export.png)

</details>

## Verify the Go model

A convincing line of Shakespeare wouldn’t tell me if I’d read the weights correctly. So the exporter also saves the **65 raw next-character scores** that PyTorch produces for `First Citizen:`. At startup, Go runs the same prompt and compares every score. On my WSL run, the largest absolute difference was **0.00000715** against a tolerance of **0.001**. Run the reference check and the Go tests locally.

```bash
go run . -verify
go test -v ./...
```

![Terminal showing Go verifying all 65 logits before starting the local server](docs/images/go-verification.png)

The [Go model](model.go) reads 78 little-endian float32 tensors. They hold the parameters for a six-layer, six-head transformer with a width of 384 and normalization before each attention and feed-forward operation.

### What I learned

- **Compare logits before sampling.** Matching all 65 PyTorch scores gave me a direct check on the Go forward pass. The sampled text can vary between runs.
- **Rebuild the KV cache when the context window shifts.** Once the 256-character window moves, the remaining characters get new absolute positions. Go rebuilds each request’s cache at that point, which can slow down long continuations. The [shifted-window test](model_test.go) uses a four-character context and compares each greedy prediction with a fresh calculation.

## Run with Podman or K3s

<details>
<summary>Build and run the container locally</summary>

```bash
podman build -t localhost/mini-go:1 .
podman run --rm -p 127.0.0.1:8080:8080 localhost/mini-go:1
```

Open [the local demo](http://127.0.0.1:8080). If the Go server is already using port 8080, stop it first or publish a different host port.

</details>

<details>
<summary>Deploy to a single K3s node</summary>

Save the image and import it on the node where the Pod will run.

```bash
podman save --format docker-archive localhost/mini-go:1 -o mini-go-image.tar
sudo k3s ctr images import mini-go-image.tar
kubectl apply -f deploy/k3s.yaml
kubectl rollout status deployment/mini-go
kubectl port-forward svc/mini-go 8080:80
```

For multiple nodes, push the image to your registry and update the image in the [Deployment](deploy/k3s.yaml). To expose the demo through APISIX, set your hostname in the [route template](deploy/apisix.yaml), point its DNS to the gateway, configure TLS at the ingress, and apply the route in the Service’s namespace. The template uses the `apisix.apache.org/v2` ApisixRoute CRD.

</details>

## Credits and license

The model trains on Tiny Shakespeare, a collection of William Shakespeare’s text distributed through Andrej Karpathy’s char-rnn repository. [Dataset source](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare)

This repository currently specifies no license for the project code or the included model weights.
