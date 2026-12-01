# MiniGPT from scratch

I built this in my own time because I wanted to understand what happens between typing a prompt and seeing the next character appear. I trained a small transformer on Shakespeare in Google Colab, exported the weights, and ran the same model on my laptop with a Go server.

One of my prompts was `how the earth`. A few words later the model started a new line of dialogue for `CLARENCE:`. The speaker names and line breaks looked familiar even when the sentences wandered. That helped me understand what the training objective actually rewards: predicting the next character.

## Try the model

Go 1.22 or later is sufficient. From the repository root, run

```bash
go test -v ./...
go run .
```

Open http://127.0.0.1:8080 and enter an opening line. The page streams 120 new characters. Stop cancels the request. For a standalone executable, run `go build -o mini-go .` and keep the model directory alongside it, or pass `-model /path/to/export`.

## Stream a continuation

```bash
curl -sS -N -w '\n' http://127.0.0.1:8080/generate \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"First Citizen:","count":100,"temperature":0.8}'
```

The plain-text response contains only newly generated characters. Count accepts 1–512. Temperature accepts 0–5, with 0 selecting the most likely character. Unsupported characters return HTTP 400. The server accepts two concurrent generations.

## What changing the temperature did

I tried the same opening, `First Citizen:`, at three temperatures.

| Temperature | What I saw |
| ---: | --- |
| 0 | “The state of the world of the world,” followed by several variations on “the sea.” Picking the most likely character each time produced a repeating rhythm. |
| 0.8 | The model introduced `LADY CAPULET:` and started a new speech. The dialogue had the shape of a play even when the sentences were hard to follow. |
| 5 | Digits, capitals, and punctuation appeared inside words. With probability spread more evenly across characters, the model frequently sampled characters that were unlikely in context. |

## Model and verification

The export contains 78 little-endian float32 tensors for a width-384, six-layer, six-head pre-norm transformer. Each generation gets its own key/value cache. After 256 characters, learned absolute positions require recomputing the shifted window to reproduce the Python generator. Longer continuations therefore slow down. Startup checks the final-position logits for the exported reference prompt against PyTorch, with a maximum absolute error tolerance of 0.001. Run `go run . -verify` to perform just this check.

## Train it in Colab

Open [the training notebook](notebooks/train.ipynb) in Google Colab with a GPU runtime. Its first code cell lets you upload [the trainer](mini_llm_gpu.py) and [the exporter](export_weights.py). The notebook downloads the Tiny Shakespeare text from [Andrej Karpathy’s char-rnn repository](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare) and saves checkpoints to Google Drive.

I ran two independent experiments. In the 5,000-step run, training loss kept falling while validation loss rose. I used the shorter run for the demo. These are the recorded losses at the **last step** of each run. Validation averages 20 sampled batches, so another run can differ.

| Training steps | Training loss | Validation loss |
| ---: | ---: | ---: |
| 5,000 | 0.993 | 1.576 |
| 2,500 | 1.237 | 1.473 |

To serve your own run, copy the exported `meta.json` and `weights.bin` from the notebook’s Drive export directory into `model/`, then run the Go tests again. The repository includes the 2,500-step inference export so you can try it immediately. The larger training checkpoints stay in Drive.

## What I checked

For the prompt `First Citizen:`, I compared the 65 next-character scores from Go against PyTorch. The largest absolute difference on my WSL run was 0.00000715. That comparison gave me a way to check the implementation independently of whether a generated line sounded convincing.

## Podman and K3s

```bash
podman build -t localhost/mini-go:1 .
podman run --rm -p 127.0.0.1:8080:8080 localhost/mini-go:1
```

For a single K3s node, import the image on that node and apply the service.

```bash
podman save --format docker-archive localhost/mini-go:1 -o mini-go-image.tar
sudo k3s ctr images import mini-go-image.tar
kubectl apply -f deploy/k3s.yaml
kubectl rollout status deployment/mini-go
kubectl port-forward svc/mini-go 8080:80
```

For multiple nodes, push the image to your registry and update the Deployment image. To use the optional APISIX route, set the hostname in deploy/apisix.yaml, point its DNS to your gateway, and apply it in the same namespace as the Service. The template assumes the apisix.apache.org/v2 ApisixRoute CRD is installed. Configure TLS for that host at your ingress when publishing the demo.