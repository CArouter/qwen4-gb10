# Qwen4-35B-A3B on one GB10

**One small machine on a desk, dozens of people to serve, a model that started too slow. This is how we made it write code 1.6 times faster, and what we learned on the way.**

A GB10 (NVIDIA DGX Spark and its siblings) is a box 15 cm wide. We wanted one to serve dozens of people with Qwen4-35B-A3B: a model that reads documents of 200,000 tokens, looks at images, calls tools and reasons before it answers. To fit such a machine and run fast, a model has its numbers shortened, here mostly from 16 bits to 4. In NVFP4, the 4-bit build NVIDIA published, it wrote 56 tokens a second for one person, and 67 once we had set one engine option. The model it had to replace, Qwen3.6-35B-A3B, wrote 123.

Twelve hours after the first test of this campaign, Qwen4 wrote code 1.6 times faster than those 67 tokens a second, and other text 1.3 to 1.6 times faster. It went into service at [CArouter](https://carouter.ai). The engine, the program that runs the model and answers requests, is the open-source [vLLM](https://github.com/vllm-project/vllm) without a single patch. The gain comes from four choices, each measured on its own.

This page is the whole road: the question, the bets we wrote down before testing, what the machine answered, the ideas that failed. If you own a GB10, two commands run the result. If you work on another model, the method may serve you as well.

| Tokens written per second, all requests together | 1 request | 4 requests | 14 requests |
|---|---|---|---|
| Where we started: NVIDIA's NVFP4 build and its own draft | 67 | 173 | 369 |
| **Where we arrived: this repository** | **111** | **280** | **571** |
| Qwen3.6-35B-A3B, the model it replaced, as we served it | 123 | 272 | 486 |

*Writing code at temperature 0.7. A token is a word or a piece of one. A draft is a tiny model that guesses the next tokens for the large one to check ([second choice](#2-a-draft-that-guesses-four-tokens-at-once)).*

*The first row already has the one option we mention above, an output head in 4 bits for the draft. Without it, the build as published wrote 56 tokens a second for one request and 343 for fourteen, on vLLM 0.36.0rc2, where the option gave 66 and 374. Each row was measured on a different GB10: the same setup on two of them differed by 2 to 3%. Qwen3.6 ran on vLLM 0.32.0, the release our server used, and Qwen4 on the nightly pinned below.*

**Contents:** [Run it](#run-it) · [What one machine does now](#what-one-machine-does-now) · [One number rules the machine](#one-number-rules-the-machine) · [The rules we set ourselves](#the-rules-we-set-ourselves) · [Four choices](#four-choices) · [Filling the machine](#filling-the-machine) · [Did we break the model?](#did-we-break-the-model) · [What the old model taught us](#what-the-old-model-taught-us) · [What we predicted, what we found](#what-we-predicted-what-we-found) · [Dead ends](#dead-ends) · [The gap we know we have](#the-gap-we-know-we-have) · [What we would try next](#what-we-would-try-next) · [Repeat the measurements](#repeat-the-measurements) · [Credits](#credits-and-licences)

## Run it

You need a GB10 with Docker, about 70 GB of free disk and about 65 GB of free memory. We tested NVIDIA drivers 580.178.04 and 580.196.07. Clone this repository, then run both commands from its folder:

```sh
docker run --rm -v "$PWD:/repo" -v "$PWD/models:/models" --entrypoint sh \
  vllm/vllm-openai:nightly-aarch64@sha256:2f03ea8b4f2fa5157fb1dbfeb15a3e9aee3714a425c9718e1c197fd8d7f07536 /repo/prepare.sh /models
./serve.sh models 8000
```

`prepare.sh` downloads the two checkpoints at pinned revisions and prepares the output head (the [third choice](#3-an-output-head-in-4-bits) below). `serve.sh` starts the server on `127.0.0.1:8000` and keeps the terminal. It offers a window of 262,144 tokens, up to four images a request, tool calls and 14 requests at a time. The first start compiles for several minutes; the `qwen4-gb10-cache` volume keeps the result for the next ones.

The server is ready when `curl http://127.0.0.1:8000/health` succeeds. Send your requests to `/v1/chat/completions` with the model name `qwen4-35b-a3b`.

If the server stops while it reserves memory, the page cache is often the cause. Free it with `sync; echo 3 | sudo tee /proc/sys/vm/drop_caches`, then start again.

## What one machine does now

**It serves a crowd.** We kept 14 requests in flight for ten minutes, three times, on two GB10s, with a hard mix: 8,700 tokens to read and 480 to write on average, prompts of up to 250,000 tokens, nothing shared between them. In all, 820 requests completed without an error: about 1,580 an hour, once the time to finish the last long answers is counted. Half of them got their first word within about a second, nine in ten within about 6. The typical answer then came at about 18 tokens a second, faster than people read, and the slowest tenth at 11 or less.

**How many people is that?** If each person sends one request every two minutes, 1,580 an hour is about fifty people. Keep a third of the capacity free for busy moments and it is about thirty-five. This is arithmetic on a synthetic load: we have not tested real people, who pause, read and come back. Their follow-up questions would also reuse the cache, which our load never does.

**It takes in long documents.** At 200,000 tokens the first word comes after 33 seconds. A follow-up question on a conversation of 35,000 tokens gets its first word in 0.7 seconds, against 5.1 the first time.

**It keeps its pace.** One request writes 94 tokens a second at 1,000 tokens of conversation and 78 at 100,000.

![One request: tokens written per second by length of the conversation. Qwen4-35B-A3B goes from 94 at 1,000 tokens to 78 at 100,000. Qwen3.6-35B-A3B goes from 98 to 33 as our server ran it, and from 98 to 77 with two settings changed.](images/02-as-the-conversation-grows.png)

## One number rules the machine

A GB10 has 128 GB of memory, shared by its processor and its GPU. It reads that memory at [273 GB a second](https://docs.nvidia.com/dgx/dgx-spark/hardware.html). Nearly everything in this project follows from that number.

A model writes in steps. At each step the GPU reads the parts of the model it needs, then produces one token or a few. We profiled the final setup: a step for one request takes 25 milliseconds, and a task is running on the GPU 99.5% of that time. Better scheduling had nothing left to give. Two levers remain: **read fewer bytes in each step**, or **keep more tokens from each step**.

Here is what the GPU does during a step:

| Share of the GPU's work | 1 request | 14 requests |
|---|---|---|
| The experts, which each token picks from (4 bits) | 27% | 45% |
| Attention projections and shared experts (8 bits) | 28% | 13% |
| Hyper-connections, small matrices that mix the layers (16 bits) | 13% | 7% |
| Linear-attention states, the running notes of each conversation (16 bits) | 2% | 16% |
| The output head, which scores every possible next token (4 bits) | 8% | 4% |
| Everything else, in dozens of small tasks | 22% | 15% |

This table explains most of what follows. The dense layers (attention, shared experts, hyper-connections and output head) are read once a step, however many people share it. The experts and the running notes grow with every person who joins. A change that delights one user can do nothing for fourteen, and the other way round. We needed both.

It also explains why Qwen4 started so far behind. In NVIDIA's NVFP4 build, each step reads 4.6 GB of dense weights. Qwen3.6 reads 1.7. Qwen4 kept 2.2 tokens a step where Qwen3.6 kept 3.1. More to read, less to show for it.

## The rules we set ourselves

We read first: the engine's source, the model cards, what other owners of this machine had published. Then we ranked thirteen levers, before FP4-Local, DFlash2 or the 16-bit notes, the three you will meet below, had given us a figure. To match Qwen3.6 we needed 1.87 times the speed at one request, 1.65 at four and 1.31 at fourteen. No single lever was expected to get there.

Then we tested, on six GB10s, up to four at a time: 40 hours of machine time, 88 engine starts. Five rules kept us honest.

1. **One idea per start.** Each hypothesis is a small file dropped in a queue, so a new idea never interrupts the campaign.
2. **Write the prediction down first.** A result teaches twice as much when it contradicts you.
3. **Compare like with like.** The same setup completed 193, 237 and 175 requests on three draws of the same traffic. We compare setups on the same draws and treat small gaps as noise.
4. **Set the quality limit before the speed test.** In the answers it writes, a setup may drift from the original 16-bit model by at most 1.25 times what NVIDIA's own NVFP4 build does, run the way the engine runs it by default. We later held fixed texts to the same limit. Two fast ideas were refused: a smaller output head on a community build broke both limits, more layers in 4 bits broke the later one.
5. **Give the old model the same chance.** Whatever we learn goes to Qwen3.6 too. This rule cost us our best headline and gave us our best surprise.

## Four choices

![Tokens written per second on one GB10, all requests together, at 1, 4 and 14 requests. NVIDIA's NVFP4 build with its own draft: 67, 173 and 369. With FP4-Local weights and the DFlash2 draft: 105, 247 and 464. With the output head in 4 bits: 113, 254 and 490. With the running summaries in 16 bits: 111, 280 and 571. Qwen3.6-35B-A3B as our server ran it: 123, 272 and 486.](images/01-four-changes.png)

### 1. Weights that ask less of the memory

NVIDIA's NVFP4 build puts the experts in 4 bits and leaves the other layers a step must read in 16. The arithmetic was tempting: take the attention and the shared experts down to 8 bits, read 1.4 GB less, save 5.1 milliseconds a step. We tried it with a community build, [kenwaylabs' NVFP4-FP8-Attn](https://huggingface.co/kenwaylabs/Qwen4-35B-A3B-NVFP4-FP8-Attn), on the same machine with the same draft. It saved 5.5. From then on we trusted bytes as a compass.

[FP4-Local](https://huggingface.co/nvidia/Qwen4-35B-A3B-FP4-Local) was only days old, and NVIDIA names this machine among its targets. The experts are in 4 bits, the attention, the shared experts and the output head in 8. A large lookup table goes from 8 bits to 4, which is where most of the memory is saved. With the newer version of the model's own two-guess draft, taken from the NVFP4 build, it writes 83, 204 and 415 tokens a second at 1, 4 and 14 requests. The whole engine then takes about 11 GiB less memory.

What we did not expect: this lighter build is also *closer* to the original model than the NVFP4 build as the engine runs it by default. We measured that with [AdrienBrault's kit](https://huggingface.co/AdrienBrault/Qwen4-35B-A3B-NVFP4A16-4o6-FP8-15-24), which compares a server's probabilities with those of the 16-bit model over 25,000 positions. The distance is counted in nats a token, 0 meaning identical probabilities. On written answers FP4-Local sits at 0.048 and the NVFP4 build at 0.065.

The explanation is in what flows into the experts: FP4-Local keeps those numbers in 16 bits, where the other build rounds them to 4 as well. One flag, `--moe-backend marlin`, keeps them in 16 bits there too. The NVFP4 build then comes to 0.042, closer than FP4-Local, and writes 2 to 4% faster than before. FP4-Local remains the faster and the lighter of the two.

### 2. A draft that guesses four tokens at once

A draft is a tiny model that guesses what comes next. The large model checks all the guesses in a single step and keeps those it agrees with. Good guesses are nearly free tokens.

Qwen4 ships with a draft that makes its guesses one after another. [DFlash2](https://huggingface.co/prexon-ai/Qwen4-35B-A3B-NVFP4-DFlash2) guesses a whole block in one small pass. On the same weights and the same machine, four guesses took us to 105, 247 and 464 tokens a second: 26%, 21% and 12% more.

The published results on this machine contradicted each other. [One tester](https://github.com/vllm-project/vllm/pull/72364#issuecomment-7599339125), with five guesses, gained 52% at one request, 7% at four and 28% at eight. [WIVEB](https://github.com/WIVEB/qwen4-35b-a3b-dgx-spark), with seven, saw the gain all but vanish from four requests on: slightly slower or slightly faster depending on the setup. Our tests point to depth:

| Tokens a second on code | 1 request | 4 requests | 14 requests |
|---|---|---|---|
| The model's own draft, 2 guesses | 80 | 198 | 404 |
| DFlash2, 3 guesses | 83 | 212 | 440 |
| DFlash2, 4 guesses | 87 | 220 | 431 |
| DFlash2, 7 guesses | 82 | 187 | 392 |

*Measured on an earlier set of weights, with [RadixArk's draft](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) still in 16 bits.*

A guess only counts if every guess before it was right. Drafting seven at a time, the first was kept 68% of the time, the fourth 20%, the seventh 6%. Meanwhile every guess, kept or thrown away, brings its own work. For a server that sees everything, four is where the curve bends.

How much a draft brings depends on what you write. The same setup keeps 4.7 tokens a step on easy code, 3.0 on a mixed load, 2.4 on English prose and 2.2 on French. Whoever quotes code alone, as our first table does, shows its best side. On prose, one request writes 92 to 96 tokens a second in English and 86 to 91 in French, where Qwen3.6 with the flags we served it with, on the same nightly, writes 104 to 107 and 102 to 105. On a mix of prose and code, four requests write 205 to 213 together (Qwen3.6: 228 to 235) and fourteen write 395 to 412 (397 to 401).

### 3. An output head in 4 bits

The output head is one large matrix: 509 million numbers that turn the model's last thought into a score for each of 248,320 tokens. It is read in full twice a step, once by the draft and once by the model. In 8 bits, that is a gigabyte of reading for every handful of tokens.

vLLM can shrink a head to 4 bits as it loads, provided the checkpoint left it alone. FP4-Local ships it in 8 bits already, so our own notes said it "cannot be re-quantized".

The way round took one small script. Each 8-bit number here is a short fraction multiplied by a power of two, so it fits in a 16-bit number *exactly*: writing the head back in 16 bits loses nothing. The engine then sees a head nobody has touched, and one flag, `--quantization-config.lm_head nvfp4_weight_only`, takes it to 4 bits as it loads. [`head_to_bf16.py`](head_to_bf16.py) does this with Python's standard library and refuses any value it could not write exactly.

Speed went to 113, 254 and 490. This is also the choice that costs some closeness: from 0.048 to 0.053 nats on written answers, still under the 0.065 of the NVFP4 build by default. On fixed texts it goes from 0.022 to 0.031, just inside our limit of 0.033. The same head on the community build of step 1 was as fast and broke the limit. The better weights had left us room to spend.

### 4. Shorter notes for each conversation

Thirty of Qwen4's forty layers use linear attention. In place of rereading the conversation, they keep running notes of it (the *running summaries* of the chart above) and rewrite them at every step. The engine stores these notes in 32 bits.

Alone, a conversation's notes are a detail. With fourteen conversations and four guesses each, by our calculation, the machine reads and writes 5 GB of notes *per step*. Halving them is one flag, `--mamba-ssm-cache-dtype float16`, close to an idea [WIVEB](https://github.com/WIVEB/qwen4-35b-a3b-dgx-spark) had tried before us on the same machine. Four requests went from 254 to 280 tokens a second and fourteen from 490 to 571.

The risk was an error that builds up: a small rounding at every step, thousands of times. We looked for it in documents of 100,000 to 200,000 tokens. Out of 324 questions, the shorter notes lost 11 answers and won 12. Over 12,000 tokens written in a row, nothing drifted.

## Filling the machine

This is the test that matters for a crowd. On a full machine, the long prompts being read slow down everyone who is waiting for words, so gains shrink. On the first draw below, NVIDIA's NVFP4 build as published had completed 216 requests (on vLLM 0.36.0rc2). The setup of this repository completed 260: 1.2 times more.

| Ten minutes, 14 requests in flight: requests completed | Draw 1 | Draw 2 | Draw 3 |
|---|---|---|---|
| Qwen3.6 with the flags we served it with | 193 | 237 | 175 |
| Qwen3.6 with [two flags changed](#what-the-old-model-taught-us) | 224 | 288 | 270 |
| **Qwen4, this repository** | **260** | **290** | **270** |

*All three rows ran on the same vLLM nightly. On 0.32.0, the release we served Qwen3.6 on, draw 1 gave 189, and 206 with the two flags.*

Three things we now know about a busy GB10:

- **Memory traffic fills up long before memory does.** The cache holds 1.39 million tokens in 16 GiB and was at most half full at 14 requests. In an earlier test we cut it in half: the machine completed exactly as many requests.
- **More at once is a trade.** With 24 requests in flight the machine completes 19% more. Each person then waits twice as long for the first word and reads an answer that arrives 41% slower. We stayed at 14.
- **It can share the desk.** With two embedding models and a reranker answering beside it, plus 18 GiB set aside for one more engine, at least 17.8 GiB stayed available and no request failed. Qwen4 then completed 29% fewer requests an hour.

## Did we break the model?

Going faster is easy if nobody checks the answers. Across the campaign we scored 29,812 of them.

| Test | Qwen3.6-35B-A3B | Qwen4, this repository | Beyond chance? |
|---|---|---|---|
| Facts found in documents of 100,000 to 200,000 tokens (144) | 109 | **128** | yes |
| Values followed through their changes in the same documents (144) | 81 | **101** | yes |
| Complete lists from the same documents (36) | 14 | **36** | yes |
| IFEval, precise instructions (541) | **482** | 448 | yes |
| GPQA Diamond, science (198) | 159 | 167 | no |
| BFCL, tool calls (500) | 406 | 398 | no |
| Belebele, reading in French / English (900 each) | 840 / 861 | 846 / 861 | no |
| OCRBench, text in images (1,000) | 899 | 881 | no |
| MMStar, questions on images (1,500) | 1,109 | 1,097 | no |

*IFEval, GPQA Diamond and BFCL with reasoning at its default effort, the others with reasoning off. Both models ran on the same vLLM nightly, Qwen3.6 with the flags we served it with.*

![Documents of 100,000 to 200,000 tokens, share answered correctly. Find a fact: Qwen4 89%, Qwen3.6 76% with or without the two settings. Follow a value that changes: 70%, 56% and 56%. Give a complete list: 100%, 53% with the two settings, 39% without.](images/03-long-documents.png)

**What it wins.** Long documents, clearly. Look at *how* Qwen3.6 misses: in its 22 incomplete lists it never invents an amount. It leaves one out, sometimes two or three. A list with a hole looks exactly like a complete list to the person reading it. Qwen4 gave all 36.

**What it loses.** Precise instructions: a word count, a format, a word to avoid. That gap belongs to the model itself. NVIDIA's own NVFP4 build scores 444 and 462 on two runs, and a lower temperature brings nothing back. If your work depends on exact formats, test it before you switch. A stray Chinese word also slips more often into an answer in another language: 11 answers of 541, against 2.

**What it does with fewer words.** Qwen4 answers the same tool-call questions with a third of the tokens. On 500 image questions with reasoning on, it used a quarter. Fewer tokens is also speed.

**Does the draft change what the model says?** It must not. That can be tested: at temperature 1, a model should write its first choice exactly as often as its own probabilities say. Our first reading was alarming, 119 standard deviations off. The fault was in our test, which misread the order of the engine's list. The second reading, on a setup with seven guesses, was still 3.0 off overall and 6.9 off where the model hesitates. We put that down to words that tie for first place, which have to be counted together. With both faults corrected, a setup with five guesses read 1.7 over 53,281 tokens, inside our limit of 3. We did not run the seven-guess setup again.

## What the old model taught us

Rule five asked us to give Qwen3.6 every improvement that could apply to it. Two of Qwen4's flags did:

```
--kv-cache-dtype fp8 --mamba-ssm-cache-dtype float16
```

At 100,000 tokens of conversation, Qwen3.6-35B-A3B went from 33 tokens a second to 77 (NVIDIA's NVFP4 build on vLLM 0.32.0). It turned out that 8 bits for the conversation cache do more than save memory. The engine's usual attention code, FlashAttention, does not take that format, so it switches to a kernel NVIDIA wrote, shipped in FlashInfer. With that flag alone changed, on the nightly, what 100,000 tokens of conversation add to a step fell from 47 milliseconds to 6 or 7, far more than halving the bytes explains. We had avoided the flag because someone had once reported garbled text with a neighbouring setting. We never saw any.

On short code prompts, those two flags even put the old model ahead of the new one: 126, 293 and 582 tokens a second. Under full load, on the same nightly as Qwen4, it completes 782 requests where Qwen4 completes 820: too close to call. With only two requests in flight it is ahead, 188 completed against 175. Had we compared Qwen4 with the old settings alone, we would have published a lead of 36% and believed it.

We still moved to Qwen4. Speed was a setting. Reading a long document to the end is the model: no flag closed that gap.

If you run Qwen3.6 on a GB10, those two flags are worth a test today. On vLLM 0.32.0, its answers stayed within chance of those the old flags gave on the nightly: IFEval (476 of 541 against 482), GPQA Diamond (153 of 198 against 159) and reading in French (839 of 900 against 840). Check science again if it matters to you: an earlier GPQA Diamond run on the nightly, stopped at 95 questions, had 67 right against 77, a gap beyond chance. The complete run has 74 on those same 95.

The cost is the wait for the first word of a very long prompt. At 200,000 tokens it is 85 seconds against 69 on the nightly, and 90 on 0.32.0.

## What we predicted, what we found

The most useful table of the project.

| What we predicted | What the machine said |
|---|---|
| Matching Qwen3.6 at one request takes 3.6 tokens kept per step. | 3.0 to 3.1. The draft reads the output head too, so shrinking the head paid twice. |
| Head and draft from 16 to 8 bits save 4.7 ms a step at any load. | 5.1, 5.5 and 4.8 ms at 1, 4 and 14 requests. The byte arithmetic at its best. |
| Going from 4 to 7 guesses costs 5 ms a step at 14 requests, by the same arithmetic. | 24 ms. The estimate had left out the running notes, which every guess rewrites: by our calculation, about 10 of the missing 19 ms. We did not break down the rest. |
| 16-bit notes bring 5 to 13% at 14 requests. | 16%. We had counted two guesses a step. We use four, and each one rewrites the notes. |
| The newer version of the model's own draft will matter. | On the same code prompts its second guess was kept 53% of the time in place of 43%. Speed at 14 requests did not move. |
| The conversation cache may be lost on follow-up questions, as an [open report](https://github.com/vllm-project/vllm/issues/68779) says of another model. | It never was. |
| 24 requests at once write a third more, for a fifth less speed each (estimated on pure writing). | 12% more, for 41% less speed each, on a mixed load. |

The pattern: counting bytes is an excellent guide when every byte is counted. On a full machine we undercounted the running notes twice, and part of the gap is still unexplained.

## Dead ends

Each of these looked good on paper. Some looked good on the bench.

| Idea | What happened |
|---|---|
| Take more layers to 4 bits (linear attention and shared experts) | 119 tokens a second for one request, against 105 to 109 without it. Too far from the original on fixed texts, so refused. |
| Withdraw the guesses the draft doubts ([a patch by Alssndr0](https://github.com/Alssndr0/qwen4-35b-a3b-spark-vllm)), with five guesses and 8-bit hyper-connections ([vLLM #72110](https://github.com/vllm-project/vllm/pull/72110)) | A few percent on clean benchmarks at low load, where the 8-bit hyper-connections were still off. Under full load, with them on: 254 and 283 requests completed, against 260 and 290 without. We kept the engine as it comes. |
| Let the engine choose the number of guesses | It refuses to start with this model. |
| Put the conversation cache in 4 bits | 1.6 times the room at the same quality. We never filled the 8-bit one. |
| Raise the reading budget from 4,096 to 4,736 tokens a step, to fit one more block of the cache | 6,910 tokens read a second against 6,892. |
| Ask for one letter in 16 tokens on image questions | Qwen4 scored 587 of 1,500, as if it could barely see. It was explaining first and getting cut off. With room to answer: 1,097. |

## The gap we know we have

- **A development build.** This needs a nightly of vLLM, pinned here by digest. No release runs all of it at the time of writing (December 2026).
- **The window is set to 262,144 tokens, a quarter of the model's 1,048,576.** It matches the model we replaced. We tested this setup on documents of up to 200,000 tokens. The cache has room for 1.39 million, so a longer window may fit: we have not tried it here.
- **Most figures ran once.** Speed at one request goes from 110 to 122 tokens a second between starts of the same setup, because the number of guesses kept varies. The time of a step repeats within 0.2 ms.
- **The number of people is an estimate.** We held 14 requests in flight. Nobody paused, read or came back.
- **The draft test ran with five guesses,** on the patched engine with its cutoff at zero. The four-guess setup served here did not go through it.
- **The long documents are invented ledgers.** They measure exact look-ups, changing values and complete lists. Contracts and novels may behave differently.
- **The test machines ran drivers 580.178.04 and 580.196.07,** with nothing else on them unless we say so.

## What we would try next

- **The experts.** On a full machine they are 45% of the work and already in 4 bits. We expect the next big gain to be there.
- **The hyper-connections in 8 bits,** the day the kernels land in vLLM: a few percent for one to four people, with no loss of quality that we could measure.
- **[DSpine2](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8),** a draft from Tencent whose card puts it ahead of the DFlash2 drafts it was compared with (ours is not among them). lcz479 has an open pull request for it ([vLLM #76908](https://github.com/vllm-project/vllm/pull/76908)). We wrote a second patch to serve with it and have run neither yet.
- **A depth that follows the crowd:** more guesses for one person, fewer for fourteen.
- **SGLang, another open-source engine, with DFlash2.** [sojufx's recipe](https://github.com/sojufx/Qwen4-35B-A3B-NVFP4-DGX-Spark-Recipe) reports 259 tokens a second on code for one request and 685 for four, at temperature 0 on its own prompts. That is well above our figures. We know of none at fourteen.
- **[Alssndr0's full recipe](https://github.com/Alssndr0/qwen4-35b-a3b-spark-vllm).** We tried one idea from it, adapted to our engine. The whole, with its own weights and a modified vLLM, reports 226 tokens a second on code for one request at temperature 1. Its prompts are not ours, and we have not run it.
- **Real people,** with their pauses and their follow-up questions.

If you try one of these, tell us what you find, above all if it contradicts this page.

## Repeat the measurements

With the server running, these scripts repeat part of our measurements:

```sh
U=http://127.0.0.1:8000; M=qwen4-35b-a3b; mkdir -p out
python3 measure/ctx.py $U $M                                   # writing speed from 1,000 to 100,000 tokens of conversation
python3 measure/loadtest.py $U $M 14 600                       # a full machine for ten minutes
python3 measure/long.py $U $M out facts 12 > out/long.jsonl    # facts, changing values and lists in long documents
python3 measure/french.py $U $M out                            # the same questions in French and in English
python3 measure/lossless.py $U $M                              # does the draft change what the model says?
```

`python3 measure/pair.py <folder> <other folder>` compares two runs of `long.py` question by question: give each run its own folder in place of `out`. The lengths in `loadtest.py` are invented, close in average to those of our tests. Compare two setups on the same seed, and expect your totals to differ from ours.

The code speeds of the first table, OCRBench and MMStar have no script here yet. The distance to the 16-bit model comes from AdrienBrault's kit, linked above. IFEval, GPQA Diamond and BFCL are those of [Inspect Evals](https://github.com/UKGovernmentBEIS/inspect_evals). [`results/summary.json`](results/summary.json) holds the figures we kept, setup by setup.

## Credits and licences

We assembled this; many people made it possible. Qwen built the model. NVIDIA made the FP4-Local weights. RadixArk published the first DFlash2 draft for this model, and the miners of prexon-ai's network trained it further into the one we use. All three are under Apache 2.0 on their cards in December 2026. AdrienBrault's kit let us measure in minutes how far a build sits from the original. WIVEB, Alssndr0 and [kenwaylabs](https://huggingface.co/kenwaylabs/Qwen4-35B-A3B-NVFP4-FP8-Attn) published their work on this model before us, limits included. The vLLM contributors tuned kernels for a chip few people own, and three other open projects do most of the computing here: Marlin runs the experts, FlashInfer the 8-bit layers, Humming the output head.

No weights are included here. The code of this repository is under Apache 2.0.
