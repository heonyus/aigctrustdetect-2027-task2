# Team dalkom: AIGCTrustDetect@COLING 2027, Shared Task 2

Code, logs and documentation of our final submission to Shared Task 2 (archaic texts, label 0 human-written, 1 LLM-generated). Four classifiers trained on the official training file give a score; a language model, called through its API, reads the same text and gives a probability; a fixed formula makes the label. The method, the order of our decisions and the known weaknesses are described in [technical_report.pdf](technical_report.pdf).

| Part | Model | Exact version and settings |
|---|---|---|
| Qwen a, Qwen b | [Qwen/Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base) with LoRA, rank 16 | revision `ea980cb0a6c2ae4b936e82123acc929f1cec04c1`; a: plain recipe, b: variety recipe; reads the raw and the normalised text |
| mmBERT a, mmBERT b | [jhu-clsp/mmBERT-base](https://huggingface.co/jhu-clsp/mmBERT-base), all weights trained | revision `c5955035435e2bf121cde7f3c8863ef52ff35d82`; a: plain, b: variety; reads the normalised text |
| Reader | `claude-opus-5-6` (Anthropic) | Claude Code 2.1.354 (`claude -p`), effort `high`, no tools, one text per call |
| Instruction of the reader | four known languages: `639cc83803c6` | first 12 characters of the SHA-256 of instruction, message form, model id and effort; in clear text in `api_logs/instructions/` |
| | Sanskrit: `98ee271635a2` | the same text, only the list of languages also names Sanskrit |

| Language of the text | Score *d* of the classifiers | Label 1 if |
|---|---|---|
| Arabic, Ancient Greek | mean of all four, minus the cut (-.12, -.06) | *d* + 4 (*p* - .3) > 0 |
| Classical Chinese, Latin | mean of Qwen a and b, minus the cut (-.13, -.02) | *d* + 4 (*p* - .3) > 0 |
| Sanskrit (no training texts) | not used | *p* > .5 |

*p* is the answer of the reader: the probability, from 0 to 1, that a language model wrote the passage.

The repository holds no text file of the task and no weights. The answers of the reader are left as we received them, and they quote words and phrases of the passages (section 9).

## 1. Setup

| Step | Hardware we used | Software |
|---|---|---|
| Training and scoring of the Qwen pair, all runs for the choices | hosted notebook, two NVIDIA Tesla T4 (one process per card) | Python 3.13, `transformers` 5.27.1 |
| Training of the mmBERT pair (two sessions each, together 1,124 and 1,063 minutes of training) and its scoring | hosted notebook, 4 virtual processors, no GPU | the same |
| Reader | Claude Code 2.1.354 on a laptop | |
| Labels, choices, checks | the same laptop (Apple silicon) | Python 3.14.7, NumPy 2.4.2, scikit-learn 1.9.0 |

The notebooks were private and downloaded both official files from the task page. `transformers` was the only version we pinned. The logs do not print the version of PyTorch; other runs of ours on the same notebook image in the same days printed 2.11.0 (CUDA 13.0 with a GPU, CPU build without).

Sections 2, 6 and 7 need only a CPU and `pip install numpy scikit-learn`; training and scoring need `pip install -r requirements.txt`. All commands run in the folder of this README; the blocks are written for bash. The official files come from the task page:

```bash
mkdir -p data/train data/test
B=https://nlp2ct.github.io/COLING-2027-Workshop-AIGCTrustDetect/shared-tasks
curl -L -o data/train/2_train.json $B/2_train.json
curl -L -o data/test/2_test.json $B/2_test.json
```

| File | SHA-256 |
|---|---|
| `2_train.json` | `260d503c5e1451f6964c25df2071ce88b66c76aa31de96c63c2bb44c3ba61840` |
| `2_test.json` | `45d9d3d405680b63881de039e69f568f1f0035aa04a0d2f85699f5fecb4c6d4e` |

The scripts stop if a file has another hash.

## 2. (a) The submitted file again

```bash
python src/rebuild.py
```

This takes a few seconds and calls no model. It starts from the stored scores of the four classifiers (`scores/final`) and the answers of the reader in the API log, and ends with

```
prediction.json is byte for byte the submitted one: True
SHA-256 of prediction.json   aa0bf7be53de66c840ed5d4b25348524fcd10fd5e3222fb2d2aa4249d02041b8
SHA-256 of the ZIP file      e421e68527199d6498dbdb356b18d32b38aba1b8a5f57f7af902cb2a9fb52ab6
```

The second value is that of the ZIP file we uploaded (submission 1183755). Both files are also in `submission/`. We got the same ZIP file with Python 3.9 to 3.14 and zlib 1.2.12; another zlib may pack the same `prediction.json` into other bytes, and the script then says so.

## 3. (b) Scoring the test file with the four trained models

This needs our weights: `qwen_a.pt` and `qwen_b.pt` (LoRA matrices and classification head), `mmbert_a.pt` and `mmbert_b.pt` (all weights). They are too large for this repository; the organisers can get them on request through the contact of our registration. Their SHA-256 values are in `weights.sha256` (`shasum -a 256 -c weights.sha256`).

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
QWEN="--model Qwen/Qwen3-1.7B-Base --revision ea980cb0a6c2ae4b936e82123acc929f1cec04c1 --mode lora --views raw,norm"
MMBERT="--model jhu-clsp/mmBERT-base --revision c5955035435e2bf121cde7f3c8863ef52ff35d82 --mode full --views norm --device cpu"
SAME="--window 768 --gc 0 --hold final --seed 2027 --test data/test/2_test.json"

CUDA_VISIBLE_DEVICES=0 python src/t2.py --load weights/qwen_a.pt $QWEN $SAME --variety 0 --out work/new/f_qa
CUDA_VISIBLE_DEVICES=1 python src/t2.py --load weights/qwen_b.pt $QWEN $SAME --variety 1 --out work/new/f_qb
python src/t2.py --load weights/mmbert_a.pt $MMBERT $SAME --variety 0 --out work/new/t_ma
python src/t2.py --load weights/mmbert_b.pt $MMBERT $SAME --variety 1 --out work/new/t_mb

python src/rebuild.py work/new        # labels from these scores, compared with the submitted file
```

Every test text is scored alone. With `--load` nothing is trained; the line `plan` in the logs of the mmBERT scoring runs therefore shows unused default values for training. In our runs the test file took 31.8 and 28.1 minutes for the Qwen models on a T4 and 97.3 and 96.6 minutes for the mmBERT models on processors. `--device cpu` can be left out if a GPU is there.

## 4. (c) Training the four models

Only `2_train.json` is read for training. The Qwen runs score the test file at the end with the model in memory; without `--test …` they only train.

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
QWEN="--model Qwen/Qwen3-1.7B-Base --revision ea980cb0a6c2ae4b936e82123acc929f1cec04c1 --mode lora --lr 1e-4 --micro 6144 --minutes 38 --views raw,norm"
MMBERT="--model jhu-clsp/mmBERT-base --revision c5955035435e2bf121cde7f3c8863ef52ff35d82 --mode full --lr 4e-5 --micro 4096 --epochs 2 --minutes 1320 --session 670 --views norm --device cpu"
SAME="--window 768 --gc 0 --hold final --seed 2027"

# Qwen pair, one card each
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 python src/t2.py $QWEN $SAME --variety 0 --test data/test/2_test.json --out work/new/f_qa
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 python src/t2.py $QWEN $SAME --variety 1 --test data/test/2_test.json --out work/new/f_qb

# mmBERT pair on processors, each in two sessions of at most 670 minutes; the second one goes on from the saved state
OMP_NUM_THREADS=4 python src/t2.py $MMBERT $SAME --variety 0 --out work/new/f_ma_first
OMP_NUM_THREADS=4 python src/t2.py $MMBERT $SAME --variety 0 --out work/new/f_ma --resume work/new/f_ma_first/state.pt
OMP_NUM_THREADS=4 python src/t2.py $MMBERT $SAME --variety 1 --out work/new/f_mb_first
OMP_NUM_THREADS=4 python src/t2.py $MMBERT $SAME --variety 1 --out work/new/f_mb --resume work/new/f_mb_first/state.pt
```

The weights are then `work/new/<name>/weights.pt`; the mmBERT pair is scored with the commands of section 3. If a first session is fast enough to finish, it writes `weights.pt` itself and the second one is not needed.

New training gives similar, not identical weights. The clock was part of the Qwen runs: both ended after 38.0 minutes, a at step 749 of 950 and b at step 893 of 949, and the learning rate falls with the time used.

`python src/split.py` and `python src/final_hold.py` make the folds, the topics and the 50 passages per language that only set the scale of the final models. They gave the stored files `values/split.json` and `values/final_hold.json` again (scikit-learn 1.9.0). `python src/shortcuts.py data/train/2_train.json` prints the formatting traits that the normalisation removes (output in `logs/choices/shortcuts.txt`).

## 5. (d) Asking the reader

One text. `--show` prints the command, the environment and the message without a call:

```bash
python src/ask_one.py --id Latin-12 --show
python src/ask_one.py --id Latin-12
python src/ask_one.py --file passage.txt --language "Ancient Greek"
```

A call needs Claude Code, signed in with your own account, which also pays for it. The command is

```
claude -p --model claude-opus-5-6 --effort high --system-prompt "<instruction>" --tools "" --strict-mcp-config
       --setting-sources "" --disable-slash-commands --no-session-persistence --output-format stream-json --verbose
```

in an empty folder, with the message on standard input: `Language: <name>`, an empty line, and the untouched text between `<passage>` and `</passage>`. Environment variables switch off memory files, attachments and the fallback to another model, and write the complete request and response to a folder. Another version of Claude Code may send other technical parts with a request. The answer ends with the lines `SOURCE: …` and `P: <0 to 100>`.

All texts, up to four calls at the same time, in the order of our run (after section 2, which makes the scores it sorts by):

```bash
export READER=new                      # without it no script makes a call or reads new answers
python src/reader_many.py unseen       # 1,943 Sanskrit texts
python src/reader_many.py zone         # 1,360 texts near the cut
python src/reader_many.py rest         # 3,728 other texts
python src/rebuild.py                  # labels from your own answers in work/reader
```

## 6. (e) The choice of all values

```bash
python src/choose_values.py
```

About 20 seconds, no model, nothing of the test file. It takes the scores of held-out training texts (`scores/c1_*`, `scores/c2_*`, `scores/lolo`, `scores/final/*/scores.npz`) and the answers of the reader on training texts, applies the rules, and prints the 31 chosen values beside those the entry uses: scale of every member, system, cuts, members per language, the cut for Sanskrit without the reader, weight and neutral point of the reader, its use for every text, its threshold for Sanskrit. All 31 are the same. The complete output of every step is in `logs/choices/` and is compared too.

The held-out scores come from these runs, on two T4 (the logs are in `logs/training/`):

```bash
bash run/choice_runs.sh c1                       # generator 2 and one topic per language held out
bash run/choice_runs.sh c2                       # generator 4 and another topic per language held out
bash run/choice_runs.sh leave_one_language_out
READER=new python src/judge.py check values/pick_c2.json      # 269 held-out training texts near the cut
READER=new python src/judge5.py lolo                          # 160 texts of the languages left out
READER=new python src/judge_wide.py ask                       # 94 held-out training texts far from the cut
```

## 7. (f) The API log

```bash
python src/check_log.py             # the table of claims; --show also prints a complete request
python src/restore_log.py           # the complete log again, with the texts of the official files
```

`api_logs/test_texts.jsonl.gz` holds the 7,031 calls for the test texts and `api_logs/training_texts.jsonl.gz` the 546 calls for training texts and set-up, one call per line in the order they were started: set, record id, time, model, effort, instruction, attempt, state, the complete request, the complete response, the messages as they were streamed, usage, and for test texts the final label. Times are Korean time (UTC+9). The first two lines of each file are notes; "second reader" there means the reader, with the classifiers as the first.

**Texts replaced by placeholders.** Where a passage stood in a request there is now

`[[TEXT <official file> | <record id> | <field> | sha256 <hash of the text> | <length> characters]]`

`restore_log.py` puts the texts back from your copy of the official files, checks each text against its hash and length, and compares every restored line with the SHA-256 lists `api_logs/*.sha256`. The result is in `work/`.

**What `check_log.py` shows from the log alone** (26 of 26 checks as claimed):

| | Test texts | Training texts |
|---|---|---|
| Calls, different texts | 7,031, 7,031 | 546, 543 (three invented calls share two ids, two texts were asked again, see below) |
| Attempts, refusals, errors | first attempt always, 0, 0 | first attempt always, 0, 0 |
| Passages per request | 1, that of the record named by the call | 1 |
| Model asked and answering, effort | `claude-opus-5-6`, high | the same; three calls with effort max |
| Tools offered, tool calls, web searches | 0, 0, 0 | 0, 0, 0 |
| Fixed parts of the request | one form per instruction | the same form, see below |
| Final label | equal to `submission/prediction.json` for all 7,031, also when computed again from the last line of the raw answer | |

Fixed parts means the whole request without the passage and the name of the language. So no record id, label, search result or other material went to the model with a text.

Things that are less simple than the table:

- Claude Code writes its version as `2.1.354.xxx`. The last three characters follow the language name (Sanskrit `6dd`, Arabic and Latin `e91`, Greek `ffc`, Chinese `b2f`). The comparison of the fixed parts leaves them out.
- In 48 calls of the first evening (23 December, training and invented texts) Claude Code sent the request twice within about a second, once with and once without a field `thread`. Each of these calls has one answer. No call for a test text did this.
- In 396 test calls and 30 training calls Claude Code left its copy of the response body empty (`null`). The complete answer is then in the streamed messages of the same line (`events`).
- The first instruction (`bb7b4adcc055`) and effort max (`ca19d8ac8bdd`) were tried on invented passages. Two training texts were also asked at effort max; these two answers were set aside unread and the texts asked again at effort high.
- Two calls of the first evening are not in the log: a set-up test with an invented sentence, and a call for a training text that was broken off and made again.
- The reasoning of the model came only as an encrypted signature. The analysis in clear text (at most 150 words) is part of every answer.

**Blanked.** Claude Code adds to every request a short note with the mail address of the account, and ids of device, account, session and prompt; every answer has a message id. These are blanked in the log (`[mail address blanked]`, `[id blanked]`, `msg_[blanked]`). Nothing else was changed. The official texts Sanskrit-16 and Sanskrit-623 themselves contain a mail address; it was sent as part of the text and comes back with `restore_log.py`.

## 8. What is exact and what is only similar when repeated

| Step | Result |
|---|---|
| (a) submitted file, (e) values, (f) checks and restored log | exact |
| Splits | exact with scikit-learn 1.9.0; another version may cluster differently, so the stored files are used |
| (b) scoring with the stored weights | similar: the weights are stored in 16 bit, while the stored Qwen scores come from the model in memory; cards and library versions differ too |
| (c) training | similar: hardware, library versions, and the clock |
| (d) reader | similar: a hosted model does not always give the same answer |

## 9. Limits of this repository

- The answers of the reader quote the passages it judges. Runs of 12 or more characters (Chinese: 6) that also stand in the passage cover 6.4% of the characters of the test texts; the longest is 130 characters long.
- Paths in the logs are those of the notebooks. The name of our notebook account, progress bars and lines about our computer were taken out; one error message was shortened because it showed local paths.

## 10. Files

| Path | Content |
|---|---|
| `submission/` | the ZIP file we uploaded and its `prediction.json` |
| `technical_report.pdf`, `report/` | report and its source (Typst 0.15.1: `typst compile report/technical_report.typ technical_report.pdf`) |
| `src/rebuild.py`, `choose_values.py`, `ask_one.py`, `check_log.py`, `restore_log.py`, `reader_log.py` | the commands of sections 2, 6, 5 and 7; access to the log |
| `src/common.py`, `t2s.json`, `shortcuts.py` | loading, normalisation of the text, Unicode table of simplified Chinese characters; formatting traits of the training file that the normalisation removes |
| `src/split.py`, `final_hold.py` | folds and topics; passages that set the scale |
| `src/t2.py`, `swap.py`, `noise.py` | training and scoring of a classifier; changed formatting for one check; damaged texts (imported, not used by the entry) |
| `src/earlier/` | the versions of `t2.py` that made the runs C1 and C2 |
| `src/lolo.py`, `zero.py`, `lolo_rule.py` | leave one language out, six numbers of an untrained model, the choice for a language without training texts |
| `src/check.py`, `rule.py`, `pick.py`, `ratio.py`, `by_language.py` | error measures, scale, choice of the system, cuts, members per language |
| `src/judge.py`, `judge5.py`, `reader_many.py` | the reader: instruction, call, reading of the answer; Sanskrit; many texts |
| `src/judge2.py`, `judge_wide.py`, `reader_base.py` | choice and checks of the reader's weight and neutral point |
| `src/finish.py`, `reader_file.py`, `make_zip.py` | labels of the classifiers, final labels, the ZIP file |
| `run/choice_runs.sh` | the training runs behind the choices |
| `scores/`, `values/` | scores of the classifiers (ids, numbers, short codes, no texts); chosen values |
| `logs/training/`, `logs/choices/`, `logs/reader/` | training and scoring runs; output of every choice; progress of the reader runs |
| `weights.sha256` | SHA-256 of the four weight files |
| `api_logs/` | the API log, SHA-256 of every line of the complete log, the two instructions |

In the scores, `gen` is the block of 1,000 LLM texts (0 to 4, -1 for human texts), `group` the number of the human passage and `fold` and `topic_held` the held-out parts.

**Changed for the release.** `t2.py` is the program that ran, except for two paths and the words of comments and help texts.

| Change | Scripts |
|---|---|
| comments, help texts and printed words only | `common.py`, `swap.py`, `lolo.py`, `zero.py`, `check.py`, `rule.py`, `pick.py`, `make_zip.py`, `shortcuts.py` |
| also paths | `t2.py`, `noise.py`, `by_language.py`, `reader_file.py`, `earlier/*` |
| also: results go to `work/` and the stored values stay untouched | `split.py`, `final_hold.py`, `ratio.py`, `reader_base.py`, `judge2.py`, `judge_wide.py`, `lolo_rule.py` |
| also: self-tests and branches for candidates that were not chosen are left out | `finish.py`, `judge2.py`, `judge_wide.py`, `lolo_rule.py`, `judge5.py` |
| reads the answers from `api_logs/`; makes calls only with `READER=new`; the switches that paused it for our other programs are left out, and so are the modes for test texts (now only in `reader_many.py`) and for our own export of the log | `judge.py`, `judge5.py`, `lolo_rule.py` |
| written again without the parts that watched our account and our computer | `reader_many.py` |
| new | `rebuild.py`, `choose_values.py`, `ask_one.py`, `reader_log.py`, `restore_log.py`, `check_log.py`, `run/choice_runs.sh` |

After the changes we ran sections 2, 6 and 7 with the results shown there. Old and new `t2.py` gave equal scores for two small stand-in models, trained and tested on a few texts. The versions in `earlier/` and the current `t2.py` build the same training texts for C1 and C2. With a stand-in for the `claude` program, `ask_one.py` sent the instruction and message that stand in the log, and `reader_many.py` asked the same texts in the same order as our run. Scoring with the real weights and new training were not repeated from this folder.
