#set document(title: "Four classifiers and a language model as reader for archaic texts", author: "dalkom", date: datetime(year: 2026, month: 12, day: 28))
#set page(paper: "a4", margin: (x: 2.2cm, y: 1.9cm), numbering: "1")
#set text(font: "New Computer Modern", size: 10pt, lang: "en")
#set par(justify: true, leading: 0.56em)
#set heading(numbering: "1")
#show heading: set text(size: 11pt)
#show heading: set block(above: 1.05em, below: 0.55em)
#show raw: set text(size: 8.5pt)
#show link: set text(fill: rgb("#1a4f8b"))
#show figure.where(kind: table): set figure.caption(position: top)
#show figure: set block(above: 0.95em, below: 0.95em)
#show table: set text(size: 8.6pt)
#show table: set par(justify: false)
#let tab(..a) = table(stroke: none, inset: (x: 5pt, y: 2.6pt), align: left, ..a)
#let top = table.hline(stroke: 0.8pt)
#let mid = table.hline(stroke: 0.4pt)

#align(center)[
  #text(size: 14pt, weight: "bold")[Four classifiers and a language model as reader for archaic texts]
  #v(0.2em)
  Technical report of team dalkom \
  AIGCTrustDetect\@COLING 2027, Shared Task 2 \
  28 December 2026
]

= Summary

Our system has two parts. Four _classifiers_, two Qwen3-1.7B-Base models @qwen with LoRA @lora and two mmBERT-base models @mmbert, were trained on the official training file only. A _reader_, the language model `claude-opus-5-6` called through its API without tools, sees each text once and alone and gives the probability $p$ that a language model wrote it. For Arabic, Ancient Greek, Classical Chinese and Latin a fixed formula joins the score of the classifiers with $p$. For Sanskrit, which has no training texts, the label depends on $p$ alone. There are no hand-written detection rules. Every choice was made on held-out training texts or fixed in advance. No label or score of the test file chose anything; what we knew of that file, and when, is listed in @sec-test. On held-out training texts the reader lowers the error of the classifiers from .0252 to .0024. We do not expect such values on the test file: in 740 test texts the classifiers overrule the reader, and most of these labels are probably wrong (@sec-wrong).

= Data

We used the official training file and no other corpus, and we did not generate, translate or collect texts. The file has 1,000 human passages in each of four languages and, per language, five blocks of 1,000 LLM texts. Every block holds one text for each human passage, so we treat a block as the output of one generator; the file does not say this. The only other resources are general pretrained models and the Unicode 17 tables for normal forms and simplified Chinese characters. We used no model that was pretrained on classical corpora or tuned for detection.

*Formatting.* The classes are formatted differently. Chinese human texts have no quotation marks (0%, LLM texts 80 to 94%) but spaces in their place (92%, LLM texts 1 to 14%). In Arabic, the use of vowel marks and their Unicode form differ between the human texts and some of the LLM blocks. 91% of the Greek and 64% of the Latin human texts begin with a small letter (LLM texts 0 to 7%). Such traces come from the editions and from the way the file was made, and a system that relies on them would fail on other editions. All classifiers therefore read a normalised text: quotation marks, brackets, digits, vowel marks, letter case and traditional character forms are removed or unified by the same rules for every text. The Qwen models also read the raw text.

*Splits.* 423 Greek and 194 Latin passages share 30 or more letters with another passage. Passages with a common run of 40 letters (12 Chinese characters) stay together, and so do a passage and its LLM texts. We made five folds and, with k-means, five topics per language. Two check runs hold out one fold, one topic per language and one block of LLM texts: C1 (block 2) and C2 (block 4, harder topics). All checks below use the texts of the held-out topics.

= Classifiers

#figure(
  tab(columns: (3.4cm, 1fr, 1fr),
    top, table.header([], [*Qwen a, b*], [*mmBERT a, b*]), mid,
    [Base model, revision], [Qwen3-1.7B-Base, `ea980cb`], [mmBERT-base, `c595503`],
    [Trained weights], [LoRA matrices (rank 16) and head], [all],
    [Passes, learning rate], [at most 1, 1e-4], [2, 4e-5],
    [Hardware and time], [one Tesla T4 each; both ended by the clock after 38 minutes (749 and 893 of about 950 steps)], [four virtual processors each; 18.7 (a) and 17.7 (b) hours of training in two sessions, all 1,900 steps],
    [Reads], [raw and normalised text, mean of both scores], [normalised text],
    top),
  caption: [The four classifiers. Common settings: window of 768 tokens, 16 texts per step, seed 2027.],
) <tab-models>

Each model was trained with one setting, without a search. In one pass every human passage is used twice, together with as many LLM texts of the same passage. Half of the training texts are read raw, half normalised. Of the longer texts 60% are cut to a random part of 40 to 100%, and 30% of all texts lose their punctuation; this is the same for both classes. The score of a text is the difference of the two class logits. Test texts are scored one at a time. Model a of each pair was trained in this way. Model b uses a _variety_ recipe: passages of small topics are drawn more often (weight $1\/sqrt("size of the topic")$), texts are cut to 25 to 100%, and in half of them 10% of the tokens are hidden (mmBERT) or left out (Qwen).

= Scale, cuts and members per language <sec-scale>

*Scale.* For each model and language the median score of held-out human texts becomes −1 and that of held-out LLM texts +1. The final models are trained on all passages except 50 per language, which only set this scale. The members of the system are averaged on this scale, and $d$ is the mean minus a cut per language.

*Models.* The deciding number S is the balanced macro-F1 for texts as they are (weight 2), without formatting traces (1) and with the traces of the two classes swapped (1). On C1, S was .9145 for a letter model, .9750 for mmBERT, .9801 for XLM-R-large @xlmr and .9802 for Qwen; .9845 for Qwen with mmBERT, .9840 for Qwen with XLM-R and .9862 for all three. Our rule, written before the scores, asked for a gain of .003 for a second model and for the higher AUC between equal pairs, so Qwen and mmBERT were taken. It did not foresee a third model, which would have added .0017. On C2, S was .9594 for the plain pair, .9504 for the variety pair and .9582 for all four. By the rule all four stay unless a pair is better by .003. The variety recipe did not help by itself.

*Cuts.* The cut has the smallest error on C1 and C2 when every score is moved by a random shift (standard deviation .4), which stands for the unknown distance between our topics and the test texts. The first version weighted both classes equally. After the scores of C2 had been read, we noticed that the official macro-F1 is computed over all texts, so that the class ratio matters, and that the training file has five LLM texts per human text. We then changed the error to the mean of 1 − macro-F1 at the ratios 1:1 and 1:5. With cuts from the other check run this gives a macro-F1 of .9710 instead of .9726 at 1:1 and .9565 instead of .9498 at 1:5. The cuts are −.12 (Arabic), −.06 (Greek), −.13 (Chinese) and −.02 (Latin).

*Members per language.* This choice was made on 25 December at 04:36, _after_ the first complete file had been built, and it departs from the rule fixed before. It rests on held-out training texts only (@tab-members): the four models stay unless the Qwen models alone are better in both checks at both ratios. So Chinese and Latin use the Qwen models alone, with unchanged cuts. By then we had seen how many texts per language our file called LLM; the rule does not use these counts. Against the four models the gain is .0078 on C2 (95% interval .0038 to .0119) and .0016 on C1 (.0005 to .0029), nearly all of it in Chinese on C2. Against the Qwen models alone in all languages it is not beyond chance.

#figure(
  tab(columns: (3.2cm, 2.6cm, 2.6cm, 2.6cm, 2.6cm, 2.2cm), align: (left, center, center, center, center, left),
    top, table.header([], [*C1, Qwen alone*], [*C1, all members*], [*C2, Qwen alone*], [*C2, all members*], [*Used*]), mid,
    [Arabic], [.944 / .957], [.955 / .966], [.956 / .913], [.956 / .917], [all four],
    [Ancient Greek], [.990 / .989], [.996 / .993], [.993 / .993], [.998 / .999], [all four],
    [Classical Chinese], [1.000 / 1.000], [.997 / .991], [.938 / .891], [.914 / .853], [Qwen alone],
    [Latin], [.995 / .986], [.992 / .977], [.991 / .995], [.985 / .991], [Qwen alone],
    top),
  caption: [Macro-F1 of the classifiers at one / five LLM texts per human text, held-out training texts. C1 has one model of each kind, C2 has two.],
) <tab-members>

= Reader <sec-reader>

The reader is Claude Opus 5.6 (`claude-opus-5-6`) in Claude Code 2.1.354, effort `high`. A request holds a fixed instruction, the name of the language and the untouched text of one record. Apart from a technical block that Claude Code adds (@sec-logs) it holds nothing else: no record id, no label, no other passage. No tool, web search or retrieval is offered. The instruction, printed in our repository, asks the model to judge only from the passage and its own knowledge, to weigh recognition, content, language and slips, and to ignore layout and punctuation. The answer is an analysis of at most 150 words, the source if the model recognises the passage, and a number from 0 to 100, which gives $p$. The instruction also says that about half of the passages are authentic. This was our assumption; when we wrote it we knew only the number of test records. What the reader knows of classical literature comes from its own pretraining.

*Rule.* A text is labelled LLM if $d + 2w(p - t) > 0$ with $w = 2$ and $t = .3$. Where the classifiers are very sure ($|d|$ near 1), only a reader that is sure as well ($p$ above .55 or below .05) overrules them.

*Checks.* The rules below were written before the answers were read, and each asked for an error at least a fifth lower in the mean and higher in neither check run. (1) The reader read 269 texts within .5 of the cut, where 80% of the weighted error on C1 lies. There its AUC was 1.000 (C1) and .990 (C2), against .796 and .795 for the classifiers. $w$ and $t$ for one run were chosen on the other, with the same result both times. (2) It read 94 texts farther from the cut, 48 with a wrong label and 46 with a right one. It repaired 39 of the 48 (Chinese 21 of 30, other languages 18 of 18) and spoiled none of the 46, which still allows a rate of about 6% (95% bound). So the formula is used for every text. (3) Check 1 was computed again with the members per language, without new calls. @tab-reader gives the errors. The exact combination of the entry (members per language, final cuts and the reader for every text) was not computed as a whole; checks 2 and 3 cover its two parts.

#figure(
  tab(columns: (8.6cm, 1.6cm, 1.6cm, 1.6cm), align: (left, right, right, right),
    top, table.header([*Weighted error on held-out topics*], [*C1*], [*C2*], [*Mean*]), mid,
    [Classifiers, all members, first version of the cuts], [.0123], [.0380], [.0252],
    [... with the reader within .5 of the cut (check 1)], [.0032], [.0144], [.0088],
    [... with the reader for every text (check 2)], [.0000], [.0047], [.0024], mid,
    [Classifiers, members per language, final version of the cuts], [.0217], [.0402], [.0309],
    [... with the reader within .5 of the cut (check 3)], [.0036], [.0098], [.0067],
    top),
  caption: [Effect of the reader on training texts that the classifiers had not seen. Human and LLM texts have equal weight, and so have the four languages; cuts, $w$ and $t$ come from the other check run.],
) <tab-reader>

*Order in time.* Instruction and settings were fixed on 23 December at 22:26, $w$ and $t$ on 24 December at 03:21, and the rule of check 2 at 03:23. The first test text was sent on 25 December at 23:49. The calls of check 2 ran from 23:47 to 23:55 on that evening, so the first Sanskrit texts were read at the same time. The first test text in one of the other languages was sent on 26 December at 00:48. Before any answer was read, the effort had been lowered from `max` to `high` because of the cost; two answers for training texts at `max` were discarded unread.

= Sanskrit <sec-sanskrit>

1,943 of the 7,031 test texts are in Sanskrit, a language that is not in the training file. We learned this from the test file and then wrote a rule that needs training texts only: each training language in turn is left out and treated as unknown. The error, defined as for the cuts, was .303 for the Qwen models with one cut from the other languages (macro-F1 about .70), .368 for Qwen with mmBERT, .425 for mmBERT and .439 to .667 for three candidates that use statistics of an untrained language model. The reader, with an instruction that differs only by the word Sanskrit in the list of languages, made no error on 160 of these texts (Qwen on the same texts .316). A mix of both was not better, so the reader decides alone with $p > .5$. Our program had first taken the mix because of a tie; this was corrected to the written rule before any test text was sent.

This check has limits. No error in 160 texts still allows about 2%. The reader named the author or work of 72 of the 80 human texts, so it knows these literatures well, and it may know Sanskrit less. None of our checks measures Sanskrit itself.

Two further candidates failed their rules: the open model Gemma 4 26B as reader, and a pair of Qwen3-1.7B models that compares a text with its shuffled copy. Their runs also scored the Sanskrit test texts. We never downloaded or used these scores.

= What looks wrong <sec-wrong>

After the final file had been built and checked, we counted its labels (@tab-final). In 740 texts the file says LLM while the reader says human: Arabic 488, Chinese 242, Greek 7, Latin 3. The opposite case does not occur.

#figure(
  tab(columns: (3.2cm, 2.9cm, 2.9cm, 2.2cm, 3cm), align: (left, right, right, right, right),
    top, table.header([], [*Submitted file* \ LLM / human], [*Reader alone* \ LLM / human], [*Reader* \ *overruled*], [*Changed against* \ *classifiers alone*]), mid,
    [Arabic], [1,405 / 389], [917 / 877], [488], [14.9%],
    [Ancient Greek], [473 / 459], [466 / 466], [7], [18.7%],
    [Classical Chinese], [1,098 / 570], [856 / 812], [242], [16.8%],
    [Latin], [350 / 344], [347 / 347], [3], [13.8%],
    [Sanskrit], [970 / 973], [970 / 973], [0], [11.4%],
    [All], [4,296 / 2,735], [3,556 / 3,475], [740], [14.8%],
    top),
  caption: [Labels of the 7,031 test texts. No true label is known to us.],
) <tab-final>

There are signs that the reader is right in most of these texts. Alone, it divides every language close to one half. This would fit a file made of pairs of one human and one LLM text, like the records of the training file. The classifiers give the label LLM to most of the Arabic texts that it takes for human. There are also signs of doubt, because these texts are unlike the labelled ones. Of the Arabic and Chinese test texts that the reader takes for human, 74% and 69% have $p$ above .10 (labelled human texts: 1 of 69 and 0 of 71), and it names a source for 4% and 0% of them (labelled: 47% and 100%). All 8 labelled Chinese texts with $p$ from .11 to .50 were LLM texts.

The likely reason is our weight. We fitted $w$ and $t$ on held-out passages of the training collection, where the classifiers are strong. On human passages from other works the classifiers are probably wrong with large scores and overrule a reader that is only moderately sure. The weight should have been checked with classifiers that are wrong under such a shift, before the test file was read.

We did not repair this. The finding comes from test texts, and the task forbids to develop or optimise a detector with them. Our estimate for the submitted file is a macro-F1 of about .89 (range .85 to .95), and about .75 (.72 to .82) for the classifiers alone. If the reader were right everywhere the value would be .893, if it were wrong on 5% of its labels .853, and if it were right in only a quarter of the 740 texts .973. These are not measured scores. The estimate from training texts alone, .98 to .995 for the four known languages, does not fit what the test texts show.

= What we knew of the test file, and when <sec-test>

#figure(
  tab(columns: (2.6cm, 1fr),
    top, table.header([*Time (KST)*], [*What became known*]), mid,
    [23 Dec, 15:48], [The file was downloaded after a letter model, a fallback that is not part of the entry, had been frozen. Its program printed the number of records only.],
    [24 Dec, 02:57], [From the ids and labels in the output of that model: the languages of the records and how many texts per language it called LLM. At 03:00 the names of the fields and the pattern of the ids, at 03:05 that language field and script fit in every record. The rule for Sanskrit was written at 03:01.],
    [24 Dec, 07:28], [Token counts, to plan computing time. Because of them the Qwen models were trained for 38 instead of 45 minutes.],
    [24 Dec, 08:42], [Labels per language in a file of the Qwen models, counted when the file was finished.],
    [25 Dec, 04:31], [Labels per language in the first complete file, how many labels differ between our files, how often the four models agree. The members per language were chosen after this, at 04:36.],
    [25 Dec, 23:35], [1,360 of the 5,088 texts of the four known languages lie within .5 of the cut (27%, against 4% on C1 and 9% on C2).],
    [25 Dec, 23:49], [First test text sent to the reader; last one on 26 December at 12:51.],
    [26 Dec, after 12:51], [File built once and checked, then labels counted and the 740 texts of @sec-wrong found. Nothing was changed after that.],
    top),
  caption: [Knowledge of the test file before and after our decisions.],
) <tab-time>

Apart from the reader, nobody has read a test text. We know no true label and no score: the submission page returned 1.0 for a valid format, also for our earlier files (among them submissions 1163732, the Qwen models alone, and 1170436, the classifiers without the reader). Except for the training time, none of the facts in @tab-time enters a rule, a model, a cut, a weight or a threshold.

Three decisions were taken with such facts in view, and we name them for this reason. First, we wrote a rule for Sanskrit because we had seen the languages of the records. Second, we chose the members per language when we had seen label counts of our own file (@sec-scale). Third, we used the reader for the test texts. It had passed its rule on 24 December but was first left out because of the number of calls. When we decided on 25 December to use it after all, we knew the labels per language of our own files and the number of texts near the cut. Its instruction, weight and thresholds stayed as they had been fixed on training texts.

= Logs and reproduction <sec-logs>

The repository (#link("https://github.com/heonyus/aigctrustdetect-2027-task2")) holds the code, the logs of training and choices, the stored scores and the complete log of the reader: 7,031 calls for test texts and 546 for training texts and set-up. Every test text was sent in its own session, up to four sessions at the same time, and answered at the first attempt, without refusal and without tool use. In the public log a placeholder with record id, length and SHA-256 stands for each passage; a script puts the texts back from the official files. The answers are unchanged and quote words and phrases of the passages. The internal reasoning of the model is returned only as an encrypted signature, so the log has the written analysis of every answer but no summary of the reasoning. Claude Code adds a block with the mail address of the account and several ids to every request; we blanked them. Two calls of the first evening, both without a test text, are missing (README, section 7).

`prediction.json` is rebuilt byte for byte from the stored scores and answers, and a second script computes all values of @sec-scale to @sec-sanskrit again. New training and new calls give similar, not identical results: the clock ended the training of the Qwen models, and the reader does not repeat its answers exactly. The weights are not public, but their SHA-256 values are in the repository. The organisers can get them on request through the contact of our registration.

#show bibliography: set text(size: 8.8pt)
#bibliography("refs.yml", title: "References", style: "ieee")
