# Tamil voice duplex

A Tamil and English speech-to-speech agent that answers from uploaded documents. A caller talks,
can interrupt at any time, and hears an answer taken from the documents, or a plain "that is not
in my documents".

This file is the operating guide. How each part works and why is in the docstring at the top of
each module in `duplex/`; measurements are quoted there next to the code they justify.

## What runs

Five systemd user services (they start at boot and restart on failure; unit files are kept in
`ops/systemd/`, installed copies in `~/.config/systemd/user/`):

| Service | Port | What it is |
|---|---|---|
| `tamil-duplex` | 8200 | The voice server: web page, `/ws` audio socket, document upload, search, answer check |
| `tamil-duplex-llm@sarvam-30b` | 8201 | Answering model (llama.cpp, one request at a time) |
| `tamil-duplex-llm@agaram-2.5b` | 8202 | Translator for questions and names |
| `tamil-duplex-tts` | 8220 | Indic Parler voices |
| `tamil-duplex-tunnel` | — | Cloudflare quick tunnel to port 8200 |

It also uses, when it is there, the Qwen3 server of another project on port 8355 for the answer
check. Without it answers are spoken unchecked.

## Everyday commands

```bash
./run.sh status     # the five services and the public URL
./run.sh health     # which parts answer; exit code 1 when callers cannot be answered
./run.sh url        # the current public URL
./run.sh restart    # restart the voice server only (about a minute; the URL does not change)
./run.sh logs       # follow the voice server log
./run.sh check      # six checks that need no model, then the live fault check (about two minutes)
./run.sh start      # enable and start everything
./run.sh stop       # stop and disable everything
./run.sh lock       # set an admin key: changing the documents then needs it
./run.sh unlock     # remove the key again
```

`GET /api/health` returns 200 with one true/false per part (`llm`, `translator`, `voice`,
`answer_check`) and the number of callers talking; it returns 503 when the answering model is down.
Point any uptime monitor at it.

## What a caller gets when something is down

| Down | Effect |
|---|---|
| Answering model | The caller hears "Sorry, I cannot answer right now…"; health returns 503 |
| Answering model hung | The same, after 20 s without a first word |
| Voice server | Tamil answers in the plain built-in voice; English answers shown as text only |
| Translator | Tamil questions over English documents match less well; nothing fails |
| Answer check (port 8355) | Answers are spoken unchecked; a line in the log says so |

## How an answer is checked

1. The search hands the answering model the three best passages (a list passage counts entry by entry; an entry whose name is in the question, such as a character's own line in a list of characters, is always considered).
2. While the answer is written, the checking model (port 8355) answers the same question on its own.
3. Before the first sentence is spoken: if the checking model found no answer, the bot declines. If the
   two answers differ, both models read the passages once more in the opposite order: a reader that
   misread seldom misreads the same way twice, so the answer that is repeated is the one spoken, and
   the bot declines if neither holds up (this adds about a second on the roughly one turn in ten where
   it happens). If the two agree, a yes/no check on the sentence decides, and a rejected answer is
   written once more before the bot declines.
4. Each later sentence is checked too; the answer stops before one the passages do not support. A later sentence of a Tamil answer over English documents is checked in an English translation, and an English one is asked about twice with the passages in either order (about three in four wrong later sentences are stopped, where one in three was before; about one right one in seven is lost with them, where one in twenty was).
5. If the answering model says "not in my documents" although the checking model found an answer, the
   passages are read three more times (the checking model in the other order, the answering model in
   short form in both orders). When the checking model gives its answer again and the answering model
   gives it at least once, it is written out instead of the decline, and that sentence must then pass
   the yes/no check. This is what answers relations asked the other way round from how a list states
   them ("Murugaiyyan: Poonkuzlali's brother", asked "Who is Murugaiyyan's sister?"). It happens on
   about one turn in twenty-five and adds about a second.
6. A name written as a near-miss of a name in the passages ("முருகைய்யன்" for முருகய்யன், "Poonkuzhali"
   for Poonkuzlali) is given the spelling from the document's name list before the sentence is checked
   and spoken. Words that stand in the passages themselves are never changed. When an answer written
   around a second reading that is just a name contains words that are neither the question's nor a
   name (a mangled name is the usual cause), the name alone is spoken.
7. Over Tamil passages (a Tamil answer checked against Tamil text) the checking model's "no" to the
   first sentence stands on its own; elsewhere it stands only if the answering model is itself less
   than 90% sure.
8. When the bot is about to say "not in my documents" (its own decline, or a rejected answer), and the
   search rated further passages a match, the next three are read once; an answer from them is spoken
   only if the checking model does not say no. In a long book this recovers answers that sit in the
   fourth to sixth passage; it adds about 1.4 s to that turn.

Greetings and questions that match nothing in the documents skip all of this: they get a short reply
or the "not in my documents" line.

Every one of these steps can be switched off (see Settings). What still gets through is listed at the
end of `duplex/check.py`'s second-reader notes: mistakes both models make when reading alone.

## Limits on the public endpoints

- Six callers in conversation at a time (`DUPLEX_MAX_SESSIONS`). An open page that has not pressed
  the button does not count. A caller silent for ten minutes is put on hold; a connection on hold
  for an hour is closed.
- Typed questions are cut at 500 characters. Microphone audio that arrives faster than real time,
  or in pieces over 64 KB, is dropped.
- Uploads: PDF, Word, text; 20 MB each; 500 PDF pages (3,000 with bookmarks, see below). PDFs are read by `pdftotext` under a
  memory, time and output ceiling; a Word file that would unpack to more than 100 MB is refused.
- A scanned PDF (pages that are pictures of text) is read by OCR (`duplex/ocr.py`: Tesseract with
  the Tamil and English models, each empty page drawn at 200 dpi): up to 300 scanned pages a file
  (`DUPLEX_OCR_PAGES`), about three pages a second with six pages read at a time, shown on the
  page as "reading scanned page n of N". Measured: every word right on the Tamil handbook and the
  English manual turned into scans, 94 words in 100 on 24 pages of the Tamil novel (the rest
  mostly one letter off). The upload's answer says when a file was read this way. Without
  Tesseract and its Tamil model on the machine, scanned PDFs are refused as before.
- A Tamil PDF whose text layer has lost its letters (it looks right on screen but extracts as
  "ெபா ெச வ" for "பொன்னியின் செல்வன்") is detected and read glyph by glyph instead
  (`duplex/pdfglyphs.py`, needs `pdfminer.six`): exact text, no OCR, about 20 pages a second. It
  knows the glyphs of Tamil Sangam MN (calibre-made PDFs); with any other font such a PDF is
  refused with the reason, where before it was indexed as rubble and reported as a success.
- A Tamil PDF with bookmarks is indexed as a book (`duplex/book.py`): page headers and numbers
  are taken out, the text is cut into sections at the bookmarks, contents pages are replaced by
  a contents list written from the bookmarks, paragraphs that run over a page are rejoined, and
  passages are whole paragraphs (about 600 characters) that never cross a chapter, each under
  "part · chapter", with its page and its place in the document. Such a PDF may have 3,000
  pages; one over 2,000,000 characters is stored as one document per top-level bookmark
  ("file.pdf · part title"), and uploading the file again replaces all of them. On the Tamil
  Ponniyin Selvan (1,940 pages): five documents, 7,703 passages, read and cut in about two
  minutes, embedded in half a minute more.
- An upload runs as a job (`server.py`): `POST /api/docs` answers within 20 s with whatever is
  finished and `"done": false` plus a job id otherwise; `GET /api/docs/jobs/{id}` reports the
  file in hand, its step (reading, cutting, embedding n of N, saving) and the results at the
  end. The page shows this and picks a running upload up again after a reload. One upload is
  worked on at a time, at most three wait, and the index changes only when a file is complete.
  This is what lets a whole book be uploaded through the public tunnel, which gives up on any
  single request after about 100 s. While a book is embedded, questions still get their turn
  (a 2 ms pause after each batch; without it a question waited up to 27 s).
- A book stored as several part documents gets one description written by the model (the first
  part, which holds the title page) and, for each later part, one built from its bookmarks: the
  model, asked to describe a later part from sample passages, invented a plot around its name.
- One voice sample (`/api/tts`) at a time; one name-list rebuild per document at a time.

## Who may change the documents

Asking questions is open to anyone with the link. So are adding and removing files, editing name
lists and making English copies, until you set an admin key:

```bash
./run.sh lock
```

It asks for the key in the terminal (8 characters or more) and keeps it in
`~/.config/tamil-duplex/admin_key`, readable by you alone. From then on the page asks for the key
the first time someone adds, removes or edits, and remembers it in that browser; without it those
requests are refused, and ten wrong keys in a minute make everyone wait a minute. No restart is
needed, and `./run.sh unlock` opens it again. Questions and voices are never locked.

## An English copy of a Tamil file

The answering model misreads literary Tamil sentences that it reads correctly in English. Each
Tamil file in the list therefore has a **Make English copy** button: the checking model (port
8355) translates the file passage by passage, with every name held to one English spelling, and
the translation is indexed beside the Tamil text as "file · … (English)" with the names it uses
as its name list. How it is made, and why each step is there, is at the top of `duplex/twin.py`.

- **When it helps.** For a Tamil file with no English version in the knowledge base. On the
  Tamil Ponniyin Selvan (256 answers): 173 right, 24 declined, 59 wrong
  with the Tamil book alone; 189, 18, 49 with the copy the app makes (all 20 questions the book
  cannot answer declined); 193, 22, 41 with the trial copy, whose name list was cleaned by hand.
  The gain is the English text: the name list without the passages gave 171, 21, 64.
- **When it does not.** Where an English version is already there. The live index has a
  published English part of the novel, and adding the machine copy to it gave 188 right and 49
  wrong where it has 193 and 39 without. So the copy has NOT been made for the novel; the
  translation is kept (`data/twin_trial/`, and the app's own work folder for the book is filled
  from it), so pressing the button for it takes minutes, not the 1.6 hours it took to make.
- **What it costs.** About 0.75 s a passage, eight requests at a time (two while a caller is
  talking), during which the checking model's other users are slower. The index doubles and
  answers start about 0.3 s later. One copy is made at a time; the page shows how far it is.
- **If it is interrupted** (a restart, the checking model away) the work done is kept in
  `rag_store/english_copy/`; press the button again to go on.
- **Removing it.** The copy is removed like any file, and goes with its Tamil file when that is
  removed or uploaded again. Its name list is not given to the speech recogniser.
- It is a machine translation and has mistakes of its own (a sorceress became a widow, an owl a
  crow). The Tamil passages stay in the index, and every answer is still checked.

## The knowledge base

Everything is in `rag_store/`: passages (`chunks.jsonl`), their vectors (`vectors.npy`), the Tamil
spellings of names (`glossary.json`), one description per document (`about.json`) and the work
files of English copies (`english_copy/`). Uploaded files themselves are not kept.

- Files are written whole and then swapped in, so a crash or power cut cannot leave half a file.
  A file that is unreadable at start-up is set aside as `<name>.damaged` and the server starts
  without it; lost vectors are rebuilt from the passages.
- A dated copy is written once a day to `rag_store.snapshots/YYYYMMDD/` and the last seven are kept.
  To go back to one: `./run.sh stop`, copy its files over `rag_store/`, `./run.sh start`.
- Uploading a file again replaces its passages and keeps the name spellings corrected by hand.

## The public URL

The tunnel is a Cloudflare quick tunnel: the address stays the same while the tunnel service keeps
running and changes whenever it restarts or the machine reboots. Read it with `./run.sh url`.
An address that never changes needs a Cloudflare account and a domain (`cloudflared tunnel login`,
then a named tunnel in `ops/tunnel.sh`).

## Tests

All of these leave the documents alone: the offline ones work on a temporary copy of the knowledge
base, the live ones upload and remove only their own files.

```bash
./run.sh check                               # the six no-model checks below and fault_check.py in one go
.venv/bin/python scripts/fault_check.py      # live: bad input, model unreachable, bad uploads, six callers
.venv/bin/python scripts/rag_e2e.py          # live: typed and spoken questions in both languages, Word and PDF
./run.sh test --ask "நந்தினி யார்? அவளைப் பற்றி விரிவாகச் சொல்லுங்கள்."    # live: interruptions, echo, pauses
.venv/bin/python scripts/answers_eval.py     # offline: single questions in every language direction
.venv/bin/python scripts/followup_eval.py    # offline: second and third questions of a conversation
.venv/bin/python scripts/decline_eval.py     # offline: yes/no questions, stated and not stated
.venv/bin/python scripts/ask.py "கேள்வி"     # ask the live bot one typed question
.venv/bin/python scripts/names_check.py     # no models needed: names in an answer are respelt, ordinary words are not; list entries named by a question are found
.venv/bin/python scripts/pdf_tamil_check.py [book.pdf]   # no models needed: damaged Tamil PDFs are detected and read; with a PDF, every bookmark must be found letter for letter on its page
.venv/bin/python scripts/book_check.py [book.pdf]        # no models needed: a PDF with bookmarks is cut at its chapters; with a PDF, it is indexed as an upload would (stand-in embedder) and every passage must sit under a real title
.venv/bin/python scripts/upload_check.py                 # no models needed: upload jobs (early answer, progress, queue of three, a bad file fails alone)
.venv/bin/python scripts/ocr_check.py [book.pdf 20 43]   # no models needed: test PDFs turned into scans are read by OCR, word for word against the original
.venv/bin/python scripts/copy_check.py                   # no models needed: the admin key on every changing route; an English copy made, resumed, removed (stand-in translator)
.venv/bin/python scripts/book_eval.py [--answers]        # the Tamil book's own questions (data/book_eval): is the passage with the answer shown, is the answer right
.venv/bin/python scripts/book_eval.py --answers --set unseen   # the second set of book questions, which no rule was tuned on
.venv/bin/python scripts/book_live.py --typed 25 --spoken 25   # book questions asked of the LIVE server, typed and spoken; it only asks
```

The offline tests load the search models a second time (about 3 GB). Memory on this machine is
tight, so run them one at a time and under a ceiling:
`systemd-run --user --scope -p MemoryMax=14G -p MemorySwapMax=0 .venv/bin/python scripts/…`

## Settings

Every setting is an environment variable read in `duplex/config.py`, with the reason for its value
beside it. To change one for the live server, add `Environment="NAME=value"` to
`~/.config/systemd/user/tamil-duplex.service`, then `systemctl --user daemon-reload` and
`./run.sh restart`. The ones most likely to be needed:

| Variable | Default | Meaning |
|---|---|---|
| `DUPLEX_MAX_SESSIONS` | 6 | Callers in conversation at once |
| `DUPLEX_CHECK_URL` | `http://127.0.0.1:8355/v1` | Server used to check answers; empty turns the check off |
| `DUPLEX_SECOND_READER` | 1 | The checking model also answers the question on its own and the two answers are compared (catches misread answers; about 0.3 s more before the first audio). 0 = only the yes/no check |
| `DUPLEX_READER_SETTLE` | 1 | Settle a disagreement between the two readers by reading again in the other order. 0 = by the answering model's confidence in each answer |
| `DUPLEX_DECLINE_RECHECK` | 1 | When the answering model declines but the checking model found an answer, read three more times and give the answer if the checking model repeats it and the answering model gives it too. 0 = the decline stands |
| `DUPLEX_SECOND_ATTEMPT` | 1 | Write a rejected answer once more before declining |
| `DUPLEX_CHECK_NO_STANDS_TA` | 1 | Over Tamil passages the checking model's "no" to a Tamil answer stands without asking the answering model how sure it is |
| `DUPLEX_RAG_MORE` | 3 | After a decline or a rejected answer, read this many of the next passages (only those rated a match) once before saying it is not in the documents. 0 = never |
| `DUPLEX_RESPELL_NAMES` | 1 | Give names in an answer the spelling from the document's name list. 0 = spoken as the model wrote them |
| `DUPLEX_CHECK_EVERY_SENTENCE` | 1 | Check later sentences too and stop before an unsupported one |
| `DUPLEX_CHECK_LATER_IN_ENGLISH` | 1 | Check a later Tamil sentence over English documents in an English translation |
| `DUPLEX_CHECK_LATER_TWICE` | 1 | Ask about a later sentence twice, passages in either order, when it is checked as written |
| `DUPLEX_NO_MATCH` | 0.01 | Best passage below this: nothing matches, so no passages are shown and the reply is small talk or "not in my documents" |
| `DUPLEX_RAG_CANDIDATES`, `DUPLEX_RAG_WORDED` | 10, 20 | Passages handed to the reranker per search, by meaning and by wording |
| `DUPLEX_SPLIT_ENTRIES` | 1 | Judge and show a list passage ("Name -- who that is. …") one entry at a time |
| `DUPLEX_NAMED_ENTRIES` | 6 | List entries named by a word of the question that always reach the reranker (at most this many; 0 = off) |
| `DUPLEX_BOOK_CHUNKS` | ta | Which PDFs with bookmarks are indexed as books: `ta` Tamil ones, `all`, `off` (English files were measured with the paragraph chunker and keep it by default) |
| `DUPLEX_BOOK_TARGET` / `DUPLEX_BOOK_LIMIT` | 600 / 900 | Passage size for books, in characters: paragraphs are added up to the target; one paragraph over the limit is cut at sentence ends |
| `DUPLEX_OTHER_FILE_RATIO` | 0.5 | A passage from another file than the best one is shown only if it scores at least this share of the best one's score; a follow-up that nothing matches well keeps to the file the conversation is about. 0 = the top three whatever file they are from |
| `DUPLEX_BOOK_NEIGHBOURS` | 0 | Passages either side of a chosen book passage shown to the answering model with it. Off: on 83 questions about the Tamil book it gave 59 right answers against 57, cost 0.46 s a question and lost 2 of 6 follow-ups |
| `DUPLEX_NAME_SPELLING` | 1 | Write names in a question the way the documents spell them before searching |
| `DUPLEX_VOICE` | `jaya` | Default voice |
| `DUPLEX_MAX_UPLOAD_MB` | 20 | Largest upload |
| `DUPLEX_OCR_PAGES` / `DUPLEX_OCR_WORKERS` | 300 / 6 | Scanned pages of one file read by OCR; pages read at a time |
| `DUPLEX_TESSERACT` | found on the PATH, then in `~/miniconda3` | The Tesseract program used for scanned PDFs (needs its `tam` and `eng` models) |
| `DUPLEX_ADMIN_KEY_FILE` | `~/.config/tamil-duplex/admin_key` | Where `./run.sh lock` keeps the admin key |

## Memory and restarts

- `scripts/llm.sh` sets how much RAM each llama.cpp server may use for its prompt cache
  (`--cache-ram`). The servers and this project's Python services are the first to be stopped by
  the kernel if the machine runs out (`OOMScoreAdjust=900`), so that other projects on the machine
  survive.
- The voice server (`tamil-duplex-tts`) used to grow by about 10 MB with every sentence it spoke,
  until it was stopped at its 14 GB ceiling after some 1,100 sentences (the outage of 2026-12-08).
  Cause: a new thread for each sentence, and PyTorch and CUDA keep state per thread. It now speaks
  every sentence on one thread; over 45 sentences, 15 of them cut off as an interruption does, its
  memory stayed within 0.02 GB (before: +0.4 GB over 40). Expect about 2 to 4 GB.
- "CUDA error: out of memory" at a start, with tens of GB free, was the order of two steps:
  reading a model's weights uses up every free block of memory of 2 MB and more, and the GPU
  driver needs such blocks to set up a new process. Every loader now sets the GPU up first
  (`duplex/gpu.py`); measured with the voice model, the old order failed 6 times of 6 and the
  new one worked 4 of 4. The llama.cpp servers are not changed (they map their file instead of
  reading it, and have not failed this way).

## What was measured on the Tamil book

- Measured on the Tamil Ponniyin Selvan (`scripts/book_eval.py`; 83 questions written from the
  book and a second set of 45 written afterwards, each asked twice): about three answers in four
  are right (125 of 166 and 68 of 90), about one in six is wrong (25 and 14), the rest declined;
  28 of 30 answers to questions the book cannot answer are declines. The passage that holds the
  answer is among the three shown for 60 of the 83, among the reranker's top five for 65, and
  for 11 it is not among the candidates at all. Of 63 answers that are not right (both sets, 256
  answers), 30 had the passage shown and 33 did not: the search and the reading cost about the
  same. Why a passage is not shown (26 questions): the passage does not use the name asked
  (dialogue says "you", "my father", or the person's other name; 8), the fact is said in passing
  in a scene about something else (5), a similar scene is rated higher (7), or the English
  file was shown instead and held the answer (6). That English file (`pm1013.pdf`) is not the
  whole novel: it is Part 4B, about a tenth of it, with a "story so far" of the first three
  parts. It still helps: with it removed from a copy of the index, 109 of 166 were right instead
  of 125 and 43 wrong instead of 25 (64 of 90 instead of 68). A machine-made English copy of the
  whole Tamil book does the same job (tried 2026-12-11 on a copy of the index, not adopted yet;
  everything is kept in `data/twin_trial/`): each of the 7,702 Tamil passages translated by the
  Qwen3 30B on :8355 with 528 names held to fixed spellings, indexed as English passages of the
  same file with those names as its name list. Right / declined / wrong of 256 answers:
  Tamil book alone 173 / 24 / 59; with the machine copy 193 / 22 / 41; with the published Part 4B
  instead (the live index) 193 / 24 / 39; with both 188 / 19 / 49; with the machine copy's name
  list but not its passages 171 / 21 / 64. So the gain is the English text, not the names, and
  adding the machine copy to an index that already has the published part gains nothing. Costs:
  1.6 hours of that model for the book (0.5 h listing names, 1.1 h translating, 8 requests at a
  time), an index twice the size, answers about 0.3 s slower (median 1.6 s instead of 1.2 to
  1.3), and spellings that drift from the book's: 8 of its 41 "wrong" answers are right ones
  written differently (அறுபத்தி for அறுபத்து, சின்ன for சின்னப்). The translation itself has
  errors (a sorceress became a widow, an owl a crow); Sarvam 30B translated worse than Qwen
  (one passage garbled, one returned untranslated) and neither model keeps names intact unless
  the spellings are given to it. A wording search that reads each passage with its neighbours made 4 of the
  13 never-found passages candidates; built and measured on 2026-12-11, it changed nothing (the
  answering passage shown for 61 of 83 and 42 of 45 with and without it: the reranker reads the
  passage alone and rates it as before), so it was taken out again. A larger second reranker (Qwen3-Reranker-4B re-reading the top 8) was tried for that and
  not adopted: 64 of the 83 instead of 60, one fewer on English questions, for 2.0 s a turn
  (numbers at `rerank_model` in `duplex/config.py`). Spoken questions do about as well as typed ones live (18 and 19 of 25; `scripts/book_live.py`):
  the names are heard right, what is misheard are ordinary words. BGE-M3 and 600-character
  passages were kept after comparing Qwen3-Embedding 0.6B, 420 / 800 characters, three heading
  styles and wider candidate pools; none of them moved the result. What was tried on the
  answering side and what it gave is in `duplex/check.py` ("Tamil passages, and the next passages").
- What a 7,700-passage book costs the other files (`scripts/followup_eval.py`, 96 follow-up
  questions about the handbook, the manual and the English translation of the same novel):
  90 right before the book, 80 with it, 86 with the two rules that keep an unrelated book scene
  out of the three passages shown (`DUPLEX_OTHER_FILE_RATIO`), 91 with the stricter check over
  Tamil passages. The novel is in the index twice, in English and in Tamil, and a Tamil question
  about it is now matched by the Tamil passages of the WHOLE novel: of the 20 older Tamil
  questions about it (`scripts/answers_eval.py`), written against the English file, 14 to 15
  are answered as that file would ("where did Poonkuzlali take the prince?" has more than one
  answer in five parts).
