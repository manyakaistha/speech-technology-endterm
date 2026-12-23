# Speech Technology, from sound to end term

A dark, client-side study site for the IITM BS Speech Technology end term. It is for someone who has not studied yet and wants to understand the subject, not only pass it.

**Open it:** https://manyakaistha.github.io/speech-technology-endterm/

- **Lessons** in one story, from what a sound is to how speech language models work. Each idea goes from intuition to mechanism to a small worked example to a check you answer yourself, then a real exam question.
- **Things to try**: 21 interactive pieces, some with sound. Sound plays only when you press a button.
- **Practice** from real past questions. Take a 25-mark mock, drill one topic, sit a whole paper, or redo what you missed. Written answers show a model answer and a marking list you tick yourself.
- **Past papers**, to search and filter by topic, paper and type.
- **Ask AI**, which opens your question and its solution as a prompt in the AI chat you use.

Progress stays in your browser. There is no account or server.

## Where the answers come from

`data/bank.json` holds 157 questions from 13 papers: six end terms and seven quizzes. Some were set more than once, so 134 are different.

**The papers came without an official answer key.** The answers and solutions are AI-written. Each question was solved twice, by separate runs that could not see each other's work, and the results were compared. Two questions have two defensible answers, and the site accepts both. `data/flags.json` lists every question that is unclear, incomplete or open to more than one reading, and the site shows that note beside it.

Topic labels (Must know, Should know, Groundwork) rest on only six end terms, and the two newest differ a lot from the four older ones. They are a guide to where time pays, not a prediction.

## Work on it

```sh
npm ci
npm run build            # writes _site/
npm test                 # marking and mock-paper rules
npm run check            # links, anchors, images and maths in the built site
npm run e2e              # drives installed Google Chrome through the whole site
```

| Path | What it is |
| :-- | :-- |
| `content/` | Home page, formula sheet and lessons, in Markdown |
| `data/` | Question bank, topic labels, routing and notes on unclear questions |
| `site-assets/` | Browser code, styles and question figures |
| `scripts/` | Build and checks. The `.py` scripts made the bank from the original PDFs, which are not in this repository |

Pushing to `main` publishes the site.
