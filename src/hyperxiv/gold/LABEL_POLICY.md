# Label Policy

How we label the gold set. Both annotators follow these rules, so that disagreements come from the papers and not from different readings of the task.

## The task

Each cell of `outputs/tables/gold_labeling_sheet.csv` is one pair: **one paper, one technology**.

For every pair, answer one question:

> **How much is this paper about this technology?**

Judge each of the 10 technology columns on its own. One paper can be `2` for several technologies.

## Labels

| Label | Name | Meaning | Example for "Generative AI" |
|:---:|---|---|---|
| `2` | **Core** | The paper substantively addresses the technology. | proposes a new diffusion model; evaluates how well LLMs generate code |
| `1` | **Mention** | The technology appears only in passing. | "generative models have attracted attention" as motivation |
| `0` | **Unrelated** | The paper has nothing to do with the technology. | a scheduling algorithm for databases |

A blank cell counts as `0`.

## How to decide

Go through the questions in order. **The first "yes" gives the label.**

1. Is the technology the subject, the method, or the object of study of the paper? → **`2` Core**
2. Does the technology appear only as motivation, framing, related work, a baseline, or future work? → **`1` Mention**
3. Neither? → **`0` Unrelated**

The test for `2`: if you removed the technology, would the paper lose its contribution? If yes, it is Core.

## Rules for edge cases

- **Meaning over wording.** A paper can be Core without using the exact Gartner name. A paper using the name in a different sense is `0`. Example: "transformer" in a power grid paper for "Foundation Models".
- **Narrower counts.** A specific instance of the technology counts. Example: a paper on GANs is Core for "Generative AI".
- **Broader does not count.** A general topic is not the specific technology. Example: a paper on deep learning in general is not Core for "Generative AI".
- **Surveys, benchmarks and datasets** about the technology are Core.
- **Used as a tool** in the paper's own method or experiments is Core. Used only as a baseline to compare against is Mention.
- **When torn between two labels**, choose the lower one and write a note.

## What you may use

- **Only** the bare Gartner technology name from the column header, plus the paper's title and abstract.
- **No** definitions, synonym lists, full texts, author names or publication years. This keeps the human labels comparable to the automated methods, which see the same input.

## Procedure

1. **Label alone.** Both annotators label all 100 papers independently. No discussion until both are done.
2. **Measure agreement** before resolving anything: raw agreement and Cohen's kappa.
3. **Resolve together.** Discuss every disagreement and agree on a final label. If you cannot agree, the lower label wins.
4. **Keep everything.** Store both original labels next to the final one.
5. **Freeze.** Commit the final 100 labeled papers. After that, labels do not change.

## LLM judge

The LLM is a third annotator. It gets the same input as we do and the same rules. Its labels are compared with ours like a third person's.

The paper must justify this setup (same prompt, same input, settings, no few-shot). Arguments and open citations: `paper/notes_llm_judge.md`.

### Rules for using it

- **Same input:** title, abstract and the 10 technology names. Nothing else.
- **Frozen prompt:** do not tune the prompt on the 100 gold papers. Test changes on the 5 practice pairs only, then freeze the prompt before the run.
- **Sampling as trained:** `temperature = 1`, `top_p = 1`, as OpenAI recommends for gpt-oss. Reasoning models are trained with sampling at temperature 1; greedy decoding can loop in long reasoning, and the greedy path is not the most likely label over all reasoning paths.
- **Three runs, median label:** the judge labels every paper 3 times with seeds `42`, `43`, `44`. The final label per paper and technology is the median of the three (always defined on the 0/1/2 scale). This is self-consistency: several sampled reasoning paths instead of one.
- **Measure stability:** report how many labels change between runs (raw agreement and Cohen's kappa between each pair of runs).
- **Reproducible by storage, not by rerun:** sampling is seeded, but batching and floating point order still change outputs. The raw JSON of all three runs is the result and lives in Git (`outputs/llm_judge/run_1.json` to `run_3.json`). Record model name, quantization and vLLM version.
- **Valid output only:** the JSON schema below is enforced by the server. A response cut off by `max_tokens` (`finish_reason = "length"`) or otherwise invalid counts as failed and is rerun with a new seed (run seed + 1000 per retry, at most 3 attempts), never repaired by hand.

### System prompt

```text
You are an expert annotator in a research study on AI technologies in scientific papers.
For one paper, you decide how much the paper is about each of several technologies.
You only see the paper's title and abstract and the technology names. Use nothing else. 
Do not speculate about or infer what might be mentioned or discussed in the full text. Base your evaluation strictly and exclusively on the provided input text.

LABELS
2 = Core: the paper substantively addresses the technology.
1 = Mention: the technology appears only in passing.
0 = Unrelated: the paper has nothing to do with the technology.

HOW TO DECIDE
Judge every technology on its own. Several technologies can be Core for the same paper.
For each technology, go through these questions in order. The first "yes" gives the label.
1. Is the technology the subject, the method, or the object of study of the paper? Then 2.
2. Does the technology appear only as motivation, framing, related work, a baseline, or future work? Then 1.
3. Neither? Then 0.
Test for 2: if you removed the technology, would the paper lose its contribution? If yes, it is 2.

EDGE CASES
- Meaning over wording. A paper can be 2 without using the exact technology name.
  A paper that uses the name in a different sense is 0.
  Example: "transformer" in a power grid paper is 0 for "Foundation Models".
- Narrower counts. A specific instance of the technology counts.
  Example: a paper on GANs is 2 for "Generative AI".
- Broader does not count. A general topic is not the specific technology.
  Example: a paper on deep learning in general is not 2 for "Generative AI".
- Surveys, benchmarks and datasets about the technology are 2.
- Used as a tool in the paper's own method or experiments is 2.
  Used only as a baseline to compare against is 1.
- When torn between two labels, choose the lower one.

OUTPUT
Return JSON only, following the given schema.
For every technology, first write "reason": one short sentence (at most 25 words)
naming the evidence from the title or abstract. Then give "label" as 0, 1 or 2.
```

### User message

Filled in once per paper. `{technologies}` is the list of the 10 column names, one per line.

```text
TITLE
{title}

ABSTRACT
{abstract}

TECHNOLOGIES
{technologies}
```

### JSON schema

Keys must match the column names of `gold_labeling_sheet.csv` exactly.

```json
{
  "type": "object",
  "properties": {
    "Embodied AI": {
      "type": "object",
      "properties": {
        "reason": {
          "type": "string"
        },
        "label": {
          "type": "integer",
          "enum": [0, 1, 2]
        }
      },
      "required": ["reason", "label"],
      "additionalProperties": false
    },
    "Multiagent Systems": {
      "type": "object",
      "properties": {
        "reason": {
          "type": "string"
        },
        "label": {
          "type": "integer",
          "enum": [0, 1, 2]
        }
      },
      "required": ["reason", "label"],
      "additionalProperties": false
    },
    "Artificial General Intelligence": {
      "type": "object",
      "properties": {
        "reason": {
          "type": "string"
        },
        "label": {
          "type": "integer",
          "enum": [0, 1, 2]
        }
      },
      "required": ["reason", "label"],
      "additionalProperties": false
    },
    "Prompt Engineering": {
      "type": "object",
      "properties": {
        "reason": {
          "type": "string"
        },
        "label": {
          "type": "integer",
          "enum": [0, 1, 2]
        }
      },
      "required": ["reason", "label"],
      "additionalProperties": false
    },
    "Edge AI": {
      "type": "object",
      "properties": {
        "reason": {
          "type": "string"
        },
        "label": {
          "type": "integer",
          "enum": [0, 1, 2]
        }
      },
      "required": ["reason", "label"],
      "additionalProperties": false
    },
    "Foundation Models": {
      "type": "object",
      "properties": {
        "reason": {
          "type": "string"
        },
        "label": {
          "type": "integer",
          "enum": [0, 1, 2]
        }
      },
      "required": ["reason", "label"],
      "additionalProperties": false
    },
    "Generative AI": {
      "type": "object",
      "properties": {
        "reason": {
          "type": "string"
        },
        "label": {
          "type": "integer",
          "enum": [0, 1, 2]
        }
      },
      "required": ["reason", "label"],
      "additionalProperties": false
    },
    "Cloud AI Services": {
      "type": "object",
      "properties": {
        "reason": {
          "type": "string"
        },
        "label": {
          "type": "integer",
          "enum": [0, 1, 2]
        }
      },
      "required": ["reason", "label"],
      "additionalProperties": false
    },
    "Autonomous Vehicles": {
      "type": "object",
      "properties": {
        "reason": {
          "type": "string"
        },
        "label": {
          "type": "integer",
          "enum": [0, 1, 2]
        }
      },
      "required": ["reason", "label"],
      "additionalProperties": false
    },
    "Computer Vision": {
      "type": "object",
      "properties": {
        "reason": {
          "type": "string"
        },
        "label": {
          "type": "integer",
          "enum": [0, 1, 2]
        }
      },
      "required": ["reason", "label"],
      "additionalProperties": false
    }
  },
  "required": [
    "Embodied AI",
    "Multiagent Systems",
    "Artificial General Intelligence",
    "Prompt Engineering",
    "Edge AI",
    "Foundation Models",
    "Generative AI",
    "Cloud AI Services",
    "Autonomous Vehicles",
    "Computer Vision"
  ],
  "additionalProperties": false
}
```

### Request settings

Model: `gpt-oss-120b`, served by vLLM (OpenAI-compatible API) on the university's NVIDIA DGX Spark. `uv run hyperxiv llm-judge` reads the system prompt, user message and JSON schema from this file and stores each run (model, vLLM version, settings, policy hash, raw answers and reasoning) in `outputs/llm_judge/run_<k>.json`.

| Setting | Value | Why |
|---|---|---|
| `temperature` | `1` | OpenAI's recommendation for gpt-oss; the model reasons as trained |
| `top_p` | `1` | no sampling cut (also recommended) |
| `seed` | `42`, `43`, `44` | one seed per run, so the runs are distinct samples; retries add `1000` |
| `n` | `1` | one answer per request; the 3 runs are separate requests |
| runs | `3` | final label = median of the 3 runs |
| `reasoning_effort` | `medium` | gpt-oss reasons before it answers; medium balances label quality and runtime for 100 papers |
| `max_tokens` | `8192` | reasoning tokens count against the limit; the JSON itself needs only ~600 |
| `response_format` | `json_schema` with the schema above, `strict: true` | only valid JSON |
