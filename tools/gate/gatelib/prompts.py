"""Prompts of the API checks. Short prompts are written for the suite; long ones come from the generated corpus."""
import re

from .corpus import context

SHORT = {
    "code": "Write a Python function that checks whether a number is prime, with two tests.",
    "prose": "Explain in two paragraphs why the sky is blue.",
    "list": "List eight uses of a hash map, one line each, with a short example for each.",
    "q5": "Write a haiku about a database index, then explain it.",
    "r6": "Write a Rust function that reverses the words of a sentence, with one test.",
    "r7": "Describe a quiet harbor town at dawn in one paragraph.",
    "r8": "Write a SQL query that finds the three largest orders per customer, then explain it.",
}
BENCH_SHORT = {
    "code": ["Write a Python function that checks whether a number is prime, with a few tests.",
             "Write a Python function that reverses a linked list, with a few tests.",
             "Write a Python function that merges two sorted lists, with a few tests.",
             "Write a Python function that parses an ISO date string, with a few tests.",
             "Write a Python function that computes a running median, with a few tests.",
             "Write a Python function that flattens a nested dictionary, with a few tests.",
             "Write a Python function that validates an IPv4 address, with a few tests.",
             "Write a Python function that groups anagrams in a list, with a few tests."],
    "prose": ["Write a short essay about the history of tea.", "Write a short essay about the history of coffee.",
              "Write a short essay about the history of paper.", "Write a short essay about the history of glass.",
              "Write a short essay about the history of maps.", "Write a short essay about the history of clocks.",
              "Write a short essay about the history of bridges.", "Write a short essay about the history of salt."],
    # an agent turn: the answer is a read_file call (speed cells pass the suite's tool)
    "tool": ["Open src/server/config.py with read_file and tell me which settings it reads from the environment."],
    # one long code answer (about 1,500 tokens), asked once on a fresh server: no prompt cache, a whole drafted request
    "codelong": ["Write a complete Python module for a small library-loan system: classes for books, members and loans, due-date "
                 "and fine calculation, search by title and author, saving to and loading from JSON, and a unittest suite with at least "
                 "ten tests. Give the whole module in one code block, then a short explanation."],
    # prose then code in one answer (drafting acceptance changes inside the reply)
    "mixed": ["Write a short poem about autumn, then a Python function that counts the words of the poem, with a test.",
              "Write a short poem about the sea, then a Python function that finds its longest line, with a test.",
              "Write a short poem about a city at night, then a Python function that reverses each of its lines, with a test.",
              "Write a short poem about snow, then a Python function that counts its vowels, with a test.",
              "Write a short poem about a garden, then a Python function that sorts its words by length, with a test.",
              "Write a short poem about trains, then a Python function that capitalises every line, with a test.",
              "Write a short poem about rain, then a Python function that finds repeated words, with a test.",
              "Write a short poem about mountains, then a Python function that counts its syllables roughly, with a test."],
}


def _edit_prompt(i):
    """a whole-file rewrite (copy drafting: most of the answer re-emits the prompt): rename the file's first method everywhere"""
    code = context(1000, "code", f"edit{i}")
    name = re.search(r"pub fn (\w+)", code).group(1)
    return (f"Here is a Rust source file:\n```rust\n{code}```\nRename every method named `{name}` to `{name}_checked` and return "
            "the whole file, unchanged otherwise, in one code block. No explanation.")


def _echo_prompt(i):
    return ("Repeat the following passage exactly, word for word, then write DONE on its own line.\n\n" + context(500, "prose", f"echo{i}"))


# copy drafting cells (answers that repeat the prompt): a file rewrite and an echo, two prompts each (one stream uses the first)
BENCH_SHORT["edit"] = [_edit_prompt(i) for i in range(2)]
BENCH_SHORT["echo"] = [_echo_prompt(i) for i in range(2)]

PEN_PROMPTS = ["Write a Python function that merges overlapping intervals, with tests.", "Write a short story about a lighthouse in winter.",
               "Explain how a B-tree index works, step by step.", "Write a Rust function that parses a CSV line with quoted fields."]
PEN_PARAMS = [{"temperature": 0.8, "top_p": 0.95}, {"temperature": 1.0, "top_k": 40, "repetition_penalty": 1.1},
              {"temperature": 0.7, "min_p": 0.05, "presence_penalty": 0.4, "frequency_penalty": 0.2}, {"temperature": 1.2, "top_p": 0.9, "top_k": 100}]


def user(t):
    return [{"role": "user", "content": t}]


def exact_prompts():
    P = {k: user(v) for k, v in SHORT.items()}
    P["k8"] = user("Here is some code:\n" + context(8000, "code", "exact-k8") + "\nSummarise what it does in four sentences.")
    P["k30"] = user("Here is a large source file:\n" + context(30000, "code", "exact-k30") + "\nName three functions in it and what they do.")
    return P


MAXT = {"code": 220, "prose": 220, "list": 260, "q5": 160, "r6": 200, "r7": 160, "r8": 200, "k8": 160, "k30": 120}
SEED = {k: 1000 + i for i, k in enumerate(MAXT)}


def conv(i, turn, t1_answer=None):
    m = user(f"Conversation {i}. Read this:\n" + context(1800, "code", f"conv{i}") + "\nWhat is the first identifier in it?")
    if turn == 2:
        m += [{"role": "assistant", "content": t1_answer}, {"role": "user", "content": "And the last identifier? One line."}]
    return m


def pconv(i, turn, answers):
    kind = "code" if i % 2 == 0 else "prose"
    m = user(f"Park conversation {i}. Read this:\n" + context(3000, kind, f"park{i}") + "\nName one word or identifier in it.")
    for t in range(1, turn):
        m += [{"role": "assistant", "content": answers[t - 1]}, {"role": "user", "content": f"Turn {t + 1}: name another one. One line."}]
    return m


def bench_context(tokens, kind, i):
    """completion prompt of about `tokens` tokens that the answer continues; prompts i differ from their first token.
    NOT for speed cells: the corpus is template text and its continuation repeats itself (90%+ of a reply's 8-grams on
    the 8K prose prompt), which copy drafts turn into a meaningless speed. Speed cells use bench_task."""
    return context(tokens, kind, f"bench{tokens}-{i}")


def bench_task(tokens, kind, i):
    """chat messages for a long-prompt speed cell: a document of about `tokens` tokens (the text of
    bench_context(tokens, kind, i)), then a real task whose answer is written fresh (BENCH_SHORT[kind][i % 8]); prompts
    i differ from their first token"""
    base = kind.split("+")[0]
    return user("Background document (the task after it does not need it):\n\n" + context(tokens, base, f"bench{tokens}-{i}")
                + "\n\nTask: " + BENCH_SHORT[base][i % len(BENCH_SHORT[base])])
