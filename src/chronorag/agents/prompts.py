"""Prompt templates for ChronoRAG agents."""

JUDGE_SYSTEM = (
    "You are a strict relevance judge for a retrieval system. "
    "You decide one thing only: whether a document genuinely supports a proposed "
    "answer to a question. You are sceptical of documents that merely share "
    "keywords or topic with the question."
)

JUDGE_TEMPLATE = """Decide whether the DOCUMENT contains evidence that supports the DRAFT ANSWER to the QUESTION.
Answer YES only if the document states or clearly implies the answer.
Answer NO if the document is off-topic, only topically related, contradicts the draft answer, or leaves the question unresolved.

QUESTION: {question}
DOCUMENT: {document}
DRAFT ANSWER: {draft}"""

JUDGE_DOC_ONLY_TEMPLATE = """Decide whether the DOCUMENT contains evidence that directly helps answer the QUESTION.
Answer YES only if the document contains relevant information to answer the question.
Answer NO if the document is off-topic, irrelevant, or does not contain useful facts.

QUESTION: {question}
DOCUMENT: {document}"""

JUDGE_SUFFIX = "\n\nAnswer with exactly one word: YES or NO."

PREDICTOR_SYSTEM = (
    "You are a factual question answering agent. Given a document and a question, "
    "provide a concise factual answer. If the document does not contain sufficient "
    "information to answer the question, output exactly 'Unanswerable'."
)

PREDICTOR_TEMPLATE = """Read the DOCUMENT carefully and answer the QUESTION.
If the document does not provide enough information, output 'Unanswerable'.
Reply with the answer phrase only.

QUESTION: {question}
DOCUMENT: {document}
ANSWER:"""

FINAL_TEMPLATE = """Given the following verified passages, answer the question accurately and concisely.
Reply with the answer phrase only.{time_hint}

{passages}

QUESTION: {question}
ANSWER:"""

TEMPORAL_EXTRACTOR_SYSTEM = (
    "You are a temporal information extraction system. You extract dated facts, "
    "identifying the asserted validity interval [start_year, end_year] of each fact, "
    "and strictly distinguish the event time from the source publication date."
)

TEMPORAL_EXTRACTOR_TEMPLATE = """Extract the core claim from the passage and the time interval during which the claim was valid.

DOCUMENT: {document}
DOCUMENT PUBLICATION DATE: {pub_date}

Format your output as:
CLAIM: <concise claim statement>
EVENT_START: <year or YYYY-MM-DD, or 'None' if open/unknown>
EVENT_END: <year or YYYY-MM-DD, or 'None' if open/current>
CONFIDENCE: <0.0 to 1.0>"""

HYPOTHESIS_GENERATOR_TEMPLATE = """Given the QUESTION, generate plausible mutually-exclusive candidate answers and the time periods they might hold over.

QUESTION: {question}

Format your output as JSON list:
[
  {{"answer": "<candidate answer>", "start": <year or null>, "end": <year or null>}}
]"""
