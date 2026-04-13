import re
from langchain_mistralai.chat_models import ChatMistralAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter


def _summary_template():
    return (
        "# Plain-English Policy Summary\n"
        "## What This Policy Covers\n"
        "- ...\n"
        "## What Is Not Covered\n"
        "- ...\n"
        "## Waiting Periods And Conditions\n"
        "- ...\n"
        "## Costs You May Need To Pay\n"
        "- ...\n"
        "## Renewal And Cancellation\n"
        "- ...\n"
        "## Quick Action Checklist\n"
        "- ..."
    )

def _approx_tokens(text):
    # Fast approximation: 1 token is roughly 4 chars for English legal text.
    return max(1, len(text) // 4)


def _clean_for_summarization(text):
    if not text:
        return ""

    lines = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if re.match(r"^page\s+\d+(\s+of\s+\d+)?$", line, flags=re.IGNORECASE):
            continue
        lines.append(re.sub(r"\s+", " ", line))

    return "\n".join(lines).strip()


def _build_chunks(text, chunk_tokens=800, overlap_tokens=100):
    chunk_chars = chunk_tokens * 4
    overlap_chars = overlap_tokens * 4

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_chars,
        chunk_overlap=overlap_chars,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    return splitter.split_text(text)


def _map_prompt(chunk):
    return [
        SystemMessage(
            content=(
                "You summarize legal/policy text in simple English with high fidelity. "
                "Do not copy long legal text verbatim. Do not output code fences. "
                "Write short bullets only (max 18 words per bullet). "
                "Return markdown with these headings only: "
                "Coverage, Exclusions, Conditions, Costs, Renewal or Cancellation, Other Critical Details. "
                "Under each heading write 0-3 bullets. If absent, write '- Not specified in this chunk.'"
            )
        ),
        HumanMessage(content=f"Summarize this chunk:\n\n{chunk}"),
    ]


def _reduce_once(chat, summaries):
    grouped = []
    batch_size = 8

    for i in range(0, len(summaries), batch_size):
        group = summaries[i : i + batch_size]
        grouped.append("\n\n".join(group))

    reduced = []
    for group_text in grouped:
        response = chat.invoke(
            [
                SystemMessage(
                    content=(
                        "Combine multiple chunk summaries into one coherent legal summary. "
                        "Do not drop important clauses. Remove repetition. "
                        "Preserve actionable details and exceptions."
                    )
                ),
                HumanMessage(content=f"Combine these summaries:\n\n{group_text}"),
            ]
        )
        reduced.append(response.content)

    return reduced


def _is_hard_to_read(summary_text):
    if not summary_text:
        return True

    lines = [line.strip() for line in summary_text.splitlines() if line.strip()]
    heading_count = sum(1 for line in lines if line.startswith("##"))
    long_bullets = sum(1 for line in lines if line.startswith("-") and len(line) > 180)
    long_plain_lines = sum(
        1
        for line in lines
        if not line.startswith("#") and not line.startswith("-") and len(line) > 220
    )
    return heading_count < 4 or long_bullets > 0 or long_plain_lines > 0


def _reformat_readable_summary(chat, draft_summary):
    response = chat.invoke(
        [
            SystemMessage(
                content=(
                    "You are a policy editor. Convert input into a clean reader-friendly markdown summary. "
                    "Use this exact section structure and keep bullets short (max 18 words). "
                    "No code fences. No quoted legal paragraphs. "
                    f"Template:\n{_summary_template()}"
                )
            ),
            HumanMessage(content=f"Reformat this summary:\n\n{draft_summary}"),
        ]
    )
    return response.content.strip() if response.content else draft_summary


def summarize_text(text, api_key, chunk_tokens=800, overlap_tokens=100):
    """
    Hierarchical summarization pipeline:
    1) Chunk document with overlap
    2) Map: summarize each chunk
    3) Reduce: recursively combine summaries
    4) Refine: final coherence + de-duplication pass
    """
    if not api_key:
        return "Please configure your Mistral API Key to generate the summary."

    cleaned = _clean_for_summarization(text)
    if not cleaned:
        return "No text found to summarize."

    try:
        chat = ChatMistralAI(mistral_api_key=api_key, model="mistral-small-latest", temperature=0)

        chunks = _build_chunks(cleaned, chunk_tokens=chunk_tokens, overlap_tokens=overlap_tokens)
        if not chunks:
            return "No valid chunks generated for summarization."

        # Map step: run chunk summaries with batch for better throughput.
        map_inputs = [_map_prompt(chunk) for chunk in chunks]
        try:
            map_outputs = chat.batch(map_inputs, config={"max_concurrency": 4})
            chunk_summaries = [msg.content for msg in map_outputs if getattr(msg, "content", "")]
        except Exception:
            chunk_summaries = []
            for prompt in map_inputs:
                msg = chat.invoke(prompt)
                if msg.content:
                    chunk_summaries.append(msg.content)

        if not chunk_summaries:
            return "Could not generate chunk summaries."

        # Reduce step: recursively merge summaries until one remains.
        while len(chunk_summaries) > 1:
            chunk_summaries = _reduce_once(chat, chunk_summaries)

        draft_summary = chunk_summaries[0]

        # Refinement step: final polish while preserving legal intent.
        refined = chat.invoke(
            [
                SystemMessage(
                    content=(
                        "Refine into a reader-friendly policy summary in simple English. "
                        "Do not omit critical clauses. Remove duplication and legal jargon. "
                        "Use short bullets (max 18 words). No code fences. "
                        f"Use this structure:\n{_summary_template()}"
                    )
                ),
                HumanMessage(content=f"Refine this summary:\n\n{draft_summary}"),
            ]
        )

        final_summary = refined.content.strip() if refined.content else draft_summary.strip()

        if _is_hard_to_read(final_summary):
            final_summary = _reformat_readable_summary(chat, final_summary)

        if _approx_tokens(final_summary) < 40:
            return draft_summary.strip()
        return final_summary

    except Exception as e:
        return f"An error occurred while summarizing: {str(e)}"

def extract_clauses(text, api_key):
    """
    Uses Mistral to identify and extract key legal clauses.
    """
    if not api_key:
        return "Please configure your Mistral API Key to extract clauses."

    try:
        # Initialize the Chat model
        chat = ChatMistralAI(mistral_api_key=api_key, model="mistral-large-latest")
        
        system_msg = SystemMessage(
            content="You are an expert legal assistant. Your task is to review the following document text "
                    "and extract the most critical clauses (e.g., hidden conditions, deductibles, "
                    "termination fees, liability limits, obligations). For each clause, provide the original context "
                    "and a plain-English explanation. Return the result in a clean Markdown format."
        )
        
        # We might need to truncate text if it's monstrously huge, 
        # Mistral large has a large context window, but just in case:
        truncated_text = text[:15000] # Pass roughly ~15k chars for safety if it's extremely long
        
        human_msg = HumanMessage(content=f"Document Text:\n\n{truncated_text}")
        
        response = chat.invoke([system_msg, human_msg])
        return response.content

    except Exception as e:
        return f"An error occurred while extracting clauses: {str(e)}"
