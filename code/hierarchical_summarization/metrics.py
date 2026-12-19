from __future__ import annotations

import math
import time
import threading
from typing import Any, Dict

from tted.tree_format import TextTree
from tted.computation import tted as _tted, stted as _stted, alignment_metrics


class TokenRateLimiter:
    def __init__(self, tokens_per_minute: int = 30000, safety_factor: float = 0.8):
        import tiktoken

        self.tokens_per_minute = tokens_per_minute
        self.limit = tokens_per_minute * safety_factor  # e.g., 24 000
        self.last_request_time = 0.0
        self.lock = threading.Lock()
        # Use cl100k_base (GPT-4) encoding; adjust if using another model
        self.encoder = tiktoken.get_encoding("cl100k_base")

    def count_tokens(self, text: str) -> int:
        return len(self.encoder.encode(text))

    def wait_if_needed(self, prompt_tokens: int, estimated_output_tokens: int = 500):
        """
        Estimate total tokens for this request and sleep if needed to stay under the TPM limit.
        """
        total_tokens = prompt_tokens + estimated_output_tokens
        with self.lock:
            now = time.time()
            # Time needed to respect the limit
            needed_interval = (total_tokens / self.limit) * 60.0  # seconds
            elapsed = now - self.last_request_time
            if elapsed < needed_interval:
                sleep_time = needed_interval - elapsed
                time.sleep(sleep_time)
            self.last_request_time = time.time()


def rouge_score(tree_a: TextTree, tree_b: TextTree, at: int | None = None):
    '''
    Calculate text tree similarity with ROUGE (as linear texts).
    The sentences of the tree are ordered in DFS order.

    Arguments:
        tree_a, tree_b: TextTree - trees to compare;
        at: int | None = None - if not None, trees are compared up to specified depth.

    Returns:
        rouge_scores: Score dict from rouge_score.RougeScorer (keys rouge1/rouge2/rougeL).
    '''
    tree_1 = tree_a.copy()
    tree_2 = tree_b.copy()

    if at is not None:
        tree_1 = tree_1.at(at)
        tree_2 = tree_2.at(at)

    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    rouge_scores = scorer.score(tree_1.text_dfs(), tree_2.text_dfs())

    return rouge_scores


def bertscore(tree_a: TextTree, tree_b: TextTree, at: int | None = None):
    '''
    Calculate text tree similarity with BERTScore (as linear texts).
    The sentences of the tree are ordered in DFS order.

    Arguments:
        tree_a, tree_b: TextTree - trees to compare;
        at: int | None = None - if not None, trees are compared up to specified depth.

    Returns:
        score: float - BERTScore similarity coefficient.
    '''
    tree_1 = tree_a.copy()
    tree_2 = tree_b.copy()

    if at is not None:
        tree_1 = tree_1.at(at)
        tree_2 = tree_2.at(at)

    from bert_score import score as _bertscore

    score = float(_bertscore([tree_1.text_dfs()], [tree_2.text_dfs()], lang='en')[0])

    return score


def summac_conv(tree: TextTree, doc_file: str, at: int | None = None):
    '''
    Calculate hierarchical summary consistency with SummaCConv.
    The sentences of the tree are ordered in DFS order.

    Arguments:
        tree: TextTree - candidate hierarchical summary;
        doc_file: str - name of the file with the source document;
        at: int | None = None - if not None, trees are compared up to specified depth.

    Returns:
        score: float - SummaCConv consistency score.
    '''
    from summac.model_summac import SummaCConv

    summary = tree.copy()

    if at is not None:
        summary = summary.at(at)

    with open(doc_file, 'r', encoding='utf-8') as f:
        document = f.read()

    model_conv = SummaCConv(granularity="sentence", device="cuda")
    score_conv = model_conv.score([document], [summary.text_dfs()])
    score = float(score_conv['scores'][0])

    return score


def summac_zs(tree: TextTree, doc_file: str, at: int | None = None):
    '''
    Calculate hierarchical summary consistency with SummaCZS.
    The sentences of the tree are ordered in DFS order.

    Arguments:
        tree: TextTree - candidate hierarchical summary;
        doc_file: str - name of the file with the source document;
        at: int | None = None - if not None, trees are compared up to specified depth.

    Returns:
        score: float - SummaCZS consistency score.
    '''
    from summac.model_summac import SummaCZS

    summary = tree.copy()

    if at is not None:
        summary = summary.at(at)

    with open(doc_file, 'r', encoding='utf-8') as f:
        document = f.read()

    model_zs = SummaCZS(granularity="sentence", model_name="vitc-base", device="cuda")
    score_zs = model_zs.score([document], [summary.text_dfs()])
    score = float(math.exp(score_zs['scores'][0]))

    return score


def extend_to(arr, length):
    '''Helper function to extend array to needed length'''
    return [arr[i] if i < len(arr) else arr[-1] for i in range(length)]


def calculate_comparative_metrics(
    tree_a: TextTree, 
    tree_b: TextTree, 
    encoder, 
    embedding_dist, 
    threshold: float,
    normalize: bool = True,
    unordered: bool = True,
    use_context: bool = False,
    up_to: int | None = None,
):
    '''
    Calculates all comparative metrics for a pair of text trees.
    Returns them in a dictionary.
    '''
    def cummean(arr):
        """Helper function for cumulative mean calculation."""
        return [sum(arr[:i]) / i for i in range(1, len(arr) + 1)]
    
    max_depth = max((max(tree_a.depths.values()), max(tree_b.depths.values())))

    tted_full = [
        _tted(
            tree_a, 
            tree_b, 
            encoder, 
            embedding_dist, 
            normalize=normalize, 
            unordered=unordered, 
            at=k, 
            use_context=use_context,
            backtrace=True,
        ) for k in range(1, max_depth+1)
    ]
    tted = [item[0] for item in tted_full]

    align_metrics = [
        alignment_metrics(
            tted_full[i][1], 
            tted[i],
            tree_a.at(i+1), 
            tree_b.at(i+1), 
            threshold
        ) for i in range(max_depth)
    ]

    ins_cost = [item['ins_cost'] for i, item in enumerate(align_metrics)] 
    del_cost = [item['del_cost'] for i, item in enumerate(align_metrics)] 
    struct_cost = [item['struct_cost'] for i, item in enumerate(align_metrics)] 
    sem_cost = [item['sem_cost'] for i, item in enumerate(align_metrics)] 
    avg_sem_cost = [item['avg_sem_cost'] for item in align_metrics] 
    avg_depth_diff = [item['avg_depth_diff'] for item in align_metrics] 
    equiv_count = [item['equiv_count'] for item in align_metrics] 

    avg_tted = cummean(tted)

    stted = [
        _stted(
            tree_a,
            tree_b,
            encoder,
            embedding_dist,
            threshold=threshold,
            normalize=normalize,
            unordered = True,
            at=k,
            backtrace=False,
        ) for k in range(1, max_depth+1)
    ]

    rouge = [
        rouge_score(tree_a, tree_b, at=k) for k in range(1, max_depth+1)
    ]
    rouge_1 = [rouge[i]['rouge1'].fmeasure for i in range(max_depth)]
    rouge_2 = [rouge[i]['rouge2'].fmeasure for i in range(max_depth)]
    rouge_l = [rouge[i]['rougeL'].fmeasure for i in range(max_depth)]

    bertscores = [
        bertscore(tree_a, tree_b, at=k) for k in range(1, max_depth+1)
    ]

    if up_to is not None:
        tted = extend_to(tted, up_to)
        avg_tted = extend_to(tted, up_to)
        stted = extend_to(stted, up_to)
        rouge_1 = extend_to(rouge_1, up_to)
        rouge_2 = extend_to(rouge_2, up_to)
        rouge_l = extend_to(rouge_l, up_to)
        bertscores = extend_to(bertscores, up_to)
        ins_cost = extend_to(ins_cost, up_to)
        del_cost = extend_to(del_cost, up_to)
        struct_cost = extend_to(struct_cost, up_to)
        sem_cost = extend_to(sem_cost, up_to)
        avg_sem_cost = extend_to(avg_sem_cost, up_to)
        avg_depth_diff = extend_to(avg_depth_diff, up_to)
        equiv_count = extend_to(equiv_count, up_to)
    
    return {
        'tted': tted,
        'avg_tted': avg_tted,
        'stted': stted,
        'rouge-1': rouge_1,
        'rouge-2': rouge_2,
        'rouge-l': rouge_l,
        'bertscore': bertscores,
        'ins_cost': ins_cost,
        'del_cost': del_cost,
        'struct_cost': struct_cost,
        'sem_cost': sem_cost,
        'avg_sem_cost': avg_sem_cost,
        'avg_depth_diff': avg_depth_diff,
        'equiv_count': equiv_count,
    }


def calculate_consistency_metrics(
    tree: TextTree, 
    doc_file: str,
    up_to: int | None = None,
    conv: bool = True,
):
    '''
    Calculates consistency metrics for a hierarchical summary and source document.
    Returns them in a dictionary.
    '''
    
    max_depth = max(tree.depths.values())

    scores_zs = [
        summac_zs(tree, doc_file, at=k) for k in range(1, max_depth+1)
    ]

    if not conv:
        if up_to is not None:
            scores_zs = extend_to(scores_zs, up_to)
        return {'summac_zs': scores_zs}

    scores_conv = [
        summac_conv(tree, doc_file, at=k) for k in range(1, max_depth+1)
    ]

    if up_to is not None:
        scores_zs = extend_to(scores_zs, up_to)
        scores_conv = extend_to(scores_conv, up_to)
    
    return {
        'summac_conv': scores_conv,
        'summac_zs': scores_zs,
    }


def _build_geval_metrics(model: str = "gpt-4o-mini") -> dict[str, Any]:
    """
    Build the four original G-Eval summarization metrics:
    coherence, consistency, fluency, relevance.

    DeepEval scores are normalized to 0..1.
    """
    from deepeval.metrics import GEval
    from deepeval.test_case import LLMTestCaseParams

    coherence = GEval(
        name="Coherence",
        model=model,
        evaluation_steps=[
            "Read the source document and identify its main topic and key points.",
            "Read the summary and determine whether the information is presented in a clear, logical, and easy-to-follow order.",
            "Check whether the sentences connect naturally and form a well-structured whole rather than a disjoint list of facts.",
            "Assign a score based on the overall coherence of the summary."
        ],
        evaluation_params=[
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.CONTEXT,
        ],
        async_mode=False,
        verbose_mode=False,
    )

    consistency = GEval(
        name="Consistency",
        model=model,
        evaluation_steps=[
            "Read the source document carefully and identify the key factual claims, entities, numbers, and relationships.",
            "Read the summary and compare each factual statement against the source document.",
            "Penalize any hallucination, contradiction, unsupported statement, or misleading distortion.",
            "Assign a score based on how factually consistent the summary is with the source document."
        ],
        evaluation_params=[
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.CONTEXT,
        ],
        async_mode=False,
        verbose_mode=False,
    )

    fluency = GEval(
        name="Fluency",
        model=model,
        evaluation_steps=[
            "Read the summary carefully.",
            "Assess grammar, spelling, punctuation, phrasing, and readability.",
            "Check whether the summary sounds natural and well-written, without awkward or broken language.",
            "Assign a score based on the fluency of the summary."
        ],
        evaluation_params=[
            LLMTestCaseParams.ACTUAL_OUTPUT,
        ],
        async_mode=False,
        verbose_mode=False,
    )

    relevance = GEval(
        name="Relevance",
        model=model,
        evaluation_steps=[
            "Read the source document and identify its main topic and most important points.",
            "Read the summary and determine whether it includes the important information from the source.",
            "Penalize statements that are off-topic, trivial relative to the source, or miss central content.",
            "Assign a score based on how relevant the summary content is to the source document."
        ],
        evaluation_params=[
            LLMTestCaseParams.ACTUAL_OUTPUT,
            LLMTestCaseParams.CONTEXT,
        ],
        async_mode=False,
        verbose_mode=False,
    )

    return {
        "coherence": coherence,
        "consistency": consistency,
        "fluency": fluency,
        "relevance": relevance,
    }


_global_limiter: TokenRateLimiter | None = None


def _get_global_limiter() -> TokenRateLimiter:
    global _global_limiter
    if _global_limiter is None:
        _global_limiter = TokenRateLimiter(tokens_per_minute=200000)
    return _global_limiter


def geval_summary_scores(
    summary: str,
    source_document: str,
    *,
    model: str = "gpt-4o-mini",
    include_reasons: bool = True,
) -> Dict[str, Any]:
    """
    Score a summary with DeepEval's GEval on the original paper's
    summarization dimensions: coherence, consistency, fluency, relevance.

    Parameters
    ----------
    summary:
        Candidate summary to evaluate.
    source_document:
        Source text the summary is supposed to summarize.
    model:
        Judge model passed to DeepEval GEval.
    include_reasons:
        Whether to include DeepEval's textual reason for each metric.

    Returns
    -------
    dict
        Example:
        {
            "coherence": {"score": 0.84, "reason": "..."},
            "consistency": {"score": 0.91, "reason": "..."},
            "fluency": {"score": 0.96, "reason": "..."},
            "relevance": {"score": 0.79, "reason": "..."},
            "overall": 0.875
        }

    Notes
    -----
    - Requires `OPENAI_API_KEY` (or the provider config your DeepEval setup uses).
    - DeepEval normalizes GEval scores to 0..1.
    """
    if not isinstance(summary, str) or not summary.strip():
        raise ValueError("summary must be a non-empty string")
    if not isinstance(source_document, str) or not source_document.strip():
        raise ValueError("source_document must be a non-empty string")

    from deepeval.test_case import LLMTestCase

    metrics = _build_geval_metrics(model=model)

    # DeepEval supports CONTEXT as an evaluation parameter.
    # In practice, passing the source document as context lets the judge
    # compare the summary against the original text.
    #
    # Some DeepEval versions/use-cases expect context-like fields as a list.
    # If your installed version expects a plain string instead, change:
    #     context=[source_document]
    # to:
    #     context=source_document
    test_case = LLMTestCase(
        input="Summarize the source document.",
        actual_output=summary,
        context=[source_document],
    )
    # Count tokens for the entire prompt (source + summary)
    # DeepEval constructs the prompt internally, but we can approximate:
    limiter = _get_global_limiter()
    prompt_text = source_document + "\n\n" + summary
    prompt_tokens = limiter.count_tokens(prompt_text)
    # Estimate output tokens (G-Eval returns a score and possibly a reason)
    estimated_output = 300 if include_reasons else 50

    results: Dict[str, Any] = {}
    numeric_scores = []

    for name, metric in metrics.items():
        # Wait if needed – this blocks until it's safe to send the request
        limiter.wait_if_needed(prompt_tokens, estimated_output)
        score = float(metric.measure(test_case))

        numeric_scores.append(score)

        if include_reasons:
            results[name] = {
                "score": score,
                "reason": getattr(metric, "reason", None),
            }
        else:
            results[name] = score

    results["overall"] = sum(numeric_scores) / len(numeric_scores)
    return results


def calculate_g_eval(
    tree: TextTree, 
    doc_file: str,
    up_to: int | None = None,
):
    '''
    Calculates G-Eval metrics for a hierarchical summary and source document.
    Returns them in a dictionary.
    '''
    max_depth = max(tree.depths.values())
    summary = tree.copy()
    with open(doc_file, 'r', encoding='utf-8') as f:
        source = f.read()

    scores = []
    for k in range(1, max_depth):
        scores.append(geval_summary_scores(summary.at(k).text_dfs(), source, include_reasons=False))

    scores_flu = [score['fluency'] for score in scores]
    scores_coh = [score['coherence'] for score in scores]
    scores_rel = [score['relevance'] for score in scores]
    scores_con = [score['consistency'] for score in scores]
    scores_ove = [score['overall'] for score in scores]    

    if up_to is not None:
        scores_coh = extend_to(scores_coh, up_to)
        scores_con = extend_to(scores_con, up_to)
        scores_rel = extend_to(scores_rel, up_to)
        scores_flu = extend_to(scores_flu, up_to)
        scores_ove = extend_to(scores_ove, up_to)
    
    return {
        'consistency': scores_con,
        'coherence': scores_coh,
        'fluency': scores_flu,
        'relevance': scores_rel,
        'overall': scores_ove,
    }