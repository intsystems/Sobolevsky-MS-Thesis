from .tree_format import TextTree
from edist.ted import ted, ted_backtrace
from edist.uted import uted, uted_backtrace


def precompute_dists(tree_a: TextTree, tree_b: TextTree, encoder, embedding_dist):
    '''
    A helper function to precompute semantic distance between pairs of sentences in two text trees.

    Arguments:
        tree_a, tree_b: TextTree - two text tree instances;
        encoder - function that encodes text to vectors;
        embedding_dist - function used to measure distance between text embeddings;

    Output:
        sentence_dists: dict(dict(string: float)) - a 2-D dict containing scores for each pair of sentences from tree_a and tree_b.
        sentence_weights: dict(string: float) - a dict containing sentence weights (that is, distances to "") for deletion and insertion operation costs
    '''
    sentences_a, sentences_b = tree_a.nodes, tree_b.nodes
    embeddings_a, embeddings_b = list(encoder(sentences_a)), list(encoder(sentences_b))

    sentence_dists = {}
    for sentence in sentences_a:
        sentence_dists[sentence] = {}

    for sent_a, emb_a in zip(sentences_a, embeddings_a):
        for sent_b, emb_b in zip(sentences_b, embeddings_b):
            sentence_dists[sent_a][sent_b] = float(embedding_dist(emb_a, emb_b))

    sentence_weights = {}
    empty_emb = encoder("")
    for sent, emb in zip(sentences_a + sentences_b, embeddings_a + embeddings_b):
        sentence_weights[sent] = float(embedding_dist(emb, empty_emb))

    return sentence_dists, sentence_weights


def precompute_equivs(tree_a: TextTree, tree_b: TextTree, encoder, embedding_dist, threshold: float):
    '''
    A helper function to predetermine equivalence between pairs of sentences in two text trees.

    Arguments:
        tree_a, tree_b: TextTree - two text tree instances;
        encoder - function that encodes text to vectors;
        embedding_dist - function used to measure distance between text embeddings.
        threshold: int - the value of distance up to which sentences are considered equivalent;

    Output:
        sentence_equivs: dict(dict(string: bool)) - a 2-D dict containing equivalence flags for each pair of sentences from tree_a and tree_b.
    '''
    sentence_dists, _ = precompute_dists(tree_a, tree_b, encoder, embedding_dist)
    
    sentence_equivs = {
        sent_a: {
            sent_b: sentence_dists[sent_a][sent_b] <= threshold for sent_b in sentence_dists[sent_a].keys()
        } for sent_a in sentence_dists.keys()
    }

    return sentence_equivs


def tted(
    tree_1: TextTree, 
    tree_2: TextTree, 
    encoder, 
    embedding_dist, 
    normalize: bool = False, 
    unordered: bool = True, 
    use_context: bool = False, 
    at: int | None = None,
    backtrace: bool = False,
):
    '''
    The function that calculates tree edit distance between to trees given a similarity function for sentence pairs.
    
    Arguments:
        tree_1, tree_2: TextTree - two text tree instances to be compared;
        encoder - function that encodes text to vectors;
        embedding_dist - function used to measure distance between text embeddings;
        normalize: bool - flag indicating whether the distance is normalized;
        unordered: bool - flag indicating whether the trees are considered unordered;
        use_context: bool - a flag indicating whether parents of the given node will be used as context for sentence comparison;
        at: int | None - if not None, the trees are trimmed to the specified depth (TTED@k);
        backtrace: bool - if True, the optimal alignment of the trees is returned as well in the edist.alignment.Alignment format

    Output:
        dist: float - the calculated TTED between tree_a and tree_b
    '''
    tree_a = tree_1.copy()
    tree_b = tree_2.copy()

    if at is not None:
        tree_a = tree_a.at(at)
        tree_b = tree_b.at(at)
    
    if use_context:
        tree_a = tree_a.add_context()
        tree_b = tree_b.add_context()

    sentence_dists, sentence_weights = precompute_dists(tree_a, tree_b, encoder, embedding_dist)

    def update_cost(node_a: str, node_b: str):
        if node_a is None:
            return sentence_weights[node_b]
        if node_b is None:
            return sentence_weights[node_a]
        
        return sentence_dists[node_a][node_b]

    if backtrace:
        if unordered:
            align = uted_backtrace(*tree_a.nodes_and_adj(), *tree_b.nodes_and_adj(), update_cost)
        else:
            align = ted_backtrace(*tree_a.nodes_and_adj(), *tree_b.nodes_and_adj(), update_cost)
        
        dist = align.cost(tree_a.nodes, tree_b.nodes, update_cost)

        alignment = []
        for pair in align:
            cost = pair.cost(tree_a.nodes, tree_b.nodes, update_cost)
            alignment.append((pair._left, pair._right, cost))

    else:
        if unordered:
            dist = uted(*tree_a.nodes_and_adj(), *tree_b.nodes_and_adj(), update_cost)
        else:
            dist = ted(*tree_a.nodes_and_adj(), *tree_b.nodes_and_adj(), update_cost)

    if normalize:
        dist = 2 * dist / (float(max(sentence_weights.values())) * (len(tree_a) + len(tree_b)) + dist)

    if backtrace:
        return dist, alignment
    return dist


def avg_tted(
    tree_1: TextTree, 
    tree_2: TextTree, 
    encoder, 
    embedding_dist, 
    unordered: bool = True, 
    use_context: bool = False,
    at: int | None = None,
):
    '''
    Function that calculates AvgTTED - average normalized TTED@k for all depths k (or up to a certain depth if specified).
    
    Arguments:
        tree_1, tree_2: TextTree - two text tree instances to be compared;
        encoder - function that encodes text to vectors;
        embedding_dist - function used to measure distance between text embeddings;
        unordered: bool - flag indicating whether the trees are considered unordered;
        use_context: bool - a flag indicating whether parents of the given node will be used as context for sentence comparison;
        at: int | None - If not None, AvgTTED@k will be computed (up to the specified depth).

    Output:
        dist: float - the calculated AvgTTED between tree_1 and tree_2
    '''
    max_depth = max((max(tree_1.depths.values()), max(tree_2.depths.values())))
    if at is not None:
        max_depth = min(at, max_depth)

    dists = []
    for depth in range(1, max_depth+1):
        dists.append(
            tted(tree_1, tree_2, encoder, embedding_dist, normalize=True, unordered=unordered, use_context=use_context, at=depth)
        )

    return sum(dists) / len(dists)


def stted(
    tree_1: TextTree,
    tree_2: TextTree,
    encoder,
    embedding_dist,
    threshold: int,
    normalize: bool = False,
    unordered: bool = True,
    at: int | None = None,
    backtrace: bool = False,
):
    '''
    Function that calculates structural TTED (STTED) - a version of standard tree edit distance (TED) for text trees.
    Every pair of sentences is considered either equivalent (d = 1) or non-equivalent (d = 0).
    The equivalence of sentences is determined using the specified encoder with the given embedding distance
    function and distance threshold.
    
    Arguments:
        tree_1, tree_2: TextTree - two text tree instances to be compared;
        encoder - function that encodes text to vectors;
        embedding_sim - function used to measure distance between text embeddings;
        threshold: int - the value of distance up to which sentences are considered equivalent;
        normalize: bool - flag indicating whether the distance is normalized;
        unordered: bool - flag indicating whether the trees are considered unordered;
        at: int | None - If not None, STTED@k will be computed (up to the specified depth).

    Output:
        dist: float - the calculated STTED between tree_1 and tree_2.
    '''
    tree_a = tree_1.copy()
    tree_b = tree_2.copy()

    if at is not None:
        tree_a = tree_a.at(at)
        tree_b = tree_b.at(at)

    sentence_equivs = precompute_equivs(tree_a, tree_b, encoder, embedding_dist, threshold)

    def update_cost(node_a: str, node_b: str):
        if node_a is None or node_b is None:
            return 1
        return 0 if sentence_equivs[node_a][node_b] else 1

    if backtrace:
        if unordered:
            align = uted_backtrace(*tree_a.nodes_and_adj(), *tree_b.nodes_and_adj(), update_cost)
        else:
            align = ted_backtrace(*tree_a.nodes_and_adj(), *tree_b.nodes_and_adj(), update_cost)
        
        dist = align.cost(tree_a.nodes, tree_b.nodes, update_cost)

        alignment = []
        for pair in align:
            cost = pair.cost(tree_a.nodes, tree_b.nodes, update_cost)
            alignment.append((pair._left, pair._right, cost))

    else:
        if unordered:
            dist = uted(*tree_a.nodes_and_adj(), *tree_b.nodes_and_adj(), update_cost)
        else:
            dist = ted(*tree_a.nodes_and_adj(), *tree_b.nodes_and_adj(), update_cost)

    if normalize:
        dist = 2 * dist / (len(tree_a) + len(tree_b) + dist)
          
    if backtrace:
        return dist, alignment
    return dist


def alignment_metrics(alignment, dist, tree_a, tree_b, threshold):
    '''
    Calculate the following metrics on tree alignments:
    - Cost of insertion operations.
    - Cost of deletion operations.
    - Cost of semantic edits (update operations).
    - Cost of structural edits (insertions + deletions).
    - Average semantic distance between aligned nodes.
    - Average depth difference for aligned nodes.
    - Fraction of equivalent pairs among aligned nodes.

    Arguments:
        alignment: list - alignment returned by tted(...) with backtrace=True;
        dist - distance returned by tted(...)
        tree_a, tree_b: TextTree - aligned text trees;
        threshold - distance threshold for equivalence determination.

    Returns:
        dict containing all specified metrics.
    '''
    ins_cost = 0
    del_cost = 0
    sem_cost = 0
    sem_count = 0
    depth_diff = 0
    equiv_count = 0
    
    for left, right, cost in alignment:
        if left == -1:
            ins_cost += cost
        elif right == -1:
            del_cost += cost
        else:
            sem_cost += cost
            sem_count += 1
            depth_diff += abs(tree_a.depths[left] - tree_b.depths[right])
            if cost <= threshold:
                equiv_count += 1

    struct_cost = del_cost + ins_cost
    full_cost = struct_cost + sem_cost

    return {
        'ins_cost': 0 if full_cost == 0 else ins_cost / full_cost * dist, 
        'del_cost': 0 if full_cost == 0 else del_cost / full_cost * dist,
        'struct_cost': 0 if full_cost == 0 else struct_cost / full_cost * dist, 
        'sem_cost': 1 if full_cost == 0 else sem_cost / full_cost * dist,
        'avg_sem_cost': sem_cost / sem_count,
        'avg_depth_diff': depth_diff / sem_count,
        'equiv_count': equiv_count / sem_count,
    }