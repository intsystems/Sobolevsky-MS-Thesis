import os
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

from sentence_transformers import SentenceTransformer

from tted.tree_format import TextTree
from metrics import calculate_comparative_metrics, calculate_consistency_metrics, calculate_g_eval


def run_comparative_evaluation(papers, authors, models, save=True):
    '''
    Calculates all comparative metrics for given set of hierarchical summaries.
    Specifically, this experiment calculates:
    a) best model-human metrics;
    b) mean human-human metrics.
    The format of input data is "maps/{paper_name}/{paper_name}_{author/model}.json"

    Arguments:
        papers - list of paper names;
        authors - list of authors;
        models - list of model names.

    Returns:
        model_human_stats - best values of model-human metrics for each model;
        human_human_stats - values of human-human metrics.
    '''
    encoder = SentenceTransformer('sentence-transformers/paraphrase-distilroberta-base-v2')
    def cos_dist(a_embedding, b_embedding):
        return np.sqrt(abs(1 - encoder.similarity(a_embedding, b_embedding)))

    max_depth = 5

    # max_depth = 0
    # for paper in papers:
    #     for author in models + authors:
    #         if not Path(f'maps/{paper}/{paper}_{author}.json').is_file():
    #             continue
    #         tree = TextTree.from_json(f'maps/{paper}/{paper}_{author}.json')
    #         max_depth = max(max_depth, max(tree.depths.values()))

    model_human_stats = {}
    for model in models:
        model_human_stats[model] = []
        for paper in tqdm(papers):
            full_stats = []
            for author in authors:
                if not Path(f'maps/{paper}/{paper}_{author}.json').is_file():
                    continue
                A = TextTree.from_json(f'maps/{paper}/{paper}_{author}.json')
                B = TextTree.from_json(f'maps/{paper}/{paper}_{model}.json')
                full_stats.append(
                    calculate_comparative_metrics(
                        A, B, 
                        encoder.encode, 
                        cos_dist, 
                        threshold=0.656, 
                        normalize=True, 
                        unordered=False, 
                        up_to=max_depth,
                    )
                )
                
            best_stats = {
                label: list(np.min(
                    [stats[label] for stats in full_stats], 
                    axis=0,
                )) for label in [
                    'tted', 'stted', 'avg_tted', 'avg_sem_cost', 'avg_depth_diff',
                    'ins_cost', 'del_cost', 'struct_cost', 'sem_cost',
                ]
            } | {
                label: list(np.max(
                    [stats[label] for stats in full_stats], 
                    axis=0,
                )) for label in ['rouge-1', 'rouge-2', 'rouge-l', 'bertscore', 'equiv_count']
            }

            model_human_stats[model].append(best_stats)

    if save:
        os.makedirs("results/stats", exist_ok=True)

        for model in models:
            filename = f'results/stats/{model}_comparative.json'
            with open(filename, 'w') as f:
                json.dump(model_human_stats[model], f, indent=2)

    human_human_stats = []
    for paper in tqdm(papers):
        for i in range(len(authors) - 1):
            for j in range(i + 1, len(authors)):
                if not Path(f'maps/{paper}/{paper}_{authors[i]}.json').is_file():
                    continue
                if not Path(f'maps/{paper}/{paper}_{authors[j]}.json').is_file():
                    continue
                A = TextTree.from_json(f'maps/{paper}/{paper}_{authors[i]}.json')
                B = TextTree.from_json(f'maps/{paper}/{paper}_{authors[j]}.json')
                human_human_stats.append(
                    calculate_comparative_metrics(
                        A, B, 
                        encoder.encode, 
                        cos_dist, 
                        threshold=0.656, 
                        normalize=True, 
                        unordered=False, 
                        up_to=max_depth,
                    )
                )

    if save:
        filename = f'results/stats/human_comparative.json'
        with open(filename, 'w') as f:
            json.dump(human_human_stats, f, indent=2)
    
    return model_human_stats, human_human_stats


def run_consistency_evaluation(papers, authors, models, save=True, conv=True):
    '''
    Calculates consistency metrics for given set of hierarchical summaries.
    Specifically, this experiment calculates two SummaC variants.
    The format of input data is "maps/{paper_name}/{paper_name}_{author/model}.json"
    The format of source documents is "input/{paper_name}.md"

    Arguments:
        papers - list of paper names;
        authors - list of authors;
        models - list of model names.

    Returns:
        model_stats - values of model scores for each model;
        human_stats - values of human scores.
    '''

    max_depth = 0
    for paper in papers:
        for author in models + authors:
            if not Path(f'maps/{paper}/{paper}_{author}.json').is_file():
                continue
            tree = TextTree.from_json(f'maps/{paper}/{paper}_{author}.json')
            max_depth = max(max_depth, max(tree.depths.values()))

    model_stats = {}
    for model in models:
        model_stats[model] = []
        for paper in tqdm(papers):
            summary = TextTree.from_json(f'maps/{paper}/{paper}_{model}.json')
            doc_file = f'input/{paper}.md'

            stats = calculate_consistency_metrics(
                summary,
                doc_file,
                up_to=max_depth,
                conv=conv,
            )

            model_stats[model].append(stats)

    if save:
        os.makedirs("results/stats", exist_ok=True)

        for model in models:
            filename = f'results/stats/{model}_consistency.json'
            with open(filename, 'w') as f:
                json.dump(model_stats[model], f, indent=2)

    human_stats = []
    for paper in tqdm(papers):
        doc_file = f'input/{paper}.md'
        for author in authors:
            if not Path(f'maps/{paper}/{paper}_{author}.json').is_file():
                continue
            summary = TextTree.from_json(f'maps/{paper}/{paper}_{author}.json')

            stats = calculate_consistency_metrics(
                summary,
                doc_file,
                up_to=max_depth,
                conv=conv,
            )

            human_stats.append(stats)

    if save:
        filename = f'results/stats/human_consistency.json'
        with open(filename, 'w') as f:
            json.dump(human_stats, f, indent=2)
    
    return model_stats, human_stats


def run_g_eval(papers, authors, models, save=True):
    '''
    Calculates G-Eval metrics for given set of hierarchical summaries.
    Specifically, this experiment calculates coherence, consistency, fluency, relevance and overall scores.
    The format of input data is "maps/{paper_name}/{paper_name}_{author/model}.json"
    The format of source documents is "input/{paper_name}.md"

    Arguments:
        papers - list of paper names;
        authors - list of authors;
        models - list of model names.

    Returns:
        model_stats - values of model scores for each model;
        human_stats - values of human scores.
    '''

    max_depth = 5

    # max_depth = 0
    # for paper in papers:
    #     for author in models + authors:
    #         if not Path(f'maps/{paper}/{paper}_{author}.json').is_file():
    #             continue
    #         tree = TextTree.from_json(f'maps/{paper}/{paper}_{author}.json')
    #         max_depth = max(max_depth, max(tree.depths.values()))

    model_stats = {}
    for model in models:
        model_stats[model] = []
        for paper in tqdm(papers):
            summary = TextTree.from_json(f'maps/{paper}/{paper}_{model}.json')
            doc_file = f'input/{paper}.md'

            stats = calculate_g_eval(
                summary,
                doc_file,
                up_to=max_depth,
            )

            model_stats[model].append(stats)

        if save:
            os.makedirs("results/stats", exist_ok=True)

            filename = f'results/stats/{model}_geval.json'
            with open(filename, 'w') as f:
                json.dump(model_stats[model], f, indent=2)

    human_stats = []
    for paper in tqdm(papers):
        doc_file = f'input/{paper}.md'
        for author in authors:
            if not Path(f'maps/{paper}/{paper}_{author}.json').is_file():
                continue
            summary = TextTree.from_json(f'maps/{paper}/{paper}_{author}.json')

            stats = calculate_g_eval(
                summary,
                doc_file,
                up_to=max_depth,
            )

            human_stats.append(stats)

    if save:
        filename = f'results/stats/human_geval.json'
        with open(filename, 'w') as f:
            json.dump(human_stats, f, indent=2)
    
    return model_stats, human_stats


def plot_metric(model_stats, human_stats, metric_name: str, save: bool = True, filename: str = None):
    '''
    Plot given metric for human-human and model-human pairs.
    '''
    # Plot formatting
    plt.rcParams['font.family'] = 'DejaVu Serif'
    plt.rcParams['lines.linewidth'] = 2
    plt.rcParams['lines.markersize'] = 12
    plt.rcParams['xtick.labelsize'] = 24
    plt.rcParams['ytick.labelsize'] = 24
    plt.rcParams['legend.fontsize'] = 24
    plt.rcParams['axes.titlesize'] = 36
    plt.rcParams['axes.labelsize'] = 24

    fig, ax = plt.subplots(figsize=(7, 9))

    m_h_stat = {}
    for model_name in model_stats.keys():
        m_h_stat[model_name] = [stat[metric_name] for stat in model_stats[model_name]]
    h_h_stat = [stat[metric_name] for stat in human_stats]

    m_h_mean, m_h_std = {}, {}
    for model_name in model_stats.keys():
        m_h_mean[model_name] = np.mean(m_h_stat[model_name], axis=0)[1:-1]
        m_h_std[model_name] = np.std(m_h_stat[model_name], axis=0)[1:-1]
    h_h_mean, h_h_std = np.mean(h_h_stat, axis=0)[1:-1], np.std(h_h_stat, axis=0)[1:-1]

    max_k = len(h_h_mean) + 2
    grid = np.arange(2, max_k)
    
    plt.plot(grid, h_h_mean, label='Average human', marker='.')
    plt.fill_between(grid, h_h_mean - h_h_std, h_h_mean + h_h_std, alpha=0.3)

    markers = ['*', 's', 'p', 'v', '^', 'X']
    linestyles = ['--', '-.', ':', '-', '--', '-.']
    i = 0
    
    for model_name in model_stats.keys():
        plt.plot(grid, m_h_mean[model_name], label=model_name, marker=markers[i], linestyle=linestyles[i])
        i = (i + 1) % 6
        plt.fill_between(grid, m_h_mean[model_name] - m_h_std[model_name], m_h_mean[model_name] + m_h_std[model_name], alpha=0.3)
            
    plt.xlabel(r'Depth $k$')
    plt.ylabel(metric_name)
    plt.grid()
    plt.legend()
    # plt.ylim((0, 1))

    if save:
        os.makedirs("results/img", exist_ok=True)
        if filename is None:
            filename = f'results/img/{metric_name}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        
    plt.show()
    plt.close()


def plot_tted_components(stats, model_name, save=True):
    """
    Plot TTED decomposition in the form of a stack plot from given model/human stats.
    """
    comp_names = ['ins_cost', 'del_cost', 'sem_cost']
    comps = {}
    for comp in comp_names:
        comps[comp] = [stat[comp] for stat in stats]

    comp_means = {comp: np.mean(comps[comp], axis=0) for comp in comp_names}

    max_k = len(comp_means['ins_cost'])
    grid = np.arange(1, max_k + 1)
    
    plt.stackplot(grid, comp_means.values(), labels=comp_means.keys())
            
    plt.xlabel(r'Depth $k$')
    plt.ylabel('TTED')
    plt.grid()
    plt.legend()
    plt.ylim((0, 1))

    if save:
        os.makedirs("results/img", exist_ok=True)
        filename = f'results/img/{model_name}_comps.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        
    plt.show()
    plt.close()
    