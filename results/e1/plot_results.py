import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

METRICS = ["Hamming loss ↓", "Subset acc. ↑", "Macro F1 ↑", "Micro F1 ↑",
           "Ranking loss ↓", "Avg. precision ↑", "One error ↓"]   
COVERAGE_LABEL = "Coverage ↓"                                      
CLFS = ["DT", "kNN", "LR", "SVM"]
CLF_NAMES = {"DT": "Drzewo decyzyjne", "kNN": "kNN",
             "LR": "Regresja logistyczna", "SVM": "SVM"}
METHODS = ["BR", "CC", "ECC"]
PALETTE = {  
    "DT":  ["#9ecae1", "#4292c6", "#08519c"],
    "kNN": ["#fdae6b", "#f16913", "#a63603"],
    "LR":  ["#a1d99b", "#41ab5d", "#006d2c"],
    "SVM": ["#bdbdbd", "#737373", "#252525"],
}

def plot_dataset(name, mean, std, outfile_stem):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13, 5),
        gridspec_kw={"width_ratios": [7, 1.6], "wspace": 0.12})

    series = [(c, m) for c in CLFS for m in METHODS]  
    n = len(series)
    w = 0.8 / n

    def draw(ax, idxs):
        x = np.arange(len(idxs))
        for i, (c, m) in enumerate(series):
            vals = [mean[(m, c)][j] for j in idxs]
            errs = [std[(m, c)][j] for j in idxs]
            ax.bar(x - 0.4 + w * (i + 0.5), vals, w * 0.95,
                   color=PALETTE[c][METHODS.index(m)],
                   label=f"{CLF_NAMES[c]} – {m}", linewidth=0,
                   yerr=errs,
                   error_kw=dict(ecolor="#222", elinewidth=0.7,
                                 capsize=1.2, capthick=0.7))
        ax.set_xticks(x)
        ax.grid(axis="y", color="#e3e3e3", linewidth=0.7)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.spines["left"].set_color("#999")
        ax.spines["bottom"].set_color("#999")
        ax.tick_params(length=0)

    def top(idxs, margin=1.08):
        """Maksimum (średnia + std) dla podanych metryk, z niewielkim zapasem."""
        return max(mean[k][j] + std[k][j] for k in mean for j in idxs) * margin

    draw(ax1, range(7))
    ax1.set_xticklabels(METRICS)
    ax1.set_ylim(0, min(1.0, top(range(7))))  
    ax1.set_ylabel("Wartość metryki")

    draw(ax2, [7])
    ax2.set_xticklabels([COVERAGE_LABEL])
    ax2.set_ylim(0, top([7]))              
    ax2.set_ylabel("Wartość (inna skala)")

    h, l = ax1.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=9,
               columnspacing=2, handlelength=1.4)
    # fig.suptitle(f"{name} – średnia ± odch. standardowe", y=0.98, fontsize=12)
    fig.subplots_adjust(bottom=0.26, top=0.90, left=0.06, right=0.99)
    fig.savefig(f"{outfile_stem}.png", dpi=200)
    fig.savefig(f"{outfile_stem}.pdf")      
    plt.close(fig)


CLF_MAP = {"decision_tree": "DT", "knn": "kNN", "logistic_regression": "LR", "svm": "SVM"}

def _is_float(s):
    try:
        float(s.replace(",", "."))
        return True
    except ValueError:
        return False

def parse_table(text):
    """Tabela wklejona z Excela (TSV) -> (mean, std) w formacie używanym przez plot_dataset."""
    mean, std = {}, {}
    method = None
    for line in text.strip().splitlines():
        parts = [p.strip() for p in line.split("\t")]
        idx = next((i for i, p in enumerate(parts) if _is_float(p)), None)
        if idx is None:                       # nagłówek
            continue
        labels = [p for p in parts[:idx] if p]
        clf_raw = labels[-1].lower()
        if len(labels) >= 2 and labels[-2].upper() in ("BR", "CC", "ECC"):
            method = labels[-2].upper()
        nums = [float(p.replace(",", ".")) for p in parts[idx:] if p != ""]
        mean[(method, CLF_MAP[clf_raw])] = nums[0::2]
        std[(method, CLF_MAP[clf_raw])] = nums[1::2]
    return mean, std

tables = {
    "birds": """		hamming_loss	std	subset_accuracy	std	macro_F1	std	micro_F1	std	ranking_loss	std	average_precision	std	one_error	std	coverage	std
BR	decision_tree	0.072	0.002	0.368	0.016	0.242	0.028	0.342	0.024	0.371	0.009	0.613	0.010	0.808	0.014	7.563	0.137
	kNN	0.052	0.001	0.467	0.017	0.094	0.027	0.167	0.044	0.291	0.020	0.653	0.018	0.795	0.029	6.064	0.340
	logistic_regression	0.065	0.004	0.456	0.023	0.271	0.030	0.371	0.026	0.112	0.006	0.763	0.008	0.726	0.021	2.744	0.159
	SVM	0.047	0.003	0.505	0.021	0.213	0.016	0.350	0.036	0.108	0.007	0.764	0.015	0.727	0.018	2.570	0.126
CC	decision_tree	0.071	0.003	0.372	0.024	0.247	0.017	0.352	0.024	0.365	0.011	0.618	0.011	0.801	0.018	7.527	0.143
	kNN	0.052	0.001	0.469	0.016	0.093	0.026	0.163	0.044	0.299	0.018	0.651	0.017	0.797	0.029	6.212	0.319
	logistic_regression	0.064	0.004	0.458	0.017	0.273	0.029	0.369	0.026	0.113	0.007	0.763	0.012	0.725	0.019	2.730	0.185
	SVM	0.048	0.003	0.504	0.022	0.216	0.023	0.350	0.038	0.109	0.007	0.763	0.012	0.727	0.021	2.577	0.135
ECC	decision_tree	0.070	0.002	0.378	0.023	0.260	0.025	0.360	0.025	0.309	0.013	0.666	0.010	0.775	0.019	6.699	0.248
	kNN	0.052	0.001	0.469	0.017	0.093	0.025	0.161	0.044	0.280	0.018	0.668	0.016	0.799	0.027	5.895	0.304
	logistic_regression	0.064	0.003	0.459	0.019	0.274	0.026	0.372	0.026	0.111	0.005	0.765	0.009	0.723	0.021	2.708	0.158
	SVM	0.047	0.003	0.505	0.023	0.219	0.019	0.354	0.034	0.108	0.008	0.765	0.015	0.727	0.017	2.551	0.142
""",

    "emotions": """		hamming_loss	std	subset_accuracy	std	macro_F1	std	micro_F1	std	ranking_loss	std	average_precision	std	one_error	std	coverage	std
BR	decision_tree	0.283	0.012	0.133	0.019	0.542	0.025	0.548	0.024	0.551	0.028	0.530	0.014	0.468	0.026	3.726	0.164
	kNN	0.210	0.015	0.276	0.034	0.629	0.032	0.644	0.030	0.250	0.017	0.730	0.016	0.293	0.017	2.264	0.116
	logistic_regression	0.233	0.012	0.193	0.035	0.607	0.027	0.617	0.028	0.187	0.018	0.775	0.018	0.308	0.025	1.925	0.101
	SVM	0.193	0.013	0.284	0.028	0.630	0.028	0.655	0.029	0.156	0.017	0.810	0.015	0.253	0.021	1.762	0.110
CC	decision_tree	0.277	0.011	0.177	0.017	0.550	0.021	0.558	0.022	0.530	0.022	0.550	0.011	0.460	0.021	3.627	0.114
	kNN	0.215	0.014	0.286	0.034	0.633	0.028	0.649	0.026	0.245	0.020	0.734	0.017	0.306	0.016	2.234	0.135
	logistic_regression	0.238	0.014	0.226	0.036	0.605	0.027	0.614	0.028	0.199	0.021	0.759	0.021	0.342	0.028	1.968	0.118
	SVM	0.196	0.014	0.302	0.027	0.638	0.030	0.664	0.031	0.161	0.018	0.801	0.017	0.281	0.027	1.765	0.109
ECC	decision_tree	0.257	0.014	0.198	0.031	0.579	0.028	0.593	0.028	0.301	0.030	0.695	0.019	0.375	0.023	2.556	0.195
	kNN	0.213	0.014	0.286	0.030	0.637	0.026	0.651	0.025	0.203	0.017	0.770	0.015	0.291	0.022	2.015	0.110
	logistic_regression	0.228	0.015	0.233	0.040	0.618	0.029	0.627	0.030	0.186	0.021	0.773	0.022	0.319	0.027	1.908	0.114
	SVM	0.194	0.013	0.304	0.030	0.649	0.031	0.669	0.030	0.155	0.018	0.808	0.017	0.262	0.026	1.751	0.106
""",

    "enron": """		hamming_loss	std	subset_accuracy	std	macro_F1	std	micro_F1	std	ranking_loss	std	average_precision	std	one_error	std	coverage	std
BR	decision_tree	0.073	0.002	0.069	0.013	0.180	0.008	0.455	0.010	0.515	0.014	0.342	0.012	0.465	0.026	43.020	0.666
	kNN	0.062	0.002	0.064	0.019	0.069	0.005	0.256	0.031	0.445	0.043	0.375	0.035	0.587	0.078	38.119	0.807
	logistic_regression	0.053	0.001	0.117	0.010	0.191	0.010	0.533	0.007	0.105	0.003	0.645	0.003	0.287	0.009	15.122	0.306
	SVM	0.047	0.001	0.116	0.013	0.135	0.006	0.549	0.006	0.084	0.002	0.681	0.003	0.249	0.014	12.572	0.170
CC	decision_tree	0.075	0.002	0.092	0.010	0.177	0.011	0.447	0.013	0.527	0.014	0.347	0.014	0.468	0.024	43.042	0.470
	kNN	0.063	0.002	0.104	0.025	0.066	0.005	0.266	0.022	0.471	0.036	0.383	0.027	0.565	0.047	39.160	0.622
	logistic_regression	0.053	0.001	0.131	0.008	0.191	0.011	0.532	0.008	0.104	0.003	0.646	0.004	0.293	0.011	15.046	0.397
	SVM	0.047	0.001	0.129	0.010	0.143	0.008	0.561	0.005	0.083	0.001	0.684	0.004	0.254	0.012	12.379	0.183
ECC	decision_tree	0.063	0.002	0.098	0.012	0.191	0.011	0.513	0.012	0.275	0.009	0.529	0.015	0.388	0.030	31.452	0.749
	kNN	0.065	0.002	0.107	0.025	0.065	0.003	0.261	0.026	0.374	0.033	0.430	0.027	0.591	0.056	35.716	0.818
	logistic_regression	0.052	0.001	0.135	0.009	0.193	0.010	0.540	0.006	0.095	0.002	0.656	0.003	0.290	0.012	14.094	0.333
	SVM	0.047	0.000	0.139	0.010	0.141	0.008	0.554	0.006	0.083	0.001	0.680	0.004	0.272	0.014	12.362	0.185
""",

    "medical": """		hamming_loss	std	subset_accuracy	std	macro_F1	std	micro_F1	std	ranking_loss	std	average_precision	std	one_error	std	coverage	std
BR	decision_tree	0.013	0.001	0.605	0.013	0.414	0.024	0.774	0.012	0.216	0.017	0.717	0.013	0.237	0.021	11.579	0.852
	kNN	0.025	0.001	0.241	0.017	0.083	0.010	0.420	0.028	0.227	0.035	0.544	0.014	0.487	0.031	12.004	1.573
	logistic_regression	0.014	0.001	0.516	0.023	0.327	0.019	0.709	0.018	0.028	0.003	0.854	0.008	0.197	0.015	1.915	0.105
	SVM	0.016	0.001	0.470	0.026	0.313	0.027	0.687	0.017	0.036	0.004	0.815	0.012	0.252	0.018	2.319	0.171
CC	decision_tree	0.013	0.001	0.615	0.023	0.409	0.021	0.768	0.018	0.223	0.018	0.719	0.019	0.236	0.025	11.897	0.959
	kNN	0.026	0.002	0.259	0.022	0.090	0.015	0.433	0.027	0.222	0.030	0.539	0.024	0.501	0.041	11.819	1.375
	logistic_regression	0.014	0.001	0.526	0.026	0.327	0.019	0.711	0.019	0.029	0.003	0.853	0.007	0.197	0.016	1.929	0.098
	SVM	0.016	0.001	0.481	0.027	0.317	0.027	0.693	0.019	0.036	0.004	0.818	0.009	0.246	0.013	2.339	0.171
ECC	decision_tree	0.012	0.001	0.633	0.021	0.421	0.030	0.785	0.015	0.133	0.013	0.808	0.011	0.186	0.014	7.477	0.672
	kNN	0.025	0.002	0.271	0.023	0.089	0.011	0.442	0.025	0.197	0.036	0.592	0.020	0.502	0.039	10.570	1.632
	logistic_regression	0.014	0.001	0.529	0.025	0.329	0.022	0.715	0.018	0.029	0.003	0.852	0.008	0.199	0.015	1.933	0.093
	SVM	0.016	0.001	0.485	0.026	0.315	0.026	0.690	0.019	0.036	0.004	0.818	0.011	0.246	0.016	2.312	0.174
""",

    "scene": """		hamming_loss	std	subset_accuracy	std	macro_F1	std	micro_F1	std	ranking_loss	std	average_precision	std	one_error	std	coverage	std
BR	decision_tree	0.157	0.006	0.351	0.016	0.581	0.011	0.571	0.012	0.462	0.014	0.547	0.011	0.451	0.017	2.411	0.073
	kNN	0.101	0.004	0.605	0.009	0.697	0.009	0.691	0.010	0.154	0.005	0.793	0.006	0.267	0.010	0.877	0.026
	logistic_regression	0.127	0.004	0.459	0.012	0.656	0.009	0.645	0.008	0.111	0.005	0.813	0.007	0.307	0.013	0.645	0.022
	SVM	0.082	0.002	0.629	0.010	0.755	0.008	0.750	0.008	0.068	0.003	0.879	0.004	0.206	0.007	0.425	0.015
CC	decision_tree	0.159	0.006	0.419	0.020	0.576	0.013	0.565	0.014	0.449	0.015	0.583	0.013	0.436	0.016	2.355	0.080
	kNN	0.102	0.004	0.622	0.010	0.699	0.009	0.693	0.009	0.154	0.005	0.797	0.005	0.269	0.010	0.879	0.025
	logistic_regression	0.123	0.005	0.568	0.015	0.672	0.014	0.658	0.013	0.118	0.007	0.805	0.010	0.318	0.014	0.681	0.033
	SVM	0.082	0.003	0.674	0.009	0.765	0.008	0.757	0.008	0.070	0.003	0.876	0.004	0.210	0.006	0.434	0.019
ECC	decision_tree	0.148	0.005	0.439	0.017	0.608	0.010	0.598	0.011	0.259	0.014	0.714	0.012	0.386	0.014	1.402	0.076
	kNN	0.101	0.004	0.626	0.012	0.705	0.011	0.698	0.011	0.137	0.006	0.813	0.007	0.270	0.012	0.793	0.034
	logistic_regression	0.115	0.004	0.559	0.013	0.684	0.011	0.673	0.011	0.106	0.004	0.821	0.007	0.296	0.012	0.617	0.020
	SVM	0.080	0.002	0.671	0.010	0.771	0.006	0.764	0.006	0.068	0.002	0.879	0.003	0.205	0.006	0.423	0.014
""",

    "yeast": """		hamming_loss	std	subset_accuracy	std	macro_F1	std	micro_F1	std	ranking_loss	std	average_precision	std	one_error	std	coverage	std
BR	decision_tree	0.282	0.004	0.038	0.006	0.383	0.005	0.536	0.006	0.556	0.007	0.486	0.006	0.493	0.012	11.528	0.091
	kNN	0.213	0.004	0.185	0.008	0.409	0.005	0.627	0.006	0.266	0.006	0.698	0.007	0.286	0.013	7.832	0.086
	logistic_regression	0.220	0.002	0.126	0.006	0.398	0.005	0.614	0.003	0.191	0.005	0.735	0.007	0.269	0.014	6.706	0.048
	SVM	0.190	0.002	0.190	0.008	0.388	0.007	0.655	0.003	0.161	0.003	0.773	0.007	0.220	0.013	6.237	0.051
CC	decision_tree	0.289	0.005	0.098	0.007	0.379	0.010	0.528	0.009	0.559	0.010	0.503	0.005	0.501	0.014	10.875	0.142
	kNN	0.216	0.004	0.197	0.010	0.412	0.008	0.625	0.008	0.272	0.006	0.694	0.007	0.294	0.012	7.967	0.086
	logistic_regression	0.235	0.003	0.174	0.006	0.413	0.006	0.599	0.005	0.224	0.004	0.691	0.007	0.324	0.012	7.289	0.061
	SVM	0.199	0.003	0.239	0.007	0.431	0.010	0.654	0.005	0.186	0.004	0.736	0.006	0.259	0.011	6.724	0.120
ECC	decision_tree	0.243	0.007	0.124	0.011	0.407	0.010	0.595	0.013	0.258	0.009	0.691	0.010	0.305	0.015	7.645	0.130
	kNN	0.211	0.005	0.209	0.011	0.417	0.008	0.638	0.008	0.212	0.005	0.738	0.007	0.265	0.011	7.034	0.070
	logistic_regression	0.221	0.002	0.170	0.006	0.402	0.007	0.620	0.003	0.192	0.004	0.736	0.006	0.262	0.014	6.655	0.055
	SVM	0.192	0.003	0.243	0.009	0.411	0.007	0.671	0.006	0.165	0.003	0.768	0.007	0.227	0.009	6.245	0.057
""",
}

if __name__ == "__main__":
    for name, txt in tables.items():
        mean, std = parse_table(txt)
        plot_dataset(name, mean, std, f"{name}_wykres_std")