"""LaTeX table of the p-values of the proposed model against the baseline, per rate (rows) and metric (columns).

``generate_latex_pvalue_table(csv_paths_dict, output_tex_file, baseline_name)``: ``csv_paths_dict`` maps each metric
column (``"AP50"``, ...) to its ``get_stddev_seeds_SigTests.py`` CSV (``P-value_<bpp>`` columns of the first
non-baseline row) and ``"csv_file"`` to the JPEG AI ``results_summary.csv`` of the test set (``Target Bpp`` →
``Bpp Mean``, the first column of the table). p-values below 0.001 are written as ``x.xxe-xx``; values above 0.05 are
set in bold.

Edit the variables under ``if __name__ == "__main__":`` and run the script (venv ``venv_Detection_py3.8``). Output:
``${CDIP_RESULTS}/Detectron2/results/Significance_Tests/p_values_table_<Lucchi|Kasthuri><out_suffix>.tex`` (default
``out_suffix`` ``_Test``; ``""`` overwrites the published tables).
"""
from cdip_core import paths as cdip_paths
import pandas as pd

def generate_latex_pvalue_table(csv_paths_dict, output_tex_file, baseline_name="CD_Baseline"):
    # 1. Load the Bpp Mapping (Target Bpp -> Bpp Mean)
    csv_paths_dict = dict(csv_paths_dict)
    mapping_path = csv_paths_dict.pop("csv_file")
    mapping_df = pd.read_csv(mapping_path)
    
    # Create a dictionary for lookup: {12: 0.0895, 25: 0.3456, ...}
    # Note: We ensure the keys are integers for easy matching
    bpp_map = dict(zip(mapping_df['Target Bpp'].astype(int), mapping_df['Bpp Mean']))

    # 2. Extract P-values from Metric CSVs
    table_data = {} # Structure: {Target_Bpp_Int: {Metric_Name: p_val}}
    metrics = csv_paths_dict.keys()
    
    for metric, path in csv_paths_dict.items():
        df = pd.read_csv(path, sep=';')
        
        # Filter for the proposed model
        proposed_df = df[df['Model'] != baseline_name]
        if proposed_df.empty:
            continue
        row = proposed_df.iloc[0]
        
        # Find all P-value columns (e.g., P-value_012)
        p_cols = [c for c in df.columns if c.startswith("P-value_")]
        
        for col in p_cols:
            # Extract target bpp (handle '012' -> 12)
            target_bpp_str = col.replace("P-value_", "")
            target_bpp_int = int(target_bpp_str)
            
            p_val = row[col]
            
            if target_bpp_int not in table_data:
                table_data[target_bpp_int] = {}
            table_data[target_bpp_int][metric] = p_val

    # 3. Build LaTeX Table with Booktabs
    col_setup = "l" + "c" * len(metrics)
    
    tex = []
    tex.append(r"\begin{table}[ht]")
    tex.append(r"\centering")
    tex.append(r"\caption{Statistical Significance ($p$-values) across different metrics and bitrates using [1] as the baseline.}")
    tex.append(r"\begin{tabular}{" + col_setup + r"}")
    tex.append(r"\toprule")
    
    # Header: Actual Bpp (Mean) | Metric 1 | Metric 2 ...
    clean_metrics = [m.replace("_", r"\_") for m in metrics]
    header = r"\multirow{2}{*}{bpp} & \multicolumn{" + str(len(metrics)) + r"}{c}{Metrics} \\"
    tex.append(header)
    midrule = r"\cmidrule(lr){" + "2-" + str(len(metrics)+1) + r"}"
    tex.append(midrule)
    header = " & " + " & ".join(clean_metrics) + r" \\"
    tex.append(header)
    tex.append(r"\midrule")
    
    # Rows: Sorted by Target Bpp (which aligns with bitrate order)
    for target_bpp in sorted(table_data.keys()):
        # Get the Mean Bpp from our mapping
        actual_bpp = bpp_map.get(target_bpp, target_bpp) 
        row_str = f"{actual_bpp:.4f}" # Format mean bpp to 4 decimals
        
        for metric in metrics:
            p_val = table_data[target_bpp].get(metric, 1.0)
            p_val = float(p_val.replace(",", ".")) # Ensure it's a float
            
            # Format p-value
            if p_val < 0.001:
                formatted_p = f"{p_val:.2e}"
            else:
                formatted_p = f"{p_val:.4f}"
            
            # Bold if not significant (p > 0.05)
            if p_val > 0.05:
                formatted_p = r"\mathbf{" + formatted_p + "}"
                
            row_str += f" & {formatted_p}"
        
        row_str += r" \\"
        tex.append(row_str)
    
    tex.append(r"\bottomrule")
    tex.append(r"\end{tabular}")
    tex.append(r"\label{tab:significance_bpp_mean}")
    tex.append(r"\end{table}")
    
    # Write to file
    with open(output_tex_file, "w") as f:
        f.write("\n".join(tex))
    
    print(f"LaTeX table generated: {output_tex_file}")

SIG_DIR = cdip_paths.RESULTS + "/Detectron2/results/Significance_Tests"
CSV_RESULTS = {
    "Lucchi++": {
        "csv_file": (cdip_paths.JPEGAI_DATA + "/results_Test_In_Lucchi++/8bits_sRGB/JPEG-AI/high_op_tools_on_LatRep_testSet/results_summary.csv"),
        "AP50": SIG_DIR + "/VarSeed_Lucchi_AP50_SigTests.csv",
        "AP75": SIG_DIR + "/VarSeed_Lucchi_AP75_SigTests.csv",
        "AP":   SIG_DIR + "/VarSeed_Lucchi_AP_SigTests.csv",
    },
    "Kasthuri++": {
        "csv_file": (cdip_paths.JPEGAI_DATA + "/results_Test_In_Kasthuri++/8bits_sRGB/JPEG-AI/high_op_tools_on_LatRep_test_Padding_1664x1536/results_summary.csv"),
        "AP50": SIG_DIR + "/VarSeed_Kasthuri_AP50_SigTests.csv",
        "AP75": SIG_DIR + "/VarSeed_Kasthuri_AP75_SigTests.csv",
        "AP":   SIG_DIR + "/VarSeed_Kasthuri_AP_SigTests.csv",
    },
}

if __name__ == "__main__":
    dataset = "Lucchi++"    # "Lucchi++" or "Kasthuri++"
    out_suffix = "_Test"    # "" overwrites the published tables

    generate_latex_pvalue_table(CSV_RESULTS[dataset],
                                f"{SIG_DIR}/p_values_table_{dataset.rstrip('+')}{out_suffix}.tex")
