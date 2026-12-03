"""Give the raw extraction (extract_outputs.py) short, readable names.

Usage: python organize_results.py <raw_results_dir> <clean_results_dir>
"""
import re
import shutil
import sys
from pathlib import Path

SCENES = {
    "MVUB": ["andrew", "david", "phil", "sarah"],
    "8iVFB": ["longdress", "loot", "redandblack", "soldier"],
    "Owlii": ["basketball_player", "dancer", "exercise", "model"],
}
P5_SCALES = ["s0.75", "s0.5", "s0.25"]
P4_KIND = ["A_debit_qualite", "C_qualite_energie_latence_r7", "D_qualite_energie_vs_debit"]  # letters as in the notebooks

ENERGY_TABLES = {
    "cell4_": "00_test_officiel_pcgcv2.csv",
    "cell11_": "01_energie_par_module_redandblack_r1.csv",
    "cell11c_.*table01": "02_profil_par_groupe_redandblack_r1.csv",
    "cell11c_.*table02": "03_totaux_par_scene.csv",
    "cell12_.*table01": "04_macs_vs_energie_redandblack_r1.csv",
    "cell12_.*table02": "05_controle_flops_vs_papier.csv",
    "cell13_.*table01": "06_validation_a_modules_isoles.csv",
    "cell13_.*table02": "07_validation_b_pipeline_sondes.csv",
    "cell13_.*table03": "08_validation_ratio_isole_pipeline_redandblack_r1.csv",
    "cell13_.*table04": "09_validation_c_memoire_gpu.csv",
    "cell13_.*table05": "10_validation_d_puissance_attente_gpu.csv",
    "cell13_.*table06": "11_validation_e_environnement.csv",
    "cell14_": "energie_cpu_wsl_redandblack_r1.csv",
    "cell15_": "energie_gpu_cpu_redandblack_r1_r7.csv",
}
ENERGY_FIGURES = {
    "cell5_": "00_nuages_decodes_r1_r4_r7.png",
    "cell11b_": "01_energie_par_scene_r1_vs_r7.png",
    "cell11c_": "02_profil_par_groupe_redandblack_r1.png",
    "cell12_": "03_macs_vs_energie.png",
    "cell13_": "04_ratio_isole_pipeline.png",
    "cell14_": "energie_cpu_wsl_redandblack_r1.png",
    "cell15_.*fig01": "energie_gpu_cpu_01.png",
    "cell15_.*fig02": "energie_gpu_cpu_02.png",
}
ENERGY_LOGS = {"cell3_": "test_officiel_pcgcv2.txt", "cell10_": "mesure_par_module.txt",
               "cell13_": "validation_des_mesures.txt"}


def match(table, name):
    for pattern, new in table.items():
        if re.match(pattern, name):
            return new
    return None


def new_name(rel, key):
    parts = rel.parts
    name = rel.name
    kind = parts[-2]  # tables / figures / logs
    if parts[0] == "energy":
        mapping = {"tables": ENERGY_TABLES, "figures": ENERGY_FIGURES, "logs": ENERGY_LOGS}[kind]
        return match(mapping, name)
    dataset = parts[1]
    scenes = SCENES[dataset]
    if kind == "logs":
        if re.match(r"cell[12]_", name):
            return None  # installation logs: no result inside
        if name.startswith("cellm2"):
            return "M2_test_metriques.txt"
        if name.startswith("cells2"):
            return "S2_campagne_scaling.txt"
        if name.startswith("cellp3_bis"):
            return "P3bis_campagne_exercise_model.txt"
        if name.startswith("cellp3"):
            return "P3_campagne_reconstruction.txt"
        if name.startswith("cellp5"):
            return "P5_visualisation.txt"
        return name
    n = int(re.search(r"(?:table|fig)(\d+)", name).group(1))
    if kind == "tables":
        if name.startswith("cells3"):
            return {1: "synthese_scaling_{}_r7.csv".format(
                {"MVUB": "andrew", "8iVFB": "redandblack", "Owlii": "basketball_player"}[dataset]),
                    2: "scaling_tous_debits.csv"}[n]
        if name.startswith("cellp4"):
            if n <= 4:
                return "avant_apres_{}_r7.csv".format(scenes[n - 1])
            return {5: "avant_apres_moyenne_r7.csv", 6: "part_ecart_recuperee_r7.csv"}[n]
    if kind == "figures":
        if name.startswith("cells4"):
            return "S4_graphes_{:02d}.png".format(n)
        if name.startswith("cells5"):
            return "S5_nuage_apres_scaling.png"
        if name.startswith("cellp4"):
            if n <= 12:
                return "P4_{}_{}.png".format(scenes[(n - 1) // 3], P4_KIND[(n - 1) % 3])
            return "P4_E_part_ecart_recuperee.png"
        if name.startswith("cellp5"):
            return "P5_{}_{}_avant_apres.png".format(scenes[(n - 1) // 3], P5_SCALES[(n - 1) % 3])
    return name


def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    if dst.exists():
        shutil.rmtree(dst)
    seen = set()
    for path in sorted(src.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(src)
        name = new_name(rel, None)
        if name is None:
            continue
        target = dst / rel.parent / name
        if target in seen:
            raise SystemExit("name collision: {}".format(target))
        seen.add(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        print(rel, "->", target.relative_to(dst))


if __name__ == "__main__":
    main()
